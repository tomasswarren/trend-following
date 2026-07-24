"""Regra de condicionalidade — agenda_pesquisa.pdf, Seção 5.3.

    w^condicionado_{i,t} = w^base_{i,t} * f(P(tendencia_t), CrashRisk_t),
    f = P(tendencia_t) * (1 - CrashRisk_t)   ("forma mais simples", Seção 5.3)

Aplicado por instrumento (checkpoint confirmado, ver LOG_DIVERGENCIAS.md). O hazard Weibull
de cada estado é reestimado mensalmente (janela expansiva, sem look-ahead), mesma cadência do
resto do pipeline.
"""
from __future__ import annotations

import pandas as pd

from src.regime import expanding_crash_risk, fit_har_rv, parkinson_rv, rolling_skew
from src.replication import (
    _month_end_dates, apply_monthly_weights_to_daily_returns, calibrate_c, signal_12m, vol_60d_annualized,
)
from src.returns import apply_confirmed_price_removals, compute_returns
from src.semi_markov import assign_states, completed_sojourns, daily_trend_strength, fit_weibull_hazard_mle, p_tendencia, running_duration


def compute_instrument_regime(price: pd.Series, high: pd.Series, low: pd.Series, params: dict) -> dict:
    """Série diária de estado, duração corrente e CrashRisk para um instrumento — insumos
    para a condicionalidade e para o gráfico obrigatório de regime sobreposto ao preço."""
    p4 = params["fase4_eixo_complementar"]
    decisions_returns = compute_returns(price)

    rv = parkinson_rv(high.reindex(decisions_returns.index), low.reindex(decisions_returns.index))
    vol = decisions_returns.rolling(p4["crash_risk"]["janela_vol_dias"]).std() * (252 ** 0.5)
    skew = rolling_skew(decisions_returns, p4["crash_risk"]["janela_skew_dias"])
    crash_risk = expanding_crash_risk(
        vol, skew, p4["crash_risk"]["percentil_vol_alto"], p4["crash_risk"]["percentil_skew_baixo"]
    )

    phi = daily_trend_strength(price.reindex(decisions_returns.index), decisions_returns)
    states = assign_states(crash_risk, phi)
    duracao = running_duration(states)

    return {"returns": decisions_returns, "rv": rv, "crash_risk": crash_risk, "states": states, "duracao": duracao}


def monthly_f_factor(states: pd.Series, duracao: pd.Series, crash_risk: pd.Series, month_ends: pd.DatetimeIndex) -> pd.Series:
    """f_t mensal: reestima o hazard Weibull (janela expansiva) em cada fim de mês, usando só
    sojourns já completos até aquele ponto, e aplica ao estado/duração corrente."""
    valores = {}
    for m in month_ends:
        if m not in states.index:
            continue
        estados_ate_m = states.loc[:m]
        sojourns = completed_sojourns(estados_ate_m)

        hazard_por_estado = {}
        fit_tendencia = fit_weibull_hazard_mle(sojourns.get("tendencia", []))
        if fit_tendencia is not None:
            hazard_por_estado["tendencia"] = fit_tendencia

        estado_atual = states.loc[m]
        duracao_atual = int(duracao.loc[m])
        p_tend = p_tendencia(estado_atual, duracao_atual, hazard_por_estado)
        crash_atual = bool(crash_risk.loc[m])

        valores[m] = p_tend * (1 - crash_atual)

    return pd.Series(valores)


def portfolio_predominant_state(regimes_por_ticker: dict[str, dict]) -> pd.Series:
    """Reduz os estados por instrumento (Fase 4) a um único estado por dia do portfólio —
    não vem da agenda (que define estado por instrumento), é uma decisão de agregação
    própria da Fase 5, documentada em LOG_DIVERGENCIAS.md: se algum instrumento estiver em
    `crash` naquele dia, o portfólio é marcado `crash` (prioridade ao estado mais raro/mais
    urgente); caso contrário, o estado é o mais frequente entre `tendencia` e `neutro` entre
    os instrumentos com dado disponível naquele dia."""
    todas_as_series = {t: r["states"] for t, r in regimes_por_ticker.items()}
    painel = pd.DataFrame(todas_as_series)

    n_crash = (painel == "crash").sum(axis=1)
    n_tendencia = (painel == "tendencia").sum(axis=1)
    n_neutro = (painel == "neutro").sum(axis=1)

    estado = pd.Series("neutro", index=painel.index)
    estado[n_tendencia >= n_neutro] = "tendencia"
    estado[n_crash > 0] = "crash"
    return estado


def build_conditioned_and_base_returns(prices: dict[str, pd.Series], raw_data: dict[str, pd.DataFrame], params: dict, decisions: dict) -> dict:
    """Constrói, para o universo inteiro, o retorno do modelo base (Fase 2, sinal binário +
    vol-scaling) e do modelo condicionado (Seção 5.3), ambos calibrados ao mesmo vol-alvo de
    10% a.a. para comparação de CVaR/drawdown em risco equivalente (Seção 5.4)."""
    all_dates = sorted(set().union(*[p.index for p in prices.values()]))
    all_dates = pd.DatetimeIndex(all_dates)
    month_ends = _month_end_dates(all_dates)

    pesos_base, pesos_condicionado, daily_returns_by_ticker = {}, {}, {}
    f_factors_by_ticker, regimes_por_ticker = {}, {}

    for ticker, price in prices.items():
        price_limpo = apply_confirmed_price_removals(price, ticker, decisions)
        returns = compute_returns(price_limpo)
        daily_returns_by_ticker[ticker] = returns

        sinal = signal_12m(price_limpo, month_ends)
        vol = vol_60d_annualized(returns, month_ends)
        peso_base = (sinal / vol).dropna()
        pesos_base[ticker] = peso_base

        df_raw = raw_data[ticker]
        regime = compute_instrument_regime(price_limpo, df_raw["High"], df_raw["Low"], params)
        regimes_por_ticker[ticker] = regime
        f_t = monthly_f_factor(regime["states"], regime["duracao"], regime["crash_risk"], month_ends)
        f_factors_by_ticker[ticker] = f_t

        peso_cond = (peso_base * f_t.reindex(peso_base.index)).dropna()
        pesos_condicionado[ticker] = peso_cond

    pesos_base_df = pd.DataFrame(pesos_base)
    pesos_condicionado_df = pd.DataFrame(pesos_condicionado)

    r_base_nao_escalado = apply_monthly_weights_to_daily_returns(pesos_base_df, daily_returns_by_ticker, all_dates)
    r_cond_nao_escalado = apply_monthly_weights_to_daily_returns(pesos_condicionado_df, daily_returns_by_ticker, all_dates)

    vol_alvo = params["fase2_replicacao_dirigida"]["vol_alvo_anual"]
    c_base = calibrate_c(r_base_nao_escalado, vol_alvo)
    c_cond = calibrate_c(r_cond_nao_escalado, vol_alvo)

    return {
        "retorno_base": c_base * r_base_nao_escalado,
        "retorno_condicionado": c_cond * r_cond_nao_escalado,
        "f_factors_by_ticker": f_factors_by_ticker,
        "pesos_base": pesos_base_df,
        "pesos_condicionado": pesos_condicionado_df,
        "regimes_por_ticker": regimes_por_ticker,
    }
