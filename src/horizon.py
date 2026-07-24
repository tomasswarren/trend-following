"""H2 — horizonte endógeno versus horizonte fixo (agenda_pesquisa.pdf, Seção 4.2).

Half-life da persistência, por regressão exponencial sobre o perfil de ACF:

    rho_hat_k = alpha * exp(-lambda*k),   h* = ln(2) / lambda

"Esse é o horizonte que os dados sugerem para aquele ativo específico naquele período" — ou
seja, h* é estimado POR INSTRUMENTO, usando só dados até o momento da decisão (sem
look-ahead), e pode mudar de um fold de walk-forward para o outro.

A comparação usa três versões do modelo, todas com a mesma escala por volatilidade de 60
dias e o mesmo sinal binário — só o horizonte do sinal muda:
    1. Horizonte fixo de 12 meses.
    2. Horizonte fixo "escolhido por otimização histórica": grade de candidatos
       {1,3,6,9,12,18,24,36} meses (checkpoint confirmado, ver LOG_DIVERGENCIAS.md),
       escolhido no fim de cada janela de treino por Sharpe in-sample.
    3. Horizonte endógeno h*, por instrumento, reestimado a cada fold.

Critério de comparação: Sharpe out-of-sample em validação walk-forward com janela
expansível (inicial de 5 anos, passo de 1 ano — checkpoint confirmado).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from src.characterize import compute_acf_profile
from src.replication import _month_end_dates, apply_monthly_weights_to_daily_returns, vol_60d_annualized
from src.returns import compute_returns

TRADING_DAYS_PER_MONTH = 21


def estimate_half_life_months(returns: pd.Series, max_lag: int = 252) -> float | None:
    """Ajusta rho_hat_k = alpha*exp(-lambda*k) por mínimos quadrados não-lineares e converte
    h* = ln(2)/lambda de dias de pregão para meses. Retorna None se o ajuste não convergir ou
    se lambda estimado não for positivo (perfil de ACF não decai — não há half-life finito)."""
    rho = compute_acf_profile(returns, nlags=max_lag)
    k = rho.index.to_numpy(dtype=float)
    y = rho.to_numpy(dtype=float)

    try:
        (alpha, lam), _ = curve_fit(lambda k, alpha, lam: alpha * np.exp(-lam * k), k, y, p0=[0.1, 0.01], maxfev=5000)
    except RuntimeError:
        return None

    if lam <= 0:
        return None

    half_life_dias = np.log(2) / lam
    return half_life_dias / TRADING_DAYS_PER_MONTH


def binary_signal_horizon(price: pd.Series, month_ends: pd.DatetimeIndex, h_months: int) -> pd.Series:
    """sign(P_t/P_{t-h} - 1) avaliado em cada fim de mês, com h em meses (generaliza
    signal_12m de src/replication.py para horizonte arbitrário)."""
    price_at_month_end = price.reindex(month_ends, method="ffill")
    lagged = price_at_month_end.shift(h_months)
    ret_h = price_at_month_end / lagged - 1
    return np.sign(ret_h)


def portfolio_returns_for_horizon(
    prices: dict[str, pd.Series], h_months_by_ticker: int | dict[str, int], ate_data: pd.Timestamp | None = None
) -> pd.Series:
    """Constrói o retorno diário não escalado (c=1) do portfólio de sinal binário + vol-scaling
    de 60 dias, com horizonte do sinal igual a h_months_by_ticker — um único inteiro (mesmo
    horizonte para todos os instrumentos, usado no fixo e no fixo-otimizado) ou um dicionário
    por instrumento (usado no horizonte endógeno). `ate_data`, se informado, restringe todo o
    cálculo a preços até aquela data (para avaliação in-sample durante a otimização de fold)."""
    pesos_por_ticker, retornos_por_ticker = {}, {}

    precos_recortados = {
        ticker: (price.loc[:ate_data] if ate_data is not None else price) for ticker, price in prices.items()
    }
    all_dates = sorted(set().union(*[p.index for p in precos_recortados.values()]))
    all_dates = pd.DatetimeIndex(all_dates)
    month_ends = _month_end_dates(all_dates)

    for ticker, price in precos_recortados.items():
        h = h_months_by_ticker if isinstance(h_months_by_ticker, int) else h_months_by_ticker.get(ticker)
        if h is None:
            continue

        returns = compute_returns(price)
        retornos_por_ticker[ticker] = returns

        sinal = binary_signal_horizon(price, month_ends, h)
        vol = vol_60d_annualized(returns, month_ends)
        pesos_por_ticker[ticker] = (sinal / vol).dropna()

    pesos_mensais = pd.DataFrame(pesos_por_ticker)
    return apply_monthly_weights_to_daily_returns(pesos_mensais, retornos_por_ticker, all_dates)


def best_horizon_in_sample(
    prices: dict[str, pd.Series], candidatos_meses: list[int], ate_data: pd.Timestamp
) -> tuple[int, dict[int, float]]:
    """Roda cada horizonte candidato usando só dados até `ate_data`, calcula o Sharpe diário
    in-sample de cada um, e retorna o de maior Sharpe (junto com todos os resultados, para
    inspeção)."""
    sharpe_by_h = {}
    for h in candidatos_meses:
        r = portfolio_returns_for_horizon(prices, h, ate_data=ate_data)
        if len(r) > 30:
            sharpe_by_h[h] = r.mean() / r.std()
    melhor_h = max(sharpe_by_h, key=sharpe_by_h.get)
    return melhor_h, sharpe_by_h


def generate_walkforward_folds(
    all_dates: pd.DatetimeIndex, janela_inicial_anos: int, passo_anos: int
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(fim_do_treino, fim_do_teste) para cada fold — janela de treino expansível (sempre
    começa no início da amostra), passo fixo. Backtesting_TrendFollowing_Melhores_Praticas.pdf,
    Seção 6.1: só a performance dos segmentos de teste encadeados é reportável."""
    inicio = all_dates.min()
    fim = all_dates.max()
    folds = []
    train_end = inicio + pd.DateOffset(years=janela_inicial_anos)
    while train_end < fim:
        test_end = min(train_end + pd.DateOffset(years=passo_anos), fim)
        folds.append((train_end, test_end))
        train_end = test_end
    return folds


def run_walk_forward(prices: dict[str, pd.Series], params: dict) -> dict:
    """Roda as três variantes de horizonte (fixo 12m, fixo-otimizado, endógeno) em walk-forward
    e retorna as séries de retorno OOS encadeadas de cada uma, mais o histórico de horizonte
    escolhido por fold (fixo-otimizado e endógeno) para inspeção."""
    h2 = params["fase3_eixo_principal"]["h2_horizonte_endogeno"]
    candidatos = h2["horizontes_candidatos_otimizacao_meses"]
    janela_inicial_anos = h2["walk_forward"]["janela_inicial_anos"]
    passo_anos = h2["walk_forward"]["passo_anos"]

    all_dates = pd.DatetimeIndex(sorted(set().union(*[p.index for p in prices.values()])))
    folds = generate_walkforward_folds(all_dates, janela_inicial_anos, passo_anos)

    oos_fixo, oos_otimizado, oos_endogeno = [], [], []
    historico_fold = []

    for train_end, test_end in folds:
        h_otimizado, sharpes_grade = best_horizon_in_sample(prices, candidatos, ate_data=train_end)
        horizontes_endogenos = endogenous_horizons_in_sample(prices, ate_data=train_end)

        r_fixo = portfolio_returns_for_horizon(prices, 12, ate_data=test_end)
        r_otimizado = portfolio_returns_for_horizon(prices, h_otimizado, ate_data=test_end)

        oos_fixo.append(r_fixo[(r_fixo.index > train_end) & (r_fixo.index <= test_end)])
        oos_otimizado.append(r_otimizado[(r_otimizado.index > train_end) & (r_otimizado.index <= test_end)])

        if horizontes_endogenos:
            r_endogeno = portfolio_returns_for_horizon(prices, horizontes_endogenos, ate_data=test_end)
            oos_endogeno.append(r_endogeno[(r_endogeno.index > train_end) & (r_endogeno.index <= test_end)])

        historico_fold.append({
            "train_end": train_end,
            "test_end": test_end,
            "h_otimizado_meses": h_otimizado,
            "n_instrumentos_endogeno": len(horizontes_endogenos),
            "mediana_h_endogeno_meses": np.median(list(horizontes_endogenos.values())) if horizontes_endogenos else None,
        })

    return {
        "oos_fixo_12m": pd.concat(oos_fixo).sort_index(),
        "oos_fixo_otimizado": pd.concat(oos_otimizado).sort_index(),
        "oos_endogeno": pd.concat(oos_endogeno).sort_index() if oos_endogeno else pd.Series(dtype=float),
        "historico_fold": pd.DataFrame(historico_fold).set_index("train_end"),
    }


def endogenous_horizons_in_sample(
    prices: dict[str, pd.Series], ate_data: pd.Timestamp, min_meses: int = 1, max_meses: int = 36
) -> dict[str, int]:
    """Meia-vida por instrumento, estimada só com dados até `ate_data`, arredondada para o mês
    mais próximo e limitada à mesma faixa da grade de candidatos (para manter os horizontes
    comparáveis entre variantes) — instrumentos sem ajuste válido (ver
    estimate_half_life_months) ficam de fora do portfólio endógeno naquele fold."""
    horizontes = {}
    for ticker, price in prices.items():
        returns = compute_returns(price.loc[:ate_data])
        if len(returns) < 260:
            continue
        h = estimate_half_life_months(returns)
        if h is not None:
            h_arredondado = int(np.clip(round(h), min_meses, max_meses))
            horizontes[ticker] = h_arredondado
    return horizontes
