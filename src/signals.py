"""H1 — sinal não-linear versus sinal binário (agenda_pesquisa.pdf, Seção 4.1).

Sinal com tanh:
    w_{i,t} = (c/sigma_{i,t}) * tanh( r_{i,t-h,t} / (sigma_{i,t} * sqrt(h)) )

Sinal com polinômio cúbico: peso proporcional a a*phi_hat_{i,t} - b*phi_hat_{i,t}^3, onde
phi_hat_{i,t} é a força da tendência normalizada e a,b são estimados por regressão usando
apenas dados passados.

Duas leituras não literais na agenda, ambas documentadas em LOG_DIVERGENCIAS.md:
    - phi_hat_{i,t} é lido aqui como o mesmo argumento normalizado usado dentro do tanh:
      phi_hat = r_{t-h,t} / (sigma_{i,t} * sqrt(h)) — mesma notação "chapéu", introduzida
      uma linha antes da fórmula cúbica.
    - Como sigma_{i,t} é anualizado (Seção 3.2) mas h é medido em meses, sqrt(h) vira
      sqrt(h/12) para manter a mesma unidade (variância escalando linearmente com o tempo em
      anos sob um passeio aleatório).
    - a, b não têm índice i na fórmula (só phi_hat tem) — são parâmetros globais, estimados
      em painel (pooled) entre instrumentos, não um par por instrumento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.replication import _month_end_dates, apply_monthly_weights_to_daily_returns, vol_60d_annualized
from src.returns import compute_returns


def phi_normalized(price: pd.Series, returns: pd.Series, month_ends: pd.DatetimeIndex, h_months: int) -> pd.Series:
    """phi_hat_{t} = r_{t-h,t} / (sigma_{t} * sqrt(h/12)), avaliado em cada fim de mês."""
    price_at_month_end = price.reindex(month_ends, method="ffill")
    lagged = price_at_month_end.shift(h_months)
    r_h = price_at_month_end / lagged - 1

    sigma = vol_60d_annualized(returns, month_ends)
    return r_h / (sigma * np.sqrt(h_months / 12))


def tanh_weight(phi: pd.Series) -> pd.Series:
    return np.tanh(phi)


def _fit_cubic_coefficients(painel_phi: np.ndarray, painel_retorno_seguinte: np.ndarray) -> tuple[float, float]:
    """OLS sem intercepto de retorno_seguinte ~ phi + phi^3, retornando (a, b) tais que o peso
    é a*phi - b*phi^3 (ou seja, b = -coeficiente bruto de phi^3)."""
    X = np.column_stack([painel_phi, painel_phi ** 3])
    coef, *_ = np.linalg.lstsq(X, painel_retorno_seguinte, rcond=None)
    a, coef_phi3 = coef
    b = -coef_phi3
    return float(a), float(b)


def cubic_weight_panel(
    phi_by_ticker: dict[str, pd.Series], next_month_return_by_ticker: dict[str, pd.Series]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Para cada fim de mês m, ajusta (a,b) usando só pares (phi_s, retorno_{s+1}) com s < m
    (nenhum dado de m em diante entra na regressão), depois usa phi_m para prever o peso do
    mês m+1: a*phi_m - b*phi_m^3.

    Retorna (pesos_cubico, coeficientes_ab) para inspeção.

    Nota de desempenho (Fase 6): reescrita para O(M·K·log M) em vez do laço original
    O(M²·K) (para cada mês, reconstruía o painel inteiro varrendo, em Python puro, todo o
    histórico anterior de cada instrumento). A reescrita pré-ordena os pares (phi, retorno
    seguinte) por instrumento e usa corte por busca binária (`searchsorted`) em vez de
    reconstruir a lista a cada mês — resultado numérico idêntico (verificado byte-a-byte
    contra a versão anterior nos dados reais do projeto antes da troca, ver
    LOG_DIVERGENCIAS.md), ~95x mais rápido. Necessário porque a Fase 6 reexecuta esta função
    milhares de vezes (teste de permutação de Monte Carlo).
    """
    all_month_ends = pd.DatetimeIndex(sorted(set().union(*[s.index for s in phi_by_ticker.values()])))

    pares_por_ticker = {}
    for ticker, phi in phi_by_ticker.items():
        next_ret = next_month_return_by_ticker[ticker]
        common_idx = phi.index.intersection(next_ret.index).sort_values()
        pares_por_ticker[ticker] = (common_idx, phi.loc[common_idx].to_numpy(), next_ret.loc[common_idx].to_numpy())

    coeficientes = []
    pesos_por_ticker = {t: {} for t in phi_by_ticker}

    for m in all_month_ends:
        partes_phi, partes_ret = [], []
        for common_idx, phi_vals, ret_vals in pares_por_ticker.values():
            corte = common_idx.searchsorted(m, side="left")
            if corte > 0:
                partes_phi.append(phi_vals[:corte])
                partes_ret.append(ret_vals[:corte])

        if not partes_phi:
            continue
        painel_phi = np.concatenate(partes_phi)
        painel_ret = np.concatenate(partes_ret)

        if len(painel_phi) < 24:  # mínimo de observações pooled para uma regressão de 2 parâmetros minimamente estável
            continue

        a, b = _fit_cubic_coefficients(painel_phi, painel_ret)
        coeficientes.append({"mes": m, "a": a, "b": b, "n_obs_painel": len(painel_phi)})

        for ticker, phi in phi_by_ticker.items():
            if m in phi.index and pd.notna(phi.loc[m]):
                pesos_por_ticker[ticker][m] = a * phi.loc[m] - b * phi.loc[m] ** 3

    pesos_cubico = pd.DataFrame(pesos_por_ticker)
    coeficientes_ab = pd.DataFrame(coeficientes).set_index("mes")
    return pesos_cubico, coeficientes_ab


def build_h1_inputs(prices: dict[str, pd.Series], h_months: int) -> dict:
    """Monta phi, sigma, retorno do mês seguinte (para a regressão do sinal cúbico) e as
    datas de fim de mês comuns a todo o universo — usado tanto pelo tanh quanto pelo
    cúbico."""
    all_dates = sorted(set().union(*[p.index for p in prices.values()]))
    all_dates = pd.DatetimeIndex(all_dates)
    month_ends = _month_end_dates(all_dates)

    phi_by_ticker, sigma_by_ticker, returns_by_ticker, next_month_return_by_ticker = {}, {}, {}, {}
    for ticker, price in prices.items():
        returns = compute_returns(price)
        returns_by_ticker[ticker] = returns
        sigma_by_ticker[ticker] = vol_60d_annualized(returns, month_ends)

        phi = phi_normalized(price, returns, month_ends, h_months).dropna()
        phi_by_ticker[ticker] = phi

        price_me = price.reindex(month_ends, method="ffill")
        retorno_mensal = (price_me / price_me.shift(1) - 1)
        next_month_return_by_ticker[ticker] = retorno_mensal.shift(-1).dropna()

    return {
        "all_dates": all_dates,
        "month_ends": month_ends,
        "phi_by_ticker": phi_by_ticker,
        "sigma_by_ticker": sigma_by_ticker,
        "returns_by_ticker": returns_by_ticker,
        "next_month_return_by_ticker": next_month_return_by_ticker,
    }


def build_tanh_portfolio_returns(prices: dict[str, pd.Series], h_months: int) -> tuple[pd.Series, dict]:
    """w_{i,t} (antes de c) = tanh(phi_hat_{i,t}) / sigma_{i,t}, aplicado ao mês seguinte."""
    inputs = build_h1_inputs(prices, h_months)
    pesos = {}
    for ticker, phi in inputs["phi_by_ticker"].items():
        sigma = inputs["sigma_by_ticker"][ticker].reindex(phi.index)
        pesos[ticker] = (tanh_weight(phi) / sigma).dropna()

    pesos_mensais = pd.DataFrame(pesos)
    retorno = apply_monthly_weights_to_daily_returns(pesos_mensais, inputs["returns_by_ticker"], inputs["all_dates"])
    return retorno, {"pesos_mensais": pesos_mensais}


def build_cubic_portfolio_returns(prices: dict[str, pd.Series], h_months: int) -> tuple[pd.Series, dict]:
    """w_{i,t} (antes de c) = (a*phi_hat_{i,t} - b*phi_hat_{i,t}^3) / sigma_{i,t}, com a,b
    estimados em painel expansivo (ver cubic_weight_panel), aplicado ao mês seguinte."""
    inputs = build_h1_inputs(prices, h_months)
    pesos_cubico_bruto, coeficientes_ab = cubic_weight_panel(
        inputs["phi_by_ticker"], inputs["next_month_return_by_ticker"]
    )

    pesos = {}
    for ticker in pesos_cubico_bruto.columns:
        sigma = inputs["sigma_by_ticker"][ticker].reindex(pesos_cubico_bruto.index)
        pesos[ticker] = (pesos_cubico_bruto[ticker] / sigma).dropna()

    pesos_mensais = pd.DataFrame(pesos)
    retorno = apply_monthly_weights_to_daily_returns(pesos_mensais, inputs["returns_by_ticker"], inputs["all_dates"])
    return retorno, {"pesos_mensais": pesos_mensais, "coeficientes_ab": coeficientes_ab}
