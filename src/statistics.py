"""Utilitários estatísticos compartilhados entre fases.

Erro-padrão do Sharpe Ratio com correção de Newey-West — agenda_pesquisa.pdf, Seção 3.3:

    SE[SR_hat] = sqrt( (1/T) * (1 + mu_hat^2 / (2*sigma_hat^2)) * V_NW_hat )

onde V_NW_hat é "a variância de longo prazo estimada com kernel de Bartlett". Lida aqui como
a razão entre a variância de longo prazo (ajustada por autocorrelação) e a variância amostral
simples — dessa forma a fórmula se reduz à conhecida aproximação de Lo (2002) para retornos
i.i.d., SE[SR] = sqrt((1 + SR^2/2)/T), no caso em que não há autocorrelação (V_NW = 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _autocovariance(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    T = len(x)
    if lag == 0:
        return float(np.sum(x * x) / T)
    return float(np.sum(x[lag:] * x[:-lag]) / T)


def long_run_variance_bartlett(x: pd.Series, lags: int) -> float:
    """gamma_0 + 2 * sum_{k=1}^{lags} (1 - k/(lags+1)) * gamma_k — kernel de Bartlett."""
    values = x.dropna().to_numpy()
    lrv = _autocovariance(values, 0)
    for k in range(1, lags + 1):
        peso_bartlett = 1 - k / (lags + 1)
        lrv += 2 * peso_bartlett * _autocovariance(values, k)
    return lrv


def newey_west_sharpe_se(returns: pd.Series, lags: int) -> dict:
    """Sharpe ratio (na frequência da série de entrada) e seu erro-padrão ajustado por
    Newey-West. Retorna também V_NW para inspeção (quanto maior que 1, mais a autocorrelação
    está inflando a incerteza em relação ao caso i.i.d.)."""
    returns = returns.dropna()
    T = len(returns)
    mu = returns.mean()
    sigma = returns.std(ddof=0)
    sharpe = mu / sigma

    lrv = long_run_variance_bartlett(returns, lags)
    v_nw = lrv / (sigma ** 2)

    se = np.sqrt((1 / T) * (1 + sharpe ** 2 / 2) * v_nw)

    return {
        "sharpe": sharpe,
        "se_newey_west": se,
        "v_nw": v_nw,
        "n_obs": T,
        "lags": lags,
    }


def annualize_sharpe(sharpe_diario: float, se_diario: float, periodos_por_ano: int = 252) -> dict:
    """Convenção padrão de anualização de Sharpe/SE por sqrt(periodos_por_ano) — mesma usada
    por Lo (2002) e pela literatura de trend-following citada no protocolo de boas práticas."""
    fator = np.sqrt(periodos_por_ano)
    return {"sharpe_anual": sharpe_diario * fator, "se_anual": se_diario * fator}
