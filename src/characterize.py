"""Caracterização empírica das séries (agenda_pesquisa.pdf, Seção 2.4).

Autocorrelação:
    rho_k = Cov(r_t, r_{t-k}) / Var(r_t),  k = 1, ..., 252
    rho_k > 0 (lags pequenos) => persistência; rho_k < 0 => reversão.

Hurst via Detrended Fluctuation Analysis (DFA) — "mais robusto do que o R/S clássico":
    H > 0.5 => persistência; H < 0.5 => anti-persistência; H = 0.5 => random walk.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import nolds
import pandas as pd
from statsmodels.tsa.stattools import acf

LAG_MAXIMO = 252  # agenda_pesquisa.pdf, Seção 2.4


def compute_acf_profile(returns: pd.Series, nlags: int = LAG_MAXIMO) -> pd.Series:
    valores = acf(returns.dropna(), nlags=nlags, fft=True)
    return pd.Series(valores[1:], index=range(1, nlags + 1), name="rho_k")


def compute_hurst_dfa(returns: pd.Series) -> float:
    """nolds.dfa aplica o algoritmo de Detrended Fluctuation Analysis ao perfil acumulado da
    série de retornos e retorna o expoente alpha, que é a estimativa de Hurst para este fim."""
    return float(nolds.dfa(returns.dropna().values))


def interpret_hurst(h: float) -> str:
    if h > 0.55:
        return "persistência (tendência)"
    if h < 0.45:
        return "anti-persistência (reversão)"
    return "próximo de random walk"


def plot_acf_profile(rho: pd.Series, titulo: str):
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.bar(rho.index, rho.values, width=1.0, color="steelblue")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"{titulo} — perfil de autocorrelação (k=1..{len(rho)})")
    ax.set_xlabel("lag (dias)")
    ax.set_ylabel(r"$\rho_k$")
    fig.tight_layout()
    return fig


def characterize_universe(returns_by_ticker: dict[str, pd.Series]) -> pd.DataFrame:
    """Roda ACF resumido (rho_1, rho_5, rho_22 como referência rápida) e Hurst/DFA para cada
    instrumento — não substitui a inspeção do perfil completo de ACF no notebook, só resume."""
    linhas = []
    for ticker, returns in returns_by_ticker.items():
        rho = compute_acf_profile(returns)
        h = compute_hurst_dfa(returns)
        linhas.append({
            "ticker": ticker,
            "rho_1": rho.loc[1],
            "rho_5": rho.loc[5],
            "rho_22": rho.loc[22],
            "hurst_dfa": h,
            "interpretacao": interpret_hurst(h),
        })
    return pd.DataFrame(linhas).set_index("ticker")
