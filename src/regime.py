"""HAR-RV e indicador de regime de crash — agenda_pesquisa.pdf, Seção 5.1.

RV proxy sem dado intradiário — estimador de Parkinson (checkpoint confirmado, ver
LOG_DIVERGENCIAS.md):

    RV_t = (1 / (4 ln 2)) * (ln(High_t / Low_t))^2

HAR-RV (Heterogeneous Autoregressive Model of Realized Volatility):

    RV_t = alpha + beta_d * RV_{t-1} + beta_w * RV_{t-5,t-1} + beta_m * RV_{t-22,t-1} + eps_t

Indicador binário de crash:

    CrashRisk_t = 1[Vol_t > Vol_90%] * 1[Skew_t < Skew_10%]

onde Vol_t é o desvio de 60 dias já padrão no projeto, Skew_t a assimetria em janela de 60
dias, e os percentis 90%/10% são calculados de forma expansiva (todo o histórico até t-1,
sem look-ahead) — checkpoints confirmados, ver LOG_DIVERGENCIAS.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LN2 = np.log(2)


def parkinson_rv(high: pd.Series, low: pd.Series) -> pd.Series:
    return (1 / (4 * LN2)) * (np.log(high / low)) ** 2


def har_rv_features(rv: pd.Series, lags: tuple[int, int, int] = (1, 5, 22)) -> pd.DataFrame:
    """RV_{t-1} (diário), média de RV_{t-5,t-1} (semanal) e RV_{t-22,t-1} (mensal) —
    agenda_pesquisa.pdf, Seção 5.1."""
    lag_d, lag_w, lag_m = lags
    return pd.DataFrame({
        "RV_t": rv,
        "RV_lag_d": rv.shift(1),
        "RV_lag_w": rv.shift(1).rolling(lag_w).mean(),
        "RV_lag_m": rv.shift(1).rolling(lag_m).mean(),
    }).dropna()


def fit_har_rv(rv: pd.Series) -> dict:
    """OLS de RV_t sobre RV_{t-1}, media(RV_{t-5,t-1}), media(RV_{t-22,t-1}) — diagnóstico
    descritivo de amostra completa (Seção 5.1), não um componente re-otimizado no
    walk-forward."""
    df = har_rv_features(rv)
    X = np.column_stack([np.ones(len(df)), df["RV_lag_d"], df["RV_lag_w"], df["RV_lag_m"]])
    y = df["RV_t"].to_numpy()
    coef, residuos, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ coef
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return {
        "alpha": coef[0], "beta_d": coef[1], "beta_w": coef[2], "beta_m": coef[3],
        "r2": r2, "n_obs": len(df),
    }


def rolling_skew(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window).skew()


def expanding_crash_risk(
    vol: pd.Series, skew: pd.Series, percentil_vol_alto: float, percentil_skew_baixo: float
) -> pd.Series:
    """CrashRisk_t usando percentis expansivos calculados só com dados até t-1 (shift(1) antes
    do .expanding(), evitando que o próprio valor de hoje ajude a definir o limiar de hoje)."""
    limiar_vol = vol.shift(1).expanding().quantile(percentil_vol_alto)
    limiar_skew = skew.shift(1).expanding().quantile(percentil_skew_baixo)

    vol_alta = vol > limiar_vol
    skew_baixo = skew < limiar_skew
    return (vol_alta & skew_baixo).fillna(False)
