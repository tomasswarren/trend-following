"""Modelo semi-Markov de 3 estados — agenda_pesquisa.pdf, Seção 5.2.

    A probabilidade de permanecer no estado s dado que já está nele há d períodos é 1-h(d),
    com h(d) = lambda*gamma*d^(gamma-1) (Weibull). Para gamma > 1, a probabilidade de
    transição cresce com a duração — um regime de tendência longo é progressivamente mais
    vulnerável à reversão.

Estados construídos de forma observável (checkpoint confirmado, ver LOG_DIVERGENCIAS.md):
`crash` (CrashRisk_t=1), `tendencia` (CrashRisk_t=0 e |phi_t| acima da mediana expansiva
histórica), `neutro` (caso contrário). Como os estados são observáveis, não há E-step —
"estimação por EM" simplifica-se a MLE direto dos parâmetros Weibull sobre os sojourns
(durações de permanência) já completos de cada estado (ver LOG_DIVERGENCIAS.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS_PER_MONTH = 21


def daily_trend_strength(price: pd.Series, returns: pd.Series, h_months: int = 12, vol_window: int = 60) -> pd.Series:
    """phi_t diário — mesma normalização do H1 (src/signals.py), avaliada em toda data de
    pregão em vez de só nos fins de mês."""
    lookback_dias = h_months * TRADING_DAYS_PER_MONTH
    r_h = price / price.shift(lookback_dias) - 1
    sigma_anual = returns.rolling(vol_window).std() * np.sqrt(252)
    return r_h / (sigma_anual * np.sqrt(h_months / 12))


def assign_states(crash_risk: pd.Series, phi: pd.Series) -> pd.Series:
    limiar = phi.abs().shift(1).expanding().median()
    forte_tendencia = phi.abs() > limiar

    states = pd.Series("neutro", index=phi.index)
    states[forte_tendencia & ~crash_risk] = "tendencia"
    states[crash_risk.astype(bool)] = "crash"
    return states


def running_duration(states: pd.Series) -> pd.Series:
    """Quantos dias consecutivos (incluindo hoje) o estado atual já dura."""
    novo_spell = states != states.shift()
    grupo = novo_spell.cumsum()
    return states.groupby(grupo).cumcount() + 1


def completed_sojourns(states: pd.Series) -> dict[str, list[int]]:
    """Durações de todos os sojourns (spells) JÁ ENCERRADOS na série informada — o último
    spell (ainda em curso na última data da série) é excluído."""
    novo_spell = states != states.shift()
    grupo = novo_spell.cumsum()
    tamanhos = states.groupby(grupo).agg(estado="first", duracao="size")

    if len(tamanhos) <= 1:
        return {estado: [] for estado in states.unique()}

    completos = tamanhos.iloc[:-1]
    return {estado: completos.loc[completos["estado"] == estado, "duracao"].tolist() for estado in states.unique()}


def _neg_log_likelihood_weibull_hazard(params: np.ndarray, duracoes: np.ndarray) -> float:
    log_lam, log_gam = params
    lam, gam = np.exp(log_lam), np.exp(log_gam)
    ll = np.sum(np.log(lam) + np.log(gam) + (gam - 1) * np.log(duracoes) - lam * duracoes ** gam)
    return -ll


def fit_weibull_hazard_mle(duracoes: list[int], min_obs: int = 5) -> dict | None:
    """MLE de (lambda, gamma) sobre sojourns completos — ver docstring do módulo. Retorna
    None se não houver sojourns completos suficientes para um ajuste minimamente estável."""
    if len(duracoes) < min_obs:
        return None
    d = np.array(duracoes, dtype=float)
    resultado = minimize(_neg_log_likelihood_weibull_hazard, x0=[0.0, 0.0], args=(d,), method="Nelder-Mead")
    log_lam, log_gam = resultado.x
    return {"lambda": float(np.exp(log_lam)), "gamma": float(np.exp(log_gam))}


def weibull_hazard(d: float, lam: float, gam: float) -> float:
    return lam * gam * (d ** (gam - 1))


def survival_probability(d: float, lam: float, gam: float) -> float:
    """1 - h(d), truncado em [0, 1] — leitura literal da agenda, Seção 5.2."""
    return float(np.clip(1 - weibull_hazard(d, lam, gam), 0.0, 1.0))


def p_tendencia(estado_atual: str, duracao_atual: int, hazard_por_estado: dict[str, dict]) -> float:
    """P(tendencia_t) = probabilidade de a tendência atual persistir, se o estado agora é
    'tendencia'; caso contrário, 0 — interpretação documentada em LOG_DIVERGENCIAS.md."""
    if estado_atual != "tendencia":
        return 0.0
    params = hazard_por_estado.get("tendencia")
    if params is None:
        return 0.0
    return survival_probability(duracao_atual, params["lambda"], params["gamma"])
