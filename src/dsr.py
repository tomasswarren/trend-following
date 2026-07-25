"""Deflated Sharpe Ratio — Bailey & López de Prado (2014), Equações 1 e 2.

Implementado a partir do PAPER PRIMÁRIO (`references/bailey_lopezdeprado_2014_deflated_sharpe_ratio.pdf`),
não da paráfrase de `agenda_pesquisa.pdf` Seção 4.1, que diverge em dois pontos da fórmula
original (ver LOG_DIVERGENCIAS.md, entrada "Fórmula do DSR").

Limiar esperado do máximo de N tentativas (Equação 1):

    SR0_hat = sqrt(V[{SR_n}]) * ( (1-gamma)*Z^-1[1 - 1/N] + gamma*Z^-1[1 - 1/(N*e)] )

onde gamma ~ 0.5772 (constante de Euler-Mascheroni), Z^-1 é a inversa da CDF normal padrão,
N é o número de tentativas independentes, e V[{SR_n}] é a variância das razões de Sharpe
estimadas entre as N tentativas.

Deflated Sharpe Ratio (Equação 2):

    DSR_hat = Z[ (SR_hat - SR0_hat) * sqrt(T-1) / sqrt(1 - gamma3*SR_hat + (gamma4-1)/4 * SR_hat^2) ]

onde SR_hat é o Sharpe da estratégia selecionada (mesma frequência de T), T é o comprimento
da amostra, gamma3 é a assimetria (skewness) e gamma4 é a curtose "crua" (não-excedente; para
retornos normais, gamma4=3) dos retornos da estratégia selecionada. Z é a CDF normal padrão.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI = 0.5772156649


def expected_max_sharpe(variancia_trials: float, n_trials: int) -> float:
    """SR0_hat — Equação 1."""
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return np.sqrt(variancia_trials) * ((1 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def minimum_backtest_length(n_trials: int, sr_alvo: float) -> float:
    """Comprimento mínimo de backtest (Fase 6, R1) — `Backtesting_TrendFollowing_Melhores_Praticas.pdf`,
    Seção 4.3, resumindo Bailey & López de Prado (2014): dado o número de tentativas
    independentes testadas e um Sharpe-alvo observado, qual o comprimento mínimo de amostra
    para que esse Sharpe não seja, provavelmente, só o resultado esperado do acaso?

    Reaproveita o mesmo termo de teoria de valores extremos já usado em `expected_max_sharpe`
    (Equação 1), mas resolvido para T em vez de para o Sharpe esperado, assumindo
    Var[SR_n] ~= 1/(T-1) sob a hipótese nula de que as N tentativas não têm poder preditivo
    genuíno (variância amostral padrão de um estimador de Sharpe i.i.d.):

        T_min = 1 + ( [(1-gamma)*Z^-1(1-1/N) + gamma*Z^-1(1-1/(Ne))] / SR* )^2
    """
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    termo = (1 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
    return 1 + (termo / sr_alvo) ** 2


def deflated_sharpe_ratio(
    retorno_selecionado: pd.Series, sharpes_todos_trials: dict[str, float]
) -> dict:
    """Calcula o DSR da estratégia selecionada (a de maior Sharpe entre `sharpes_todos_trials`)
    usando a variância entre TODAS as tentativas e o comprimento/momentos da série do
    retorno selecionado."""
    retorno_selecionado = retorno_selecionado.dropna()
    T = len(retorno_selecionado)
    sr_hat = retorno_selecionado.mean() / retorno_selecionado.std()

    n_trials = len(sharpes_todos_trials)
    variancia_trials = np.var(list(sharpes_todos_trials.values()), ddof=1)
    sr0 = expected_max_sharpe(variancia_trials, n_trials)

    gamma3 = stats.skew(retorno_selecionado)
    gamma4 = stats.kurtosis(retorno_selecionado, fisher=False)  # "crua", não-excedente (Normal = 3)

    numerador = (sr_hat - sr0) * np.sqrt(T - 1)
    denominador = np.sqrt(1 - gamma3 * sr_hat + ((gamma4 - 1) / 4) * sr_hat ** 2)
    dsr = stats.norm.cdf(numerador / denominador)

    return {
        "dsr": float(dsr),
        "sr_hat": float(sr_hat),
        "sr0_hat": float(sr0),
        "n_trials": n_trials,
        "variancia_trials": float(variancia_trials),
        "T": T,
        "skewness": float(gamma3),
        "kurtosis_crua": float(gamma4),
    }
