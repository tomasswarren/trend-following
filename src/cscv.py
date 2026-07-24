"""CSCV / PBO — Bailey, Borwein, López de Prado & Zhu (2015), Algoritmo 2.3.

Implementado a partir do PAPER PRIMÁRIO
(`references/bailey_borwein_lopezdeprado_zhu_2015_probability_backtest_overfitting.pdf`).

Algoritmo (S submatrizes, N especificações, T observações sincronizadas):
    1. Particionar a matriz M (T x N) em S blocos contíguos de linhas, de tamanho igual.
    2. Formar todas as C(S, S/2) combinações de S/2 blocos como conjunto de treino; o
       complemento (os outros S/2 blocos) é o conjunto de teste.
    3. Para cada combinação c: juntar os blocos de treino (mantendo a ordem original) em J,
       e os de teste em J_barra. Calcular o Sharpe de cada uma das N especificações em J
       (IS) e em J_barra (OOS).
    4. n* = especificação com melhor Sharpe IS. omega_c = posto_OOS(n*) / (N+1).
    5. logit_c = ln(omega_c / (1 - omega_c)).
    6. PBO = fração dos logits < 0 — proporção de combinações em que a especificação
       "vencedora" no in-sample ficou abaixo da mediana no out-of-sample.

Para S=16: C(16,8) = 12870 combinações (agenda_pesquisa.pdf, Seção 4.3).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def run_cscv(M: pd.DataFrame, S: int = 16) -> dict:
    """M: DataFrame (T x N), uma coluna de retorno por especificação, mesmas datas em todas
    as colunas (sem NaN — alinhar/recortar antes de chamar)."""
    if M.isna().any().any():
        raise ValueError("M não pode ter NaN — alinhe as N especificações às mesmas datas antes de chamar run_cscv.")

    valores = M.to_numpy()
    T, N = valores.shape
    blocos = np.array_split(valores, S, axis=0)

    logits = []
    pares_is_oos = []
    for treino_idx in combinations(range(S), S // 2):
        teste_idx = [i for i in range(S) if i not in treino_idx]

        J = np.vstack([blocos[i] for i in treino_idx])
        J_barra = np.vstack([blocos[i] for i in teste_idx])

        sharpe_is = J.mean(axis=0) / J.std(axis=0)
        sharpe_oos = J_barra.mean(axis=0) / J_barra.std(axis=0)

        rank_is = rankdata(sharpe_is)
        rank_oos = rankdata(sharpe_oos)

        n_estrela = np.argmax(rank_is)
        omega = rank_oos[n_estrela] / (N + 1)
        omega = np.clip(omega, 1e-6, 1 - 1e-6)
        logit = np.log(omega / (1 - omega))

        logits.append(logit)
        pares_is_oos.append((sharpe_is[n_estrela], sharpe_oos[n_estrela]))

    logits = np.array(logits)
    pares_is_oos = np.array(pares_is_oos)

    return {
        "logits": logits,
        "pbo": float(np.mean(logits < 0)),
        "prob_perda_oos": float(np.mean(pares_is_oos[:, 1] < 0)),
        "pares_sharpe_is_oos": pares_is_oos,
        "n_combinacoes": len(logits),
        "especificacoes": list(M.columns),
    }
