"""CPCV — Validação Cruzada Purgada Combinatória (Fase 6).

`Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 5.3, resumindo López de Prado (2018)
"Advances in Financial Machine Learning" (livro comercial sem versão gratuita legal — ver
`references/BIBLIOGRAFIA.md`, citado via o protocolo já resumido, mesma prática já usada no
projeto para outras lacunas de fonte primária). Distinto do CSCV/PBO já implementado em
`src/cscv.py` (Fase 3, H3): CSCV compara N especificações concorrentes e mede reversão de
ranking IS->OOS; CPCV, aqui, mede a distribuição de Sharpe fora da amostra de UM modelo já
especificado, cortando a série em blocos e considerando várias combinações de blocos como
"janela de teste".

Adaptação documentada (LOG_DIVERGENCIAS.md): a formulação original do CPCV reotimiza parâmetros
no conjunto de treino e mede desempenho no teste correspondente. Aqui não há reotimização — um
modelo já fixo (o canônico da Fase 2, ou a comparação condicionado-vs-base da Fase 4) é medido
em cada combinação de blocos de teste, para obter uma DISTRIBUIÇÃO de Sharpe "fora da amostra"
em vez do único caminho que o walk-forward de H2 (Fase 3) produz. Nesse contexto, "purga" e
"embargo" significam recortar as `purge_dias` observações iniciais e as `embargo_dias`
observações finais de cada bloco de teste contíguo antes de calcular seu Sharpe — para que o
valor não seja contaminado por observações cuja janela de formação de sinal (que olha para trás)
se sobreponha a um bloco vizinho não incluído naquela combinação de teste.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def run_cpcv(
    returns: pd.Series,
    n_grupos: int = 16,
    k_teste: int = 2,
    purge_dias: int = 21,
    embargo_dias: int = 21,
) -> dict:
    """`returns`: retorno diário de um único modelo já especificado (sem NaN — dropar antes).
    `n_grupos`: em quantos blocos contíguos particionar a série.
    `k_teste`: quantos blocos formam o conjunto de teste em cada combinação (C(n_grupos, k_teste)
    combinações no total).
    `purge_dias`/`embargo_dias`: quantas observações recortar do início/fim de cada bloco de
    teste contíguo antes de calcular o Sharpe daquele bloco."""
    valores = returns.dropna().to_numpy()
    blocos = np.array_split(valores, n_grupos)

    sharpes_oos = []
    combinacoes_usadas = []
    for teste_idx in combinations(range(n_grupos), k_teste):
        segmentos = []
        for i in teste_idx:
            bloco = blocos[i]
            if len(bloco) <= purge_dias + embargo_dias:
                continue
            recorte = bloco[purge_dias: len(bloco) - embargo_dias]
            segmentos.append(recorte)
        if not segmentos:
            continue
        pool = np.concatenate(segmentos)
        if len(pool) < 2 or pool.std() == 0:
            continue
        sharpes_oos.append(pool.mean() / pool.std())
        combinacoes_usadas.append(teste_idx)

    sharpes_oos = np.array(sharpes_oos)
    return {
        "sharpes_oos": sharpes_oos,
        "mediana_sharpe_oos": float(np.median(sharpes_oos)),
        "ic_baixo_5pct": float(np.percentile(sharpes_oos, 5)),
        "ic_alto_95pct": float(np.percentile(sharpes_oos, 95)),
        "n_combinacoes": len(sharpes_oos),
        "n_grupos": n_grupos,
        "k_teste": k_teste,
    }
