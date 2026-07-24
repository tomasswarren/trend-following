"""Detecção de candidatos a outlier (agenda_pesquisa.pdf, Seção 2.3).

    "O critério padrão da literatura é winsorizar retornos além de cinco desvios padrão da
    distribuição histórica. Contudo, esse critério deve ser verificado visualmente para cada
    série, não aplicado mecanicamente. A distinção relevante é entre outlier que é erro de
    dado — que deve ser removido — e outlier que é evento real — que deve ser mantido."

Este módulo SÓ sinaliza candidatos (triagem). Nenhuma função aqui remove ou modifica um
retorno. A decisão de remover ou manter é sempre do usuário, feita olhando o gráfico gerado
por `plot_outlier_candidates` — checkpoint obrigatório da Seção 4 das Instruções de Projeto.

Nota de implementação: "distribuição histórica" é lido aqui como o desvio-padrão da amostra
completa (estático), não uma janela móvel — é a leitura mais literal do texto da agenda, já
que ela não especifica uma janela para esse desvio-padrão de triagem (distinto do desvio de
60 dias usado no dimensionamento de posição, Seção 3.2).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def screen_outlier_candidates(returns: pd.Series, n_std: float = 5.0) -> pd.Series:
    """Retorna uma máscara booleana dos retornos além de n_std desvios-padrão da amostra
    completa. Somente triagem — ver docstring do módulo."""
    mu, sigma = returns.mean(), returns.std()
    limite = n_std * sigma
    return (returns - mu).abs() > limite


def plot_outlier_candidates(price: pd.Series, returns: pd.Series, candidates: pd.Series, titulo: str):
    """Gráfico obrigatório da Fase 1 (Seção 5 das Instruções): série de preço com outliers
    marcados. Cada ponto marcado é um candidato — não uma decisão já tomada."""
    fig, (ax_price, ax_ret) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    candidates_on_price = candidates.reindex(price.index, fill_value=False)
    ax_price.plot(price.index, price.values, color="steelblue", linewidth=0.8, label="preço de fechamento")
    ax_price.scatter(price.index[candidates_on_price], price[candidates_on_price],
                      color="crimson", s=25, zorder=3, label="candidato a outlier (>5 desvios-padrão)")
    ax_price.set_title(f"{titulo} — preço com candidatos a outlier marcados")
    ax_price.set_ylabel("preço")
    ax_price.legend(loc="upper left", fontsize=8)

    ax_ret.plot(returns.index, returns.values, color="gray", linewidth=0.6, label="retorno diário")
    ax_ret.scatter(returns.index[candidates], returns[candidates], color="crimson", s=25, zorder=3,
                    label="mesmo candidato marcado acima")
    ax_ret.axhline(0, color="black", linewidth=0.5)
    ax_ret.set_title("retorno diário — mesmas datas marcadas em vermelho")
    ax_ret.set_ylabel("retorno")
    ax_ret.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    return fig


def summarize_candidates(price: pd.Series, returns: pd.Series, candidates: pd.Series) -> pd.DataFrame:
    """Tabela com data, retorno e preço de cada candidato, para a decisão visual do usuário
    (erro de dado vs. evento real) — nunca uma remoção automática."""
    dates = returns.index[candidates]
    return pd.DataFrame({
        "retorno": returns[candidates],
        "preco": price.reindex(dates),
    }).sort_values("retorno", key=lambda s: s.abs(), ascending=False)
