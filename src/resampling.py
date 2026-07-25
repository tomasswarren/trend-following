"""Reamostragem em blocos — permutação de Monte Carlo e bootstrap (Fase 6).

Implementado a partir de `Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 7 (lida na
íntegra nesta sessão):

Seção 7.1-7.2 — distinção crucial entre dois procedimentos frequentemente confundidos sob o
rótulo "Monte Carlo":
    (a) Reamostrar a lista de trades já realizados: NÃO testa a lógica da estratégia (nunca
        reexecuta o processo de geração de sinal sobre dados novos) — só serve para estimar
        distribuições de risco (ex.: drawdown máximo possível), não para significância.
    (b) Reexecutar a estratégia inteira sobre séries de preço SINTÉTICAS, nas quais a estrutura
        de tendência foi destruída por embaralhamento (tradição de Masters): a estratégia
        completa (sinal, dimensionamento, tudo) é recalculada do zero em cada réplica. Só este
        segundo procedimento é um teste de significância genuíno. Este módulo implementa o
        segundo.

Seção 7.3 — bootstrap em blocos (não observação-a-observação, que destruiria a autocorrelação
de curto prazo/agrupamento de volatilidade): reamostrar blocos contíguos de `comprimento_bloco`
observações. A literatura recomenda testar sensibilidade a comprimentos entre 20 e 60 dias
úteis e desconfiar de qualquer resultado cujo valor-p varie muito com essa escolha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.returns import compute_returns


def block_shuffle_series(returns: pd.Series, comprimento_bloco: int, rng: np.random.Generator) -> pd.Series:
    """Particiona `returns` em blocos contíguos e embaralha a ORDEM dos blocos (permutação sem
    reposição, cada observação aparece exatamente uma vez) — preserva a autocorrelação de curto
    prazo dentro de cada bloco, destrói a estrutura de tendência entre blocos."""
    valores = returns.to_numpy()
    n = len(valores)
    n_blocos = n // comprimento_bloco
    blocos = [valores[i * comprimento_bloco:(i + 1) * comprimento_bloco] for i in range(n_blocos)]
    resto = valores[n_blocos * comprimento_bloco:]
    ordem = rng.permutation(n_blocos)
    partes = [blocos[i] for i in ordem]
    if len(resto):
        partes.append(resto)
    embaralhado = np.concatenate(partes)
    return pd.Series(embaralhado, index=returns.index)


def block_bootstrap_series(returns: pd.Series, comprimento_bloco: int, rng: np.random.Generator) -> pd.Series:
    """Reamostra blocos contíguos COM reposição até atingir o comprimento original (moving
    block bootstrap) — usado para construir intervalos de confiança empíricos."""
    valores = returns.to_numpy()
    n = len(valores)
    max_inicio = n - comprimento_bloco
    n_blocos_necessarios = int(np.ceil(n / comprimento_bloco))
    inicios = rng.integers(0, max_inicio + 1, size=n_blocos_necessarios)
    blocos = [valores[s:s + comprimento_bloco] for s in inicios]
    reamostrado = np.concatenate(blocos)[:n]
    return pd.Series(reamostrado, index=returns.index)


def synthetic_price_from_returns(price: pd.Series, r_sintetico: pd.Series) -> pd.Series:
    """Reconstrói uma série de preço sintética a partir de uma série de retorno já embaralhada
    ou reamostrada — Seção 7.2: "embaralhando a ordem temporal dos retornos e depois
    reconstruindo uma série de preços a partir desses retornos reordenados"."""
    preco_inicial = float(price.iloc[0])
    niveis = preco_inicial * (1 + r_sintetico).cumprod()
    primeiro_ponto = pd.Series([preco_inicial], index=[price.index[0]])
    return pd.concat([primeiro_ponto, niveis])


def build_synthetic_prices(
    prices: dict[str, pd.Series], comprimento_bloco: int, rng: np.random.Generator, metodo: str = "shuffle",
) -> dict[str, pd.Series]:
    """Aplica embaralhamento (metodo="shuffle", para o teste de permutação) ou bootstrap
    (metodo="bootstrap", para IC) em blocos, POR INSTRUMENTO INDEPENDENTEMENTE (cada instrumento
    tem seu próprio histórico e blocos, não uma permutação conjunta única para os 13 — decisão
    documentada em LOG_DIVERGENCIAS.md: simplifica a implementação diante de janelas de
    histórico desalinhadas entre instrumentos, ao custo de não preservar co-movimento
    cross-seccional exato em cada dia sintético — o que não é central para o que está sendo
    testado aqui, que é a estrutura de tendência PRÓPRIA de cada instrumento)."""
    sinteticos = {}
    for ticker, price in prices.items():
        returns = compute_returns(price)
        if metodo == "shuffle":
            r_sint = block_shuffle_series(returns, comprimento_bloco, rng)
        else:
            r_sint = block_bootstrap_series(returns, comprimento_bloco, rng)
        sinteticos[ticker] = synthetic_price_from_returns(price, r_sint)
    return sinteticos


def monte_carlo_permutation_test(
    prices: dict[str, pd.Series], strategy_fn, statistic_fn,
    n_iteracoes: int, comprimento_bloco: int, seed: int = 42,
) -> dict:
    """Reexecuta `strategy_fn` (recebe um dict de preços sintéticos, devolve uma pd.Series de
    retorno de portfólio) `n_iteracoes` vezes sobre preços sintéticos com a tendência destruída
    por embaralhamento em blocos. `statistic_fn` reduz a série de retorno resultante a um número
    (ex.: Sharpe). Retorna a distribuição nula desse número."""
    rng = np.random.default_rng(seed)
    nulos = np.empty(n_iteracoes)
    for i in range(n_iteracoes):
        precos_sinteticos = build_synthetic_prices(prices, comprimento_bloco, rng, metodo="shuffle")
        r_sintetico = strategy_fn(precos_sinteticos)
        nulos[i] = statistic_fn(r_sintetico)
    return {"distribuicao_nula": nulos, "n_iteracoes": n_iteracoes, "comprimento_bloco": comprimento_bloco}


def block_bootstrap_ci(
    returns: pd.Series, statistic_fn, n_iteracoes: int, comprimento_bloco: int,
    alpha: float = 0.05, seed: int = 42,
) -> dict:
    """IC empírico via bootstrap em blocos: aplica `statistic_fn` sobre `n_iteracoes`
    reamostragens em blocos com reposição da própria série `returns`, retorna os percentis
    alpha/2 e 1-alpha/2 da distribuição resultante."""
    rng = np.random.default_rng(seed)
    valores = np.empty(n_iteracoes)
    for i in range(n_iteracoes):
        r_boot = block_bootstrap_series(returns, comprimento_bloco, rng)
        valores[i] = statistic_fn(r_boot)
    return {
        "distribuicao": valores,
        "mediana": float(np.median(valores)),
        "ic_baixo": float(np.percentile(valores, 100 * alpha / 2)),
        "ic_alto": float(np.percentile(valores, 100 * (1 - alpha / 2))),
        "n_iteracoes": n_iteracoes,
        "comprimento_bloco": comprimento_bloco,
    }
