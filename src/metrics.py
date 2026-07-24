"""Métricas de tearsheet — Fase 5 (Painel de Portfólio).

Não vem da agenda (que termina na Fase 4) — é o conjunto de métricas padrão de mercado para
avaliação de performance de portfólio, no padrão dos tearsheets de `pyfolio`
(github.com/quantopian/pyfolio) e `QuantStats` (github.com/ranaroussi/quantstats), pesquisado
especificamente para esta fase (ver LOG_DIVERGENCIAS.md). Fórmulas implementadas diretamente
com pandas/numpy/scipy — nenhuma dependência nova adicionada ao projeto.

Convenção: todas as funções recebem uma série de retorno diário (não de preço), e "anual"
assume 252 dias de pregão por ano, consistente com o resto do projeto.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def cagr(returns: pd.Series) -> float:
    """Taxa de crescimento anual composta: (V_final/V_inicial)^(252/n) - 1."""
    equity = (1 + returns).cumprod()
    n = len(returns)
    return equity.iloc[-1] ** (TRADING_DAYS / n) - 1


def annual_vol(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(TRADING_DAYS)


def sortino_ratio(returns: pd.Series, mar: float = 0.0) -> float:
    """Sortino: retorno médio anualizado sobre desvio-padrão anualizado dos retornos ABAIXO
    do MAR (minimum acceptable return, aqui 0) — só penaliza volatilidade de baixa."""
    downside = returns[returns < mar]
    downside_std = downside.std() * np.sqrt(TRADING_DAYS)
    if downside_std == 0 or pd.isna(downside_std):
        return np.nan
    return (returns.mean() * TRADING_DAYS - mar * TRADING_DAYS) / downside_std


def drawdown_series(returns: pd.Series) -> pd.Series:
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    return equity / peak - 1


def max_drawdown(returns: pd.Series) -> float:
    return drawdown_series(returns).min()


def calmar_ratio(returns: pd.Series) -> float:
    """Calmar: CAGR / |máximo drawdown|."""
    mdd = max_drawdown(returns)
    if mdd == 0:
        return np.nan
    return cagr(returns) / abs(mdd)


def omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    """Omega: soma dos ganhos acima do limiar / soma das perdas abaixo do limiar — usa a
    distribuição inteira de retornos, não só os dois primeiros momentos (Keating & Shadwick, 2002)."""
    excess = returns - threshold
    ganhos = excess[excess > 0].sum()
    perdas = -excess[excess < 0].sum()
    if perdas == 0:
        return np.nan
    return ganhos / perdas


def tail_ratio(returns: pd.Series) -> float:
    """|percentil 95| / |percentil 5| — quão mais "gordo" é o lado positivo vs. o negativo."""
    p95, p5 = returns.quantile(0.95), returns.quantile(0.05)
    if p5 == 0:
        return np.nan
    return abs(p95) / abs(p5)


def var_historico(returns: pd.Series, nivel: float = 0.95) -> float:
    return returns.quantile(1 - nivel)


def cvar_historico(returns: pd.Series, nivel: float = 0.95) -> float:
    var = var_historico(returns, nivel)
    cauda = returns[returns <= var]
    return cauda.mean() if len(cauda) else np.nan


def win_rate(returns: pd.Series) -> float:
    return (returns > 0).mean()


def payoff_ratio(returns: pd.Series) -> float:
    """Razão entre o ganho médio dos dias positivos e a perda média (em módulo) dos dias
    negativos."""
    ganhos = returns[returns > 0]
    perdas = returns[returns < 0]
    if len(perdas) == 0 or perdas.mean() == 0:
        return np.nan
    return ganhos.mean() / abs(perdas.mean())


def gain_to_pain_ratio(returns: pd.Series) -> float:
    """Soma de todos os retornos / soma das perdas em módulo — quanto de "dor" (perda total)
    é necessária para cada unidade de retorno total (Schwager)."""
    perdas = -returns[returns < 0].sum()
    if perdas == 0:
        return np.nan
    return returns.sum() / perdas


def ulcer_index(returns: pd.Series) -> float:
    """Raiz da média dos drawdowns ao quadrado — penaliza tanto a profundidade quanto a
    duração do drawdown, não só o pico (Martin & McCann, 1989)."""
    dd = drawdown_series(returns)
    return float(np.sqrt((dd ** 2).mean()))


def stability_r2(returns: pd.Series) -> float:
    """R² de uma regressão linear do log-patrimônio contra o tempo — quão "suave"/consistente
    é a trajetória de crescimento (métrica usada no pyfolio como "Stability")."""
    log_equity = np.log((1 + returns).cumprod())
    x = np.arange(len(log_equity))
    slope, intercept, r_value, _, _ = stats.linregress(x, log_equity.values)
    return r_value ** 2


def drawdown_duration_recovery(returns: pd.Series, top_n: int = 5) -> pd.DataFrame:
    """As `top_n` piores janelas de drawdown: profundidade, duração (dias do pico até o
    fundo) e tempo de recuperação (dias do fundo até superar o pico anterior; NaN se ainda
    não recuperou até o fim da amostra)."""
    dd = drawdown_series(returns)
    equity = (1 + returns).cumprod()
    peak = equity.cummax()

    em_drawdown = dd < 0
    novo_episodio = em_drawdown & ~em_drawdown.shift(1, fill_value=False)
    grupo = novo_episodio.cumsum()
    grupo = grupo.where(em_drawdown)

    episodios = []
    for gid, idx in dd.groupby(grupo).groups.items():
        if pd.isna(gid):
            continue
        janela = dd.loc[idx]
        fundo_data = janela.idxmin()
        profundidade = janela.min()
        pico_data = peak.loc[:fundo_data].idxmax()
        duracao = (fundo_data - pico_data).days

        pico_valor = peak.loc[fundo_data]
        pos_fundo = equity.loc[fundo_data:]
        recuperado = pos_fundo[pos_fundo >= pico_valor]
        recuperacao = (recuperado.index[0] - fundo_data).days if len(recuperado) else np.nan

        episodios.append({
            "pico": pico_data, "fundo": fundo_data, "profundidade": profundidade,
            "duracao_dias": duracao, "recuperacao_dias": recuperacao,
        })

    resultado = pd.DataFrame(episodios).sort_values("profundidade").head(top_n)
    return resultado.set_index("pico")


def gross_exposure(pesos_mensais: pd.DataFrame) -> pd.Series:
    """Soma de |peso| por instrumento, por período — proxy de alavancagem bruta do
    portfólio."""
    return pesos_mensais.abs().sum(axis=1)


def rolling_sharpe(returns: pd.Series, window_dias: int = TRADING_DAYS) -> pd.Series:
    media = returns.rolling(window_dias).mean() * TRADING_DAYS
    vol = returns.rolling(window_dias).std() * np.sqrt(TRADING_DAYS)
    return media / vol


def rolling_vol(returns: pd.Series, window_dias: int = TRADING_DAYS) -> pd.Series:
    return returns.rolling(window_dias).std() * np.sqrt(TRADING_DAYS)


def summary_table(returns: pd.Series) -> dict:
    """Todas as métricas de resumo em um único dicionário, para montar a tabela do painel."""
    return {
        "CAGR": cagr(returns),
        "Vol anual": annual_vol(returns),
        "Sharpe anual": (returns.mean() / returns.std()) * np.sqrt(TRADING_DAYS),
        "Sortino": sortino_ratio(returns),
        "Calmar": calmar_ratio(returns),
        "Omega": omega_ratio(returns),
        "Skewness": stats.skew(returns.dropna()),
        "Kurtosis (crua)": stats.kurtosis(returns.dropna(), fisher=False),
        "Tail ratio": tail_ratio(returns),
        "VaR 95%": var_historico(returns, 0.95),
        "CVaR 95%": cvar_historico(returns, 0.95),
        "VaR 99%": var_historico(returns, 0.99),
        "CVaR 99%": cvar_historico(returns, 0.99),
        "Max drawdown": max_drawdown(returns),
        "Ulcer Index": ulcer_index(returns),
        "Win rate": win_rate(returns),
        "Payoff ratio": payoff_ratio(returns),
        "Gain-to-pain": gain_to_pain_ratio(returns),
        "Stability (R2)": stability_r2(returns),
    }
