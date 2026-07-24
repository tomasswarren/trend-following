"""Replicação do modelo canônico de Moskowitz et al. (2012) — agenda_pesquisa.pdf, Seção 3.2.

    w_{i,t} = (c / sigma_{i,t}) * sign(r_{i, t-12, t-1})

onde sigma_{i,t} é o desvio padrão dos retornos diários dos últimos 60 dias (anualizado) e c
é calibrado para que o portfólio tenha volatilidade-alvo de 10% ao ano. O retorno da
estratégia é R_t = sum_i w_{i,t} * r_{i,t+1}, com rebalanceamento mensal.

Três detalhes que a agenda não especifica foram confirmados com o usuário em 2026-07-24 (ver
LOG_DIVERGENCIAS.md) e estão fixados aqui:
    - R_t é diário, com w_{i,t} recalculado uma vez por mês e mantido fixo dentro do mês.
    - c é uma única constante, calibrada in-sample (vol realizada de toda a amostra do
      portfólio não escalado).
    - O peso definido no fim do mês m só é aplicado aos retornos do mês m+1 (nunca ao
      próprio mês m) — isso não é uma escolha extra, é o que evita look-ahead na definição
      "sign(r_{t-12,t-1})": o sinal em t só pode depender de retornos até t-1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.returns import apply_confirmed_price_removals, compute_returns, load_decisions

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"

TRADING_DAYS_PER_YEAR = 252
MESES_LOOKBACK_SINAL = 12


def load_universe_prices(universe: dict, decisions: dict | None = None) -> dict[str, pd.Series]:
    """Carrega o preço de fechamento de cada instrumento do universo, já com as remoções de
    outlier confirmadas na Fase 1 aplicadas (ver src/returns.py)."""
    decisions = decisions or load_decisions()
    prices = {}
    for classe in universe["instrumentos"].values():
        for item in classe:
            ticker = item["ticker"]
            df = pd.read_csv(RAW_DIR / f"{ticker.replace('=', '_')}.csv", index_col=0, parse_dates=True)
            prices[ticker] = apply_confirmed_price_removals(df["Close"], ticker, decisions)
    return prices


def _month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Último dia de pregão de cada mês presente no índice."""
    s = pd.Series(index, index=index)
    return s.groupby([index.year, index.month]).last().values


def signal_12m(price: pd.Series, month_ends: pd.DatetimeIndex, lookback_months: int = MESES_LOOKBACK_SINAL) -> pd.Series:
    """sign(r_{t-12, t-1}) avaliado em cada fim de mês: sinal do retorno acumulado entre o
    fim de mês de 12 meses atrás e o fim de mês corrente."""
    price_at_month_end = price.reindex(month_ends, method="ffill")
    lagged = price_at_month_end.shift(lookback_months)
    ret_12m = price_at_month_end / lagged - 1
    return np.sign(ret_12m)


def vol_60d_annualized(returns: pd.Series, month_ends: pd.DatetimeIndex, window: int = 60) -> pd.Series:
    """Desvio-padrão dos retornos diários dos últimos `window` dias, anualizado, avaliado em
    cada fim de mês (usa só dados até aquela data, sem look-ahead)."""
    rolling = returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    return rolling.reindex(month_ends, method="ffill")


def unscaled_portfolio_returns(
    prices: dict[str, pd.Series], usar_sinal: bool = True, usar_vol_scaling: bool = True
) -> tuple[pd.Series, pd.DataFrame]:
    """Constrói R_t com c=1 (não escalado ainda). Cada instrumento entra no portfólio só a
    partir do momento em que os componentes usados (sinal e/ou vol, conforme os flags) são
    calculáveis — nenhum dado é inventado para os períodos anteriores.

    `usar_sinal=False` e `usar_vol_scaling=False` implementam as variantes de decomposição de
    fonte de retorno pedidas por Backtesting_TrendFollowing_Melhores_Praticas.pdf, Seção 8.2 /
    Etapa 3 do checklist: sinal puro (sem escala por vol) e escala por vol isolada (sem
    sinal direcional, sempre comprado) — ver notebooks/fase2_replicacao.ipynb.

    Retorna (retorno_diario_nao_escalado, pesos_mensais_nao_escalados) para inspeção.
    """
    all_dates = sorted(set().union(*[p.index for p in prices.values()]))
    all_dates = pd.DatetimeIndex(all_dates)
    month_ends = _month_end_dates(all_dates)

    weights_by_ticker = {}
    daily_returns_by_ticker = {}
    for ticker, price in prices.items():
        returns = compute_returns(price)
        daily_returns_by_ticker[ticker] = returns

        sinal = signal_12m(price, month_ends) if usar_sinal else pd.Series(1.0, index=month_ends)
        vol = vol_60d_annualized(returns, month_ends) if usar_vol_scaling else pd.Series(1.0, index=month_ends)
        peso_mensal = (sinal / vol).dropna()
        weights_by_ticker[ticker] = peso_mensal

    pesos_mensais = pd.DataFrame(weights_by_ticker)
    retorno_nao_escalado = apply_monthly_weights_to_daily_returns(pesos_mensais, daily_returns_by_ticker, all_dates)

    return retorno_nao_escalado, pesos_mensais


def apply_monthly_weights_to_daily_returns(
    pesos_mensais: pd.DataFrame, daily_returns_by_ticker: dict[str, pd.Series], all_dates: pd.DatetimeIndex
) -> pd.Series:
    """Peso definido no fim do mês m vale para os dias de pregão do mês m+1 (shift de 1
    posição na grade de fins-de-mês, depois propagado para frente dia a dia) — mesma regra
    usada por qualquer variante de peso (binário, tanh, cúbico), não repetida em cada uma."""
    contrib_diaria = {}
    for ticker in daily_returns_by_ticker:
        peso_proximo_mes = pesos_mensais[ticker].shift(1)
        peso_diario = peso_proximo_mes.reindex(all_dates, method="ffill")
        contrib_diaria[ticker] = peso_diario * daily_returns_by_ticker[ticker].reindex(all_dates)

    contrib_diaria = pd.DataFrame(contrib_diaria)
    retorno = contrib_diaria.sum(axis=1, skipna=True)
    # Dias em que nenhum instrumento ainda tinha peso válido não são "retorno zero real" —
    # são ausência de posição, então ficam de fora da série (não viram um 0 artificial).
    tem_alguma_posicao = contrib_diaria.notna().any(axis=1)
    return retorno[tem_alguma_posicao]


def calibrate_c(retorno_nao_escalado: pd.Series, vol_alvo_anual: float) -> float:
    """Constante única, calibrada in-sample: c tal que a vol anualizada de c*retorno_nao_escalado
    seja igual a vol_alvo_anual (checkpoint confirmado em 2026-07-24, ver LOG_DIVERGENCIAS.md)."""
    vol_realizada = retorno_nao_escalado.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    return vol_alvo_anual / vol_realizada


def build_canonical_strategy(universe: dict, params: dict, decisions: dict | None = None) -> dict:
    """Monta a réplica do modelo canônico ponta a ponta e retorna um dicionário com a série
    de retorno final, o c calibrado, e os pesos mensais não escalados (para diagnóstico)."""
    decisions = decisions or load_decisions()
    prices = load_universe_prices(universe, decisions)
    retorno_nao_escalado, pesos_mensais = unscaled_portfolio_returns(prices)

    vol_alvo = params["fase2_replicacao_dirigida"]["vol_alvo_anual"]
    c = calibrate_c(retorno_nao_escalado, vol_alvo)
    retorno_final = c * retorno_nao_escalado

    return {
        "retorno_estrategia": retorno_final,
        "retorno_nao_escalado": retorno_nao_escalado,
        "c_calibrado": c,
        "pesos_mensais_nao_escalados": pesos_mensais,
    }
