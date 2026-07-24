"""Construção de série contínua e comparação de fontes.

A fonte primária do projeto (yfinance) já entrega uma série contínua pronta — decisão do
usuário confirmada em 2026-07-24 (ver LOG_DIVERGENCIAS.md). Por isso este módulo NÃO
implementa a construção do contínuo para o pipeline principal.

O que este módulo faz é implementar, para fins de comparação/validação apenas, a regra de
rollover exatamente como especificada em agenda_pesquisa.pdf, Seção 2.2, aplicada aos
contratos individuais do TurtleTrader (cross-check, 3 instrumentos, janela de sobreposição
2000-2002 com o yfinance):

    Em dia sem roll:
        r_t = (P^proximo_t - P^proximo_{t-1}) / P^proximo_{t-1}

    No dia do roll:
        r_t = (P^seguinte_t - P^proximo_{t-1}) / P^proximo_{t-1}

    onde "próximo" é o contrato usado no dia anterior e "seguinte" é o novo contrato da
    frente. Isso garante que o roll em si não aparece como retorno na série (o preço do novo
    contrato hoje é comparado ao preço do contrato antigo ontem, não ao preço do próprio
    contrato antigo hoje).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_MONTH_CODES = "FGHJKMNQUVXZ"  # Jan..Dec, convenção padrão de futuros


def _contract_sort_key(stem: str) -> tuple[int, int] | None:
    """Extrai (ano, mes) de um nome de arquivo tipo 'GC00F' -> (2000, 1). Retorna None se não
    casar o padrão esperado (ex.: variantes com sufixo extra como 'GC001F')."""
    m = re.match(r"^[A-Z]+(\d{2})([FGHJKMNQUVXZ])$", stem)
    if not m:
        return None
    yy, month_code = m.groups()
    yy = int(yy)
    year = 1900 + yy if yy > 50 else 2000 + yy
    month = _MONTH_CODES.index(month_code) + 1
    return (year, month)


_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "OpenInt"]


def _read_contract_file(f: Path) -> pd.DataFrame:
    # Os arquivos do TurtleTrader não são uniformes: parte deles tem cabeçalho com datas em
    # MM/DD/YYYY, e a maioria (~86% na amostra checada) não tem cabeçalho nenhum e usa datas
    # no formato YYMMDD sem separador (ex.: 830330 = 1983-03-30). Detectar e tratar os dois
    # casos é necessário para não perder a maior parte dos dados.
    first_line = f.open(encoding="utf-8").readline()
    if first_line.startswith('"Date"'):
        df = pd.read_csv(f, parse_dates=["Date"])
    else:
        df = pd.read_csv(f, header=None, names=_COLUMNS)
        # Coerce em vez de format estrito: alguns arquivos têm linhas com data truncada/corrompida
        # (ex.: "104" em vez de 6 dígitos) — descartadas, não "corrigidas" com um valor inventado.
        df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%y%m%d", errors="coerce")
        df = df.dropna(subset=["Date"])
    return df.set_index("Date").sort_index()


def load_turtletrader_contracts(dir_path: Path) -> dict[str, pd.DataFrame]:
    """Carrega cada arquivo .txt de contrato individual em um DataFrame (Date, Close),
    descartando arquivos cujo nome não bate com a convenção padrão de código de mês."""
    contracts = {}
    for f in sorted(dir_path.glob("*.txt")):
        key = _contract_sort_key(f.stem)
        if key is None:
            continue
        contracts[f.stem] = _read_contract_file(f)
    return contracts


def build_continuous_from_contracts(contracts: dict[str, pd.DataFrame]) -> pd.Series:
    """Aplica a regra de rollover de agenda_pesquisa.pdf Seção 2.2 (encadeamento de retornos)
    a um dicionário {nome_contrato: DataFrame com coluna 'Close'}, ordenados por vencimento.

    Retorna uma série de retornos diários encadeados (não uma série de nível de preço — ver
    Backtesting_TrendFollowing_Melhores_Praticas.pdf, Seção 2.1, sobre por que o encadeamento
    de retornos é o método recomendado para sinais baseados em retorno passado).
    """
    ordered_names = sorted(
        (n for n in contracts if _contract_sort_key(n) is not None),
        key=_contract_sort_key,
    )
    if not ordered_names:
        raise ValueError("Nenhum contrato com nome reconhecível para ordenar por vencimento.")

    # proximo_close_ontem carrega o fechamento de ontem do contrato que era "próximo" até
    # aquele momento. Quando o laço passa para o contrato seguinte, o primeiro retorno
    # calculado usa o close de hoje do novo contrato ("seguinte") contra esse valor — que é
    # exatamente a fórmula do dia de roll da Seção 2.2, sem precisar tratar esse caso à parte.
    all_returns = []
    proximo_close_ontem = None
    for name in ordered_names:
        for date, close in contracts[name]["Close"].items():
            if proximo_close_ontem is None:
                proximo_close_ontem = close
                continue
            r = (close - proximo_close_ontem) / proximo_close_ontem
            all_returns.append((date, r))
            proximo_close_ontem = close

    return pd.Series(dict(all_returns)).sort_index()


def compare_sources(yfinance_returns: pd.Series, turtletrader_returns: pd.Series) -> pd.DataFrame:
    """Alinha as duas séries de retorno no período de sobreposição e reporta a correlação e o
    desvio absoluto médio — nunca decide qual fonte está 'certa', só expõe a diferença para
    inspeção manual no notebook."""
    aligned = pd.concat(
        {"yfinance": yfinance_returns, "turtletrader": turtletrader_returns}, axis=1
    ).dropna()
    if aligned.empty:
        raise ValueError("Sem datas em comum entre as duas séries no período testado.")
    corr = aligned["yfinance"].corr(aligned["turtletrader"])
    mad = (aligned["yfinance"] - aligned["turtletrader"]).abs().mean()
    aligned.attrs["correlacao"] = corr
    aligned.attrs["desvio_absoluto_medio"] = mad
    return aligned
