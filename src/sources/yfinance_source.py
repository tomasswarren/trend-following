"""Fonte primária de dados (decisão do usuário, 2026-07-24 — ver LOG_DIVERGENCIAS.md).

Baixa as séries contínuas de futuros já construídas pelo yfinance (rollover próprio da
Yahoo, não documentado publicamente). Não há construção de série contínua própria nesta
etapa: essa é a divergência central desta fonte de dados em relação ao protocolo descrito em
agenda_pesquisa.pdf, Seção 2.2, e foi uma escolha explícita do usuário em favor de
simplicidade e reprodutibilidade sobre a alternativa de montar o contínuo a partir de
contratos individuais (Stooq estava bloqueado por anti-bot; TurtleTrader está congelado em
2002).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_PATH = REPO_ROOT / "config" / "universe.yaml"
RAW_DIR = REPO_ROOT / "data" / "raw"


def load_universe() -> dict:
    with open(UNIVERSE_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def iter_instruments(universe: dict):
    for classe, itens in universe["instrumentos"].items():
        for item in itens:
            yield classe, item


def download_instrument(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="max", progress=False, auto_adjust=False)
    if df.empty:
        raise ValueError(f"yfinance retornou série vazia para {ticker!r}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    return df


def download_universe(universe: dict | None = None, out_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Baixa todos os instrumentos do universo confirmado e salva um CSV bruto por ticker.

    Retorna um resumo (ticker, classe, n_obs, data_inicio, data_fim, lacuna) para conferência
    manual — nenhuma lacuna de cobertura é preenchida silenciosamente aqui.
    """
    universe = universe or load_universe()
    out_dir.mkdir(parents=True, exist_ok=True)
    linhas = []
    for classe, item in iter_instruments(universe):
        ticker = item["ticker"]
        try:
            df = download_instrument(ticker)
            fname = out_dir / f"{ticker.replace('=', '_')}.csv"
            df.to_csv(fname)
            linhas.append({
                "classe": classe,
                "ticker": ticker,
                "nome": item["nome"],
                "n_obs": len(df),
                "data_inicio": df.index.min().date().isoformat(),
                "data_fim": df.index.max().date().isoformat(),
                "arquivo": str(fname),
                "status": "ok",
            })
        except Exception as exc:  # noqa: BLE001 — reportar, não engolir
            linhas.append({
                "classe": classe,
                "ticker": ticker,
                "nome": item["nome"],
                "n_obs": 0,
                "data_inicio": None,
                "data_fim": None,
                "arquivo": None,
                "status": f"ERRO: {exc}",
            })
    resumo = pd.DataFrame(linhas)
    resumo_path = out_dir / f"_resumo_coleta_{dt.date.today().isoformat()}.csv"
    resumo.to_csv(resumo_path, index=False)
    return resumo


if __name__ == "__main__":
    resumo = download_universe()
    print(resumo.to_string(index=False))
