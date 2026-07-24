"""Cross-check parcial contra TurtleTrader.com/hpd (nunca fonte de um resultado final).

Confirmado nesta sessão: a base de contratos individuais do TurtleTrader é gratuita e real,
mas está congelada em 2002 para todo instrumento testado (ouro, petróleo, libra, dollar
index) — mais de duas décadas sem atualização. Por isso ela serve apenas para validar, no
período de sobreposição (2000-2002), se a série contínua do yfinance (fonte primária) é
consistente com uma construção independente a partir de contrato individual. Ver
config/universe.yaml -> cross_check_turtletrader e LOG_DIVERGENCIAS.md.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIVERSE_PATH = REPO_ROOT / "config" / "universe.yaml"
RAW_DIR = REPO_ROOT / "data" / "raw" / "turtletrader_crosscheck"

HEADERS = {"User-Agent": "Mozilla/5.0 (research-download)"}


def download_contract_zip(url: str, ticker_yfinance: str, out_dir: Path = RAW_DIR) -> Path:
    """Baixa o zip de contratos individuais e extrai para data/raw/turtletrader_crosscheck/<ticker>/."""
    dest = out_dir / ticker_yfinance.replace("=", "_")
    dest.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(dest)
    return dest


def load_all_contracts(dest: Path) -> pd.DataFrame:
    """Empilha todos os arquivos de contrato individual (um .txt por vencimento) em um único
    DataFrame com uma coluna 'contrato' identificando o arquivo de origem — nenhuma série
    contínua é construída aqui, isso é só para inspeção/comparação manual no notebook."""
    frames = []
    for f in sorted(dest.glob("*.txt")):
        df = pd.read_csv(f, parse_dates=["Date"])
        df["contrato"] = f.stem
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"Nenhum contrato .txt encontrado em {dest}")
    return pd.concat(frames, ignore_index=True)


def run_crosscheck_downloads(out_dir: Path = RAW_DIR) -> list[Path]:
    with open(UNIVERSE_PATH, "r", encoding="utf-8") as f:
        universe = yaml.safe_load(f)
    destinos = []
    for item in universe.get("cross_check_turtletrader", []):
        dest = download_contract_zip(item["url_contrato_individual"], item["ticker_yfinance"], out_dir)
        destinos.append(dest)
    return destinos


if __name__ == "__main__":
    for dest in run_crosscheck_downloads():
        print(f"baixado: {dest}")
