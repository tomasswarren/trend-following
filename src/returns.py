"""Retorno diário com correções confirmadas (config/outlier_decisions.yaml).

Duas regras, ambas aplicadas de forma geral (nunca hardcoded para um instrumento/data
específicos), mas cada aplicação real fica registrada em config/outlier_decisions.yaml:

1. Preços marcados como erro de dado confirmado são tratados como faltantes antes de
   calcular qualquer retorno — nunca interpolados com um valor inventado.
2. O retorno usa r_t = (P_t - P_{t-1}) / abs(P_{t-1}) em vez do pct_change() convencional.
   A diferença só aparece quando P_{t-1} < 0 (preço negativo no dia anterior) — nesse caso,
   dividir por P_{t-1} diretamente inverteria o sinal do retorno mesmo quando o preço subiu.
   Isso só ocorre neste universo no WTI (CL=F) em torno do preço negativo histórico de
   2020-04-20 (evento real, mantido — ver config/outlier_decisions.yaml).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DECISIONS_PATH = REPO_ROOT / "config" / "outlier_decisions.yaml"


def load_decisions() -> dict:
    with open(DECISIONS_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_confirmed_price_removals(price: pd.Series, ticker: str, decisions: dict | None = None) -> pd.Series:
    """Remove observações de preço confirmadas como erro de dado para este ticker."""
    decisions = decisions or load_decisions()
    price = price.copy()
    for item in decisions.get("remocoes_preco", []):
        if item["ticker"] == ticker:
            data = pd.Timestamp(item["data"])
            if data in price.index:
                price = price.drop(index=data)
    return price


def compute_returns(price: pd.Series) -> pd.Series:
    """Retorno percentual seguro a cruzamento de zero: (P_t - P_{t-1}) / abs(P_{t-1})."""
    prev = price.shift(1)
    returns = (price - prev) / prev.abs()
    return returns.dropna()


def compute_clean_returns(price: pd.Series, ticker: str, decisions: dict | None = None) -> pd.Series:
    """Aplica a remoção de preços confirmada e depois calcula o retorno seguro a zero —
    função única usada pelo notebook para não repetir os dois passos em cada célula."""
    decisions = decisions or load_decisions()
    price_limpo = apply_confirmed_price_removals(price, ticker, decisions)
    return compute_returns(price_limpo)
