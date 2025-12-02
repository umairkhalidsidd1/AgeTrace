"""Data cleaning helpers"""
from __future__ import annotations

import pandas as pd


def basic_text_clean(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Perform text replacements and filtering."""

    cleaned = df.copy()
    cleaned[text_col] = (
        cleaned[text_col]
        .fillna("")
        .str.replace(r"http\S+", "", regex=True)
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
        .str.replace("\n", " ")
        .str.strip()
    )
    cleaned = cleaned[cleaned[text_col].astype(bool)]
    cleaned = cleaned[cleaned[text_col].str.split().str.len() >= 5]
    return cleaned.reset_index(drop=True)
