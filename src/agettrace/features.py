"""Feature engineering utilities for authorship attribution."""
from __future__ import annotations

import re
from typing import Iterable

import pandas as pd


DEFAULT_TEXT_COL = "clean_text"
SLANG_TERMS: tuple[str, ...] = (
    "lol",
    "omg",
    "btw",
    "idk",
    "smh",
    "lmao",
    "rofl",
    "wtf",
)


def _validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = set(required).difference(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def compute_basic_features(
    df: pd.DataFrame,
    text_col: str = DEFAULT_TEXT_COL,
    slang_terms: Iterable[str] | None = None,
) -> pd.DataFrame:
   
   

    _validate_columns(df, [text_col])
    enriched = df.copy()
    slang_vocab = tuple(slang_terms or SLANG_TERMS)

    text_series = enriched[text_col].fillna("")
    enriched["word_count"] = text_series.str.split().str.len()
    enriched["char_count"] = text_series.str.len()
    enriched["exclaim_count"] = text_series.str.count("!")
    enriched["ellipsis_count"] = text_series.str.count(r"\.\.\.")
    if slang_vocab:
        pattern = r"\b(" + "|".join(slang_vocab) + r")\b"
        enriched["slang_hits"] = text_series.str.count(pattern, flags=re.IGNORECASE)
    else:
        enriched["slang_hits"] = 0
    return enriched


def summarize_by_author(
    df: pd.DataFrame,
    author_col: str = "author",
    feature_cols: Iterable[str] | None = None,
    text_col: str = DEFAULT_TEXT_COL,
) -> pd.DataFrame:
    """Aggregate per-post features to the author level."""

    default_features = (
        "word_count",
        "char_count",
        "exclaim_count",
        "ellipsis_count",
        "slang_hits",
    )
    metrics = tuple(feature_cols or default_features)
    _validate_columns(df, [author_col, *metrics])

    _validate_columns(df, [text_col])

    aggregations = {feat: "mean" for feat in metrics}
    aggregations[text_col] = "size"
    summary = df.groupby(author_col).agg(aggregations).reset_index()
    summary = summary.rename(columns={text_col: "post_count"})
    return summary
