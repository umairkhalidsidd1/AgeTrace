"""Model training utilities built on scikit-learn."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report


@dataclass
class ModelConfig:
    test_size: float = 0.2
    random_state: int = 42


AGE_BIN_EDGES: tuple[int, ...] = (10, 18, 25, 35, 50, 100)
AGE_BIN_LABELS: tuple[str, ...] = (
    "13-17",
    "18-24",
    "25-34",
    "35-49",
    "50+",
)


def bucketize_ages(ages: pd.Series) -> pd.Series:
    """Return categorical age groups aligned with lecture ranges."""

    return pd.cut(
        ages.astype(float),
        bins=AGE_BIN_EDGES,
        labels=AGE_BIN_LABELS,
        right=False,
    )


def prepare_training_frame(
    df: pd.DataFrame,
    text_col: str = "text",
    age_col: str = "age",
    label_col: str = "age_group",
) -> pd.DataFrame:
    """Drop incomplete rows and derive the age-group label column."""

    frame = df.dropna(subset=[text_col, age_col]).copy()
    frame[label_col] = bucketize_ages(frame[age_col])
    frame = frame.dropna(subset=[label_col])
    frame[label_col] = frame[label_col].astype(str)
    return frame


def train_pipeline(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "age_group",
    algorithm: str = "logreg",
    config: ModelConfig | None = None,
) -> Tuple[Pipeline, str]:
    cfg = config or ModelConfig()
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col], df[label_col],
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=df[label_col],
    )

    clf = (
        LogisticRegression(max_iter=500, solver='saga', C=1.0)
        if algorithm == "logreg"
        else MultinomialNB()
    )

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(
                max_features=20_000,  # Increased vocabulary
                ngram_range=(1, 3),   # Include trigrams
                min_df=2,             # Ignore very rare words
                max_df=0.95,          # Ignore too common words
                sublinear_tf=True     # Better scaling for long documents
            )),
            ("clf", clf),
        ]
    )
    pipeline.fit(X_train, y_train)
    report = classification_report(y_test, pipeline.predict(X_test))
    return pipeline, report
