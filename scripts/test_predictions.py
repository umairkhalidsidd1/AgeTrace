"""Train/test AgeTrace baselines from the command line."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agettrace.model import ModelConfig, prepare_training_frame, train_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/blog_posts_clean.csv"),
        help="CSV containing cleaned blog posts",
    )
    parser.add_argument(
        "--text-col",
        default="text",
        help="Column holding the blog text",
    )
    parser.add_argument(
        "--age-col",
        default="age",
        help="Column holding the numeric age label",
    )
    parser.add_argument(
        "--label-col",
        default="age_group",
        help="Name for the derived categorical label column",
    )
    parser.add_argument(
        "--algorithm",
        choices=("logreg", "nb"),
        default="logreg",
        help="Classifier to use",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="Optional cap on rows for quick local runs",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split proportion",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for sampling and splitting",
    )
    parser.add_argument(
        "--predict-text",
        action="append",
        default=(),
        help="Optional text snippets to score after training (can be repeated)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)
    if args.sample_size:
        df = df.sample(n=min(args.sample_size, len(df)), random_state=args.random_state)

    df = df.rename(columns={args.text_col: "text", args.age_col: "age"})
    if "text" not in df.columns or "age" not in df.columns:
        raise KeyError(
            f"Could not find required columns after renaming: text_col={args.text_col}, age_col={args.age_col}"
        )
    prepared = prepare_training_frame(df, text_col="text", age_col="age", label_col=args.label_col)
    print(f"Loaded {len(df)} rows -> {len(prepared)} rows with age-group labels")

    config = ModelConfig(test_size=args.test_size, random_state=args.random_state)
    pipeline, report = train_pipeline(
        prepared,
        text_col="text",
        label_col=args.label_col,
        algorithm=args.algorithm,
        config=config,
    )
    print("\n=== Classification report ===")
    print(report)

    if args.predict_text:
        sample_series = pd.Series(args.predict_text)
        predictions = pipeline.predict(sample_series)
        print("\n=== Sample predictions ===")
        for text, pred in zip(args.predict_text, predictions, strict=False):
            preview = (text[:80] + "...") if len(text) > 80 else text
            print(f"{pred:>6}: {preview}")


if __name__ == "__main__":
    main()
