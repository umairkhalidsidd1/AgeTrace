"""Clean raw blog CSV exports using AgeTrace utilities."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agettrace import clean  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/blog_posts.csv"),
        help="Path to raw CSV exported from convert_blogs_to_csv.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/blog_posts_clean.csv"),
        help="Destination path for the cleaned CSV",
    )
    parser.add_argument(
        "--text-col",
        default="text",
        help="Name of the text column to clean",
    )
    parser.add_argument(
        "--label-col",
        default="age",
        help="Label column used for NaN validation",
    )
    parser.add_argument(
        "--remove-columns",
        nargs="*",
        default=(),
        help="Optional list of column names to drop before cleaning",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    print(f"[Step 1] Loaded {args.input} with shape {df.shape}")

    dropna_subset = [col for col in (args.text_col, args.label_col) if col in df.columns]
    if dropna_subset:
        df = df.dropna(subset=dropna_subset)
    print(f"[Step 2] After dropna on {dropna_subset}: {df.shape}")

    df = df.drop_duplicates(subset=[args.text_col])
    print(f"[Step 3] After drop_duplicates on '{args.text_col}': {df.shape}")

    removable = [col for col in args.remove_columns if col in df.columns]
    if removable:
        df = df.drop(columns=removable)
        print(f"[Step 4] Dropped columns: {removable}")
    else:
        print("[Step 4] No removable columns provided.")

    cleaned = clean.basic_text_clean(df, text_col=args.text_col)
    print("[Step 5] Applied text-specific replacements and filters.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    print(
        f"Cleaned {len(df)} rows -> {len(cleaned)} rows. Saved to {args.output}"
    )


if __name__ == "__main__":
    main()
