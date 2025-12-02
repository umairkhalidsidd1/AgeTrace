"""Convert Blog Authorship XML files into a single CSV for AgeTrace."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd
from bs4 import BeautifulSoup


def parse_blog_file(path: Path) -> list[dict[str, str | int]]:
    """Parse a single XML file into structured rows."""

    author_id, gender, age, occupation, zodiac, _ = path.name.split(".", 5)
    soup = BeautifulSoup(path.read_text(encoding="latin-1"), "lxml")

    dates = [node.get_text(" ", strip=True) for node in soup.find_all("date")]
    posts = [node.get_text(" ", strip=True) for node in soup.find_all("post")]

    rows = []
    for date, text in zip(dates, posts):
        if not text:
            continue
        rows.append(
            {
                "author_id": author_id,
                "gender": gender,
                "age": int(age),
                "occupation": occupation,
                "zodiac": zodiac,
                "date": date,
                "text": text,
            }
        )
    return rows


def build_dataframe(xml_paths: Iterable[Path]) -> pd.DataFrame:
    """Aggregate parsed rows from many XML paths into a DataFrame."""

    records: list[dict[str, str | int]] = []
    for path in xml_paths:
        records.extend(parse_blog_file(path))
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blogs-dir",
        type=Path,
        default=Path("blogs"),
        help="Directory containing Blog Authorship XML files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/blog_posts.csv"),
        help="Destination CSV path.",
    )
    args = parser.parse_args()

    xml_paths = sorted(args.blogs_dir.glob("*.xml"))
    if not xml_paths:
        raise FileNotFoundError(f"No XML files found in {args.blogs_dir}")

    df = build_dataframe(xml_paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
