# AgeTrace

AgeTrace is an authorship attribution workspace focused on predicting author age groups from age-labeled text (currently loaded from supplied CSVs). It mirrors your Lecture 01-04 toolkit by emphasizing Pandas-based cleaning, exploratory visualization, and baseline text classification models.

## Project layout

```
.
├── data/                 # Raw and processed datasets (CSV/Parquet)
├── notebooks/            # Jupyter notebooks for EDA and experimentation
├── reports/figures/      # Saved static/interactive visualizations
├── scripts/              # CLI entry points (e.g., future ingestion jobs)
├── src/agettrace/        # Reusable Python package for pipelines
└── tests/                # Future automated tests
```

## Getting started

1. **Set up environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Load CSV data**
   - Place the provided age-labeled CSVs into `data/raw/`.
   - Need to convert the included Blog Authorship XML dump? Run `python scripts/convert_blogs_to_csv.py` to build `data/raw/blog_posts.csv` from the files inside `blogs/`.
   - Use Pandas (`pd.read_csv`) to read the generated CSVs inside notebooks or scripts, ensuring columns such as `author_id`, `text`, `source`, `age_group`.
3. **Clean and filter**
   - Run `python scripts/clean_blog_csv.py` (or call `agettrace.clean.basic_text_clean` within a notebook) to remove nulls/duplicates, strip URLs/non-ASCII characters, and enforce a minimum word count.
   - Save cleaned outputs to `data/processed/` for reproducible analysis.
4. **Visualize and analyze**
   - Enrich with `agettrace.features.compute_basic_features`.
   - Use `agettrace.visualize` helpers inside notebooks to build pie/bar/box plots for mid-evaluation deliverables.
5. **Model baseline predictors**
   - Feed processed frames into `agettrace.model.train_pipeline` to obtain TF-IDF + Logistic Regression/MNB baselines.
   - Store metrics in `reports/` and iterate on features.

## Mid-evaluation roadmap

1. **Data selection** – Using the Blog Authorship Corpus with 681,288 posts from 19,320 bloggers containing age, gender, occupation, and zodiac sign metadata.
2. **Data ingestion** – Convert XML files to CSV using `python scripts/convert_blogs_to_csv.py`, then load via Pandas for offline analysis.
3. **Cleaning & filtering** – Apply `agettrace.clean.basic_text_clean` to drop nulls/duplicates, enforce word-count thresholds, and strip URLs/non-ASCII tokens (run `python scripts/clean_blog_csv.py` for the default pipeline).
4. **Visualization** – Build pies/bars/box plots from notebooks using `agettrace.visualize` helpers to report class balance, average word count, and outliers.
5. **Feature engineering** – Apply `agettrace.features.compute_basic_features` then aggregate with `.groupby().agg()` to contrast slang/punctuation habits by age group.
6. **Prediction** – Train TF-IDF + Logistic Regression or MultinomialNB pipelines with `agettrace.model.train_pipeline`, capture accuracy/F1, and log insights into `reports/`.

## Next steps

- Add notebook templates for data audit, visualization, and modeling milestones.
- Configure linting/formatting plus pytest for regression checks once core scripts stabilize.
