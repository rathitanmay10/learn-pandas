"""
Pandas Learning Project — Main Runner
=======================================
Runs all seven learning modules in sequence.
Each module prints its own section headers and output.

Modules:
  _01_basics       — DataFrame creation, CSV loading, inspection
  _02_selection    — loc, iloc, boolean indexing, query, isin
  _03_cleaning     — nulls, dtypes, renaming, dedup, replace
  _04_aggregation  — groupby, agg, transform, pivot_table
  _05_joins        — concat, merge (inner/left), suffixes
  _06_time_series  — date parsing, .dt accessor, resample, rolling, MoM
  _07_pipeline     — method chaining, .pipe(), .assign(), full pipeline

Run a single module to focus on one concept:
    uv run python src/transforms/_01_basics.py
    uv run python src/transforms/_04_aggregation.py
    ...

Run everything:
    uv run python main.py
"""

import pandas as pd

from src.transforms import (
    _01_basics as basics,
)
from src.transforms import (
    _02_selection as selection,
)
from src.transforms import (
    _03_cleaning as cleaning,
)
from src.transforms import (
    _04_aggregation as aggregation,
)
from src.transforms import (
    _05_joins as joins,
)
from src.transforms import (
    _06_time_series as time_series,
)
from src.transforms import (
    _07_pipeline as pipeline,
)


def divider(title: str) -> None:
    """Print a visual section separator."""
    width = 60
    print("\n" + "=" * width)
    print(f"  MODULE: {title}")
    print("=" * width)


def main() -> None:
    """Run all learning modules in sequence."""

    # ── Module 01: Basics ────────────────────────────────────────
    divider("01 — DataFrame Basics")
    df_manual = basics.create_dataframe_from_dict()
    basics.inspect_dataframe(df_manual)
    df: pd.DataFrame = basics.load_csv("data/sales.csv")
    basics.inspect_dataframe(df)
    basics.select_columns(df)

    # ── Module 02: Selection ─────────────────────────────────────
    divider("02 — Selection & Filtering")
    selection.demonstrate_loc(df)
    selection.demonstrate_iloc(df)
    selection.boolean_indexing(df)
    selection.query_filter(df)
    selection.isin_filter(df)

    # ── Module 03: Cleaning ──────────────────────────────────────
    divider("03 — Data Cleaning")
    cleaning.detect_nulls(df)
    df_clean = cleaning.handle_nulls(df)
    df_clean = cleaning.fix_dtypes(df_clean)
    df_clean = cleaning.rename_and_clean_columns(df_clean)
    df_clean = cleaning.drop_duplicates(df_clean)
    cleaning.replace_values(df_clean)

    # ── Module 04: Aggregation ───────────────────────────────────
    divider("04 — Aggregation & GroupBy")
    aggregation.basic_groupby(df)
    aggregation.multi_agg(df)
    aggregation.transform_example(df)
    aggregation.pivot_table_example(df)
    aggregation.value_counts_example(df)

    # ── Module 05: Joins ─────────────────────────────────────────
    divider("05 — Joins & Combining DataFrames")
    customers = joins.build_customer_lookup()
    products = joins.build_product_lookup()
    joins.concat_rows(df)
    joins.concat_columns(df)
    joins.inner_join(df, customers)
    joins.left_join(df, customers)
    joins.join_on_different_key_names(df, products)
    joins.demonstrate_suffixes(df)

    # ── Module 06: Time Series ───────────────────────────────────
    divider("06 — Time Series & Dates")
    df_dated = time_series.parse_and_extract_dates(df)
    time_series.filter_by_date(df_dated)
    time_series.resample_monthly(df_dated)
    time_series.rolling_windows(df_dated)
    time_series.period_over_period(df_dated)

    # ── Module 07: Pipeline ──────────────────────────────────────
    divider("07 — Method Chaining & Pipelines")
    orders = pipeline.build_orders_pipeline("data/sales.csv")
    pipeline.chain_example(orders)

    print("\n" + "=" * 60)
    print("  All modules complete. Explore each src/transforms/*.py")
    print("  file to read the concepts, comments, and docstrings.")
    print("=" * 60)


if __name__ == "__main__":
    main()
