"""
Module 07 — Method Chaining & Pipelines
==========================================
Concepts covered:
  - Method chaining — calling pandas methods one after another without
    intermediate variables
  - .pipe() — inject custom functions into a chain
  - .assign() — add/overwrite columns inline within a chain
  - .query() in chains — filter inline
  - Writing a reusable, readable transformation pipeline

Data engineer relevance:
  Production pipelines need to be readable, testable, and maintainable.
  Method chaining + pipe() is the pandas equivalent of dbt's model DAG:
  a clear, linear sequence of named transformations with no side effects.
"""

import pandas as pd

# ─── Individual transformation steps ────────────────────────────────────────
# Each function takes a DataFrame, does ONE thing, returns a DataFrame.
# This makes them individually testable and reusable across pipelines.


def load_raw(path: str) -> pd.DataFrame:
    """Load CSV from disk.

    Args:
        path: Path to the CSV file.

    Returns:
        Raw, unmodified DataFrame.
    """
    return pd.read_csv(path)


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse order_date string to datetime64.

    Args:
        df: Raw DataFrame.

    Returns:
        DataFrame with order_date as datetime64.
    """
    return df.assign(order_date=pd.to_datetime(df["order_date"], format="%Y-%m-%d"))


def drop_bad_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with null business keys or cancelled status.

    Args:
        df: DataFrame after date parsing.

    Returns:
        DataFrame with invalid rows removed.
    """
    return (
        df.dropna(subset=["customer_id"])  # rows without a customer are useless
        .query("status == 'completed'")  # only analyse completed orders
        .drop_duplicates(subset=["order_id"])  # one row per order
    )


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Fix column data types.

    Args:
        df: Cleaned DataFrame.

    Returns:
        DataFrame with corrected dtypes.
    """
    return df.assign(
        quantity=df["quantity"].fillna(1).astype(int),
        category=df["category"].astype("category"),
        region=df["region"].astype("category"),
    )


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add business metric columns derived from raw columns.

    Args:
        df: Cleaned + typed DataFrame.

    Returns:
        DataFrame with revenue, month, and quarter added.
    """
    # .assign() adds columns inline — does NOT mutate the input df
    # You can reference newly-created columns in the same .assign() call
    # by using lambdas that receive the intermediate df
    return df.assign(
        revenue=lambda d: (d["quantity"] * d["unit_price"]).round(2),
        month=lambda d: d["order_date"].dt.to_period("M").astype(str),
        quarter=lambda d: "Q" + d["order_date"].dt.quarter.astype(str),
        year=lambda d: d["order_date"].dt.year,
    )


def select_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns needed downstream — drop the rest.

    Keeping only necessary columns:
      - Reduces memory usage in large pipelines
      - Makes the output schema explicit and stable

    Args:
        df: Fully transformed DataFrame.

    Returns:
        DataFrame with only output columns.
    """
    output_cols = [
        "order_id",
        "customer_id",
        "customer_name",
        "product",
        "category",
        "region",
        "quantity",
        "unit_price",
        "revenue",
        "order_date",
        "month",
        "quarter",
        "year",
    ]
    return df[output_cols]


# ─── The pipeline ────────────────────────────────────────────────────────────


def build_orders_pipeline(path: str) -> pd.DataFrame:
    """Run the full orders transformation pipeline.

    Uses .pipe() to chain custom functions. Each .pipe(func) is equivalent
    to writing func(df) but keeps the whole transform as a single readable
    expression — you can read it top-to-bottom like a recipe.

    The pattern:
        df = (
            load_raw(path)
            .pipe(step_1)
            .pipe(step_2)
            .pipe(step_3, extra_arg=value)   # pass extra args after the df
        )

    Args:
        path: Path to the raw CSV.

    Returns:
        Transformed, analysis-ready orders DataFrame.
    """
    print("\n=== Running orders pipeline ===")

    result = (
        load_raw(path)
        .pipe(parse_dates)
        .pipe(drop_bad_rows)
        .pipe(cast_types)
        .pipe(add_derived_columns)
        .pipe(select_output_columns)
        .reset_index(drop=True)  # reset index after all the filtering
    )

    print(f"Pipeline complete. Output shape: {result.shape}")
    return result


# ─── Inline chaining without .pipe() ────────────────────────────────────────
# For quick ad-hoc analysis, you can chain built-in pandas methods directly.


def chain_example(df: pd.DataFrame) -> pd.DataFrame:
    """Demonstrate inline method chaining for ad-hoc analysis.

    Method chaining avoids throwaway temp variables like df1, df2, df_final.
    Each step returns a new DataFrame — the original is never mutated.

    Args:
        df: The transformed orders DataFrame.

    Returns:
        Top 5 products by revenue in the North region.
    """
    print("\n=== Inline method chaining ===")

    top_north = (
        df.query("region == 'North'")  # filter
        .assign(revenue=lambda d: d["quantity"] * d["unit_price"])  # add column
        .groupby("product")  # group
        .agg(total_revenue=("revenue", "sum"), orders=("order_id", "count"))  # aggregate
        .sort_values("total_revenue", ascending=False)  # sort
        .head(5)  # limit
        .round(2)
    )

    print("Top 5 products by revenue in North:")
    print(top_north)
    return top_north


if __name__ == "__main__":
    # Run the full pipeline
    orders = build_orders_pipeline("data/sales.csv")

    print("\n=== Pipeline output sample ===")
    print(orders.head(10))
    print("\nDtypes:")
    print(orders.dtypes)

    # Ad-hoc chaining on the result
    chain_example(orders)
