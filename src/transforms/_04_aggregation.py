"""
Module 04 — Aggregation & GroupBy
====================================
Concepts covered:
  - .groupby() — split data into groups, apply a function, combine results
  - .agg()     — apply multiple aggregation functions at once
  - .transform() — broadcast group-level values back to original row count
  - .pivot_table() — spreadsheet-style cross-tabulation
  - .value_counts() — quick frequency table for a column

Data engineer relevance:
  Aggregation IS analytics. Every KPI, metric, and summary table in a
  data warehouse is a groupby + aggregation under the hood.
  Understanding the split-apply-combine pattern is fundamental.
"""

import pandas as pd


def basic_groupby(df: pd.DataFrame) -> None:
    """Demonstrate the split-apply-combine pattern with groupby.

    GroupBy works in three steps:
      1. SPLIT   — divide df into groups based on one or more columns
      2. APPLY   — compute an aggregation on each group
      3. COMBINE — reassemble the results into a new DataFrame

    Args:
        df: The cleaned sales DataFrame (with revenue column added).
    """
    print("\n=== Basic GroupBy ===")

    # Add revenue column for richer aggregations
    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"]

    # Group by one column, sum revenue
    # Result: one row per unique category value
    revenue_by_category = df.groupby("category")["revenue"].sum()
    print("\nRevenue by category:")
    print(revenue_by_category)

    # Group by two columns — creates a multi-level index in the result
    revenue_by_region_category = df.groupby(["region", "category"])["revenue"].sum()
    print("\nRevenue by region + category:")
    print(revenue_by_region_category)

    # Common aggregation methods on a SeriesGroupBy:
    #   .sum(), .mean(), .median(), .min(), .max(), .count(), .nunique()
    print("\nAverage unit price by category:")
    print(df.groupby("category")["unit_price"].mean().round(2))


def multi_agg(df: pd.DataFrame) -> pd.DataFrame:
    """Use .agg() to compute multiple aggregations in one pass.

    .agg() accepts:
      - A single function: .agg("sum")
      - A list of functions: .agg(["sum", "mean"])
      - A dict mapping column → function(s): .agg({"col": "sum", ...})
      - Named aggregations (cleanest): .agg(alias=("col", "func"))

    Args:
        df: The sales DataFrame.

    Returns:
        Summary DataFrame grouped by category.
    """
    print("\n=== .agg() — multiple aggregations ===")

    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"]

    # Named aggregation syntax (pandas ≥ 0.25) — most readable approach
    # Format: result_column_name=("source_column", "aggregation_function")
    summary = (
        df[df["status"] == "completed"]
        .groupby("category")
        .agg(
            total_revenue=("revenue", "sum"),
            order_count=("order_id", "count"),
            avg_order_value=("revenue", "mean"),
            unique_customers=("customer_id", "nunique"),
            max_unit_price=("unit_price", "max"),
        )
        .round(2)
        .reset_index()  # moves 'category' from index back to a regular column
    )

    print(summary)
    return summary


def transform_example(df: pd.DataFrame) -> pd.DataFrame:
    """Show .transform() — returns values aligned with original DataFrame rows.

    Unlike .groupby().agg() which collapses to one row per group,
    .transform() returns a Series with the SAME length as the original df.
    This is useful for computing group-level stats as new columns.

    Args:
        df: The sales DataFrame.

    Returns:
        DataFrame with added group-level columns.
    """
    print("\n=== .transform() — broadcast group stats to each row ===")

    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"]

    # For each row, add a column showing the total revenue of its category
    # The result has the same number of rows as df — each row gets its group's sum
    df["category_total_revenue"] = df.groupby("category")["revenue"].transform("sum")

    # Now compute each order's share of its category's total
    df["revenue_share_in_category"] = (df["revenue"] / df["category_total_revenue"]).round(4)

    cols = [
        "order_id",
        "category",
        "revenue",
        "category_total_revenue",
        "revenue_share_in_category",
    ]
    print(df[cols].head(10))
    return df


def pivot_table_example(df: pd.DataFrame) -> None:
    """Build a pivot table — cross-tabulate two dimensions.

    pivot_table is the pandas equivalent of an Excel pivot table.
    It's a summarised view of data across two categorical axes.

    Args:
        df: The sales DataFrame.
    """
    print("\n=== pivot_table ===")

    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"]

    # Rows = region, Columns = category, Values = sum of revenue
    pivot = pd.pivot_table(
        df[df["status"] == "completed"],
        values="revenue",
        index="region",  # row grouping
        columns="category",  # column grouping
        aggfunc="sum",  # aggregation to apply
        fill_value=0,  # replace NaN with 0 (no sales = 0 revenue)
    ).round(2)

    print(pivot)

    # Margins adds row/column totals (like Excel's "grand total")
    pivot_with_totals = pd.pivot_table(
        df[df["status"] == "completed"],
        values="revenue",
        index="region",
        columns="category",
        aggfunc="sum",
        fill_value=0,
        margins=True,  # adds "All" row and column
        margins_name="Total",
    ).round(2)

    print("\nWith totals:")
    print(pivot_with_totals)


def value_counts_example(df: pd.DataFrame) -> None:
    """Quick frequency analysis using .value_counts().

    .value_counts() on a Series returns counts sorted descending.
    Think of it as a one-liner groupby + count.

    Args:
        df: The sales DataFrame.
    """
    print("\n=== .value_counts() ===")

    # Count of orders per product
    print("\nOrder count per product:")
    print(df["product"].value_counts())

    # Normalise=True returns proportions (0.0–1.0) instead of raw counts
    print("\nOrder proportion per status:")
    print(df["status"].value_counts(normalize=True).round(3))

    # On a DataFrame: crosstab two columns
    print("\nCross-tab: region × status:")
    print(pd.crosstab(df["region"], df["status"]))


if __name__ == "__main__":
    df = pd.read_csv("data/sales.csv")

    basic_groupby(df)
    summary = multi_agg(df)
    df_with_shares = transform_example(df)
    pivot_table_example(df)
    value_counts_example(df)
