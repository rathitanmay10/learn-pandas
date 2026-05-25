"""
Module 02 — Selection & Filtering
===================================
Concepts covered:
  - .loc[]  — label-based selection (use column names, index labels)
  - .iloc[] — position-based selection (use integer row/col positions)
  - Boolean indexing — filter rows by condition
  - .query() — SQL-like string filtering (readable for complex conditions)
  - .isin() — filter rows where a column value is in a list

Data engineer relevance:
  Pipelines constantly filter: "give me only completed orders",
  "give me Q1 data", "exclude cancelled rows". Mastering selection
  means you can slice any subset of data without loading everything.
"""

import pandas as pd


def demonstrate_loc(df: pd.DataFrame) -> None:
    """Show .loc[] — select rows and columns by LABEL.

    .loc[row_selector, column_selector]

    Row selector   → index label, list of labels, slice of labels, or boolean mask
    Column selector → column name, list of names, or slice of names

    Args:
        df: The sales DataFrame.
    """
    print("\n=== .loc[] — label-based ===")

    # Select a single row by its index label (default index = integers 0, 1, 2…)
    print("\nRow with index label 0:")
    print(df.loc[0])

    # Select rows 0 to 2 (INCLUSIVE — unlike Python slices, loc end is included)
    print("\nRows 0 to 2 (inclusive):")
    print(df.loc[0:2])

    # Select specific rows AND specific columns
    print("\nRows 0-4, columns 'customer_name' and 'product':")
    print(df.loc[0:4, ["customer_name", "product"]])

    # Select ALL rows, one column — equivalent to df["product"]
    print("\nAll rows, column 'unit_price':")
    print(df.loc[:, "unit_price"].head())


def demonstrate_iloc(df: pd.DataFrame) -> None:
    """Show .iloc[] — select rows and columns by INTEGER POSITION.

    .iloc[row_positions, column_positions]

    Works exactly like Python list slicing — end index is EXCLUSIVE.

    Args:
        df: The sales DataFrame.
    """
    print("\n=== .iloc[] — position-based ===")

    # First row (position 0)
    print("\nFirst row (position 0):")
    print(df.iloc[0])

    # Rows at positions 0, 1, 2 — note: stop=3 is exclusive
    print("\nFirst 3 rows (positions 0,1,2):")
    print(df.iloc[0:3])

    # Last row — negative indexing works just like Python lists
    print("\nLast row:")
    print(df.iloc[-1])

    # Rows 0-4, columns 0-2 (first 3 columns)
    print("\nFirst 5 rows, first 3 columns:")
    print(df.iloc[0:5, 0:3])

    # When to use iloc vs loc:
    # - iloc: you want the Nth row regardless of what the index says
    # - loc:  you want the row whose index label IS N


def boolean_indexing(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows using boolean conditions — the heart of data filtering.

    A boolean condition applied to a column returns a Series of True/False.
    Passing that Series back to df[] keeps only the True rows.

    Args:
        df: The sales DataFrame.

    Returns:
        Filtered DataFrame with only completed Electronics orders.
    """
    print("\n=== Boolean indexing ===")

    # Single condition: keep only completed orders
    # df["status"] == "completed" → Series of True/False for each row
    completed_mask = df["status"] == "completed"
    df_completed = df[completed_mask]
    print(f"\nCompleted orders: {len(df_completed)} of {len(df)}")

    # Multiple conditions with & (AND) and | (OR)
    # IMPORTANT: wrap each condition in parentheses — Python operator precedence
    # Without parens: df["status"] == "completed" & df["category"] == "Electronics"
    # would be parsed as: df["status"] == ("completed" & df["category"]) == "Electronics"
    # which is wrong and raises a cryptic error
    electronics_completed = df[(df["status"] == "completed") & (df["category"] == "Electronics")]
    print(f"\nCompleted + Electronics: {len(electronics_completed)} rows")
    print(electronics_completed[["customer_name", "product", "unit_price"]].head())

    # Negate with ~ (tilde = NOT)
    not_cancelled = df[~(df["status"] == "cancelled")]
    print(f"\nNot cancelled: {len(not_cancelled)} rows")

    return electronics_completed


def query_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Use .query() for readable, SQL-like filtering.

    .query() evaluates a string expression. Column names are referenced
    directly (no df["col"] syntax). Useful for complex multi-condition filters.

    Args:
        df: The sales DataFrame.

    Returns:
        High-value completed orders.
    """
    print("\n=== .query() ===")

    # Same as: df[(df["unit_price"] > 200) & (df["status"] == "completed")]
    expensive = df.query("unit_price > 200 and status == 'completed'")
    print(f"\nExpensive completed orders (unit_price > 200): {len(expensive)} rows")
    print(expensive[["product", "unit_price", "region"]].head())

    # Reference a Python variable inside query with @ prefix
    price_threshold = 500
    very_expensive = df.query("unit_price > @price_threshold")
    print(f"\nOrders with unit_price > {price_threshold}: {len(very_expensive)}")

    return expensive


def isin_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows where a column value is in a predefined set.

    .isin() is cleaner than chaining multiple OR conditions.

    Args:
        df: The sales DataFrame.

    Returns:
        Orders from North or East regions.
    """
    print("\n=== .isin() ===")

    target_regions = ["North", "East"]

    # Without isin you'd write:
    # df[(df["region"] == "North") | (df["region"] == "East")]
    # With isin:
    regional = df[df["region"].isin(target_regions)]
    print(f"\nNorth + East orders: {len(regional)} rows")
    print(regional["region"].value_counts())

    # Negate: rows NOT in the list
    other_regions = df[~df["region"].isin(target_regions)]
    print(f"\nOther regions: {len(other_regions)} rows")

    return regional


if __name__ == "__main__":
    df = pd.read_csv("data/sales.csv")

    demonstrate_loc(df)
    demonstrate_iloc(df)
    electronics = boolean_indexing(df)
    expensive = query_filter(df)
    regional = isin_filter(df)
