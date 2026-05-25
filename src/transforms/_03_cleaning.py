"""
Module 03 — Data Cleaning
===========================
Concepts covered:
  - Detecting and handling null / NaN values
  - Fixing data types (casting strings → numbers, parsing dates)
  - Renaming columns
  - Dropping duplicate rows
  - Replacing bad values
  - Filling / forward-filling missing values

Data engineer relevance:
  Raw data is always dirty. Before any aggregation or join, a DE must
  clean and normalise the schema. This is 60-70% of real pipeline work.
"""

import pandas as pd


def detect_nulls(df: pd.DataFrame) -> None:
    """Show how to find missing values in a DataFrame.

    Args:
        df: The sales DataFrame.
    """
    print("\n=== Null detection ===")

    # isnull() returns a DataFrame of True/False — True where value is NaN/None
    # sum() over a boolean DataFrame counts the True values per column
    null_counts = df.isnull().sum()
    print("\nNull count per column:")
    print(null_counts[null_counts > 0])  # only print columns that have nulls

    # Percentage of nulls — useful for deciding whether to drop or fill
    null_pct = (df.isnull().sum() / len(df) * 100).round(2)
    print("\nNull % per column:")
    print(null_pct[null_pct > 0])

    # Which rows have ANY null?
    rows_with_nulls = df[df.isnull().any(axis=1)]
    # axis=1 means "check across columns for each row"
    # axis=0 (default) would check across rows for each column
    print(f"\nRows with at least one null: {len(rows_with_nulls)}")
    print(rows_with_nulls)


def handle_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Demonstrate strategies for dealing with missing values.

    Strategy depends on context:
      - Drop  → when nulls are few and rows are expendable
      - Fill  → when you can infer a sensible default
      - Flag  → when you want to keep the row but mark the gap

    Args:
        df: The sales DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    print("\n=== Handling nulls ===")

    # Strategy 1: Drop rows where a critical column is null
    # customer_id is a key — a row without it can't be linked to anything
    df_no_unknown = df.dropna(subset=["customer_id"])
    print(f"\nAfter dropping rows with null customer_id: {len(df_no_unknown)} rows (was {len(df)})")

    # Strategy 2: Fill numeric nulls with a sensible default
    # quantity is null for one row — fill with 1 (assume at least 1 was ordered)
    # NOTE: In a real pipeline, discuss the fill value with the business.
    #       Don't invent defaults — flag assumptions.
    df_filled = df_no_unknown.copy()
    df_filled["quantity"] = df_filled["quantity"].fillna(1)
    print("\nquantity nulls after fillna:", df_filled["quantity"].isnull().sum())

    # Strategy 3: Forward-fill (ffill) — carry previous row's value forward
    # Useful for time-series data with sparse entries (e.g. daily prices
    # that only change when there's a trade)
    # Example: fill missing region from the previous row
    df_filled["region"] = df_filled["region"].ffill()

    return df_filled


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to correct data types.

    Pandas infers types on read_csv, but gets them wrong sometimes:
      - Numeric columns with nulls might load as float
      - Dates always load as 'object' (string) unless told otherwise
      - Category columns waste memory as object

    Args:
        df: The cleaned sales DataFrame.

    Returns:
        DataFrame with corrected dtypes.
    """
    print("\n=== Fixing dtypes ===")
    print("\nBefore:")
    print(df.dtypes)

    df = df.copy()  # always work on a copy to avoid mutating the input

    # Parse date strings → datetime64
    # format= makes parsing explicit and faster than letting pandas guess
    df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d")

    # Cast float to int where it makes sense (quantity has no decimals)
    # First fill nulls because int dtype cannot represent NaN in older pandas
    df["quantity"] = df["quantity"].fillna(0).astype(int)

    # Use 'category' dtype for low-cardinality string columns
    # This reduces memory significantly on large datasets
    # (stores strings as integer codes internally)
    df["category"] = df["category"].astype("category")
    df["status"] = df["status"].astype("category")
    df["region"] = df["region"].astype("category")

    print("\nAfter:")
    print(df.dtypes)

    # Memory savings
    return df


def rename_and_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to follow a consistent naming convention.

    Data engineers often enforce snake_case or add prefixes/suffixes
    to distinguish raw vs. transformed column names.

    Args:
        df: The sales DataFrame.

    Returns:
        DataFrame with renamed columns.
    """
    print("\n=== Renaming columns ===")

    # Rename specific columns with a dict: {old_name: new_name}
    df = df.rename(columns={"unit_price": "price_per_unit", "order_id": "id"})

    # Normalize ALL column names: lowercase, replace spaces with underscores
    # Useful when source systems have inconsistent column naming
    df.columns = df.columns.str.lower().str.replace(" ", "_", regex=False)

    print("Renamed columns:", df.columns.tolist())
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows.

    Args:
        df: The sales DataFrame.

    Returns:
        Deduplicated DataFrame.
    """
    print("\n=== Deduplication ===")
    before = len(df)

    # Keep first occurrence of duplicate rows across ALL columns
    df = df.drop_duplicates()
    print(f"Rows removed (full duplicate): {before - len(df)}")

    # More targeted: deduplicate based on a business key
    # e.g. same order_id should never appear twice
    df = df.drop_duplicates(subset=["id"], keep="first")
    print(f"Rows after dedup on 'id': {len(df)}")

    return df


def replace_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace specific values in a column — e.g. normalise status labels.

    Args:
        df: The sales DataFrame.

    Returns:
        DataFrame with normalised values.
    """
    print("\n=== Replacing values ===")

    df = df.copy()

    # Category dtype tracks a fixed set of allowed values ("categories").
    # .replace() can't introduce a new category string (e.g. "COMPLETED") that
    # wasn't in the original category list — it raises TypeError.
    # Fix: cast to plain string first, replace, then re-apply category dtype.
    mapping = {"cancelled": "CANCELLED", "completed": "COMPLETED"}
    df["status"] = df["status"].astype(str).replace(mapping).astype("category")

    print("Unique status values after replace:", df["status"].unique())
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/sales.csv")

    detect_nulls(df)
    df = handle_nulls(df)
    df = fix_dtypes(df)
    df = rename_and_clean_columns(df)
    df = drop_duplicates(df)
    df = replace_values(df)

    print("\n=== Final cleaned DataFrame info ===")
    df.info()
