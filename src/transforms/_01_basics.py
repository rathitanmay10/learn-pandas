"""
Module 01 — DataFrame Basics
==============================
Concepts covered:
  - What a DataFrame and Series are
  - Creating DataFrames from scratch (dict, list of dicts)
  - Loading data from CSV
  - Inspecting shape, dtypes, head/tail, describe
  - Selecting a single column (returns a Series)
  - Selecting multiple columns (returns a DataFrame)

Data engineer relevance:
  These are the very first operations every pipeline does: load data,
  sanity-check it, understand its schema.
"""

import pandas as pd


def create_dataframe_from_dict() -> pd.DataFrame:
    """Create a DataFrame from a plain Python dictionary.

    The dictionary keys become column names.
    The dictionary values (lists) become column data.
    Every list must have the same length.

    Returns:
        A small DataFrame with three rows.
    """
    data = {
        "name": ["Alice", "Bob", "Carol"],
        "age": [30, 25, 35],
        "city": ["New York", "London", "Paris"],
    }

    # pd.DataFrame() is the main constructor — think of it like a 2-D table
    df = pd.DataFrame(data)

    print("=== DataFrame from dict ===")
    print(df)
    # Output:
    #     name  age      city
    # 0  Alice   30  New York
    # 1    Bob   25    London
    # 2  Carol   35     Paris

    # The leftmost column (0, 1, 2) is the INDEX — a row label, not a data column
    print("\nIndex:", df.index.tolist())  # [0, 1, 2]
    return df


def inspect_dataframe(df: pd.DataFrame) -> None:
    """Print the most useful inspection methods every engineer uses daily.

    Args:
        df: Any DataFrame to inspect.
    """
    print("\n=== Shape (rows, columns) ===")
    # Returns a tuple — fast way to know how big your data is
    print(df.shape)

    print("\n=== Column names ===")
    print(df.columns.tolist())

    print("\n=== Data types of each column ===")
    # dtypes tells you int64, float64, object (= string), datetime64, bool, etc.
    # A data engineer cares about this because wrong dtypes = wrong behaviour
    # e.g. "99.5" stored as object won't sum correctly
    print(df.dtypes)

    print("\n=== First 5 rows (head) ===")
    print(df.head())  # default n=5; pass head(10) for 10 rows

    print("\n=== Last 3 rows (tail) ===")
    print(df.tail(3))

    print("\n=== Statistical summary (numeric cols only) ===")
    # describe() gives count, mean, std, min, quartiles, max
    # Useful for spotting outliers and understanding distributions
    print(df.describe())

    print("\n=== Info (dtype + null counts) ===")
    # info() is the quickest way to see if you have nulls and dtype problems
    df.info()


def select_columns(df: pd.DataFrame) -> None:
    """Demonstrate single-column (Series) vs multi-column (DataFrame) selection.

    Args:
        df: The sales DataFrame.
    """
    # ---- Single column → Series ----
    # Syntax: df["column_name"]
    # A Series is a 1-D labelled array — like a single spreadsheet column
    products: pd.Series = df["product"]
    print("\n=== Single column → Series ===")
    print(type(products))  # <class 'pandas.core.series.Series'>
    print(products.head())

    # ---- Multiple columns → DataFrame ----
    # Syntax: df[["col1", "col2"]]  ← note the double brackets
    # The inner list is just a Python list of column names
    subset: pd.DataFrame = df[["product", "quantity", "unit_price"]]
    print("\n=== Multiple columns → DataFrame ===")
    print(type(subset))
    print(subset.head())


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Args:
        path: Path to the CSV file.

    Returns:
        Loaded DataFrame.
    """
    # read_csv is the most common entry point in real pipelines
    # Key parameters to know:
    #   sep=","       — delimiter (use sep="\t" for TSV)
    #   header=0      — row index to use as column names (0 = first row)
    #   dtype={}      — override column dtypes at load time (faster + safer)
    #   parse_dates=[] — tell pandas which columns are dates
    #   nrows=1000    — read only first N rows (useful for huge files)
    df = pd.read_csv(path)

    print(f"\n=== Loaded {path} ===")
    print(f"Shape: {df.shape}")
    print(df.head(3))
    return df


if __name__ == "__main__":
    # Run each concept in sequence so you can follow along
    df_manual = create_dataframe_from_dict()
    inspect_dataframe(df_manual)

    df_sales = load_csv("data/sales.csv")
    inspect_dataframe(df_sales)
    select_columns(df_sales)
