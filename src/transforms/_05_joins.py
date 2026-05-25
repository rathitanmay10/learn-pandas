"""
Module 05 — Joins & Combining DataFrames
==========================================
Concepts covered:
  - pd.concat()   — stack DataFrames vertically (union) or horizontally
  - pd.merge()    — SQL-style joins (inner, left, right, outer)
  - .join()       — merge on index
  - Handling key mismatches (suffixes, indicator column)

Data engineer relevance:
  Data rarely lives in a single table. DEs constantly join dimensions
  to facts, union monthly snapshots, and combine datasets from
  different sources. Understanding join semantics prevents row blowup
  and silent data loss.
"""

import pandas as pd


def build_customer_lookup() -> pd.DataFrame:
    """Create a small customer dimension table for join demos.

    Returns:
        Customer DataFrame with id, tier, and signup_year.
    """
    return pd.DataFrame(
        {
            "customer_id": ["C001", "C002", "C003", "C004", "C005", "C006", "C007", "C999"],
            "tier": ["Gold", "Silver", "Gold", "Bronze", "Bronze", "Silver", "Gold", "VIP"],
            "signup_year": [2020, 2021, 2019, 2022, 2023, 2021, 2020, 2018],
        }
    )


def build_product_lookup() -> pd.DataFrame:
    """Create a small product dimension table.

    Returns:
        Product DataFrame with product name, cost, and supplier.
    """
    return pd.DataFrame(
        {
            "product": ["Laptop", "Mouse", "Keyboard", "Monitor", "Webcam", "Standing Desk"],
            "cost": [750.00, 15.00, 45.00, 280.00, 55.00, 380.00],
            "supplier": [
                "TechCorp",
                "GadgetCo",
                "GadgetCo",
                "TechCorp",
                "VisionTech",
                "FurniturePlus",
            ],
        }
    )


def concat_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Stack two DataFrames vertically — like SQL UNION ALL.

    Use case: you have January data and February data as separate files,
    and you want one combined DataFrame.

    Args:
        df: The sales DataFrame.

    Returns:
        DataFrame with duplicated rows stacked (for demo purposes).
    """
    print("\n=== pd.concat (vertical — row union) ===")

    q1 = df[df["order_date"] <= "2024-03-31"].copy()
    q2 = df[df["order_date"] > "2024-03-31"].copy()

    print(f"Q1 rows: {len(q1)}, Q2 rows: {len(q2)}")

    # ignore_index=True resets the index so you get 0,1,2,… instead of
    # the original indices which would repeat (0,1,…,N,0,1,…,M)
    combined = pd.concat([q1, q2], ignore_index=True)
    print(f"Combined rows: {len(combined)}")

    return combined


def concat_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Stack DataFrames horizontally — add new columns side by side.

    Use case: you have two DataFrames with the SAME rows but different
    columns, and you want to combine them into one wide table.

    Args:
        df: The sales DataFrame.

    Returns:
        DataFrame with extra columns added.
    """
    print("\n=== pd.concat (horizontal — column concat) ===")

    # Split into two halves by column
    left = df[["order_id", "customer_id", "product"]].copy()
    right = df[["quantity", "unit_price", "status"]].copy()

    # axis=1 means concat along columns (default axis=0 is rows)
    wide = pd.concat([left, right], axis=1)
    print(wide.head(3))
    return wide


def inner_join(sales: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Perform an inner join — keep only rows that match in BOTH tables.

    SQL equivalent: SELECT * FROM sales INNER JOIN customers ON ...

    Inner join discards rows from either side that have no match.
    This is the most common join in analytics pipelines.

    Args:
        sales: Sales fact table.
        customers: Customer dimension table.

    Returns:
        Joined DataFrame with customer tier attached to each order.
    """
    print("\n=== Inner Join ===")

    result = pd.merge(
        sales,  # left table
        customers,  # right table
        on="customer_id",  # join key (same name in both tables)
        how="inner",  # keep only matching rows
    )

    print(f"Sales rows: {len(sales)}, After inner join: {len(result)}")
    print("(Rows with customer_id not in customer table are dropped)")
    print(result[["order_id", "customer_id", "tier", "product"]].head())
    return result


def left_join(sales: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Perform a left join — keep ALL rows from left, match where possible.

    SQL equivalent: SELECT * FROM sales LEFT JOIN customers ON ...

    Use case: you want every order, even if the customer isn't in the
    customer table (e.g. guest checkouts). Unmatched rows get NaN for
    columns from the right table.

    Args:
        sales: Sales fact table (left).
        customers: Customer dimension (right).

    Returns:
        Joined DataFrame — all orders preserved.
    """
    print("\n=== Left Join ===")

    result = pd.merge(sales, customers, on="customer_id", how="left")

    print(f"Sales rows: {len(sales)}, After left join: {len(result)} (same — left is preserved)")

    # Rows with no customer match will have NaN in tier and signup_year
    unmatched = result[result["tier"].isnull()]
    print(f"Orders with no matching customer: {len(unmatched)}")
    print(unmatched[["order_id", "customer_id", "tier"]].head())

    return result


def join_on_different_key_names(sales: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Join when the key columns have different names in each table.

    Use left_on= and right_on= instead of on= when column names differ.

    Args:
        sales: Sales fact table.
        products: Product dimension table.

    Returns:
        Joined DataFrame with product cost attached.
    """
    print("\n=== Join with different key names ===")

    # Both tables have a column about the product, but both happen to be
    # named "product" here. This example shows the syntax for when they differ.
    # E.g. left has "product_name" and right has "item_name":
    # pd.merge(left, right, left_on="product_name", right_on="item_name")

    result = pd.merge(
        sales,
        products,
        left_on="product",  # column name in left table
        right_on="product",  # column name in right table (same here for demo)
        how="left",
    )

    # Compute margin: revenue - cost
    result["revenue"] = result["quantity"] * result["unit_price"]
    result["margin"] = result["revenue"] - (result["quantity"] * result["cost"])

    print(result[["order_id", "product", "revenue", "cost", "margin"]].head(5).round(2))
    return result


def demonstrate_suffixes(df: pd.DataFrame) -> None:
    """Show how to handle duplicate column names after a join.

    When both tables have a column with the same name (that isn't the key),
    pandas adds suffixes _x and _y by default. You can customise them.

    Args:
        df: Any DataFrame.
    """
    print("\n=== Handling duplicate column names (suffixes) ===")

    # Artificial example: join a table to itself with a renamed key
    left = df[["order_id", "customer_id", "product", "status"]].head(5)
    right = df[["order_id", "status"]].head(5)  # 'status' exists in both

    merged = pd.merge(left, right, on="order_id", suffixes=("_left", "_right"))
    print(merged[["order_id", "status_left", "status_right"]])

    # indicator=True adds a "_merge" column showing where each row came from:
    # "left_only", "right_only", or "both"
    diagnosed = pd.merge(
        left, right, on="order_id", how="outer", indicator=True, suffixes=("_l", "_r")
    )
    print("\nWith indicator column:")
    print(diagnosed[["order_id", "_merge"]].head())


if __name__ == "__main__":
    df = pd.read_csv("data/sales.csv")
    customers = build_customer_lookup()
    products = build_product_lookup()

    concat_rows(df)
    concat_columns(df)
    inner_join(df, customers)
    left_join(df, customers)
    join_on_different_key_names(df, products)
    demonstrate_suffixes(df)
