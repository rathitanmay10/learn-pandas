"""
Module 06 — Time Series & Dates
=================================
Concepts covered:
  - Parsing dates with pd.to_datetime()
  - Extracting date components (.dt accessor: year, month, day, weekday)
  - Sorting and filtering by date
  - Resampling — aggregate data by time period (monthly, weekly)
  - Rolling windows — moving averages, cumulative sums
  - Period-over-period comparison

Data engineer relevance:
  Almost every real dataset has a timestamp. DEs build daily/weekly/monthly
  rollups, detect trends, and compute moving KPIs constantly.
  The .dt accessor and resample() are essential tools.
"""

import pandas as pd


def parse_and_extract_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the order_date column and extract useful date components.

    Args:
        df: The sales DataFrame with order_date as a string.

    Returns:
        DataFrame with date components added as new columns.
    """
    print("\n=== Parsing and extracting date components ===")

    df = df.copy()

    # Convert string → datetime64 so we can use the .dt accessor
    df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d")

    # The .dt accessor unlocks date/time properties on a datetime Series
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.month
    df["month_name"] = df["order_date"].dt.month_name()  # "January", "February", ...
    df["day_of_week"] = df["order_date"].dt.day_name()  # "Monday", "Tuesday", ...
    df["quarter"] = df["order_date"].dt.quarter  # 1, 2, 3, or 4
    df["week_of_year"] = df["order_date"].dt.isocalendar().week.astype(int)

    print(df[["order_id", "order_date", "year", "month", "quarter", "day_of_week"]].head(6))
    return df


def filter_by_date(df: pd.DataFrame) -> None:
    """Filter rows within a date range.

    Args:
        df: The sales DataFrame with parsed order_date.
    """
    print("\n=== Filtering by date ===")

    # Method 1: Boolean comparison — works on datetime columns directly
    q1 = df[(df["order_date"] >= "2024-01-01") & (df["order_date"] <= "2024-03-31")]
    print(f"Q1 2024 orders: {len(q1)}")

    # Method 2: .query() with date strings
    feb = df.query("'2024-02-01' <= order_date <= '2024-02-29'")
    print(f"February 2024 orders: {len(feb)}")

    # Method 3: Set date as index, then use .loc with partial date string
    # In pandas ≥ 3.0, partial string indexing requires .loc[] on DataFrames
    # (direct [] only works on Series with DatetimeIndex in newer versions)
    df_indexed = df.set_index("order_date").sort_index()
    march = df_indexed.loc["2024-03"]  # .loc understands "YYYY-MM" as a month slice
    print(f"March 2024 orders (via index slicing): {len(march)}")


def resample_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample order data to monthly revenue totals.

    resample() is like groupby but for time periods. Requires a
    datetime index. Common frequency aliases:
      "D" = daily, "W" = weekly, "ME" = month-end, "QE" = quarter-end, "YE" = year-end

    Args:
        df: The sales DataFrame with parsed order_date.

    Returns:
        Monthly revenue summary DataFrame.
    """
    print("\n=== Monthly resample ===")

    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"]

    # Set datetime column as the index — required for resample()
    df_ts = df[df["status"] == "completed"].set_index("order_date").sort_index()

    # Resample to month-end frequency, sum revenue
    monthly = df_ts["revenue"].resample("ME").sum().round(2)
    monthly.index = monthly.index.strftime("%Y-%m")  # format index for readability

    print("Monthly revenue:")
    print(monthly)

    # Multiple aggregations via resample + agg
    monthly_summary = (
        df_ts.resample("ME")
        .agg(
            total_revenue=("revenue", "sum"),
            order_count=("order_id", "count"),
            avg_order_value=("revenue", "mean"),
        )
        .round(2)
    )
    monthly_summary.index = monthly_summary.index.strftime("%Y-%m")

    print("\nMonthly summary:")
    print(monthly_summary)

    return monthly_summary


def rolling_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling / moving statistics.

    A rolling window slides over the data and computes a statistic
    over the last N rows. Useful for smoothing noisy data and
    computing moving averages (a very common BI metric).

    Args:
        df: The sales DataFrame with parsed order_date.

    Returns:
        DataFrame with rolling stats added.
    """
    print("\n=== Rolling windows ===")

    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"]
    df_ts = df[df["status"] == "completed"].set_index("order_date").sort_index()

    # Daily revenue
    daily = df_ts["revenue"].resample("D").sum().fillna(0)

    # 7-day rolling average (moving average)
    # min_periods=1 prevents NaN for the first 6 days where window isn't full
    daily_df = daily.to_frame(name="daily_revenue")
    daily_df["rolling_7d_avg"] = (
        daily_df["daily_revenue"].rolling(window=7, min_periods=1).mean().round(2)
    )

    # Cumulative sum — total revenue to date
    daily_df["cumulative_revenue"] = daily_df["daily_revenue"].cumsum().round(2)

    print(daily_df[daily_df["daily_revenue"] > 0].head(10))
    return daily_df


def period_over_period(df: pd.DataFrame) -> pd.DataFrame:
    """Compute month-over-month revenue change.

    Args:
        df: The sales DataFrame with parsed order_date.

    Returns:
        Monthly revenue with MoM delta and growth %.
    """
    print("\n=== Month-over-month comparison ===")

    df = df.copy()
    df["revenue"] = df["quantity"] * df["unit_price"]
    df_ts = df[df["status"] == "completed"].set_index("order_date").sort_index()

    monthly = df_ts["revenue"].resample("ME").sum().round(2).to_frame(name="revenue")

    # .shift(1) shifts the Series down by 1 row — gives you previous month's value
    monthly["prev_month_revenue"] = monthly["revenue"].shift(1)

    # Month-over-month absolute change
    monthly["mom_delta"] = (monthly["revenue"] - monthly["prev_month_revenue"]).round(2)

    # Month-over-month growth rate
    monthly["mom_growth_pct"] = (
        (monthly["mom_delta"] / monthly["prev_month_revenue"]) * 100
    ).round(1)

    monthly.index = monthly.index.strftime("%Y-%m")
    print(monthly)
    return monthly


if __name__ == "__main__":
    df = pd.read_csv("data/sales.csv")

    df = parse_and_extract_dates(df)
    filter_by_date(df)
    resample_monthly(df)
    rolling_windows(df)
    period_over_period(df)
