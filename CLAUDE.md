# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run all modules end-to-end
uv run python main.py

# Run a single module (from project root)
uv run python src/transforms/_01_basics.py
uv run python src/transforms/_04_aggregation.py

# Lint
uv run ruff check .

# Format
uv run ruff format .

# Add a dependency
uv add <package>
```

## Project Purpose

Learning project: pandas zero → data engineer level. One concept per module, executed sequentially by `main.py`. Each module is independently runnable.

## Architecture

```
data/sales.csv                  ← single raw dataset (30 orders, intentional nulls)
src/transforms/
  _01_basics.py                 ← DataFrame creation, CSV load, inspection
  _02_selection.py              ← loc, iloc, boolean indexing, query, isin
  _03_cleaning.py               ← nulls, dtypes, rename, dedup, replace
  _04_aggregation.py            ← groupby, agg, transform, pivot_table
  _05_joins.py                  ← concat, merge (inner/left/outer), suffixes
  _06_time_series.py            ← datetime parsing, .dt, resample, rolling, MoM
  _07_pipeline.py               ← method chaining, .pipe(), .assign(), full pipeline
main.py                         ← imports all modules, runs them in order
```

Module names use `_01_` prefix (not `01_`) because Python identifiers cannot start with a digit.

## Key Conventions

- All transform functions take a `pd.DataFrame` and return a `pd.DataFrame` — no mutation of inputs (`df = df.copy()` at start of each function).
- Every function has a Google-style docstring explaining the concept and data engineer relevance.
- Comments explain WHY, not what — especially for pandas gotchas (category dtype, axis=, loc vs iloc, pandas ≥3 partial string indexing).
- `data/sales.csv` has deliberate nulls in `customer_id` and `quantity`, and two cancelled rows, to make cleaning/filtering exercises non-trivial.

## Pandas Version Notes (3.0+)

- Partial string indexing on DataFrames with DatetimeIndex requires `.loc["2024-03"]`, not `df["2024-03"]`.
- `category` dtype: `.replace()` cannot introduce new category values — cast to `str` first, replace, then re-cast to `category`.
- Resample frequency aliases: `"ME"` (month-end), `"QE"` (quarter-end), `"YE"` (year-end) — the old `"M"`, `"Q"`, `"Y"` aliases are deprecated.
