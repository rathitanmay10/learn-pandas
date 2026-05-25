# learns-pandas

Pandas from zero to data engineer level — a structured, commented learning project.

Each module teaches one core concept with inline explanations, docstrings, and real-world data engineer context. Run modules individually to focus on a topic, or run everything at once.

## Setup

```bash
uv sync
uv run python main.py
```

## Modules

| Module | File | Concepts |
|--------|------|----------|
| 01 | `_01_basics.py` | DataFrame creation, CSV loading, shape/dtypes/describe, column selection |
| 02 | `_02_selection.py` | `.loc[]`, `.iloc[]`, boolean indexing, `.query()`, `.isin()` |
| 03 | `_03_cleaning.py` | Null detection/handling, dtype casting, rename, dedup, `.replace()` |
| 04 | `_04_aggregation.py` | `.groupby()`, `.agg()`, `.transform()`, `pivot_table`, `value_counts` |
| 05 | `_05_joins.py` | `pd.concat()`, `pd.merge()` (inner/left/outer), suffixes, indicator |
| 06 | `_06_time_series.py` | Date parsing, `.dt` accessor, `resample()`, rolling windows, MoM change |
| 07 | `_07_pipeline.py` | Method chaining, `.pipe()`, `.assign()`, full reusable pipeline |

## Running

```bash
# All modules
uv run python main.py

# Single module (from project root)
uv run python src/transforms/_04_aggregation.py

# Lint / format
uv run ruff check .
uv run ruff format .
```

## Dataset

`data/sales.csv` — 30 orders across 5 regions, 3 categories, Jan–May 2024.  
Intentional nulls in `customer_id` and `quantity`, two `cancelled` rows — realistic cleaning exercise.

## Learning Path

Read the source file for a module, run it, observe the output, then modify a function and re-run. Each function is isolated (takes a DataFrame, returns a DataFrame) so you can call any one independently from a Python REPL:

```python
import pandas as pd
from src.transforms._04_aggregation import multi_agg

df = pd.read_csv("data/sales.csv")
summary = multi_agg(df)
```
