import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data" / "walmart_sales.csv"

def infer_column_types(df: pd.DataFrame):
    numeric_cols = []
    categorical_cols = []
    datetime_cols = []

    for col in df.columns:
        series = df[col]
        # Skip if all null
        if series.isnull().all():
            categorical_cols.append(col)
            continue

        # ---- Step 1: numeric conversion ----
        numeric_attempt = pd.to_numeric(series, errors='coerce')

        # Proportion of non‑null that survived conversion (not NaN)
        valid_numeric_ratio = numeric_attempt.notna().sum() / series.notna().sum()

        if valid_numeric_ratio > 0.9:
            # It's effectively numeric – decide if low‑cardinality integer (categorical) or continuous
            if pd.api.types.is_integer_dtype(numeric_attempt) and numeric_attempt.nunique() < 50:
                categorical_cols.append(col)
                df[col] = numeric_attempt.astype('category')  # store as category

            else:
                numeric_cols.append(col)
                df[col] = numeric_attempt   # store as float/int

            continue

        # ---- Step 2: datetime conversion ----
        datetime_attempt = pd.to_datetime(series, errors='coerce')
        valid_datetime_ratio = datetime_attempt.notna().sum() / series.notna().sum()

        if valid_datetime_ratio > 0.9:
            datetime_cols.append(col)
            df[col] = datetime_attempt

            continue

        # ---- Step 3: categorical fallback ----
        categorical_cols.append(col)
        df[col] = series.astype('category') if series.dtype == 'object' else series

    return numeric_cols, categorical_cols, datetime_cols

def load_sales_data():
    """Loads CSV, infers column types, returns DataFrame and column lists."""
    df = pd.read_csv(DATA_PATH)
    numeric, categorical, datetime_cols = infer_column_types(df)
    return df, numeric, categorical, datetime_cols

# Global in-memory objects (loaded at startup)
sales_df, NUMERIC_COLS, CATEGORICAL_COLS, DATETIME_COLS = load_sales_data()

def load_sales_data():
    """Loads CSV, infers column types, returns DataFrame and column lists."""

    df = pd.read_csv(DATA_PATH)
    numeric, categorical, datetime = infer_column_types(df)

    return df, numeric, categorical, datetime

SALES_DF, NUMERIC_COLS, CATEGORICAL_COLS, DATETIME_COLS = load_sales_data()
