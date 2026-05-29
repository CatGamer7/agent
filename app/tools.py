import pandas as pd
from langchain.tools import tool
from app.dataloader import SALES_DF, NUMERIC_COLS, CATEGORICAL_COLS, DATETIME_COLS
import json


# Helper: compute a single metric on a Series (shared by tools)
def _compute_metric(series: pd.Series, metric: str, is_numeric: bool) -> str:
    """Internal: compute a metric on a pandas Series."""
    if is_numeric:
        if metric == 'min':
            return f"{series.min():.2f}"
        
        elif metric == 'q1':
            return f"{series.quantile(0.25):.2f}"
        
        elif metric == 'median':
            return f"{series.median():.2f}"
        
        elif metric == 'q3':
            return f"{series.quantile(0.75):.2f}"
        
        elif metric == 'max':
            return f"{series.max():.2f}"
        
        elif metric == 'mean':
            return f"{series.mean():.2f}"
        
        elif metric in ('std', 'stdev'):
            return f"{series.std():.2f}"
        
        else:
            return f"Unsupported numeric metric: {metric}. Use min, q1, median, q3, max, mean, std."
        
    else:  # categorical
        if metric == 'mode':
            mode_val = series.mode()
            if len(mode_val) == 0:
                return "No mode found."
            
            return f"Mode: {', '.join(mode_val.astype(str))}"
        
        else:
            return f"Categorical columns only support 'mode'. Got '{metric}'."


def describe_dataset_core() -> str:
    return (f"Shape: {SALES_DF.shape}\n"
            f"Numeric columns: {NUMERIC_COLS}\n"
            f"Categorical columns: {CATEGORICAL_COLS}\n"
            f"Datetime columns: {DATETIME_COLS}")

def calculate_metric_core(column: str, metric: str) -> str:

    if column not in SALES_DF.columns:
        return f"Error: Column '{column}' not found. Available: {list(SALES_DF.columns)}"
    
    is_numeric = column in NUMERIC_COLS
    is_categorical = column in CATEGORICAL_COLS

    if not is_numeric and not is_categorical:
        return f"Error: Column '{column}' is datetime or other type. Only numeric or categorical columns are supported."
    
    series = SALES_DF[column].dropna()

    if series.empty:
        return f"Column '{column}' has no valid data."
    
    return _compute_metric(series, metric, is_numeric)

def find_top_n_core(numeric_column: str, n: int) -> str:
    
    if numeric_column not in NUMERIC_COLS:
        return f"Error: '{numeric_column}' is not a numeric column. Numeric columns: {NUMERIC_COLS}"
    
    if n <= 0:
        return "n must be a positive integer."
    
    top_df = SALES_DF.nlargest(n, numeric_column)

    if top_df.empty:
        return "No data available."
    
    return f"Top {n} rows by {numeric_column}:\n{top_df.to_string(index=False)}"

def calculate_metric_by_group_core(metric: str, numeric_column: str, group_column: str) -> str:
    
    if numeric_column not in NUMERIC_COLS:
        return f"Error: '{numeric_column}' is not numeric. Numeric columns: {NUMERIC_COLS}"
    
    if group_column not in CATEGORICAL_COLS:
        return f"Error: Group column '{group_column}' is not categorical."
    
    grouped = SALES_DF.groupby(group_column, observed=False)[numeric_column]
    metric_map = {
        'min': 'min', 'q1': lambda x: x.quantile(0.25),
        'median': 'median', 'q3': lambda x: x.quantile(0.75),
        'max': 'max', 'mean': 'mean', 'std': 'std', 'stdev': 'std'
    }

    if metric not in metric_map:
        return f"Unsupported metric for grouping: {metric}. Use min, q1, median, q3, max, mean, std."
    
    agg_func = metric_map[metric]
    result = grouped.agg(agg_func).reset_index()
    result.columns = [group_column, f"{metric}_{numeric_column}"]

    return f"Grouped by '{group_column}':\n{result.to_string(index=False)}"

def _parse_json_input(raw_input: str, required_keys: list) -> dict:
    """
    Utility to parse a JSON string and extract arguments.
    Returns a dict of parsed arguments. Raises ValueError if parsing fails.
    """
    try:
        data = json.loads(raw_input)

    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON: {raw_input}")
    
    missing = [k for k in required_keys if k not in data]

    if missing:
        raise ValueError(f"Missing required keys: {missing} in {data}")
    
    return data

@tool
def describe_dataset(raw_input: str = "") -> str:
    """
    Returns column names, data types, basic shape, and column category lists.
    Use this tool when you need to find out what data you have access to.
    Expects an empty JSON object: '{}' or no input.
    """
    
    if raw_input and raw_input.strip():
        try:
            _parse_json_input(raw_input, [])

        except ValueError:
            pass  # ignore malformed input for this tool

    return describe_dataset_core()

@tool
def calculate_metric(raw_input: str) -> str:
    """
    Calculates a metric for a single column.
    Input must be a JSON string: '{"column": "Example column", "metric": "Some metric"}'
    """

    try:
        data = _parse_json_input(raw_input, ["column", "metric"])
        column = data["column"]
        metric = data["metric"]

    except ValueError as e:
        return f"Error parsing input: {e}. Expected JSON with 'column' and 'metric'."
    
    return calculate_metric_core(column, metric)

@tool
def find_top_n(raw_input: str) -> str:
    """
    Returns top n rows (containing all columns) by a numeric column.
    Input must be a JSON string: '{"numeric_column": "Example column", "n": Some int}'
    """
    try:
        data = _parse_json_input(raw_input, ["numeric_column", "n"])
        numeric_column = data["numeric_column"]
        n = int(data["n"])

    except ValueError as e:
        return f"Error parsing input: {e}. Expected JSON with 'numeric_column' and 'n'."
    
    return find_top_n_core(numeric_column, n)

@tool
def calculate_metric_by_group(raw_input: str) -> str:
    """
    Groups data and computes a metric.
    Input must be a JSON string: '{"metric": "Example metric", "numeric_column": "Example column 1", "group_column": "Example column 2"}'
    """
    try:
        data = _parse_json_input(raw_input, ["metric", "numeric_column", "group_column"])
        metric = data["metric"]
        numeric_column = data["numeric_column"]
        group_column = data["group_column"]

    except ValueError as e:
        return f"Error parsing input: {e}. Expected JSON with 'metric', 'numeric_column', 'group_column'."
    
    return calculate_metric_by_group_core(metric, numeric_column, group_column)
