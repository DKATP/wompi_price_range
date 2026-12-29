"""Data loading and quality gates.

The run stops with a clear error instead of silently producing wrong output.
"""
import pandas as pd

from src import config


class DataValidationError(ValueError):
    """Raised when an input file does not meet the expected contract."""


def load_csv(path) -> pd.DataFrame:
    """Read a CSV file and fail early if it does not exist or is empty."""
    df = pd.read_csv(path)
    if df.empty:
        raise DataValidationError(f"The file {path} has no rows.")
    return df


def validate(df: pd.DataFrame, require_target: bool) -> pd.DataFrame:
    """Check the input schema and basic quality rules, and apply safe cleaning.

    Quality gates:
      - every expected column is present
      - uid has no nulls and no duplicates (it is the output key)
      - the target only contains known classes (training only)
    """
    expected = list(config.INPUT_COLS) + ([config.TARGET] if require_target else [])
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")

    if df[config.ID_COL].isna().any():
        raise DataValidationError("There are records without uid.")
    if df[config.ID_COL].duplicated().any():
        raise DataValidationError("There are duplicated uid values.")

    if require_target:
        unknown = set(df[config.TARGET].dropna()) - set(config.CLASS_ORDER)
        if unknown or df[config.TARGET].isna().any():
            raise DataValidationError(f"Invalid or missing target values: {unknown or 'nulls'}")

    df = df.copy()
    df[config.TEXT_COL] = df[config.TEXT_COL].fillna("")
    return df
