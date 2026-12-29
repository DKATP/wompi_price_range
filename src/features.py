"""Feature preprocessing. The same object is used in training and inference."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns, log-transform skewed ones and one-hot encode categoricals.

    - log1p compresses extreme lot sizes without dropping rows.
    - Rare categories (< 10 rows) are grouped; unseen categories at inference are ignored.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), config.NUM_COLS),
        ("log", Pipeline([("log", FunctionTransformer(np.log1p)),
                          ("scale", StandardScaler())]), config.LOG_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                              sparse_output=False), config.CAT_COLS),
    ])
