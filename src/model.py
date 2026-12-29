"""Model definition: preprocessing + classifier in a single pipeline."""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src import config
from src.features import build_preprocessor


def build_model() -> Pipeline:
    """Return the full, unfitted pipeline used in production."""
    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", HistGradientBoostingClassifier(random_state=config.RANDOM_STATE,
                                                 **config.MODEL_PARAMS)),
    ])
