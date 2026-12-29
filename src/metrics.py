"""Evaluation metrics, including an ordinal metric for ordered price ranges."""
import numpy as np

from src import config

RANK = {c: i for i, c in enumerate(config.CLASS_ORDER)}


def within_one(y_true, y_pred) -> float:
    """Share of predictions at most one price range away from the true one."""
    t = np.array([RANK[v] for v in y_true])
    p = np.array([RANK[v] for v in y_pred])
    return float(np.mean(np.abs(t - p) <= 1))
