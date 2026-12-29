"""Central configuration: paths, columns and model hyperparameters.

A change in system behavior (a new column, a different hyperparameter, another
model path) should only require editing this file.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "challenge_train.csv"
MODEL_PATH = ROOT_DIR / "models" / "price_range_model.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"

RANDOM_STATE = 42

TARGET = "priceRange"
ID_COL = "uid"

NUM_COLS = [
    "latitude", "longitude", "garageSpaces", "yearBuilt",
    "numOfPatioAndPorchFeatures", "avgSchoolRating",
    "MedianStudentsPerTeacher", "numOfBathrooms", "numOfBedrooms",
]
LOG_COLS = ["lotSizeSqFt"]
CAT_COLS = ["city", "homeType", "hasSpa"]
# Not used by the final model (see notebook, section 6.2), kept for schema validation.
TEXT_COL = "description"

FEATURE_COLS = NUM_COLS + LOG_COLS + CAT_COLS
INPUT_COLS = [ID_COL, TEXT_COL] + FEATURE_COLS  # expected schema of an inference file

CLASS_ORDER = ["0-250000", "250000-350000", "350000-450000", "450000-650000", "650000+"]

# Selected in the notebook (section 6.4) with RandomizedSearchCV, metric: F1 macro.
MODEL_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 500,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
}
