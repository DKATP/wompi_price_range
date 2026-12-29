"""Train the model from the raw CSV and save the artifact to models/.

Usage:
    python -m src.train --data data/challenge_train.csv
"""
import argparse
from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config
from src.data import load_csv, validate
from src.metrics import within_one
from src.model import build_model


def main(data_path, model_path, metadata_path) -> None:
    df = validate(load_csv(data_path), require_target=True)
    X, y = df[config.FEATURE_COLS], df[config.TARGET]

    # Out-of-fold estimate of performance, saved next to the model for traceability.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    y_oof = cross_val_predict(build_model(), X, y, cv=cv)
    metrics = {
        "f1_macro": round(f1_score(y, y_oof, average="macro"), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y, y_oof), 4),
        "accuracy": round(accuracy_score(y, y_oof), 4),
        "within_one": round(within_one(y, y_oof), 4),
    }
    print("Cross-validated metrics:", metrics)

    model = build_model().fit(X, y)  # final fit on all available data
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_rows": len(df),
        "features": config.FEATURE_COLS,
        "classes": config.CLASS_ORDER,
        "params": config.MODEL_PARAMS,
        "cv_metrics": metrics,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the price range model.")
    parser.add_argument("--data", default=config.DATA_PATH, type=Path)
    parser.add_argument("--model", default=config.MODEL_PATH, type=Path)
    parser.add_argument("--metadata", default=config.METADATA_PATH, type=Path)
    args = parser.parse_args()
    main(args.data, args.model, args.metadata)
