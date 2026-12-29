"""Generate predictions for a raw CSV (same schema as challenge_train.csv, without priceRange).

Usage:
    python -m src.predict --input path/to/input.csv --output path/to/predictions.csv
"""
import argparse
from pathlib import Path

import joblib

from src import config
from src.data import load_csv, validate


def main(input_path: Path, output_path: Path, model_path: Path) -> None:
    df = validate(load_csv(input_path), require_target=False)
    model = joblib.load(model_path)

    out = df[[config.ID_COL]].copy()
    out[config.TARGET] = model.predict(df[config.FEATURE_COLS])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"{len(out)} predictions written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict price ranges for a CSV file.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=config.MODEL_PATH, type=Path)
    args = parser.parse_args()
    main(args.input, args.output, args.model)
