"""
Final SepCheck Random Forest Training & ICU Evaluation Pipeline.

Trains the selected Random Forest classifier on engineered temporal ICU features,
evaluates discrimination and calibration with Youden's J thresholding, and optionally
exports the trained model bundle and metadata.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_MAX_PATIENTS,
    DEFAULT_MAX_ROWS,
    DEFAULT_OUTPUT_DIR,
    FEATURES,
    RANDOM_STATE,
    TARGET,
)
from src.data_pipeline import (
    apply_preprocessor,
    clean_dataset,
    engineer_temporal_features,
    find_patient_files,
    fit_preprocessor,
    limit_rows,
    load_patient_data,
    split_by_patient,
)
from src.metrics import evaluate_predictions


def build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[RandomForestClassifier, pd.Series, Dict[str, Any]]:
    """Fit preprocessor and Random Forest on training patients, evaluate on test patients."""
    medians, _ = fit_preprocessor(train_df, fit_scaler=False)
    train_imp, _ = apply_preprocessor(train_df, medians, scaler=None)
    test_imp, _ = apply_preprocessor(test_df, medians, scaler=None)

    y_train = train_imp[TARGET].values
    y_test = test_imp[TARGET].values

    print("\nTraining Random Forest Classifier (ICU Youden-Optimized)...")
    model = build_random_forest()
    model.fit(train_imp[FEATURES], y_train)
    probs = model.predict_proba(test_imp[FEATURES])[:, 1]

    metrics = evaluate_predictions("Random Forest", y_test, probs)
    return model, medians, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the final SepCheck Random Forest model.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to PhysioNet training folder.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for evaluation outputs.")
    parser.add_argument("--max-patients", type=int, default=DEFAULT_MAX_PATIENTS)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Save trained model (.joblib) and metadata (.json) to --output-dir.",
    )
    args = parser.parse_args()

    files = find_patient_files(args.data_dir)
    raw = load_patient_data(files, max_patients=args.max_patients)
    cleaned = clean_dataset(raw)
    engineered = engineer_temporal_features(cleaned)
    sampled = limit_rows(engineered, max_rows=args.max_rows)
    train_df, test_df = split_by_patient(sampled)

    model, medians, metrics = train_and_evaluate(train_df, test_df)
    metrics_df = pd.DataFrame([metrics])

    print(f"\n{'=' * 72}\nRANDOM FOREST EVALUATION SUMMARY (ICU Optimized)\n{'=' * 72}")
    print(metrics_df.to_string(index=False))

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_path = os.path.join(args.output_dir, "random_forest_icu_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to {metrics_path}")

    if args.save_model:
        model_path = os.path.join(args.output_dir, "sepcheck_rf_model.joblib")
        meta_path = os.path.join(args.output_dir, "sepcheck_rf_metadata.json")
        joblib.dump(model, model_path)
        metadata = {
            "model": "RandomForestClassifier",
            "features": FEATURES,
            "metrics": metrics,
            "medians": {k: float(v) for k, v in medians.items()},
        }
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)
        print(f"Model saved to {model_path}")
        print(f"Metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
