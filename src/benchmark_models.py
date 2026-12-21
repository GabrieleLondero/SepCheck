"""
Multi-Model ICU Sepsis Early-Warning Benchmark & Diagnostic Pipeline.

Compares XGBoost, Logistic Regression, and Random Forest on temporal clinical features
using Youden's J threshold optimization, calibration metrics (Brier Score, ECE), and
pairwise DeLong statistical significance testing.
"""

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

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
from src.metrics import delong_roc_test, evaluate_predictions


def build_xgboost(y_train: pd.Series) -> XGBClassifier:
    positive = int(y_train.sum())
    negative = len(y_train) - positive
    scale_pos_weight = float(np.sqrt(negative / positive)) if positive > 0 else 1.0

    return XGBClassifier(
        n_estimators=3000,
        max_depth=4,
        learning_rate=0.015,
        subsample=0.8,
        colsample_bytree=0.7,
        colsample_bylevel=0.7,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.2,
        reg_lambda=1.5,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=100,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_logistic_regression() -> LogisticRegression:
    return LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )


def build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def train_and_benchmark(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train all three candidate models and compute ICU metrics + DeLong test."""
    medians, scaler = fit_preprocessor(train_df, fit_scaler=True)
    train_imp, X_train_scaled = apply_preprocessor(train_df, medians, scaler)
    test_imp, X_test_scaled = apply_preprocessor(test_df, medians, scaler)

    y_train = train_imp[TARGET].values
    y_test = test_imp[TARGET].values

    # Patient-level validation split for XGBoost early stopping
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE)
    fit_idx, es_idx = next(splitter.split(train_imp, y_train, groups=train_imp["PatientID"]))
    es_fit_df = train_imp.iloc[fit_idx]
    es_val_df = train_imp.iloc[es_idx]

    predictions: Dict[str, np.ndarray] = {}

    print("\n[1/3] Training XGBoost Classifier...")
    xgb_model = build_xgboost(es_fit_df[TARGET])
    xgb_model.fit(
        es_fit_df[FEATURES],
        es_fit_df[TARGET],
        eval_set=[(es_val_df[FEATURES], es_val_df[TARGET])],
        verbose=False,
    )
    predictions["XGBoost"] = xgb_model.predict_proba(test_imp[FEATURES])[:, 1]

    print("[2/3] Training Logistic Regression...")
    lr_model = build_logistic_regression()
    lr_model.fit(X_train_scaled, y_train)
    predictions["Logistic Regression"] = lr_model.predict_proba(X_test_scaled)[:, 1]

    print("[3/3] Training Random Forest Classifier...")
    rf_model = build_random_forest()
    rf_model.fit(train_imp[FEATURES], y_train)
    predictions["Random Forest"] = rf_model.predict_proba(test_imp[FEATURES])[:, 1]

    metrics_rows: List[Dict[str, Any]] = [
        evaluate_predictions(name, y_test, probs)
        for name, probs in predictions.items()
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    delong_df = pd.DataFrame(delong_roc_test(y_test, predictions))

    return metrics_df, delong_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ICU sepsis prediction models.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to PhysioNet training folder.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for output CSVs.")
    parser.add_argument("--max-patients", type=int, default=DEFAULT_MAX_PATIENTS)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    args = parser.parse_args()

    files = find_patient_files(args.data_dir)
    raw = load_patient_data(files, max_patients=args.max_patients)
    cleaned = clean_dataset(raw)
    engineered = engineer_temporal_features(cleaned)
    sampled = limit_rows(engineered, max_rows=args.max_rows)
    train_df, test_df = split_by_patient(sampled)

    metrics_df, delong_df = train_and_benchmark(train_df, test_df)

    print(f"\n{'=' * 72}\nMODEL COMPARISON SUMMARY (ICU Youden-Optimized)\n{'=' * 72}")
    print(metrics_df.to_string(index=False))

    print(f"\n{'=' * 72}\nPAIRWISE DELONG TEST RESULTS\n{'=' * 72}")
    print(delong_df.to_string(index=False))

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_path = os.path.join(args.output_dir, "model_comparison_icu_metrics.csv")
    delong_path = os.path.join(args.output_dir, "delong_test_icu_results.csv")
    metrics_df.to_csv(metrics_path, index=False)
    delong_df.to_csv(delong_path, index=False)
    print(f"\nBenchmark results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
