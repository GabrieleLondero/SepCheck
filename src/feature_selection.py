"""
Clinical Feature Selection for Sepsis Prediction (PhysioNet 2019).

Ranks the 34 raw clinical features (vital signs + laboratory markers) by combining
normalized XGBoost gain importance and validation Permutation Importance using a
leakage-free patient-level train/validation split.
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ALL_CLINICAL_FEATURES, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, RANDOM_STATE, TARGET
from src.data_pipeline import clean_dataset, find_patient_files, limit_rows, load_patient_data


def _minmax_normalize(series: pd.Series) -> pd.Series:
    min_val, max_val = series.min(), series.max()
    if max_val == min_val:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_val) / (max_val - min_val)


def run_feature_selection(
    data_dir: str,
    output_path: str,
    max_patients: int,
    max_rows: int,
    top_n: int,
) -> pd.DataFrame:
    files = find_patient_files(data_dir)
    data = load_patient_data(
        files,
        required_features=ALL_CLINICAL_FEATURES,
        max_patients=max_patients,
        random_state=RANDOM_STATE,
    )
    data = clean_dataset(data, feature_cols=ALL_CLINICAL_FEATURES)
    data = limit_rows(data, max_rows=max_rows, random_state=RANDOM_STATE)

    # Patient-level stratified split (prevents leakage across hourly rows of the same patient)
    patient_target = data.groupby("PatientID")[TARGET].max().reset_index()
    train_ids, val_ids = train_test_split(
        patient_target["PatientID"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=patient_target[TARGET],
    )
    train_df = data[data["PatientID"].isin(set(train_ids))]
    val_df = data[data["PatientID"].isin(set(val_ids))]

    feature_cols = [
        c for c in ALL_CLINICAL_FEATURES
        if train_df[c].nunique(dropna=True) > 1
    ]

    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(train_df[feature_cols]), columns=feature_cols)
    X_val = pd.DataFrame(imputer.transform(val_df[feature_cols]), columns=feature_cols)
    y_train = train_df[TARGET].values
    y_val = val_df[TARGET].values

    positive = int(y_train.sum())
    negative = len(y_train) - positive
    scale_pos_weight = (negative / positive) if positive > 0 else 1.0

    print(f"Training XGBoost feature selector (scale_pos_weight={scale_pos_weight:.2f})...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    print(
        f"Validation ROC-AUC: {roc_auc_score(y_val, val_probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_val, val_probs):.4f}"
    )

    print("Computing permutation importance on validation set...")
    perm = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    result = pd.DataFrame({
        "Feature": feature_cols,
        "XGBoost_Importance": model.feature_importances_,
        "Permutation_Importance": perm.importances_mean,
        "Permutation_STD": perm.importances_std,
    })
    result["XGB_Normalized"] = _minmax_normalize(result["XGBoost_Importance"])
    result["Permutation_Normalized"] = _minmax_normalize(result["Permutation_Importance"])
    result["Combined_Score"] = 0.5 * result["XGB_Normalized"] + 0.5 * result["Permutation_Normalized"]
    result = result.sort_values("Combined_Score", ascending=False).reset_index(drop=True)

    print(f"\nTop {top_n} Clinical Features:")
    for rank, (_, row) in enumerate(result.head(top_n).iterrows(), start=1):
        print(f"  {rank:2d}. {row['Feature']:<20} Combined Score: {row['Combined_Score']:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"\nFeature ranking saved to {output_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank clinical features for sepsis prediction.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to PhysioNet training folder.")
    parser.add_argument(
        "--output",
        default=os.path.join(DEFAULT_OUTPUT_DIR, "clinical_feature_importance.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument("--max-patients", type=int, default=5000, help="Maximum patients to load.")
    parser.add_argument("--max-rows", type=int, default=300000, help="Maximum hourly rows to sample.")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top features to print.")
    args = parser.parse_args()

    run_feature_selection(
        data_dir=args.data_dir,
        output_path=args.output,
        max_patients=args.max_patients,
        max_rows=args.max_rows,
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
