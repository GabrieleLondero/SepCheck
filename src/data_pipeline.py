"""Data loading, cleaning, temporal feature engineering, and leakage-free preprocessing."""

import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.config import (
    DELTA_LAGS,
    DYNAMIC_FEATURES,
    FEATURES,
    NO_IMPUTE_SUFFIXES,
    RANDOM_STATE,
    RAW_FEATURES,
    ROLLING_WINDOWS,
    STATIC_FEATURES,
    TARGET,
)


def find_patient_files(data_dir: str) -> List[str]:
    """Recursively locate all PhysioNet 2019 patient .psv files."""
    pattern = os.path.join(data_dir, "**", "*.psv")
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(
            f"No .psv files found in '{data_dir}'. "
            "Pass --data-dir pointing to the PhysioNet 2019 training directory."
        )
    return files


def load_patient_data(
    files: List[str],
    required_features: Optional[List[str]] = None,
    max_patients: Optional[int] = None,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Load patient .psv files into a single DataFrame with PatientID and TimeIndex."""
    print(f"Found {len(files):,} patient files.")

    if max_patients is not None and len(files) > max_patients:
        rng = np.random.default_rng(random_state)
        files = rng.choice(files, size=max_patients, replace=False).tolist()

    print(f"Loading {len(files):,} patient files...")
    required = (required_features if required_features is not None else RAW_FEATURES) + [TARGET]
    frames: List[pd.DataFrame] = []

    for i, file_path in enumerate(files, start=1):
        try:
            df = pd.read_csv(file_path, sep="|")
            if not set(required).issubset(df.columns):
                continue
            df = df[required].copy()
            df["PatientID"] = os.path.splitext(os.path.basename(file_path))[0]
            df["TimeIndex"] = np.arange(len(df), dtype=np.int32)
            frames.append(df)
        except Exception as exc:
            print(f"Warning: could not read {file_path}: {exc}")

        if i % 2000 == 0 or i == len(files):
            print(f"  Processed {i:,}/{len(files):,} patients")

    if not frames:
        raise RuntimeError("No valid patient files were loaded.")

    data = pd.concat(frames, ignore_index=True)
    print(
        f"Loaded {len(data):,} hourly observations across "
        f"{data['PatientID'].nunique():,} patients."
    )
    return data


def clean_dataset(
    data: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Coerce numeric types, sanitize infinities, drop missing targets, and sort chronologically."""
    cols = feature_cols if feature_cols is not None else RAW_FEATURES
    df = data.copy()

    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df[df[TARGET].notna()].reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(np.int8)

    df = df.sort_values(["PatientID", "TimeIndex"], kind="mergesort").reset_index(drop=True)
    print(f"Cleaned rows: {len(df):,} | Sepsis prevalence: {df[TARGET].mean():.2%}")
    return df


def engineer_temporal_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create temporal ICU features per patient:
    - Missingness indicators
    - Forward-filled (carry-forward) values
    - Rolling mean (trend) and std (volatility) over 6h, 12h, 24h
    - Lagged differences (delta) over 6h and 24h
    """
    print("Engineering temporal clinical features (carry, rolling trends, volatility, deltas)...")
    grouped_id = data["PatientID"]
    new_cols = {}

    for col in DYNAMIC_FEATURES:
        raw = data[col]
        new_cols[f"{col}_missing"] = raw.isna().astype(np.int8)
        new_cols[f"{col}_carry"] = raw.groupby(grouped_id).ffill().astype(np.float32)

        for window in ROLLING_WINDOWS:
            rolling_obj = raw.groupby(grouped_id).rolling(window=window, min_periods=1)
            trend = rolling_obj.mean().reset_index(level=0, drop=True)
            volatility = rolling_obj.std().reset_index(level=0, drop=True).fillna(0.0)
            new_cols[f"{col}_trend{window}"] = trend.astype(np.float32)
            new_cols[f"{col}_volatility{window}"] = volatility.astype(np.float32)

        for lag in DELTA_LAGS:
            delta = raw.groupby(grouped_id).diff(periods=lag).fillna(0.0)
            new_cols[f"{col}_delta{lag}"] = delta.astype(np.float32)

    for col in STATIC_FEATURES:
        new_cols[f"{col}_missing"] = data[col].isna().astype(np.int8)

    engineered = pd.concat([data, pd.DataFrame(new_cols, index=data.index)], axis=1)
    return engineered


def limit_rows(
    data: pd.DataFrame,
    max_rows: Optional[int],
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Optionally subsample rows to cap memory/runtime."""
    if max_rows is None or len(data) <= max_rows:
        return data
    print(f"Sampling {max_rows:,} rows from {len(data):,} observations.")
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(len(data), size=max_rows, replace=False))
    return data.iloc[indices].reset_index(drop=True)


def split_by_patient(
    data: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a leakage-free patient-level train/test split."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(data, data[TARGET], groups=data["PatientID"]))

    train_df = data.iloc[train_idx].reset_index(drop=True)
    test_df = data.iloc[test_idx].reset_index(drop=True)

    print(
        f"Train: {train_df['PatientID'].nunique():,} patients "
        f"({len(train_df):,} rows, {train_df[TARGET].mean():.2%} sepsis) | "
        f"Test: {test_df['PatientID'].nunique():,} patients "
        f"({len(test_df):,} rows, {test_df[TARGET].mean():.2%} sepsis)"
    )
    return train_df, test_df


def fit_preprocessor(
    train_df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    fit_scaler: bool = True,
) -> Tuple[pd.Series, Optional[StandardScaler]]:
    """Fit median imputer (and optional StandardScaler) strictly on training data."""
    cols = feature_cols if feature_cols is not None else FEATURES
    impute_cols = [c for c in cols if not c.endswith(NO_IMPUTE_SUFFIXES)]
    medians = train_df[impute_cols].median()

    scaler: Optional[StandardScaler] = None
    if fit_scaler:
        temp = train_df[cols].copy()
        temp[medians.index] = temp[medians.index].fillna(medians)
        temp = temp.fillna(0.0)
        scaler = StandardScaler()
        scaler.fit(temp)

    return medians, scaler


def apply_preprocessor(
    df: pd.DataFrame,
    medians: pd.Series,
    scaler: Optional[StandardScaler] = None,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Optional[np.ndarray]]:
    """Apply training medians (and optional StandardScaler) to a DataFrame."""
    cols = feature_cols if feature_cols is not None else FEATURES
    df_imp = df.copy()
    df_imp[medians.index] = df_imp[medians.index].fillna(medians)
    df_imp[cols] = df_imp[cols].fillna(0.0)

    X_scaled = scaler.transform(df_imp[cols]) if scaler is not None else None
    return df_imp, X_scaled
