"""Shared configuration and clinical feature definitions for SepCheck."""

import os
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default dataset directory (override via --data-dir or SEPCHECK_DATA_DIR)
DEFAULT_DATA_DIR = os.environ.get(
    "SEPCHECK_DATA_DIR",
    str(PROJECT_ROOT / "data" / "raw"),
)
DEFAULT_OUTPUT_DIR = str(PROJECT_ROOT / "results")

# Sampling & reproducibility defaults
DEFAULT_MAX_PATIENTS = 40000
DEFAULT_MAX_ROWS = 500000
RANDOM_STATE = 42

# Temporal feature engineering windows (hours)
ROLLING_WINDOWS: List[int] = [6, 12, 24]
DELTA_LAGS: List[int] = [6, 24]

TARGET = "SepsisLabel"

# Full 34 clinical variables available in PhysioNet 2019 (used for feature selection)
ALL_CLINICAL_FEATURES: List[str] = [
    # Vital signs
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    # Laboratory values & blood gas
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
    "Creatinine", "Bilirubin_direct", "Glucose", "Lactate",
    "Magnesium", "Phosphate", "Potassium", "Bilirubin_total",
    "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets",
]

# Selected features used by the ICU prediction models (22 dynamic + 1 static)
STATIC_FEATURES: List[str] = ["Age"]

DYNAMIC_FEATURES: List[str] = [
    # Vital signs
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    # Oxygenation / blood gas
    "FiO2", "PaCO2", "pH", "SaO2", "Potassium",
    # Core & extended laboratory markers
    "Lactate", "BaseExcess", "HCO3",
    "Creatinine", "Glucose", "Bilirubin_total", "WBC", "Hgb", "Platelets",
]

RAW_FEATURES: List[str] = DYNAMIC_FEATURES + STATIC_FEATURES

# Suffixes whose NaN values are already 0-filled during engineering (skip median imputation)
NO_IMPUTE_SUFFIXES: Tuple[str, ...] = ("_missing", "_delta", "_volatility")


def build_feature_list() -> List[str]:
    """Generate the ordered list of engineered model features."""
    features: List[str] = []
    for col in DYNAMIC_FEATURES:
        features.extend([col, f"{col}_missing", f"{col}_carry"])
        features.extend(f"{col}_trend{w}" for w in ROLLING_WINDOWS)
        features.extend(f"{col}_volatility{w}" for w in ROLLING_WINDOWS)
        features.extend(f"{col}_delta{lag}" for lag in DELTA_LAGS)
    for col in STATIC_FEATURES:
        features.extend([col, f"{col}_missing"])
    return features


FEATURES: List[str] = build_feature_list()
