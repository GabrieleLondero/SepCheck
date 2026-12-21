"""CLI utility to inspect PhysioNet 2019 patient .psv files."""

import argparse
from pathlib import Path
import sys

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_DATA_DIR, TARGET
from src.data_pipeline import find_patient_files


def inspect_patient(file_path: str, n_rows: int) -> None:
    """Print shape, preview rows, missingness, data types, and label counts for one patient."""
    print(f"\n{'=' * 72}\nFILE: {file_path}\n{'=' * 72}")
    df = pd.read_csv(file_path, sep="|")

    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")
    print(f"Columns: {list(df.columns)}")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 20)

    print(f"\n--- First {n_rows} Rows ---")
    print(df.head(n_rows).to_string(index=False))

    missing = df.isna().sum().sort_values(ascending=False)
    missing_table = pd.DataFrame({
        "Missing": missing,
        "Missing_%": (missing / len(df) * 100).round(2),
    })
    print("\n--- Missing Values (Top 10) ---")
    print(missing_table.head(10).to_string())

    if TARGET in df.columns:
        print(f"\n--- {TARGET} Distribution ---")
        print(df[TARGET].value_counts().sort_index().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect PhysioNet 2019 sepsis .psv files.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to PhysioNet training folder.")
    parser.add_argument("--n-patients", type=int, default=3, help="Number of patients to inspect per set.")
    parser.add_argument("--n-rows", type=int, default=10, help="Number of hourly rows to display.")
    args = parser.parse_args()

    files = find_patient_files(args.data_dir)
    training_a = [f for f in files if "training_setA" in f]
    training_b = [f for f in files if "training_setB" in f]

    print(f"Total .psv files found: {len(files):,}")
    print(f"  Training Set A: {len(training_a):,} patients")
    print(f"  Training Set B: {len(training_b):,} patients")

    for label, subset in [("TRAINING SET A", training_a), ("TRAINING SET B", training_b)]:
        if not subset:
            continue
        print(f"\n{'#' * 72}\n# {label}\n{'#' * 72}")
        for file_path in subset[: args.n_patients]:
            inspect_patient(file_path, args.n_rows)


if __name__ == "__main__":
    main()
