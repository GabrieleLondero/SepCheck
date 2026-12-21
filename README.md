# SepCheck — Real-Time ICU Sepsis Early-Warning System

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Feature%20Selection-189AB4)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**SepCheck** is a real-time clinical decision-support prototype designed to monitor ICU patients' vital signs and laboratory markers, detect early physiological deterioration, and alert clinicians before septic shock develops.

Developed for the **ELEVATE Summer School 2026 — Prodigys Health Challenge (Track C: Smart Triage)** by **Francesca, Gabriele, Francesco, Aryan, and Yaren**.

---

## Why SepCheck?

Sepsis is a life-threatening, dysfunctional host response to infection whose early symptoms often mimic flu, a common cold, or dehydration. Every single hour of delayed antimicrobial therapy reduces patient survival by approximately **7.5%** ([Kumar et al., *Critical Care Medicine*](https://pubmed.ncbi.nlm.nih.gov/16625125/)).

SepCheck bridges scattered bedside monitor streams and Laboratory Information System (LIS) updates into a single **human-in-the-loop** risk prioritization workflow:
- Continuously scores hourly ICU observations using temporal vital-sign and lab dynamics.
- Minimizes ICU alarm fatigue through **Youden's J** operating-threshold optimization.
- Surfaces real-time risk scores, 6-hour escalation trends, and abnormal physiological flags in a lightweight clinician dashboard.

---

## Repository Structure

```text
SepCheck/
├── src/
│   ├── config.py              # Clinical feature lists, rolling windows, and shared defaults
│   ├── data_pipeline.py       # PhysioNet .psv loader, temporal feature engineering, patient-level split
│   ├── metrics.py             # ECE calibration, Youden's J thresholding, pairwise DeLong ROC test
│   ├── inspect_dataset.py     # CLI utility to inspect PhysioNet 2019 patient records
│   ├── feature_selection.py   # Clinical feature ranking (XGBoost gain + Permutation Importance)
│   ├── benchmark_models.py    # 3-model ICU benchmark (XGBoost, Logistic Regression, Random Forest)
│   └── train_model.py         # Final Random Forest training, evaluation, and model export
├── dashboard/
│   └── index.html             # Standalone interactive ICU Sepsis Dashboard (simulated demo data)
├── results/
│   ├── clinical_feature_importance.csv
│   ├── model_comparison_icu_metrics.csv
│   ├── delong_test_icu_results.csv
│   ├── model_comparison_metrics.csv
│   └── delong_test_results.csv
├── docs/
│   └── Elevate_Summer_School_SepCheck_Presentation.pdf
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Methodology & ML Pipeline

### 1. Dataset
Trained and evaluated on the **[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/)** dataset:
- **~40,336 ICU patients** across two hospital cohorts (`training_setA` and `training_setB`)
- **>1.5 million hourly observations** with 34 clinical variables (vital signs, blood gas, and laboratory tests)
- Strict **patient-level splitting** (`GroupShuffleSplit` / stratified patient IDs) to prevent temporal data leakage across hourly rows of the same patient.

### 2. Clinical Feature Selection (`src/feature_selection.py`)
A preliminary XGBoost model ranks all 34 raw clinical markers by combining normalized **XGBoost gain importance** and **validation Permutation Importance** (`0.5 * XGB_norm + 0.5 * Perm_norm`), excluding administrative identifiers (`ICULOS`, `HospAdmTime`, `Unit1`, `Unit2`).

Top ranked clinical signals (`results/clinical_feature_importance.csv`):
`HR`, `EtCO2`, `FiO2`, `SBP`, `Temp`, `Resp`, `Lactate`, `MAP`, `DBP`, `O2Sat`, `PaCO2`, `pH`, `Platelets`, `BaseExcess`.

### 3. Temporal Feature Engineering (`src/data_pipeline.py`)
From 22 selected dynamic clinical markers (vital signs, oxygenation/blood gas, and key lab panels) plus `Age`, the pipeline builds **244 temporal features** per patient:
- **Missingness indicators** (`*_missing`) — capturing informative clinical ordering patterns
- **Carry-forward values** (`*_carry`) — per-patient forward-fill of intermittent lab/vital measurements
- **Rolling trends & volatility** (`*_trend{6,12,24}`, `*_volatility{6,12,24}`) — 6h, 12h, and 24h moving averages and standard deviations
- **Lagged deltas** (`*_delta{6,24}`) — 6h and 24h physiological changes

### 4. Model Comparison & Statistical Validation (`src/benchmark_models.py`)
Three model families were benchmarked on the same patient-level holdout split with **Youden's J** threshold optimization (`Sensitivity + Specificity - 1`) to balance early detection against ICU false alarms:

#### ICU-Optimized Model Comparison (`results/model_comparison_icu_metrics.csv`)

| Model | ROC-AUC | Avg Precision | Brier Score | ECE | Youden Threshold | Precision | Recall | Youden J | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.7663** | **0.0648** | 0.1031 | 0.2843 | 0.3472 | **0.0419** | 0.6595 | **0.3907** | **26,113** | 590 |
| Logistic Regression | 0.7440 | 0.0524 | 0.1951 | 0.3863 | 0.4713 | 0.0385 | 0.6821 | 0.3781 | 29,532 | 551 |
| XGBoost | 0.6792 | 0.0466 | 0.0760 | 0.2142 | 0.2764 | 0.0333 | 0.5661 | 0.2730 | 28,473 | 752 |

#### Pairwise DeLong ROC-AUC Significance Test (`results/delong_test_icu_results.csv`)

| Comparison | AUC 1 | AUC 2 | AUC Diff | Z-score | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost vs Logistic Regression | 0.6792 | 0.7440 | -0.0648 | -9.5557 | `< 0.0001` |
| XGBoost vs Random Forest | 0.6792 | 0.7663 | -0.0871 | -14.2653 | `< 0.0001` |
| Logistic Regression vs Random Forest | 0.7440 | 0.7663 | -0.0223 | -4.2585 | `2.06e-05` |

**Random Forest** achieved the highest ROC-AUC (`0.7663`), Average Precision (`0.0648`), and Youden's J (`0.3907`), outperforming both Logistic Regression (`p = 2.06e-05`) and XGBoost (`p < 0.0001`) with the fewest false alarms (`26,113`).

---

## Interactive ICU Dashboard

Open [`dashboard/index.html`](dashboard/index.html) directly in any browser to explore the SepCheck clinician UI prototype:
- Risk-ordered ICU patient queue with case complexity indicators
- Live risk gauge against the ICU-calibrated **35% Youden threshold**
- 6-hour risk escalation sparkline and automated alert banner
- Live bedside vital-sign telemetry with abnormal parameter callouts

---

## Getting Started

### 1. Install dependencies
```bash
git clone https://github.com/GabrieleLondero/SepCheck.git
cd SepCheck
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the dataset
Download the **PhysioNet/CinC Challenge 2019** training sets (`training_setA` and `training_setB`) from [physionet.org/content/challenge-2019/1.0.0/](https://physionet.org/content/challenge-2019/1.0.0/) and place them under `data/raw/` (or pass any custom directory via `--data-dir` / `SEPCHECK_DATA_DIR`).

### 3. Run the pipeline
```bash
# Inspect sample patient .psv files
python -m src.inspect_dataset --data-dir /path/to/challenge-2019/training

# Rank the 34 clinical features
python -m src.feature_selection --data-dir /path/to/challenge-2019/training

# Run the 3-model ICU benchmark + DeLong statistical test
python -m src.benchmark_models --data-dir /path/to/challenge-2019/training

# Train & evaluate the final Random Forest model (and export .joblib + metadata)
python -m src.train_model --data-dir /path/to/challenge-2019/training --save-model
```

---

## Regulatory & Privacy-by-Design Framework

As outlined in [`docs/Elevate_Summer_School_SepCheck_Presentation.pdf`](docs/Elevate_Summer_School_SepCheck_Presentation.pdf), SepCheck is designed around European clinical AI principles:
- **GDPR (Art. 9):** On-premise inference with minimized, pseudonymized clinical telemetry.
- **EU MDR (2017/745):** Non-autonomous Clinical Decision Support (CDS) — prioritizes risk without diagnosing or prescribing.
- **EU AI Act (Art. 14):** Built-in human oversight allowing clinicians to inspect, confirm, or dismiss every alert.

> **Disclaimer:** SepCheck is a research and educational prototype developed during the ELEVATE Summer School 2026. It is **not** a certified medical device and must not be used for clinical diagnosis or patient care.

---

## License

This project is licensed under the [MIT License](LICENSE).
