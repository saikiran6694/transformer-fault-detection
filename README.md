# Transformer Fault Prediction

A machine learning pipeline for predicting transformer faults using pre-collected
CSV measurement datasets. This project analyses multivariate time-series data from
power transformer monitoring logs and classifies operational states into four
categories: Normal, Thermal, Electrical, and Mechanical faults.

## Overview

This project processes five pre-collected CSV datasets covering a 10-month monitoring
period (June 2019 – April 2020) and builds predictive models to detect various types
of transformer faults. The system combines domain knowledge from electrical engineering
standards (IEC 60599, IEC 60076) with machine learning techniques to improve transformer
reliability and support maintenance planning decisions.

### Key Features

- **Pre-collected CSV Datasets**: Five measurement files from a transformer monitoring
  system, provided as project data
- **Comprehensive Data Pipeline**: Automated loading, merging, cleaning, and feature
  engineering across all five files
- **Domain-Driven Feature Engineering**: 11 engineered features based on IEC/IEEE
  electrical standards and transformer physics
- **Rule-Based Fault Labelling**: Automated labelling using IEC/IEEE published thresholds,
  no manual annotation required
- **Multi-Model Comparison**: Trains and evaluates five classifiers (Logistic Regression,
  Random Forest, Gradient Boosting, XGBoost, MLP)
- **Detailed Visualisations**: 11 exploratory data analysis (EDA) plots for dataset
  understanding and result interpretation
- **Production-Ready Inference Module**: Trained and serialised model for classifying
  new measurement rows

---

## Dataset

The project uses five pre-collected CSV files from a transformer monitoring system.
Each file contains measurements sampled at one-minute intervals. The files are not
live sensor feeds — they are historical measurement logs provided as static datasets
for this project.

| File | Description | Key Variables |
|------|-------------|---------------|
| **CurrentVoltage.csv** | Three-phase voltage and current measurements | VL1, VL2, VL3, IL1, IL2, IL3 |
| **Overview.csv** | Temperature and oil level readings | OTI (oil temp), WTI (winding temp), ATI (ambient temp), OLI (oil level) |
| **Power.csv** | Per-phase active, apparent, and reactive power | WL1, WL2, WL3, VAL1–L3, RVAL1–L3 |
| **PowerFactor.csv** | Power factor and harmonic distortion data | Avg\_PF, FRQ, THDV\_avg, THDI\_avg, MDIL |
| **TotalPower.csv** | Aggregated power and energy metrics | KWH, KW, KVA, KVAR, MPD |

**Monitoring period**: June 2019 – April 2020 (~10 months)
**Sampling rate**: 1-minute intervals
**Rows per file**: ~19,000–20,000 rows (files share overlapping timestamps)
**Merged master table**: 31,271 rows × 50 columns (outer join on timestamp)
**Active records after cleaning**: 31,260 rows (offline periods removed)

---

## Fault Classification

The system classifies each measurement row into one of four operating states using
rule-based thresholds derived from IEC 60076 and IEC 60599 standards. No ground-truth
fault labels were available in the original datasets — labels were generated
programmatically from published industry thresholds.

| Fault Class | Label | Detection Condition |
|-------------|-------|---------------------|
| **Normal** | 0 | No fault condition detected |
| **Thermal** | 1 | Oil temp > 80°C **or** winding-oil differential > 20°C |
| **Electrical** | 2 | Voltage imbalance > 3% **or** Voltage THD > 3% |
| **Mechanical** | 3 | Oil level < 50% **or** Current imbalance > 50% |

Thermal faults are checked first (highest priority) as they cause the fastest
insulation degradation. Each subsequent rule is only applied if the higher-priority
condition is not met.

**Resulting class distribution**:
- Normal: 11,878 rows (38.0%)
- Thermal: 48 rows (0.2%)
- Electrical: 338 rows (1.1%)
- Mechanical: 18,996 rows (60.8%)

---

## Pipeline Architecture

```
1. LOAD & MERGE
   └─ Load 5 CSV files and merge on minute-floor timestamp (outer join)

2. CLEANING
   ├─ Forward/backward fill for recording gaps (NaN values)
   ├─ Filter offline periods (rows where VL1 ≤ 50V removed)
   └─ IQR-based outlier clipping for anomalous readings

3. FEATURE ENGINEERING (11 calculated features)
   ├─ Thermal: temperature differential, thermal stress ratio
   ├─ Electrical: voltage imbalance %, current imbalance %
   ├─ Power Quality: THDV_avg, THDI_avg, load factor, total active kW,
   │                 total reactive kVAr
   └─ Temporal: hour of day, month

4. FAULT LABELLING
   └─ Rule-based assignment using IEC 60076 / IEC 60599 thresholds

5. EDA & VISUALISATION
   └─ 11 plots covering distributions, correlations, patterns, and trends

6. MODEL TRAINING
   ├─ 70/30 stratified train/test split
   ├─ Stratified K-Fold cross-validation (5 folds)
   ├─ Five classifiers with balanced class weights
   └─ Best model selected by weighted F1-score

7. EVALUATION
   ├─ Accuracy, Precision, Recall, F1-score (per class and weighted)
   ├─ Confusion matrix analysis
   └─ ROC-AUC curves for each fault class

8. INFERENCE
   └─ Production-ready prediction module on new measurement rows
```

---

## Project Structure

```
transformer_fault_prediction/
├── data/                        # Input CSV dataset files
│   ├── CurrentVoltage.csv
│   ├── Overview.csv
│   ├── Power.csv
│   ├── PowerFactor.csv
│   └── TotalPower.csv
├── models/                      # Trained models and artefacts
│   ├── real_best_model.pkl      # Best trained classifier
│   ├── real_scaler.pkl          # Fitted StandardScaler
│   ├── real_features.pkl        # Feature name list
│   ├── real_results.pkl         # Evaluation metrics and predictions
│   ├── real_X_test.npy          # Test feature matrix
│   └── real_y_test.npy          # Test labels
├── outputs/                     # Generated visualisations and results
├── data_pipeline.py             # Main ETL and ML pipeline
├── main.py                      # Entry point
├── pyproject.toml               # Project configuration
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## Getting Started

### Prerequisites

- Python 3.12+
- pip or uv package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd transformer_fault_prediction
   ```

2. **Install dependencies**
   ```bash
   # Using pip
   pip install -r requirements.txt

   # Or using uv (faster)
   uv sync
   ```

3. **Verify setup**
   ```bash
   # Using uv
   uv run python -c "import pandas; import xgboost; print('Dependencies OK')"

   # Using pip
   python -c "import pandas; import xgboost; print('Dependencies OK')"
   ```

### Running the Pipeline

Place the five CSV dataset files in the `data/` directory, then execute:

```bash
# Using uv
uv run python main.py

# Using pip
python main.py
```

This will:
1. Load and merge the five CSV files on a shared timestamp
2. Clean data through imputation, outlier clipping, and offline-period filtering
3. Engineer 11 domain-specific features
4. Assign fault labels using IEC/IEEE thresholds
5. Generate 11 EDA plots saved to the `outputs/` directory
6. Train five classifiers and select the best by cross-validation F1-score
7. Evaluate the best model and save all artefacts
8. Demonstrate inference on test rows

**Expected Duration**: 2–5 minutes depending on system hardware.

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | 2.4.3 | Numerical computing |
| pandas | 3.0.1 | Data manipulation and merging |
| scikit-learn | 1.8.0 | ML algorithms, metrics, and preprocessing |
| xgboost | 3.2.0 | Gradient boosting classifier |
| matplotlib | 3.10.8 | Static visualisations |
| seaborn | 0.13.2 | Statistical plots |
| imbalanced-learn | 0.14.1 | Handling imbalanced class distributions |
| joblib | 1.5.3 | Model serialisation |

---

## Models

Five classifiers are trained and compared:

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Linear baseline; multinomial with L2 regularisation |
| **Random Forest** | Ensemble of 300 decision trees; majority vote prediction |
| **Gradient Boosting** | Sequential ensemble; each tree corrects prior errors |
| **XGBoost** | Regularised gradient boosting with tree complexity penalty |
| **MLP (Neural Network)** | Feed-forward network: 25 → 128 → 64 → 32 → 4 outputs |

The best model is selected by cross-validation weighted F1-score and saved to
`models/real_best_model.pkl` for inference use.

---

## Performance Metrics

Evaluation is carried out on the held-out test set (30% of data) and reported as:

- **Accuracy**: Overall proportion of correctly classified rows
- **Precision / Recall**: Per-fault-class detection quality
- **Weighted F1-Score**: Harmonic mean of precision and recall, weighted by class size
- **Macro AUC-ROC**: Area under the ROC curve averaged across all four classes
- **Confusion Matrix**: Full breakdown of predictions vs. true labels per class

---

## Feature Engineering Details

All 11 engineered features are calculated from the raw measurement columns. No external
data sources are used.

### Thermal Features
| Feature | Description |
|---------|-------------|
| `temp_differential` | Winding temperature minus oil temperature; indicates hot-spot formation |
| `thermal_stress` | Oil temperature divided by ambient temperature; relative thermal loading |

### Electrical Features
| Feature | Description |
|---------|-------------|
| `voltage_imbalance_pct` | Coefficient of variation across VL1, VL2, VL3 (%) |
| `current_imbalance_pct` | Coefficient of variation across IL1, IL2, IL3 (%) |
| `THDV_avg` | Average voltage total harmonic distortion across phases |
| `THDI_avg` | Average current total harmonic distortion across phases |

### Power Quality Features
| Feature | Description |
|---------|-------------|
| `total_active_kw` | Sum of active power across all phases (kW) |
| `total_reactive_kvar` | Sum of reactive power across all phases (kVAr) |
| `load_factor` | Ratio of active power to apparent power |

### Temporal Features
| Feature | Description |
|---------|-------------|
| `hour` | Hour of day (0–23); captures daily load patterns |
| `month` | Month of year (1–12); captures seasonal loading effects |

---

## Model Artefacts

After running the pipeline, the following files are saved to `models/`:

| File | Contents |
|------|----------|
| `real_best_model.pkl` | Trained best classifier (serialised with joblib) |
| `real_scaler.pkl` | Fitted StandardScaler for feature normalisation |
| `real_features.pkl` | Ordered list of feature names used during training |
| `real_X_test.npy` | Test feature matrix (for reproducibility) |
| `real_y_test.npy` | Test labels (for reproducibility) |
| `real_results.pkl` | Full evaluation metrics and prediction arrays |

### Loading the Model for Inference

```python
import joblib
import numpy as np

# Load artefacts
model    = joblib.load('models/real_best_model.pkl')
scaler   = joblib.load('models/real_scaler.pkl')
features = joblib.load('models/real_features.pkl')

# Scale and predict on new measurement rows
X_new_scaled  = scaler.transform(X_new[features])
predictions   = model.predict(X_new_scaled)
probabilities = model.predict_proba(X_new_scaled)
```

---

## Limitations

- **Rule-based labels**: Fault labels are derived from published thresholds, not
  confirmed operator fault records. Hard boundaries may introduce label noise near
  class margins.
- **Single dataset source**: All data comes from one monitoring system. The trained
  model may require retraining before being applied to different transformer units
  or monitoring setups.
- **No temporal modelling**: Each row is treated as an independent sample. Gradual
  fault development over time is not modelled; a sequential approach (LSTM, TCN)
  could improve early detection.

---

## Version Information

| Item | Detail |
|------|--------|
| Version | 0.1.0 |
| Last Updated | April 2026 |
| Python | 3.12+ |
| Course | COMP 6915 – Introduction to Machine Learning |
| Institution | Memorial University of Newfoundland |