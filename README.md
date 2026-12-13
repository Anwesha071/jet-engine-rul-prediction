# AeroVision Analytics — Jet Engine Health Monitoring & RUL Estimation

An end-to-end machine learning and predictive maintenance application for turbofan jet engine prognostics using the **NASA C-MAPSS (FD001)** dataset. Built with **XGBoost** and **Streamlit**, AeroVision estimates Remaining Useful Life (RUL) from engine telemetry, tracks sensor degradation trends, and triages fleet maintenance risk.

- **Live Dashboard:** [Launch AeroVision Analytics](https://your-app-name.streamlit.app) *(Replace with your deployed Streamlit Cloud URL)*

---

## Key Highlights & Model Performance

- **Temporal Feature Engineering (22 Features):** Filtered out 7 constant sensors and 1 constant operating setting, retaining 17 informative base channels (2 operational settings + 15 active sensors) and engineering 5-cycle trailing rolling averages across the 5 primary degradation sensors (`sensor_11`, `sensor_4`, `sensor_12`, `sensor_7`, `sensor_15`).
- **Piecewise Linear RUL Capping:** Capped training target RUL at **125 cycles** to reflect healthy baseline operation prior to measurable wear onset.
- **Official FD001 Test Set Benchmark (100 Engines):**

| Model | MAE (Cycles) | RMSE (Cycles) | R² Score | NASA Asymmetric Score |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **11.59** | **17.26** | **0.8146** | **1115.28** |
| Random Forest | 12.49 | 17.70 | 0.8049 | 1052.40 |

- **Explainable AI (SHAP):** Analyzed global and local feature contributions in the modeling notebook (`notebooks/`) using `shap.TreeExplainer`.

---

## Fleet Health Triage Classification

The dashboard dynamically classifies every engine into three operational risk tiers using adjustable cycle thresholds (defaulting to **20 cycles** for Critical and **50 cycles** for Warning):

| Status | Default RUL Threshold | Operational Guidance |
| :--- | :---: | :--- |
| **HEALTHY** | > 50 cycles | Normal operation; engine has higher estimated remaining life |
| **WARNING** | 21 – 50 cycles | Maintenance inspection recommended |
| **CRITICAL** | ≤ 20 cycles | Immediate maintenance attention recommended |

---

## Interactive Dashboard Features (`app.py`)

1. **01 • RUL Prediction:** Single-engine diagnostic triage banner, normalized RUL index, estimated run-to-failure cycle, and cycle-by-cycle XGBoost RUL trajectory chart.
2. **02 • Sensor Analysis:** Interactive telemetry explorer comparing raw sensor traces against configurable rolling averages (`3`, `5`, or `10` cycles) across 15 engine sensors.
3. **03 • Engine Results:** Searchable, sortable fleet triage table with health-tier filter pills, sparkline degradation curves, row-click cross-view syncing, and CSV export.
4. **04 • Overview:** Fleet-wide RUL distribution bar chart, architecture summary, recorded model benchmark table, and active telemetry preview.

---

## Repository Structure

```text
jet-engine-rul-prediction/
│
├── app.py                              # Main Streamlit interactive dashboard
├── preprocessing.py                    # Feature validation & 22-feature engineering pipeline
├── requirements.txt                    # Python dependencies
├── assets/
│   └── sample_engine_sensor_data.csv   # Sample FD001 telemetry for instant demo mode
├── models/
│   ├── xgboost_final.joblib            # Trained XGBoost regressor
│   ├── random_forest_final.joblib      # Trained Random Forest benchmark model
│   ├── feature_list.json               # Ordered list of 22 engineered features
│   ├── preprocessing_config.json       # Rolling window & RUL cap configuration
│   └── final_model_metadata.json       # Recorded evaluation metrics & dataset metadata
├── notebooks/                          # End-to-end Colab training & SHAP explainability notebook
└── README.md                           # Project documentation
