# Jet Engine Remaining Useful Life (RUL) Prediction & Predictive Maintenance Dashboard

An end-to-end machine learning and Explainable AI (XAI) application for turbofan jet engine prognostics using the **NASA C-MAPSS (FD001)** dataset. The project combines temporal feature engineering, gradient-boosted regression modeling, and an interactive **Streamlit** dashboard for real-time fleet health triage and sensor-level root-cause diagnostics.

- **Live Dashboard:** [Launch Streamlit App](https://your-app-name.streamlit.app) *(Replace with your deployed Streamlit Cloud URL)*

---

## Key Highlights & Results

- **Temporal Feature Engineering (112 Features):** Filtered out 7 constant sensors and 3 operating settings, retaining 14 informative sensors and engineering rolling statistics (`window = 5, 10, 20`), first-order lag differences, and normalized degradation slopes.
- **Piecewise Linear RUL Target Capping:** Capped training target RUL at **125 cycles** to reflect constant healthy engine behavior prior to measurable degradation onset.
- **Model Benchmarking (FD001 Test Set — 100 Engines):**

| Model | RMSE (Cycles) | MAE (Cycles) | R² Score | NASA Asymmetric Score |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **14.18** | **10.17** | **0.8832** | **322.17** |
| LightGBM | 14.47 | 10.42 | 0.8784 | 341.05 |
| Random Forest | 15.12 | 10.95 | 0.8672 | 389.40 |

- **Explainable AI (SHAP):** Integrated `shap.TreeExplainer` to provide both global fleet-level feature importance and local waterfall/bar explanations for individual engine predictions.

---

## Fleet Health Status Classification

The Streamlit dashboard classifies every engine into four operational risk tiers based on its predicted Remaining Useful Life:

| Status | RUL Threshold (Cycles) | Operational Action |
| :--- | :---: | :--- |
| **HEALTHY** | ≥ 90 | Normal operation; continue routine monitoring |
| **CAUTION** | 50 – 89 | Elevated wear detected; schedule inspection |
| **WARNING** | 20 – 49 | Significant degradation; plan maintenance window |
| **CRITICAL** | < 20 | Imminent failure risk; ground engine immediately |

---

## Interactive Dashboard Features (`app.py`)

1. **Fleet Overview & Risk Triage:** Live KPI cards (RMSE, MAE, NASA Score, Fleet Risk Breakdown), actual vs. predicted RUL scatter plots, and sortable engine health tables.
2. **Engine Deep-Dive & Sensor Degradation:** Interactive per-engine cycle trajectories across key thermodynamic and pressure sensors (`s2`, `s3`, `s4`, `s7`, `s11`, `s12`, `s15`, `s17`, `s20`, `s21`) with rolling trend overlays.
3. **SHAP Explainability & Model Comparison:** Global SHAP feature importance rankings, individual engine SHAP contribution breakdowns, and side-by-side model benchmark metrics.
4. **Custom Dataset Upload:** Supports uploading custom NASA C-MAPSS formatted `test_FD001.txt` and `RUL_FD001.txt` files directly from the sidebar.

---

## Repository Structure

```text
jet-engine-rul-prediction/
│
├── app.py                      # Main Streamlit interactive dashboard
├── requirements.txt            # Python dependencies
├── packages.txt                # System-level dependencies for cloud deployment (libgomp1)
├── data/                       # NASA C-MAPSS FD001 dataset directory (test_FD001.txt, RUL_FD001.txt)
├── models/                     # Serialized models & evaluation artifacts
│   ├── xgb_rul_model.pkl       # Trained XGBoost regressor
│   ├── lgb_rul_model.pkl       # Trained LightGBM regressor
│   ├── rf_rul_model.pkl        # Trained Random Forest regressor
│   ├── feature_cols.json       # Ordered list of 112 engineered features
│   ├── eval_results.json       # Test set evaluation metrics
│   └── metadata.json           # Model configuration & training metadata
├── notebooks/                  # Model development, EDA & experimentation notebooks
├── src/
│   └── preprocessing.py        # Sensor filtering, RUL capping & 112-feature engineering pipeline
└── README.md                   # Project documentation
