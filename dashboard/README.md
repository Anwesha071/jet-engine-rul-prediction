# Jet Engine Remaining Useful Life (RUL) Prediction Dashboard

## Overview

AeroVision Analytics is an interactive dashboard developed to predict the Remaining Useful Life (RUL) of turbofan jet engines using machine learning.

The system uses the NASA C-MAPSS FD001 dataset and a trained XGBoost regression model to estimate how many operating cycles an engine may have remaining before failure.

Historical sensor measurements are processed using a consistent preprocessing pipeline before being passed to the trained model. The dashboard presents predictions, sensor trends, and engine-level insights to support predictive maintenance analysis.

## Main Features

- **RUL Prediction:** Estimate the remaining useful life of individual engines using the trained XGBoost model.
- **Engine Health Classification:** Categorize predicted RUL into illustrative health levels.
- **Sensor Analysis:** Explore historical sensor readings and rolling averages.
- **Prediction Trajectory:** Examine how predicted RUL changes across an engine's operating cycles.
- **Engine Results:** View, filter, sort, and export engine prediction results.
- **Fleet Overview:** Explore engine-level prediction summaries and recorded model evaluation metrics.
- **CSV Upload:** Upload engine sensor data for prediction.
- **Sample Data:** Test the dashboard using the provided sample dataset.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- Plotly

## Project Structure

```text
dashboard/
│
├── app.py
├── preprocessing.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── xgboost_final.joblib
│   ├── feature_list.json
│   ├── preprocessing_config.json
│   └── final_model_metadata.json
│
└── assets/
    └── sample_engine_sensor_data.csv
```

## Model Information

The dashboard uses a trained XGBoost regression model developed using the NASA C-MAPSS FD001 turbofan engine dataset.

The training configuration includes:

- Training engines: 100
- Training observations: 20,631
- Original input features: 17
- Rolling-mean features: 5
- Total model features: 22
- RUL target cap: 125 operating cycles

The preprocessing pipeline calculates rolling averages using a five-cycle window for selected sensor measurements.

The model produces RUL predictions within the configured range of 0–125 cycles.

## Running the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/Anwesha071/jet-engine-rul-prediction.git
```

### 2. Navigate to the dashboard directory

```bash
cd jet-engine-rul-prediction/dashboard
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Sample Dataset

A sample engine sensor dataset is provided in the `assets/` directory:

`sample_engine_sensor_data.csv`

Users can upload the sample CSV file to explore the prediction functionality.

The dashboard also provides a synthetic fallback dataset when the sample file is unavailable. Synthetic data is intended for demonstration and should not be interpreted as actual NASA measurements.

## Deployment

The dashboard is deployed using Streamlit Community Cloud.

**Live Application:**

https://jet-engine-rul-prediction-sgpyzsrrxwp69dimeniyxc.streamlit.app/

## Project Status

The interactive Streamlit dashboard and XGBoost model integration have been developed.

Current functionality includes engine RUL prediction, sensor analysis, prediction trajectories, engine-level results, and fleet-level summaries.

Further improvements may include additional explainability capabilities and model interpretation features.

## Disclaimer

This project is developed for academic and research purposes. Its RUL predictions are estimates and should not be treated as certified aviation maintenance assessments or as a replacement for professional engineering inspections.
