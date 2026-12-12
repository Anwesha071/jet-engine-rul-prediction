# Jet Engine RUL Prediction Dashboard

## Overview

This folder contains the Streamlit application developed for the Jet Engine Failure Prediction Using Machine Learning and RUL Estimation project.

The dashboard uses a trained XGBoost regression model to estimate the Remaining Useful Life (RUL) of turbofan jet engines based on their historical sensor measurements.

Sensor preprocessing is performed before generating predictions to ensure that the input features match the format used during model training.

## Main Features

- Upload engine sensor data in CSV format.
- Automatically preprocess sensor measurements.
- Generate RUL predictions using the trained XGBoost model.
- Display prediction results for individual engines.
- Explore engine sensor information and predictive maintenance insights.

*Note: Additional visualizations and Explainable AI features are planned for future dashboard improvements.*

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- XGBoost
- Scikit-learn
- Joblib

## Folder Structure

```text
dashboard/
│
├── app.py
├── preprocessing.py
├── requirements.txt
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

## Running the Application Locally

### 1. Clone the repository

```bash
git clone https://github.com/Anwesha071/jet-engine-rul-prediction.git
```

### 2. Navigate to the dashboard folder

```bash
cd jet-engine-rul-prediction/dashboard
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit

```bash
streamlit run app.py
```

The application will open in your web browser.

## Sample Dataset

A sample engine sensor dataset is available in the `assets/` folder:

`sample_engine_sensor_data.csv`

Users can upload this file to test the prediction functionality.

## Model Information

The dashboard uses the trained XGBoost model developed using NASA's C-MAPSS FD001 dataset.

The model predicts RUL values within the project's training target range of 0–125 cycles.

## Deployment

The application is planned for deployment using Streamlit Community Cloud.

## Project Status

The initial Streamlit application and model integration files are prepared. Development of the complete interactive dashboard interface, visualizations, and deployment is ongoing.
