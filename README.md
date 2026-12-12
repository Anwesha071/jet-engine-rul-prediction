# Jet Engine Failure Prediction Using Machine Learning and RUL Estimation

## Project Overview

This project focuses on predicting the Remaining Useful Life (RUL) of turbofan jet engines using machine learning and historical sensor data.

The project uses NASA's C-MAPSS FD001 dataset to develop predictive models that estimate how many operational cycles an engine has remaining before failure. It also explores Explainable AI (XAI) techniques to improve the interpretability of machine learning predictions.

An interactive dashboard is being developed using Streamlit to allow users to upload engine sensor data, generate RUL predictions, and explore the results.

## Project Objectives

- Analyze turbofan engine sensor data to understand degradation patterns.
- Perform data preprocessing and feature engineering.
- Develop and compare multiple machine learning models.
- Evaluate model performance using appropriate regression metrics.
- Apply Explainable AI techniques to understand model predictions.
- Develop an interactive dashboard for RUL prediction.

## Dataset

**NASA C-MAPSS – FD001**

The dataset contains simulated turbofan engine sensor measurements collected over multiple operational cycles. It is used to train and evaluate machine learning models for Remaining Useful Life estimation.

## Machine Learning Models

The project explores the following regression algorithms:

- Linear Regression
- Support Vector Regression (SVR)
- Random Forest
- XGBoost

**Selected Model:** XGBoost, based on its overall performance on the held-out test data.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Matplotlib
- Google Colab
- Git and GitHub

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to investigate feature contributions and understand how sensor measurements influence machine learning predictions.

## Interactive Dashboard

The Streamlit dashboard is being developed to provide:

- Engine sensor data upload.
- Remaining Useful Life prediction.
- Prediction results in a structured format.
- Engine condition and sensor data visualization.
- Model insights and explainability.

## Repository Structure

```text
jet-engine-rul-prediction/
│
├── archive/       # Previous notebook versions
├── notebooks/     # Main machine learning development notebook
├── dashboard/     # Streamlit dashboard application
└── README.md      # Project documentation
```

## Project Status

Machine learning development and model evaluation have been completed. The Streamlit dashboard implementation and deployment are currently in progress.

## Future Improvements

- Complete the interactive dashboard interface.
- Add engine-level sensor trend visualizations.
- Integrate explainability insights into the dashboard.
- Deploy the application using Streamlit Community Cloud.

## Acknowledgement

Dataset provided by NASA's Prognostics Center of Excellence (PCoE).

---

**Project Focus:** Predictive Maintenance | Machine Learning | Remaining Useful Life Estimation | Explainable AI
