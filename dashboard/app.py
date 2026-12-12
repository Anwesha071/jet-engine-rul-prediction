
import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path

# Import our sensor preprocessing function
from preprocessing import prepare_engine_features


# Configure the Streamlit page
st.set_page_config(
    page_title="Jet Engine RUL Prediction",
    page_icon="✈️",
    layout="wide"
)


# Find the project folder and saved files
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_final.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_list.json"


# Load the trained XGBoost model
@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    return model


# Load the feature list
def load_feature_list():

    with open(FEATURE_PATH, "r") as file:

        feature_list = json.load(file)

    return feature_list


# Dashboard heading
st.title("✈️ Jet Engine Remaining Useful Life Prediction")

st.markdown(
    """
    ### Predictive Maintenance Dashboard

    This dashboard uses Machine Learning to estimate
    the Remaining Useful Life (RUL) of jet engines.

    Upload engine sensor history to generate predictions
    and understand potential engine degradation.
    """
)


# Load the saved XGBoost model
try:

    xgb_model = load_model()

    st.success("XGBoost model loaded successfully!")

except Exception as error:

    st.error(f"Unable to load the XGBoost model: {error}")

    xgb_model = None


# Load the saved feature list
try:

    feature_list = load_feature_list()

    if len(feature_list) != 22:

        raise ValueError(
            "The feature list must contain exactly 22 features."
        )

except Exception as error:

    st.error(f"Unable to load the feature list: {error}")

    feature_list = None


# Display project information
st.divider()

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset", "NASA C-MAPSS FD001")

with col2:
    st.metric("Input Features", "22")

with col3:
    st.metric("Primary Model", "XGBoost")


# Engine sensor data upload
st.divider()

st.subheader("Engine RUL Prediction")

st.write(
    "Upload an engine's historical sensor readings "
    "to estimate its Remaining Useful Life."
)

uploaded_file = st.file_uploader(
    "Upload Engine Sensor Data (CSV)",
    type=["csv"],
    help="Upload a CSV file containing engine sensor readings."
)


if uploaded_file is not None:

    try:

        # Read the uploaded CSV file
        sensor_data = pd.read_csv(uploaded_file)

        st.success("Sensor data uploaded successfully!")

        # Display the uploaded data
        st.subheader("Uploaded Sensor Data")

        st.dataframe(
            sensor_data.head(),
            use_container_width=True
        )

        st.write(
            f"Total readings: {len(sensor_data)}"
        )

        # Prepare the sensor data for machine learning
        engine_features = prepare_engine_features(sensor_data)

        # Check that the feature list loaded successfully
        if feature_list is None:

            raise ValueError(
                "The model feature list is unavailable."
            )

        # Check whether all required model features exist
        missing_features = [
            feature for feature in feature_list
            if feature not in engine_features.columns
        ]

        if missing_features:

            raise ValueError(
                f"Missing model features: {missing_features}"
            )

        # Extract the 22 model input features in the correct order
        X_input = engine_features[feature_list]

        # Generate RUL predictions
        if xgb_model is not None:

            predictions = xgb_model.predict(X_input)

            # Keep predictions within the trained RUL range
            predictions = predictions.clip(0, 125)

            # Display prediction results
            st.subheader("RUL Prediction Results")

            results = pd.DataFrame({
                "Engine Number": engine_features["unit_number"],
                "Current Cycle": engine_features["time_in_cycles"],
                "Predicted RUL (Cycles)": predictions.round(2)
            })

            st.dataframe(
                results,
                use_container_width=True
            )

            st.success(
                f"RUL predictions generated for "
                f"{len(results)} engines!"
            )

        else:

            st.warning(
                "Predictions cannot be generated because "
                "the XGBoost model did not load."
            )

    except Exception as error:

        st.error(
            f"Unable to process the uploaded sensor data: {error}"
        )


# Dashboard navigation
st.divider()

st.subheader("Dashboard Sections")

st.markdown(
    """
    - **Engine RUL Prediction:** Estimate the remaining
      useful life of an engine.
    - **Sensor Monitoring:** Examine engine sensor readings.
    - **Model Comparison:** Compare machine learning models.
    - **Explainable AI:** Understand the factors influencing
      predictions.
    """
)


# Dashboard footer
st.caption(
    "Academic Project | Jet Engine Failure Prediction "
    "Using Machine Learning and RUL Estimation"
)
