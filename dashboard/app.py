
import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path

from preprocessing import prepare_engine_features


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Jet Engine RUL Prediction",
    page_icon="✈️",
    layout="wide"
)


# ============================================================
# 2. CUSTOM DASHBOARD STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1220;
        color: #F1F5F9;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #F1F5F9 !important;
    }

    p, label, .stMarkdown {
        color: #CBD5E1;
    }

    [data-testid="stMetric"] {
        background-color: #162338;
        border: 1px solid #263B56;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #94A3B8;
    }

    [data-testid="stMetricValue"] {
        color: #38BDF8;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #263B56;
        border-radius: 10px;
    }

    hr {
        border-color: #263B56;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_final.joblib"

FEATURE_PATH = BASE_DIR / "models" / "feature_list.json"

SAMPLE_DATA_PATH = (
    BASE_DIR / "assets" / "sample_engine_sensor_data.csv"
)


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    return model


# ============================================================
# 5. LOAD MODEL FEATURE LIST
# ============================================================

def load_feature_list():

    with open(FEATURE_PATH, "r") as file:

        feature_list = json.load(file)

    return feature_list


# ============================================================
# 6. DASHBOARD HEADER
# ============================================================

header_col1, header_col2 = st.columns([3, 1])

with header_col1:

    st.markdown(
        """
        <div style="padding: 10px 0 20px 0;">

            <p style="
                color:#38BDF8;
                font-size:14px;
                font-weight:600;
                letter-spacing:2px;
            ">
                PREDICTIVE MAINTENANCE SYSTEM
            </p>

            <h1 style="font-size:36px; margin-bottom:5px;">
                ✈️ Jet Engine Health Monitor
            </h1>

            <p style="font-size:16px; color:#94A3B8;">
                Remaining Useful Life Prediction & Sensor Analysis
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )


with header_col2:

    st.markdown(
        """
        <div style="text-align:right; padding-top:25px;">

            <span style="
                background:#162338;
                color:#38BDF8;
                padding:8px 14px;
                border-radius:20px;
                font-size:13px;
            ">
                NASA C-MAPSS | FD001
            </span>

        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# ============================================================
# 7. LOAD MODEL AND FEATURES
# ============================================================

try:

    xgb_model = load_model()

    model_loaded = True

except Exception as error:

    st.error(f"Unable to load the XGBoost model: {error}")

    xgb_model = None

    model_loaded = False


try:

    feature_list = load_feature_list()

    if len(feature_list) != 22:

        raise ValueError(
            "The feature list must contain exactly 22 features."
        )

except Exception as error:

    st.error(f"Unable to load the feature list: {error}")

    feature_list = None


# ============================================================
# 8. SYSTEM OVERVIEW
# ============================================================

st.markdown("### System Overview")

st.caption(
    "Machine learning configuration and monitoring information"
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        label="Dataset",
        value="NASA FD001",
        delta="100 Training Engines"
    )


with col2:

    st.metric(
        label="Model Input Features",
        value="22",
        delta="17 Original + 5 Rolling"
    )


with col3:

    st.metric(
        label="Prediction Model",
        value="XGBoost",
        delta="Primary Model"
    )


st.divider()


# ============================================================
# 9. SENSOR DATA UPLOAD
# ============================================================

st.subheader("Engine RUL Prediction")

st.write(
    "Upload an engine's historical sensor readings "
    "to estimate its Remaining Useful Life."
)


# Sample dataset download

if SAMPLE_DATA_PATH.exists():

    with open(SAMPLE_DATA_PATH, "rb") as sample_file:

        st.download_button(
            label="⬇️ Download Sample Sensor Dataset",
            data=sample_file,
            file_name="sample_engine_sensor_data.csv",
            mime="text/csv",
            help="Download sample engine sensor readings for testing."
        )


# CSV file uploader

uploaded_file = st.file_uploader(
    "Upload Engine Sensor Data (CSV)",
    type=["csv"],
    help="Upload a CSV file containing engine sensor readings."
)


# ============================================================
# 10. PROCESS UPLOADED SENSOR DATA
# ============================================================

if uploaded_file is not None:

    try:

        # Read uploaded CSV file

        sensor_data = pd.read_csv(uploaded_file)

        if sensor_data.empty:

            raise ValueError(
                "The uploaded CSV file contains no data."
            )

        st.success("Sensor data uploaded successfully!")

        # Display uploaded data

        st.markdown("### Uploaded Sensor Data")

        st.dataframe(
            sensor_data.head(),
            use_container_width=True,
            hide_index=True
        )

        st.write(
            f"Total sensor readings: {len(sensor_data)}"
        )


        # Check model availability

        if not model_loaded or feature_list is None:

            st.warning(
                "Predictions cannot be generated because "
                "the model or feature list is unavailable."
            )

        else:

            # Prepare sensor data for machine learning

            engine_features = prepare_engine_features(
                sensor_data
            )

            if engine_features.empty:

                raise ValueError(
                    "No valid engine records were found."
                )


            # Check required model features

            missing_features = [
                feature
                for feature in feature_list
                if feature not in engine_features.columns
            ]

            if missing_features:

                raise ValueError(
                    f"Missing model features: {missing_features}"
                )


            # Extract features in the correct order

            X_input = engine_features[feature_list]


            # Generate RUL predictions

            predictions = xgb_model.predict(X_input)

            # Restrict predictions to the trained target range

            predictions = predictions.clip(0, 125)


            # =================================================
            # 11. CREATE PREDICTION RESULTS
            # =================================================

            results = pd.DataFrame({

                "Engine Number": engine_features["unit_number"],

                "Current Cycle": engine_features["time_in_cycles"],

                "Predicted RUL (Cycles)": predictions.round(2)

            })


            # =================================================
            # 12. INDIVIDUAL ENGINE SELECTION
            # =================================================

            st.divider()

            st.subheader("Individual Engine Monitoring")

            selected_engine = st.selectbox(
                "Select an Engine",
                options=results["Engine Number"].tolist(),
                help="Choose an engine to view its individual prediction."
            )


            # Retrieve selected engine prediction

            selected_result = results[
                results["Engine Number"] == selected_engine
            ].iloc[0]


            # =================================================
            # 13. ENGINE HEALTH STATUS
            # =================================================

            selected_rul = selected_result[
                "Predicted RUL (Cycles)"
            ]


            if selected_rul <= 20:

                health_status = "Critical"

                status_color = "#EF4444"

                status_message = (
                    "Immediate maintenance attention recommended."
                )


            elif selected_rul <= 50:

                health_status = "Warning"

                status_color = "#F59E0B"

                status_message = (
                    "Maintenance inspection recommended."
                )


            else:

                health_status = "Healthy"

                status_color = "#22C55E"

                status_message = (
                    "Engine has a higher estimated remaining life."
                )


            # Display health status

            st.markdown(
                f"""
                <div style="
                    background-color:#162338;
                    border-left:5px solid {status_color};
                    padding:15px;
                    border-radius:10px;
                    margin-bottom:20px;
                ">

                    <h3 style="
                        margin:0;
                        color:{status_color};
                    ">
                        Engine Status: {health_status}
                    </h3>

                    <p style="
                        margin:5px 0 0 0;
                        color:#CBD5E1;
                    ">
                        {status_message}
                    </p>

                </div>
                """,
                unsafe_allow_html=True
            )


            # =================================================
            # 14. INDIVIDUAL ENGINE METRICS
            # =================================================

            metric1, metric2 = st.columns(2)

            with metric1:

                st.metric(
                    label="Predicted Remaining Useful Life",
                    value=f"{selected_rul:.2f} cycles"
                )


            with metric2:

                st.metric(
                    label="Current Operating Cycle",
                    value=int(selected_result["Current Cycle"])
                )


            # =================================================
            # 15. SENSOR TREND VISUALIZATION
            # =================================================

            st.divider()

            st.markdown("### Engine Sensor Trends")

            # Convert engine identifiers to numeric values
            # for reliable filtering

            sensor_data["unit_number"] = pd.to_numeric(
                sensor_data["unit_number"],
                errors="coerce"
            )

            sensor_data["time_in_cycles"] = pd.to_numeric(
                sensor_data["time_in_cycles"],
                errors="coerce"
            )


            # Retrieve historical readings for selected engine

            engine_history = sensor_data[
                sensor_data["unit_number"] == selected_engine
            ].sort_values("time_in_cycles")


            # Important sensors used in feature engineering

            preferred_sensors = [
                "sensor_11",
                "sensor_4",
                "sensor_12",
                "sensor_7",
                "sensor_15"
            ]


            # Only display sensors available in uploaded data

            sensor_options = [
                sensor
                for sensor in preferred_sensors
                if sensor in engine_history.columns
            ]


            if sensor_options and not engine_history.empty:

                selected_sensor = st.selectbox(
                    "Select a Sensor",
                    options=sensor_options,
                    help="Choose a sensor to examine its historical readings."
                )


                # Prepare chart data

                sensor_chart_data = engine_history[
                    ["time_in_cycles", selected_sensor]
                ].copy()

                sensor_chart_data[selected_sensor] = pd.to_numeric(
                    sensor_chart_data[selected_sensor],
                    errors="coerce"
                )

                sensor_chart_data = sensor_chart_data.dropna()

                sensor_chart_data = sensor_chart_data.set_index(
                    "time_in_cycles"
                )


                # Display sensor trend

                st.line_chart(
                    sensor_chart_data,
                    y=selected_sensor,
                    x_label="Operating Cycle",
                    y_label="Sensor Reading"
                )


                st.caption(
                    f"Historical trend of {selected_sensor} "
                    f"for Engine {selected_engine}."
                )


            else:

                st.info(
                    "No supported sensor readings are available "
                    "for the selected engine."
                )


            # =================================================
            # 16. ALL ENGINE PREDICTIONS
            # =================================================

            st.divider()

            st.markdown("### All Engine Predictions")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )


            st.success(
                f"RUL predictions generated for {len(results)} engines!"
            )


    except Exception as error:

        st.error(
            f"Unable to process the uploaded sensor data: {error}"
        )


# ============================================================
# 17. DASHBOARD INFORMATION
# ============================================================

st.divider()

st.subheader("Dashboard Information")

st.markdown(
    """
    - **Engine RUL Prediction:** Estimate the remaining
      useful life of an engine.
    - **Sensor Monitoring:** Examine historical engine
      sensor readings.
    - **Model Comparison:** Compare machine learning models.
    - **Explainable AI:** Understand the factors influencing
      predictions.
    """
)


# ============================================================
# 18. DASHBOARD FOOTER
# ============================================================

st.divider()

st.caption(
    "Academic Project | Jet Engine Failure Prediction "
    "Using Machine Learning and RUL Estimation"
)

st.caption(
    "Model predictions are research estimates and are not "
    "a substitute for certified aviation maintenance assessments."
)
