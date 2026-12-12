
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
# 2. AEROVISION ANALYTICS — LIGHT THEME
# ============================================================

st.markdown(
    """
    <style>

    /* Main application background */
    .stApp {
        background-color: #F5F8FC;
        color: #24344D;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    /* Headings */
    h1, h2, h3 {
        color: #142D4E !important;
        font-weight: 700;
    }

    /* General text */
    p, label, .stMarkdown {
        color: #52647A;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E1EAF3;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(30, 60, 90, 0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #64748B;
    }

    [data-testid="stMetricValue"] {
        color: #168ACB;
    }

    /* Data tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #E1EAF3;
        border-radius: 10px;
        background-color: #FFFFFF;
    }

    /* Dividers */
    hr {
        border-color: #DFE7F0;
    }

    /* Buttons */
    .stButton button,
    .stDownloadButton button {
        border-radius: 8px;
        border: 1px solid #168ACB;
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
SAMPLE_DATA_PATH = BASE_DIR / "assets" / "sample_engine_sensor_data.csv"


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


# ============================================================
# 5. LOAD MODEL FEATURE LIST
# ============================================================

@st.cache_data
def load_feature_list():

    with open(FEATURE_PATH, "r") as file:
        feature_list = json.load(file)

    if not isinstance(feature_list, list):
        raise ValueError("The feature list must be a JSON list.")

    if len(feature_list) != 22:
        raise ValueError("The feature list must contain exactly 22 features.")

    if not all(isinstance(feature, str) for feature in feature_list):
        raise ValueError("All feature names must be strings.")

    if len(set(feature_list)) != len(feature_list):
        raise ValueError("The feature list contains duplicate names.")

    return feature_list


# ============================================================
# 6. DASHBOARD HEADER
# ============================================================

header_col1, header_col2 = st.columns([3, 1])

with header_col1:

    st.markdown(
        "**PREDICTIVE MAINTENANCE SYSTEM**"
    )

    st.title("✈️ Jet Engine Health Monitor")

    st.caption(
        "Remaining Useful Life Prediction & Sensor Analysis"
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


if SAMPLE_DATA_PATH.exists():

    with open(SAMPLE_DATA_PATH, "rb") as sample_file:

        st.download_button(
            label="⬇️ Download Sample Sensor Dataset",
            data=sample_file,
            file_name="sample_engine_sensor_data.csv",
            mime="text/csv",
            help="Download sample engine sensor readings for testing."
        )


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

        sensor_data = pd.read_csv(uploaded_file)

        if sensor_data.empty:
            raise ValueError("The uploaded CSV file contains no data.")

        # Check essential columns

        required_columns = [
            "unit_number",
            "time_in_cycles"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in sensor_data.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # Convert engine identifiers and cycles to numeric values

        sensor_data["unit_number"] = pd.to_numeric(
            sensor_data["unit_number"],
            errors="coerce"
        )

        sensor_data["time_in_cycles"] = pd.to_numeric(
            sensor_data["time_in_cycles"],
            errors="coerce"
        )

        # Remove rows with invalid engine identifiers or cycles

        sensor_data = sensor_data.dropna(
            subset=["unit_number", "time_in_cycles"]
        )

        if sensor_data.empty:

            raise ValueError(
                "No valid engine numbers or operating cycles were found."
            )

        if (sensor_data["unit_number"] <= 0).any():

            raise ValueError(
                "Engine numbers must be positive."
            )

        if (sensor_data["time_in_cycles"] <= 0).any():

            raise ValueError(
                "Operating cycles must be positive."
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

            engine_features = prepare_engine_features(sensor_data)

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

            predictions = pd.Series(predictions).clip(0, 125)

            # =================================================
            # 11. CREATE PREDICTION RESULTS
            # =================================================

            results = pd.DataFrame({

                "Engine Number": engine_features[
                    "unit_number"
                ].values,

                "Current Cycle": engine_features[
                    "time_in_cycles"
                ].values,

                "Predicted RUL (Cycles)": predictions.round(2).values

            })

            if results.empty:

                raise ValueError(
                    "The model did not generate any predictions."
                )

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

            selected_result = results[
                results["Engine Number"] == selected_engine
            ].iloc[0]

            # =================================================
            # 13. ENGINE HEALTH STATUS
            # =================================================

            selected_rul = float(
                selected_result["Predicted RUL (Cycles)"]
            )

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

            st.caption(
                "Health categories use demonstration thresholds "
                "(20 and 50 cycles). They are not official aviation "
                "maintenance standards."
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

            # Retrieve historical readings for selected engine

            engine_history = sensor_data[
                sensor_data["unit_number"] == selected_engine
            ].sort_values("time_in_cycles")

            preferred_sensors = [
                "sensor_11",
                "sensor_4",
                "sensor_12",
                "sensor_7",
                "sensor_15"
            ]

            # Only display supported sensors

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

                sensor_chart_data = engine_history[
                    ["time_in_cycles", selected_sensor]
                ].copy()

                sensor_chart_data[selected_sensor] = pd.to_numeric(
                    sensor_chart_data[selected_sensor],
                    errors="coerce"
                )

                sensor_chart_data = sensor_chart_data.dropna()

                if not sensor_chart_data.empty:

                    sensor_chart_data = sensor_chart_data.set_index(
                        "time_in_cycles"
                    )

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
                        "No valid readings are available for this sensor."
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
    - **Model Comparison:** Planned enhancement for comparing
      different machine learning models.
    - **Explainable AI:** Planned enhancement for understanding
      the factors influencing predictions.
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
