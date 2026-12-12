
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
    page_title="AeroVision Analytics | Jet Engine Health",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_final.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_list.json"
SAMPLE_DATA_PATH = BASE_DIR / "assets" / "sample_engine_sensor_data.csv"
IMAGE_PATH = BASE_DIR / "assets" / "jet_engine_image.png"


# ============================================================
# 3. SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "landing"

if "sensor_data" not in st.session_state:
    st.session_state.sensor_data = None

if "results" not in st.session_state:
    st.session_state.results = None

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


# ============================================================
# 4. LOAD MODEL AND FEATURE LIST
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_list():

    with open(FEATURE_PATH, "r") as file:
        features = json.load(file)

    if not isinstance(features, list):
        raise ValueError("The feature list must be a JSON list.")

    if len(features) != 22:
        raise ValueError("Expected exactly 22 model features.")

    if not all(isinstance(feature, str) for feature in features):
        raise ValueError("All feature names must be strings.")

    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names were found.")

    return features


# Load model
try:
    xgb_model = load_model()
    model_loaded = True
    model_error = None

except Exception as error:
    xgb_model = None
    model_loaded = False
    model_error = str(error)


# Load feature list
try:
    feature_list = load_feature_list()
    feature_error = None

except Exception as error:
    feature_list = None
    feature_error = str(error)


# ============================================================
# 5. ENGINE HEALTH CLASSIFICATION
# ============================================================

def get_engine_status(rul):

    if rul <= 20:
        return "Critical"

    elif rul <= 50:
        return "Warning"

    return "Healthy"


# ============================================================
# 6. PROCESS AND VALIDATE SENSOR DATA
# ============================================================

def process_sensor_data(sensor_data):

    if sensor_data.empty:
        raise ValueError("The uploaded CSV file contains no data.")

    if not model_loaded or xgb_model is None:
        raise ValueError(
            f"The XGBoost model is unavailable: {model_error}"
        )

    if feature_list is None:
        raise ValueError(
            f"The model feature list is unavailable: {feature_error}"
        )

    required_columns = [
        "unit_number",
        "time_in_cycles"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in sensor_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = sensor_data.copy()

    # Convert engine identifiers and cycles to numeric values
    data["unit_number"] = pd.to_numeric(
        data["unit_number"],
        errors="coerce"
    )

    data["time_in_cycles"] = pd.to_numeric(
        data["time_in_cycles"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["unit_number", "time_in_cycles"]
    )

    if data.empty:
        raise ValueError("No valid engine records were found.")

    if (data["unit_number"] <= 0).any():
        raise ValueError("Engine numbers must be positive.")

    if (data["time_in_cycles"] <= 0).any():
        raise ValueError("Operating cycles must be positive.")

    if not (data["unit_number"] % 1 == 0).all():
        raise ValueError("Engine numbers must be whole numbers.")

    # Generate the same features used during model training
    engine_features = prepare_engine_features(data)

    if engine_features.empty:
        raise ValueError("No valid engine features were generated.")

    # Check that all model features are available
    missing_features = [
        feature for feature in feature_list
        if feature not in engine_features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # Arrange features in the exact training order
    X_input = engine_features[feature_list]

    # Generate predictions
    predictions = xgb_model.predict(X_input)

    predictions = pd.Series(predictions).clip(0, 125)

    # Create prediction results
    results = pd.DataFrame({

        "Engine Number": engine_features[
            "unit_number"
        ].astype(int).values,

        "Current Cycle": engine_features[
            "time_in_cycles"
        ].astype(int).values,

        "Predicted RUL (Cycles)": predictions.round(2).values

    })

    if results.empty:
        raise ValueError("The model did not generate predictions.")

    results["Health Status"] = results[
        "Predicted RUL (Cycles)"
    ].apply(get_engine_status)

    return data, results


# ============================================================
# 7. SHARED HEADER AND FOOTER
# ============================================================

def show_project_header():

    st.title("✈️ AeroVision Analytics")

    st.caption(
        "Intelligent Jet Engine Health Monitoring "
        "& Remaining Useful Life Estimation"
    )

    st.caption("NASA C-MAPSS | FD001")

    st.divider()


def show_footer():

    st.divider()

    st.caption(
        "Academic Project | Jet Engine Failure Prediction "
        "Using Machine Learning and RUL Estimation"
    )

    st.caption(
        "Predictions are research estimates and are not a "
        "substitute for certified aviation maintenance assessments."
    )


# ============================================================
# 8. WELCOME PAGE
# ============================================================

def show_landing_page():

    show_project_header()

    # Hero section
    st.subheader("Predict Before Failure Happens.")

    st.write(
        "Estimate jet engine Remaining Useful Life using "
        "machine learning and historical sensor readings. "
        "Explore engine health and identify potential "
        "maintenance needs."
    )

    
    # Jet engine background hero section
    if IMAGE_PATH.exists():

        import base64

        with open(IMAGE_PATH, "rb") as image_file:
            encoded_image = base64.b64encode(image_file.read()).decode()

        st.markdown(
            f"""
            <style>
            .hero-background {{
                background:
                    linear-gradient(
                        rgba(8, 18, 35, 0.60),
                        rgba(8, 18, 35, 0.78)
                    ),
                    url("data:image/png;base64,{encoded_image}");

                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;

                min-height: 430px;
                border-radius: 16px;
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                text-align: center;
                padding: 45px 25px;
                color: white;
                margin-bottom: 25px;
            }}

            .hero-background h1 {{
                color: white;
                font-size: 46px;
                font-weight: 800;
                margin-bottom: 12px;
            }}

            .hero-background p {{
                color: #E2E8F0;
                font-size: 18px;
                max-width: 750px;
            }}
            </style>

            <div class="hero-background">
                <h1>AeroVision Analytics</h1>
                <p>
                    Intelligent Jet Engine Health Monitoring
                    and Remaining Useful Life Prediction
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        st.warning("Jet engine background image not found.")

    st.divider()


    # System overview
    st.subheader("System Overview")

    st.caption(
        "A quick look at the machine learning system configuration."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Dataset",
            "NASA FD001",
            "100 Training Engines"
        )

    with col2:
        st.metric(
            "Model Input Features",
            "22",
            "17 Original + 5 Rolling"
        )

    with col3:
        st.metric(
            "Prediction Model",
            "XGBoost",
            "Primary Model"
        )

    st.divider()

    # Upload section
    st.subheader("Start Engine Analysis")

    st.write(
        "Upload historical engine sensor readings to generate "
        "Remaining Useful Life predictions."
    )

    upload_col, info_col = st.columns([1.5, 1])

    with upload_col:

        st.markdown("### Upload Engine Sensor Data")

        st.write(
            "Select a CSV file containing engine operating "
            "cycles and sensor readings."
        )

        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Upload historical engine sensor readings.",
            key="landing_upload"
        )

        if SAMPLE_DATA_PATH.exists():

            with open(SAMPLE_DATA_PATH, "rb") as sample_file:

                st.download_button(
                    label="Download Sample Dataset",
                    data=sample_file,
                    file_name="sample_engine_sensor_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        if uploaded_file is not None:

            file_size_mb = uploaded_file.size / (1024 * 1024)

            st.write(
                f"Selected file: **{uploaded_file.name}**"
            )

            st.caption(
                f"File size: {file_size_mb:.2f} MB"
            )

            if file_size_mb > 200:

                st.error(
                    "The file exceeds the 200 MB application limit."
                )

            else:

                if st.button(
                    "Proceed to Dashboard",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        uploaded_file.seek(0)

                        sensor_data = pd.read_csv(uploaded_file)

                        with st.spinner(
                            "Processing sensor data and generating predictions..."
                        ):

                            sensor_data, results = process_sensor_data(
                                sensor_data
                            )

                        st.session_state.sensor_data = sensor_data
                        st.session_state.results = results

                        st.session_state.uploaded_filename = (
                            uploaded_file.name
                        )

                        st.session_state.page = "dashboard"

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Unable to process the uploaded file: {error}"
                        )

    with info_col:

        st.markdown("### Platform Capabilities")

        st.markdown(
            """
            **01 — RUL Prediction**

            Estimate remaining engine operating cycles.

            **02 — Sensor Analysis**

            Examine historical sensor trends.

            **03 — Engine Results**

            Review predictions across all engines.

            **04 — Overview**

            Explore system and prediction summaries.
            """
        )

        if not model_loaded:
            st.error(
                f"Model loading issue: {model_error}"
            )

        if feature_list is None:
            st.error(
                f"Feature loading issue: {feature_error}"
            )

    st.divider()

    # About the platform
    st.subheader("About the Platform")

    about_col1, about_col2 = st.columns(2)

    with about_col1:

        st.markdown("#### Engine RUL Prediction")

        st.write(
            "Estimate the remaining useful life of an engine "
            "using a trained XGBoost machine learning model."
        )

        st.markdown("#### Sensor Monitoring")

        st.write(
            "Examine historical engine sensor readings "
            "and their operating-cycle trends."
        )

    with about_col2:

        st.markdown("#### Model Comparison")

        st.write(
            "Planned enhancement for comparing multiple "
            "machine learning models."
        )

        st.markdown("#### Explainable AI")

        st.write(
            "Planned enhancement for understanding factors "
            "influencing model predictions."
        )

    show_footer()


# ============================================================
# 9. DASHBOARD NAVIGATION
# ============================================================

def show_dashboard():

    show_project_header()

    if (
        st.session_state.results is None
        or st.session_state.sensor_data is None
    ):

        st.warning(
            "No engine data is available. Please upload a CSV file first."
        )

        if st.button("Return to Welcome Page"):

            st.session_state.page = "landing"
            st.rerun()

        return

    results = st.session_state.results
    sensor_data = st.session_state.sensor_data

    st.subheader("Engine Monitoring Dashboard")

    st.caption(
        f"Uploaded dataset: {st.session_state.uploaded_filename}"
    )

    if st.button("Back to Welcome Page"):

        st.session_state.page = "landing"
        st.rerun()

    # Four dashboard pages
    selected_section = st.radio(
        "Dashboard Navigation",
        [
            "Overview",
            "RUL Prediction",
            "Sensor Analysis",
            "Engine Results"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.divider()

    # ========================================================
    # 10. OVERVIEW PAGE
    # ========================================================

    if selected_section == "Overview":

        st.subheader("Engine Fleet Overview")

        total_engines = len(results)

        average_rul = results[
            "Predicted RUL (Cycles)"
        ].mean()

        critical_count = (
            results["Health Status"] == "Critical"
        ).sum()

        warning_count = (
            results["Health Status"] == "Warning"
        ).sum()

        healthy_count = (
            results["Health Status"] == "Healthy"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Engines Analysed",
            total_engines
        )

        col2.metric(
            "Average Predicted RUL",
            f"{average_rul:.2f} cycles"
        )

        col3.metric(
            "Critical Engines",
            int(critical_count)
        )

        col4.metric(
            "Healthy Engines",
            int(healthy_count)
        )

        st.divider()

        st.markdown("### Engine Health Distribution")

        health_distribution = pd.DataFrame({
            "Health Status": [
                "Healthy",
                "Warning",
                "Critical"
            ],
            "Number of Engines": [
                int(healthy_count),
                int(warning_count),
                int(critical_count)
            ]
        })

        st.bar_chart(
            health_distribution.set_index("Health Status")
        )

        st.caption(
            "Health categories use demonstration thresholds "
            "(20 and 50 cycles), not official aviation standards."
        )

        st.markdown("### Recent Prediction Results")

        st.dataframe(
            results.head(10),
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # 11. RUL PREDICTION PAGE
    # ========================================================

    elif selected_section == "RUL Prediction":

        st.subheader("Individual Engine RUL Prediction")

        engine_options = sorted(
            results["Engine Number"].unique()
        )

        selected_engine = st.selectbox(
            "Select an Engine",
            options=engine_options
        )

        selected_result = results[
            results["Engine Number"] == selected_engine
        ].iloc[0]

        selected_rul = float(
            selected_result["Predicted RUL (Cycles)"]
        )

        selected_cycle = int(
            selected_result["Current Cycle"]
        )

        health_status = get_engine_status(selected_rul)

        st.markdown("### Engine Health Assessment")

        if health_status == "Critical":

            st.error("Critical — Maintenance attention recommended.")

        elif health_status == "Warning":

            st.warning("Warning — Maintenance inspection recommended.")

        else:

            st.success("Healthy — Higher estimated remaining useful life.")

        metric1, metric2 = st.columns(2)

        metric1.metric(
            "Predicted Remaining Useful Life",
            f"{selected_rul:.2f} cycles"
        )

        metric2.metric(
            "Current Operating Cycle",
            selected_cycle
        )

        st.info(
            "The health thresholds are demonstration categories: "
            "Critical ≤20 cycles, Warning ≤50 cycles, "
            "and Healthy >50 cycles. These are not official "
            "aviation maintenance standards."
        )

    # ========================================================
    # 12. SENSOR ANALYSIS PAGE
    # ========================================================

    elif selected_section == "Sensor Analysis":

        st.subheader("Historical Sensor Analysis")

        engine_options = sorted(
            results["Engine Number"].unique()
        )

        selected_engine = st.selectbox(
            "Select an Engine",
            options=engine_options,
            key="sensor_engine"
        )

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

        sensor_options = [
            sensor for sensor in preferred_sensors
            if sensor in engine_history.columns
        ]

        if sensor_options and not engine_history.empty:

            selected_sensor = st.selectbox(
                "Select a Sensor",
                options=sensor_options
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

                st.markdown(
                    f"### {selected_sensor} — Engine {int(selected_engine)}"
                )

                st.line_chart(sensor_chart_data)

                st.caption(
                    "This chart displays historical sensor readings "
                    "across the selected engine's operating cycles."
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

    # ========================================================
    # 13. ENGINE RESULTS PAGE
    # ========================================================

    elif selected_section == "Engine Results":

        st.subheader("All Engine Prediction Results")

        display_results = results.copy()

        st.write(
            f"Total engines analysed: {len(display_results)}"
        )

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True
        )

        # Download prediction results
        csv_results = display_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Prediction Results",
            data=csv_results,
            file_name="engine_rul_predictions.csv",
            mime="text/csv"
        )

    show_footer()


# ============================================================
# 14. APPLICATION PAGE CONTROL
# ============================================================

if st.session_state.page == "landing":

    show_landing_page()

elif st.session_state.page == "dashboard":

    show_dashboard()
