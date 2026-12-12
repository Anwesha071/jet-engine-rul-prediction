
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
# 3. AEROVISION ANALYTICS — PREMIUM LIGHT THEME
# ============================================================

st.markdown(
    """
    <style>

    /* Main background */
    .stApp {
        background:
            radial-gradient(circle at 90% 5%, #E4F3FF 0%, transparent 28%),
            linear-gradient(135deg, #F8FBFF 0%, #F0F6FC 100%);
        color: #24344D;
    }

    /* Main content spacing */
    .block-container {
        max-width: 1450px;
        padding-top: 96px;
        padding-bottom: 3rem;
    }

    /* Headings */
    h1, h2, h3 {
        color: #142D4E !important;
        font-weight: 700 !important;
    }

    /* General text */
    p, label, .stMarkdown {
        color: #52647A;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DFEAF5;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 5px 18px rgba(28, 66, 105, 0.05);
    }

    [data-testid="stMetricLabel"] {
        color: #64748B;
    }

    [data-testid="stMetricValue"] {
        color: #168ACB;
        font-weight: 750;
    }

    /* Data tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #DFEAF5;
        border-radius: 12px;
        background: #FFFFFF;
    }

    /* Upload area */
    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #8BBFE5;
        border-radius: 16px;
        padding: 18px;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid #168ACB;
        font-weight: 650;
        min-height: 42px;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #168ACB, #2377B8);
        color: white;
        border: none;
    }

    .stButton > button[kind="primary"]:hover {
        background: #125F99;
        color: white;
    }

    /* Navigation */
    div[role="radiogroup"] {
        background: #FFFFFF;
        padding: 10px;
        border: 1px solid #DFEAF5;
        border-radius: 12px;
        gap: 8px;
    }

    /* Custom panels */
    .av-card {
        background: rgba(255,255,255,0.94);
        border: 1px solid #DFEAF5;
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 5px 18px rgba(28,66,105,0.05);
        margin-bottom: 14px;
    }

    .av-eyebrow {
        color: #168ACB;
        font-size: 12px;
        font-weight: 750;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .av-muted {
        color: #71839A;
        font-size: 14px;
    }

    .av-status {
        display: inline-block;
        background: #E8F5FF;
        color: #126DA8;
        border-radius: 20px;
        padding: 6px 12px;
        font-size: 12px;
        font-weight: 700;
    }

    /* Footer */
    hr {
        border-color: #DFE7F0;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. LOAD MODEL AND FEATURE LIST
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_list():

    with open(FEATURE_PATH, "r") as file:
        feature_list = json.load(file)

    if not isinstance(feature_list, list):
        raise ValueError("The feature list must be a JSON list.")

    if len(feature_list) != 22:
        raise ValueError("Expected exactly 22 model features.")

    if not all(isinstance(feature, str) for feature in feature_list):
        raise ValueError("All feature names must be strings.")

    if len(set(feature_list)) != len(feature_list):
        raise ValueError("Duplicate feature names were found.")

    return feature_list


# ============================================================
# 5. SESSION STATE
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
# 6. PROCESS AND VALIDATE SENSOR DATA
# ============================================================

def process_sensor_data(sensor_data, xgb_model, feature_list):

    if sensor_data.empty:
        raise ValueError("The uploaded CSV file contains no data.")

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

    sensor_data = sensor_data.copy()

    sensor_data["unit_number"] = pd.to_numeric(
        sensor_data["unit_number"],
        errors="coerce"
    )

    sensor_data["time_in_cycles"] = pd.to_numeric(
        sensor_data["time_in_cycles"],
        errors="coerce"
    )

    sensor_data = sensor_data.dropna(
        subset=["unit_number", "time_in_cycles"]
    )

    if sensor_data.empty:
        raise ValueError("No valid engine records were found.")

    if (sensor_data["unit_number"] <= 0).any():
        raise ValueError("Engine numbers must be positive.")

    if (sensor_data["time_in_cycles"] <= 0).any():
        raise ValueError("Operating cycles must be positive.")

    if not model_loaded or xgb_model is None:
        raise ValueError("The trained XGBoost model is unavailable.")

    if feature_list is None:
        raise ValueError("The model feature list is unavailable.")

    # Prepare data using the existing preprocessing function
    engine_features = prepare_engine_features(sensor_data)

    if engine_features.empty:
        raise ValueError("No valid engine features were generated.")

    # Check required features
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
        raise ValueError("The model did not generate predictions.")

    return sensor_data, results


# ============================================================
# 7. ENGINE HEALTH CLASSIFICATION
# ============================================================

def get_engine_status(rul):

    if rul <= 20:
        return "Critical"

    elif rul <= 50:
        return "Warning"

    return "Healthy"


def get_status_color(status):

    colors = {
        "Critical": "#EF4444",
        "Warning": "#F59E0B",
        "Healthy": "#22C55E"
    }

    return colors.get(status, "#168ACB")


# ============================================================
# 8. LOAD MODEL AND FEATURES
# ============================================================

try:
    xgb_model = load_model()
    model_loaded = True

except Exception as error:
    xgb_model = None
    model_loaded = False
    model_error = str(error)


try:
    feature_list = load_feature_list()

except Exception as error:
    feature_list = None
    feature_error = str(error)


# ============================================================
# 9. SHARED PROJECT HEADER
# ============================================================

def show_project_header():

    col1, col2 = st.columns([3, 1])

    with col1:

        st.markdown(
            '<div class="av-eyebrow">'
            'PREDICTIVE MAINTENANCE SYSTEM'
            '</div>',
            unsafe_allow_html=True
        )

        st.title("✈️ AeroVision Analytics")

        st.caption(
            "Intelligent Jet Engine Health Monitoring "
            "& Remaining Useful Life Estimation"
        )

    with col2:

        st.markdown(
            """
            <div style="text-align:right; padding-top:20px;">
                <span class="av-status">
                    NASA C-MAPSS | FD001
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )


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
# 10. WELCOME PAGE — HERO SECTION
# ============================================================

def show_landing_page():

    show_project_header()

    st.divider()

    hero_col1, hero_col2 = st.columns([1.2, 1])

    with hero_col1:

        st.markdown(
            """
            <div style="padding-top:25px;">

                <div class="av-eyebrow">
                    FLIGHT INTELLIGENCE PLATFORM
                </div>

                <h1 style="
                    font-size:42px;
                    line-height:1.15;
                    margin-top:14px;
                    margin-bottom:14px;
                ">
                    Predict Before<br>
                    Failure Happens.
                </h1>

                <p style="
                    font-size:17px;
                    line-height:1.7;
                    color:#60758D;
                    max-width:570px;
                ">
                    Estimate jet engine Remaining Useful Life
                    using machine learning and historical sensor
                    readings. Explore engine health and identify
                    potential maintenance needs.
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )

    with hero_col2:

        if IMAGE_PATH.exists():

            st.image(
                str(IMAGE_PATH),
                use_container_width=True
            )

        else:

            st.markdown(
                """
                <div class="av-card"
                     style="
                        height:260px;
                        display:flex;
                        flex-direction:column;
                        justify-content:center;
                        align-items:center;
                        background:linear-gradient(
                            135deg,#E7F4FF,#D5EAFB
                        );
                     ">

                    <div style="font-size:65px;">✈️</div>

                    <h3 style="margin-bottom:5px;">
                        AeroVision Analytics
                    </h3>

                    <p class="av-muted">
                        Jet Engine Intelligence
                    </p>

                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    # ========================================================
    # 11. SYSTEM OVERVIEW CARDS
    # ========================================================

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

    # ========================================================
    # 12. CSV UPLOAD PANEL
    # ========================================================

    st.subheader("Start Engine Analysis")

    st.write(
        "Upload historical engine sensor readings to generate "
        "Remaining Useful Life predictions."
    )

    upload_col, info_col = st.columns([1.5, 1])

    with upload_col:

        st.markdown(
            """
            <div class="av-card">

                <div class="av-eyebrow">
                    DATA INPUT
                </div>

                <h3>Upload Engine Sensor Data</h3>

                <p class="av-muted">
                    Select a CSV file containing engine operating
                    cycles and sensor readings.
                </p>

            </div>
            """,
            unsafe_allow_html=True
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
                    label="⬇️ Download Sample Dataset",
                    data=sample_file.read(),
                    file_name="sample_engine_sensor_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        if uploaded_file is not None:

            if uploaded_file.size > 200 * 1024 * 1024:

                st.error(
                    "The file exceeds the 200 MB application limit."
                )

            else:

                st.success(
                    f"File selected: {uploaded_file.name}"
                )

                st.caption(
                    f"File size: {uploaded_file.size / (1024 * 1024):.2f} MB"
                )

                if st.button(
                    "Proceed to Dashboard →",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        if not model_loaded:
                            raise ValueError(
                                "The XGBoost model could not be loaded: "
                                + model_error
                            )

                        if feature_list is None:
                            raise ValueError(
                                "The model feature list could not be loaded: "
                                + feature_error
                            )

                        # Read the uploaded CSV
                        sensor_data = pd.read_csv(
                            uploaded_file
                        )

                        # Validate and generate predictions
                        sensor_data, results = process_sensor_data(
                            sensor_data,
                            xgb_model,
                            feature_list
                        )

                        # Save data in session state
                        st.session_state.sensor_data = sensor_data
                        st.session_state.results = results
                        st.session_state.uploaded_filename = (
                            uploaded_file.name
                        )

                        # Navigate to dashboard
                        st.session_state.page = "dashboard"

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Unable to process the uploaded file: {error}"
                        )

    with info_col:

        st.markdown(
            """
            <div class="av-card">

                <div class="av-eyebrow">
                    PLATFORM CAPABILITIES
                </div>

                <h3>What You Can Explore</h3>

                <p>
                    <b style="color:#168ACB;">01 — RUL Prediction</b><br>
                    Estimate remaining engine operating cycles.
                </p>

                <p>
                    <b style="color:#168ACB;">02 — Sensor Analysis</b><br>
                    Examine historical sensor trends.
                </p>

                <p>
                    <b style="color:#168ACB;">03 — Engine Results</b><br>
                    Review predictions across all engines.
                </p>

                <p>
                    <b style="color:#168ACB;">04 — Overview</b><br>
                    Explore system and prediction summaries.
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )

    if not model_loaded:

        st.error(
            f"Model loading issue: {model_error}"
        )

    if feature_list is None:

        st.error(
            f"Feature loading issue: {feature_error}"
        )

    # ========================================================
    # 13. DASHBOARD INFORMATION
    # ========================================================

    st.divider()

    st.subheader("About the Platform")

    info1, info2 = st.columns(2)

    with info1:

        st.markdown(
            """
            **Engine RUL Prediction**

            Estimate the remaining useful life of an engine
            using a trained XGBoost machine learning model.

            **Sensor Monitoring**

            Examine historical engine sensor readings
            and their operating-cycle trends.
            """
        )

    with info2:

        st.markdown(
            """
            **Model Comparison**

            Planned enhancement for comparing multiple
            machine learning models.

            **Explainable AI**

            Planned enhancement for understanding the
            factors influencing model predictions.
            """
        )

    show_footer()


# ============================================================
# 14. DASHBOARD HEADER AND NAVIGATION
# ============================================================

def show_dashboard():

    show_project_header()

    st.divider()

    if st.session_state.results is None or st.session_state.sensor_data is None:

        st.warning(
            "No engine data is available. Please upload a CSV file first."
        )

        if st.button("Return to Welcome Page"):

            st.session_state.page = "landing"
            st.rerun()

        return

    results = st.session_state.results
    sensor_data = st.session_state.sensor_data

    st.markdown(
        f"""
        <div class="av-card">

            <div class="av-eyebrow">
                ANALYSIS SESSION
            </div>

            <h3 style="margin-bottom:5px;">
                Engine Monitoring Dashboard
            </h3>

            <p class="av-muted">
                Uploaded dataset: {st.session_state.uploaded_filename}
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button("← Back to Welcome Page"):

        st.session_state.page = "landing"
        st.rerun()

    st.markdown("### Dashboard Navigation")

    selected_section = st.radio(
        "Choose a dashboard section",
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
    # 15. OVERVIEW SECTION
    # ========================================================

    if selected_section == "Overview":

        st.subheader("Engine Fleet Overview")

        total_engines = len(results)

        average_rul = results[
            "Predicted RUL (Cycles)"
        ].mean()

        critical_count = (
            results["Predicted RUL (Cycles)"] <= 20
        ).sum()

        warning_count = (
            (results["Predicted RUL (Cycles)"] > 20) &
            (results["Predicted RUL (Cycles)"] <= 50)
        ).sum()

        healthy_count = (
            results["Predicted RUL (Cycles)"] > 50
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Engines Analysed",
                total_engines
            )

        with col2:

            st.metric(
                "Average Predicted RUL",
                f"{average_rul:.2f} cycles"
            )

        with col3:

            st.metric(
                "Critical Engines",
                int(critical_count)
            )

        with col4:

            st.metric(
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

        chart_data = health_distribution.set_index(
            "Health Status"
        )

        st.bar_chart(
            chart_data,
            y="Number of Engines",
            y_label="Number of Engines"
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
    # 16. RUL PREDICTION SECTION
    # ========================================================

    elif selected_section == "RUL Prediction":

        st.subheader("Individual Engine RUL Prediction")

        engine_options = results[
            "Engine Number"
        ].tolist()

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
        status_color = get_status_color(health_status)

        st.markdown(
            f"""
            <div class="av-card"
                 style="border-left:5px solid {status_color};">

                <div class="av-eyebrow">
                    ENGINE HEALTH ASSESSMENT
                </div>

                <h2 style="color:{status_color} !important;">
                    {health_status}
                </h2>

                <p>
                    {
                        "Immediate maintenance attention recommended."
                        if health_status == "Critical"
                        else
                        "Maintenance inspection recommended."
                        if health_status == "Warning"
                        else
                        "Higher estimated remaining useful life."
                    }
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )

        metric1, metric2 = st.columns(2)

        with metric1:

            st.metric(
                "Predicted Remaining Useful Life",
                f"{selected_rul:.2f} cycles"
            )

        with metric2:

            st.metric(
                "Current Operating Cycle",
                selected_cycle
            )

        st.caption(
            "The health thresholds are demonstration categories, "
            "not official aviation maintenance standards."
        )

    # ========================================================
    # 17. SENSOR ANALYSIS SECTION
    # ========================================================

    elif selected_section == "Sensor Analysis":

        st.subheader("Historical Sensor Analysis")

        engine_options = results[
            "Engine Number"
        ].tolist()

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
                    f"### {selected_sensor} — Engine {selected_engine}"
                )

                st.line_chart(
                    sensor_chart_data,
                    y=selected_sensor,
                    x_label="Operating Cycle",
                    y_label="Sensor Reading"
                )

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
    # 18. ENGINE RESULTS SECTION
    # ========================================================

    elif selected_section == "Engine Results":

        st.subheader("All Engine Prediction Results")

        display_results = results.copy()

        display_results["Health Status"] = (
            display_results["Predicted RUL (Cycles)"]
            .apply(get_engine_status)
        )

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
            label="⬇️ Download Prediction Results",
            data=csv_results,
            file_name="engine_rul_predictions.csv",
            mime="text/csv"
        )

    show_footer()


# ============================================================
# 19. APPLICATION PAGE CONTROL
# ============================================================

if st.session_state.page == "landing":

    show_landing_page()

elif st.session_state.page == "dashboard":

    show_dashboard()
