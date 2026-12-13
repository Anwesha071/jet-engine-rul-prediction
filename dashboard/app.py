
import sys
import html
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

APP_DIR = Path(__file__).resolve().parent

# Supports both root-level app.py and dashboard/app.py
PROJECT_DIR = (
    APP_DIR.parent
    if APP_DIR.name.lower() == "dashboard"
    else APP_DIR
)

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocessing import prepare_engine_features


def find_project_file(folder, filename):
    """Find an artifact in the project folder or dashboard folder."""
    candidates = [
        PROJECT_DIR / folder / filename,
        APP_DIR / folder / filename,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


MODEL_PATH = find_project_file("models", "xgboost_final.joblib")
FEATURE_PATH = find_project_file("models", "feature_list.json")
SAMPLE_DATA_PATH = find_project_file(
    "assets", "sample_engine_sensor_data.csv"
)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AeroVision Analytics | Engine Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# 3. DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>

    /* --------------------------------------------------------
       GLOBAL BACKGROUND
    -------------------------------------------------------- */

    .stApp {
        background:
            radial-gradient(
                circle at 15% 15%,
                rgba(79, 70, 229, 0.045),
                transparent 28%
            ),
            radial-gradient(
                circle at 85% 30%,
                rgba(14, 165, 233, 0.07),
                transparent 30%
            ),
            linear-gradient(
                135deg,
                #eaf7ff 0%,
                #f5faff 48%,
                #edf6fc 100%
            );

        color: #172033;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 100% !important;
        width: 100% !important;
        padding-top: 1.2rem !important;
        padding-bottom: 1rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    [data-testid="stAppViewContainer"] {
        background: transparent;
    }

    /* --------------------------------------------------------
       TYPOGRAPHY
    -------------------------------------------------------- */

    h1, h2, h3, h4 {
        color: #172033 !important;
        letter-spacing: -0.5px;
    }

    p, label, .stMarkdown {
        color: #526174;
    }

    .eyebrow {
        color: #5145c7;
        font-family: monospace;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .section-label {
        color: #536174;
        font-family: monospace;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
    }

    .muted-text {
        color: #758397;
        font-size: 0.88rem;
    }

    /* --------------------------------------------------------
       TOP NAVIGATION
    -------------------------------------------------------- */

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        background: rgba(255,255,255,0.92);
        border: 1px solid #e2eaf2;
        border-radius: 14px;
        padding: 15px 20px;
        margin-bottom: 22px;
        box-shadow: 0 3px 14px rgba(35, 55, 80, 0.035);
    }

    .brand {
        color: #164e75;
        font-size: 1.12rem;
        font-weight: 800;
    }

    .brand-subtitle {
        color: #66758a;
        font-family: monospace;
        font-size: 0.65rem;
        letter-spacing: 1px;
        margin-left: 12px;
    }

    .topbar-badge {
        display: inline-block;
        color: #526174;
        background: #f1f5f9;
        border: 1px solid #e1e8f0;
        border-radius: 20px;
        padding: 7px 12px;
        font-family: monospace;
        font-size: 0.7rem;
        font-weight: 700;
    }

    /* --------------------------------------------------------
       WELCOME HERO
    -------------------------------------------------------- */

    .hero {
        background: rgba(255,255,255,0.95);
        border: 1px solid #e1eaf2;
        border-radius: 18px;
        padding: 34px;
        margin-bottom: 24px;
        box-shadow: 0 6px 25px rgba(35, 55, 80, 0.04);
    }

    .hero h1 {
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 850;
        line-height: 1.12;
        margin: 0 0 12px 0;
    }

    .hero-description {
        max-width: 760px;
        color: #59687a;
        font-size: 0.98rem;
        line-height: 1.7;
    }

    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 18px;
    }

    .hero-tag {
        background: #f1f5ff;
        color: #5145c7;
        border: 1px solid #e1e5ff;
        border-radius: 7px;
        padding: 6px 10px;
        font-family: monospace;
        font-size: 0.68rem;
        font-weight: 700;
    }

    /* --------------------------------------------------------
       WHITE PANELS AND CARDS
    -------------------------------------------------------- */

    .panel {
        background: rgba(255,255,255,0.96);
        border: 1px solid #e2eaf2;
        border-radius: 15px;
        padding: 22px;
        box-shadow: 0 4px 16px rgba(35, 55, 80, 0.035);
        height: 100%;
    }

    .panel-title {
        color: #1c293c;
        font-size: 1.05rem;
        font-weight: 750;
        margin-bottom: 6px;
    }

    .panel-description {
        color: #718096;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .info-card {
        background: rgba(255,255,255,0.96);
        border: 1px solid #e2eaf2;
        border-radius: 13px;
        padding: 18px;
        min-height: 112px;
        box-shadow: 0 3px 12px rgba(35, 55, 80, 0.03);
    }

    .info-card-label {
        color: #758397;
        font-family: monospace;
        font-size: 0.66rem;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .info-card-value {
        color: #172033;
        font-size: 1.65rem;
        font-weight: 800;
        margin-top: 5px;
    }

    .info-card-detail {
        color: #5145c7;
        font-size: 0.76rem;
        margin-top: 4px;
    }

    .capability-card {
        background: rgba(255,255,255,0.95);
        border: 1px solid #e2eaf2;
        border-radius: 13px;
        padding: 18px;
        min-height: 150px;
    }

    .capability-number {
        color: #5145c7;
        font-family: monospace;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .capability-title {
        color: #1d293b;
        font-weight: 750;
        margin: 8px 0;
    }

    .capability-description {
        color: #68778a;
        font-size: 0.8rem;
        line-height: 1.55;
    }

    /* --------------------------------------------------------
       DATASET BANNER
    -------------------------------------------------------- */

    .dataset-banner {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 15px;
        background: rgba(255,255,255,0.96);
        border: 1px solid #e2eaf2;
        border-radius: 14px;
        padding: 17px 20px;
        margin-bottom: 18px;
    }

    .dataset-name {
        color: #1b293c;
        font-family: monospace;
        font-size: 0.95rem;
        font-weight: 750;
    }

    .dataset-detail {
        color: #68778a;
        font-size: 0.72rem;
        margin-top: 5px;
    }

    .status-pill {
        display: inline-block;
        padding: 6px 11px;
        border-radius: 20px;
        font-family: monospace;
        font-size: 0.67rem;
        font-weight: 800;
    }

    .critical-pill {
        background: #fff0f1;
        color: #d92d48;
    }

    .monitor-pill {
        background: #fff6e7;
        color: #b7791f;
    }

    .healthy-pill {
        background: #eafaf1;
        color: #16834b;
    }

    /* --------------------------------------------------------
       STREAMLIT WIDGETS
    -------------------------------------------------------- */

    div[data-testid="stFileUploader"] {
        background: #f8fbff;
        border: 1px dashed #cbd8e7;
        border-radius: 12px;
        padding: 12px;
    }

    div[data-testid="stDownloadButton"] button,
    div[data-testid="stButton"] button {
        border-radius: 9px;
        min-height: 42px;
        font-weight: 650;
    }

    div[data-testid="stButton"] button[kind="primary"] {
        background: #4b3dcc;
        border-color: #4b3dcc;
        color: white;
    }

    div[data-testid="stButton"] button[kind="primary"]:hover {
        background: #3f32b5;
        border-color: #3f32b5;
    }

    div[data-testid="stSelectbox"] > div > div {
        border-radius: 9px;
        border-color: #dce5ef;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #e1eaf2;
        border-radius: 11px;
        overflow: hidden;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2eaf2;
        border-radius: 12px;
        padding: 17px;
        box-shadow: 0 3px 12px rgba(35, 55, 80, 0.025);
    }

    div[data-testid="stMetricLabel"] {
        color: #718096;
    }

    div[data-testid="stMetricValue"] {
        color: #2635a8;
    }

    /* --------------------------------------------------------
       NAVIGATION
    -------------------------------------------------------- */

    div[role="radiogroup"] {
        background: rgba(255,255,255,0.96);
        border: 1px solid #e2eaf2;
        border-radius: 12px;
        padding: 8px 12px;
        gap: 8px;
    }

    div[role="radiogroup"] label {
        background: transparent;
        border-radius: 8px;
        padding: 7px 12px;
    }

    /* --------------------------------------------------------
       FOOTER AND DIVIDERS
    -------------------------------------------------------- */

    hr {
        border-color: #dce6ef;
        margin-top: 24px;
        margin-bottom: 24px;
    }

    .footer {
        text-align: center;
        color: #718096;
        font-family: monospace;
        font-size: 0.68rem;
        line-height: 1.8;
        padding: 18px 0 8px 0;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. SESSION STATE
# ============================================================

if "sensor_data" not in st.session_state:
    st.session_state.sensor_data = None

if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None

if "active_view" not in st.session_state:
    st.session_state.active_view = "Welcome"


# ============================================================
# 5. LOAD MODEL AND FEATURE LIST
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_list():
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature list not found: {FEATURE_PATH}"
        )

    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        features = json.load(file)

    if not isinstance(features, list) or len(features) != 22:
        raise ValueError(
            "The feature list must contain exactly 22 features."
        )

    if len(set(features)) != len(features):
        raise ValueError("Duplicate features found in feature_list.json.")

    return features


model_loaded = False
xgb_model = None
feature_list = None
model_error = None

try:
    xgb_model = load_model()
    feature_list = load_feature_list()
    model_loaded = True

except Exception as error:
    model_error = str(error)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def safe_html(value):
    """Escape dynamic text before placing it in HTML."""
    return html.escape(str(value))


def classify_rul(rul):
    """
    Demonstration health categories.

    These are project display thresholds, not official
    aviation maintenance standards.
    """
    if rul < 30:
        return "Critical"

    if rul <= 75:
        return "Monitor"

    return "Healthy"


def status_class(status):
    if status == "Critical":
        return "critical-pill"

    if status == "Monitor":
        return "monitor-pill"

    return "healthy-pill"


def prepare_predictions(sensor_data):
    """Run the existing preprocessing and XGBoost pipeline."""

    if not model_loaded:
        raise RuntimeError(
            f"The prediction model is unavailable: {model_error}"
        )

    required_columns = [
        "unit_number",
        "time_in_cycles",
    ]

    missing = [
        col for col in required_columns
        if col not in sensor_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = sensor_data.copy()

    data["unit_number"] = pd.to_numeric(
        data["unit_number"], errors="coerce"
    )

    data["time_in_cycles"] = pd.to_numeric(
        data["time_in_cycles"], errors="coerce"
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

    data = data.sort_values(
        ["unit_number", "time_in_cycles"]
    ).reset_index(drop=True)

    engine_features = prepare_engine_features(data)

    if engine_features.empty:
        raise ValueError(
            "The preprocessing pipeline returned no engine features."
        )

    missing_features = [
        col for col in feature_list
        if col not in engine_features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_input = engine_features[feature_list]

    predictions = xgb_model.predict(X_input)

    predictions = pd.Series(
        predictions,
        index=engine_features.index
    ).clip(0, 125)

    results = pd.DataFrame({
        "Engine Number": engine_features["unit_number"].values,
        "Current Cycle": engine_features["time_in_cycles"].values,
        "Predicted RUL": predictions.round(2).values,
    })

    results["Health Status"] = results["Predicted RUL"].apply(
        classify_rul
    )

    return data, engine_features, results


def build_rul_trajectory(engine_history):
    """
    Generate actual historical RUL predictions by repeatedly
    applying the existing preprocessing and trained model to
    progressively longer sensor histories.

    The function samples at most 60 operating cycles to keep
    dashboard performance reasonable.
    """

    history = engine_history.sort_values(
        "time_in_cycles"
    ).copy()

    cycles = history["time_in_cycles"].dropna().unique()

    if len(cycles) == 0:
        return pd.DataFrame()

    if len(cycles) > 60:
        positions = [
            round(i * (len(cycles) - 1) / 59)
            for i in range(60)
        ]
        cycles = cycles[positions]

    trajectory = []

    for cycle in cycles:

        history_prefix = history[
            history["time_in_cycles"] <= cycle
        ].copy()

        try:
            features = prepare_engine_features(history_prefix)

            if features.empty:
                continue

            X = features[feature_list]

            predicted_rul = float(
                xgb_model.predict(X)[0]
            )

            predicted_rul = max(
                0,
                min(125, predicted_rul)
            )

            trajectory.append({
                "Operating Cycle": cycle,
                "Predicted RUL": predicted_rul,
                "Critical Threshold": 30,
            })

        except Exception:
            continue

    return pd.DataFrame(trajectory)


def show_top_sensor_changes(engine_history):
    """Show the largest observed percentage changes in sensor readings."""

    sensor_columns = [
        col for col in engine_history.columns
        if col.startswith("sensor_")
    ]

    changes = []

    for sensor in sensor_columns:

        values = pd.to_numeric(
            engine_history[sensor],
            errors="coerce"
        ).dropna()

        if len(values) < 2:
            continue

        first_value = float(values.iloc[0])
        last_value = float(values.iloc[-1])

        denominator = abs(first_value)

        if denominator < 0.000001:
            continue

        percentage = (
            (last_value - first_value) / denominator
        ) * 100

        changes.append({
            "Sensor": sensor.replace("_", " ").title(),
            "Change (%)": percentage,
        })

    if not changes:
        st.info("Not enough sensor readings to calculate changes.")
        return

    changes = sorted(
        changes,
        key=lambda item: abs(item["Change (%)"]),
        reverse=True
    )[:3]

    for index, item in enumerate(changes, start=1):

        direction = "+" if item["Change (%)"] >= 0 else ""

        st.markdown(
            f"""
            <div class="panel" style="
                padding: 11px 14px;
                margin-bottom: 8px;
                display:flex;
                justify-content:space-between;
                align-items:center;
            ">
                <span style="color:#435166;font-size:0.85rem;">
                    {safe_html(item["Sensor"])}
                </span>
                <span style="
                    color:#5145c7;
                    font-family:monospace;
                    font-weight:800;
                ">
                    {direction}{item["Change (%)"]:.2f}%
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_footer():
    st.markdown(
        """
        <div class="footer">
            ACADEMIC MACHINE LEARNING PROJECT · AEROVISION ANALYTICS
            <br>
            Predictions are research estimates, not certified aviation
            maintenance assessments.
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_topbar(dashboard_mode=False):

    left, right = st.columns([3, 2])

    with left:
        st.markdown(
            """
            <div style="padding:8px 0;">
                <span class="brand">✈ AeroVision Analytics</span>
                <span class="brand-subtitle">
                    INTELLIGENT JET ENGINE HEALTH MONITORING
                    & RUL ESTIMATION
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div style="text-align:right;padding:8px 0;">
                <span class="topbar-badge">
                    ● NASA C-MAPSS / FD001
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# 7. WELCOME PAGE
# ============================================================

def show_welcome_page():

    show_topbar()

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">
                INTELLIGENT JET ENGINE HEALTH MONITORING
                & REMAINING USEFUL LIFE ESTIMATION
            </div>

            <h1>Predict Before Failure Happens.</h1>

            <div class="hero-description">
                Catch gradual turbofan degradation early by estimating
                Remaining Useful Life from historical operating cycles
                and sensor readings. Inspect engine health trends and
                explore maintenance insights through an interactive
                analytical workspace.
            </div>

            <div class="hero-tags">
                <span class="hero-tag">XGBOOST MODEL</span>
                <span class="hero-tag">22 ENGINEERED FEATURES</span>
                <span class="hero-tag">NASA C-MAPSS FD001</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-label">SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    overview_cards = [
        ("DATASET", "NASA FD001", "100 Training Engines"),
        ("MODEL INPUT FEATURES", "22", "17 Original + 5 Rolling"),
        ("PREDICTION MODEL", "XGBoost", "Piecewise RUL Regressor"),
    ]

    for column, card in zip(
        [col1, col2, col3],
        overview_cards
    ):

        with column:
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-label">
                        {safe_html(card[0])}
                    </div>
                    <div class="info-card-value">
                        {safe_html(card[1])}
                    </div>
                    <div class="info-card-detail">
                        {safe_html(card[2])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.write("")

    upload_col, capability_col = st.columns(
        [1, 1],
        gap="large"
    )

    with upload_col:

        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">
                    Start Engine Analysis
                </div>
                <div class="panel-description">
                    Upload a telemetry CSV or load the sample FD001
                    dataset to inspect remaining useful life estimates.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        st.markdown(
            '<div class="section-label">UPLOAD ENGINE SENSOR DATA</div>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Select a CSV file containing engine operating cycles "
            "and sensor readings.",
            type=["csv"],
            key="engine_csv_upload",
        )

        if uploaded_file is not None:

            try:
                uploaded_data = pd.read_csv(uploaded_file)

                if uploaded_data.empty:
                    raise ValueError("The uploaded file is empty.")

                st.session_state.sensor_data = uploaded_data
                st.session_state.dataset_name = uploaded_file.name

                st.success("Sensor dataset uploaded successfully.")

            except Exception as error:
                st.error(f"Unable to read CSV: {error}")

        button_col1, button_col2 = st.columns(2)

        with button_col1:

            if st.button(
                "Load Sample FD001 Data",
                type="primary",
                use_container_width=True,
            ):

                if SAMPLE_DATA_PATH.exists():

                    try:
                        st.session_state.sensor_data = pd.read_csv(
                            SAMPLE_DATA_PATH
                        )

                        st.session_state.dataset_name = (
                            "NASA_FD001_sample_telemetry.csv"
                        )

                        st.session_state.active_view = (
                            "RUL Prediction"
                        )

                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Unable to load sample data: {error}"
                        )

                else:
                    st.error(
                        "Sample CSV not found. Check the assets folder."
                    )

        with button_col2:

            if SAMPLE_DATA_PATH.exists():

                with open(SAMPLE_DATA_PATH, "rb") as sample_file:

                    st.download_button(
                        "↓ Download Sample",
                        data=sample_file,
                        file_name="sample_engine_sensor_data.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

        st.caption(
            "Data is processed in-session using the existing "
            "22-feature preprocessing pipeline and trained model."
        )

        if not model_loaded:
            st.error(
                f"Model loading issue: {model_error}"
            )

    with capability_col:

        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">
                    Platform Capabilities
                </div>
                <div class="panel-description">
                    Four analytical dashboard views.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        capability_data = [
            (
                "01 · CYCLE PROGNOSTICS",
                "RUL Prediction",
                "Estimate remaining cycles and maintenance urgency.",
            ),
            (
                "02 · TELEMETRY SIGNALS",
                "Sensor Analysis",
                "Compare raw sensor readings with rolling averages.",
            ),
            (
                "03 · FLEET DIAGNOSTICS",
                "Engine Results",
                "Review and filter predictions across all engines.",
            ),
            (
                "04 · EXECUTIVE SUMMARY",
                "Overview",
                "Explore fleet health distribution and model configuration.",
            ),
        ]

        for start in [0, 2]:

            c1, c2 = st.columns(2)

            for column, item in zip(
                [c1, c2],
                capability_data[start:start + 2]
            ):

                with column:
                    st.markdown(
                        f"""
                        <div class="capability-card">
                            <div class="capability-number">
                                {safe_html(item[0])}
                            </div>
                            <div class="capability-title">
                                {safe_html(item[1])}
                            </div>
                            <div class="capability-description">
                                {safe_html(item[2])}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.write("")

    st.write("")

    st.markdown(
        """
        <div class="panel">
            <div class="section-label">
                ABOUT THE PLATFORM · ACTIVE CORE
            </div>
            <br>
            <b>Engine RUL Prediction</b>
            <p class="panel-description">
                Estimate remaining useful life using a trained
                XGBoost machine learning model.
            </p>

            <b>Sensor Monitoring</b>
            <p class="panel-description">
                Inspect historical sensor channels and rolling
                averages to examine operating trends.
            </p>

            <hr>

            <div class="section-label">
                PLANNED ENHANCEMENTS
            </div>
            <br>
            <b>Model Comparison</b>
            <p class="panel-description">
                Future enhancement for comparing multiple
                machine learning models.
            </p>

            <b>Explainable AI</b>
            <p class="panel-description">
                Future enhancement for understanding factors
                influencing model predictions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    show_footer()


# ============================================================
# 8. DASHBOARD DATA PROCESSING
# ============================================================

def show_dashboard(sensor_data, results):

    show_topbar(dashboard_mode=True)

    dataset_name = (
        st.session_state.dataset_name
        or "Uploaded Engine Sensor Dataset"
    )

    engine_count = len(results)
    total_readings = len(sensor_data)

    st.markdown(
        f"""
        <div class="dataset-banner">
            <div>
                <div class="dataset-detail">
                    ACTIVE DATASET · {engine_count} ENGINES
                    · {total_readings} SENSOR RECORDS
                </div>
                <div class="dataset-name">
                    {safe_html(dataset_name)}
                </div>
            </div>
            <div>
                <span class="topbar-badge">
                    22 XGBOOST FEATURES
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_options = [
        "Welcome",
        "RUL Prediction",
        "Sensor Analysis",
        "Engine Results",
        "Overview",
    ]

    if st.session_state.active_view not in nav_options:
        st.session_state.active_view = "RUL Prediction"

    selected_view = st.radio(
        "Dashboard Navigation",
        options=nav_options,
        horizontal=True,
        label_visibility="collapsed",
        key="dashboard_navigation",
    )

    st.session_state.active_view = selected_view

    st.write("")

    if selected_view == "Welcome":
        show_welcome_page()
        return

    if selected_view == "RUL Prediction":
        show_rul_prediction(sensor_data, results)

    elif selected_view == "Sensor Analysis":
        show_sensor_analysis(sensor_data, results)

    elif selected_view == "Engine Results":
        show_engine_results(results)

    elif selected_view == "Overview":
        show_overview(sensor_data, results)

    show_footer()


# ============================================================
# 9. RUL PREDICTION VIEW
# ============================================================

def show_rul_prediction(sensor_data, results):

    st.markdown(
        "## RUL Prediction"
    )

    st.caption(
        "Engine-level Remaining Useful Life estimates and "
        "historical prediction trajectory."
    )

    engine_options = results["Engine Number"].tolist()

    selected_engine = st.selectbox(
        "Select Active Engine",
        options=engine_options,
        format_func=lambda value: f"Engine {int(value)}",
        key="rul_engine_selector",
    )

    selected_result = results[
        results["Engine Number"] == selected_engine
    ].iloc[0]

    selected_rul = float(
        selected_result["Predicted RUL"]
    )

    current_cycle = int(
        selected_result["Current Cycle"]
    )

    health_status = selected_result["Health Status"]

    engine_history = sensor_data[
        sensor_data["unit_number"] == selected_engine
    ].sort_values("time_in_cycles")

    st.write("")

    left, right = st.columns(
        [0.85, 1.45],
        gap="large"
    )

    with left:

        st.markdown(
            """
            <div class="panel">
                <div class="section-label">
                    ENGINE PROGNOSIS
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        st.metric(
            "Estimated Remaining Useful Life",
            f"{selected_rul:.1f} cycles",
        )

        st.markdown(
            f"""
            <span class="status-pill {status_class(health_status)}">
                {safe_html(health_status.upper())}
            </span>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        if health_status == "Critical":

            st.error(
                "Low estimated RUL. Prioritize review of this "
                "engine's condition and maintenance requirements."
            )

        elif health_status == "Monitor":

            st.warning(
                "Monitor this engine and review its sensor trends."
            )

        else:

            st.success(
                "The model estimates a higher remaining useful life."
            )

        st.metric(
            "Current Operating Cycle",
            current_cycle,
        )

        st.metric(
            "Historical Sensor Records",
            len(engine_history),
        )

        st.caption(
            "Health categories use project demonstration thresholds: "
            "below 30 = Critical, 30–75 = Monitor, above 75 = Healthy. "
            "These are not official aviation maintenance standards."
        )

        st.markdown(
            "#### Largest Observed Sensor Changes"
        )

        show_top_sensor_changes(engine_history)

    with right:

        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">
                    Predicted RUL Degradation Trajectory
                </div>
                <div class="panel-description">
                    Model predictions generated from progressively
                    longer historical sensor records.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        trajectory = build_rul_trajectory(
            engine_history
        )

        if not trajectory.empty:

            chart_data = trajectory.set_index(
                "Operating Cycle"
            )

            st.line_chart(
                chart_data[
                    ["Predicted RUL", "Critical Threshold"]
                ],
                height=370,
                y_label="Remaining Useful Life (Cycles)",
            )

            st.caption(
                "The line represents actual model predictions from "
                "historical sensor prefixes. It is not a calibrated "
                "confidence interval."
            )

        else:

            st.info(
                "A historical RUL trajectory could not be generated "
                "from the available records."
            )


# ============================================================
# 10. SENSOR ANALYSIS VIEW
# ============================================================

def show_sensor_analysis(sensor_data, results):

    st.markdown(
        "## Historical Sensor Telemetry & Rolling Feature Analysis"
    )

    st.caption(
        "Compare raw operating-cycle readings with a five-cycle "
        "rolling average for the selected engine."
    )

    engine_options = results["Engine Number"].tolist()

    engine_col, sensor_col, rolling_col = st.columns(
        [1, 1.5, 1]
    )

    with engine_col:

        selected_engine = st.selectbox(
            "Select Engine",
            options=engine_options,
            format_func=lambda value: f"Engine {int(value)}",
            key="sensor_engine_selector",
        )

    engine_history = sensor_data[
        sensor_data["unit_number"] == selected_engine
    ].sort_values("time_in_cycles")

    sensor_options = [
        col for col in engine_history.columns
        if col.startswith("sensor_")
    ]

    with sensor_col:

        if sensor_options:

            selected_sensor = st.selectbox(
                "Select Sensor",
                options=sensor_options,
                key="sensor_channel_selector",
            )

        else:
            selected_sensor = None

    with rolling_col:

        show_rolling = st.checkbox(
            "Show 5-Cycle Rolling Mean",
            value=True,
        )

    if selected_sensor is None:
        st.warning("No sensor columns were found.")
        return

    chart_data = engine_history[
        ["time_in_cycles", selected_sensor]
    ].copy()

    chart_data[selected_sensor] = pd.to_numeric(
        chart_data[selected_sensor],
        errors="coerce",
    )

    chart_data = chart_data.dropna()

    if chart_data.empty:
        st.info("No valid sensor readings are available.")
        return

    chart_data = chart_data.sort_values(
        "time_in_cycles"
    )

    chart_data = chart_data.set_index(
        "time_in_cycles"
    )

    chart_data = chart_data.rename(
        columns={
            selected_sensor: "Raw Sensor Reading"
        }
    )

    if show_rolling:

        chart_data["5-Cycle Rolling Mean"] = (
            chart_data["Raw Sensor Reading"]
            .rolling(window=5, min_periods=1)
            .mean()
        )

    st.write("")

    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">
                Sensor Telemetry Trend
            </div>
            <div class="panel-description">
                Historical sensor measurements across operating cycles.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.line_chart(
        chart_data,
        height=430,
        y_label="Sensor Reading",
    )

    st.write("")

    first_value = float(
        chart_data["Raw Sensor Reading"].iloc[0]
    )

    latest_value = float(
        chart_data["Raw Sensor Reading"].iloc[-1]
    )

    mean_value = float(
        chart_data["Raw Sensor Reading"].mean()
    )

    min_value = float(
        chart_data["Raw Sensor Reading"].min()
    )

    max_value = float(
        chart_data["Raw Sensor Reading"].max()
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric("Latest Reading", f"{latest_value:.3f}")

    with metric2:
        st.metric("Average Reading", f"{mean_value:.3f}")

    with metric3:
        st.metric("Minimum Reading", f"{min_value:.3f}")

    with metric4:
        st.metric("Maximum Reading", f"{max_value:.3f}")

    st.caption(
        f"Displaying {selected_sensor} for Engine "
        f"{int(selected_engine)}. "
        f"First reading: {first_value:.3f}."
    )


# ============================================================
# 11. ENGINE RESULTS VIEW
# ============================================================

def show_engine_results(results):

    st.markdown(
        "## Fleet Engine Results"
    )

    st.caption(
        "Review, search, and filter engine-level RUL predictions."
    )

    total_engines = len(results)

    critical_count = (
        results["Health Status"] == "Critical"
    ).sum()

    monitor_count = (
        results["Health Status"] == "Monitor"
    ).sum()

    healthy_count = (
        results["Health Status"] == "Healthy"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Engines", total_engines)

    with c2:
        st.metric("Critical", int(critical_count))

    with c3:
        st.metric("Monitor", int(monitor_count))

    with c4:
        st.metric("Healthy", int(healthy_count))

    st.write("")

    filter_col, search_col = st.columns([1, 2])

    with filter_col:

        selected_tier = st.selectbox(
            "Filter by Health Status",
            [
                "All",
                "Critical",
                "Monitor",
                "Healthy",
            ],
        )

    with search_col:

        search_value = st.text_input(
            "Search Engine Number",
            placeholder="Enter an engine number...",
        )

    filtered_results = results.copy()

    if selected_tier != "All":

        filtered_results = filtered_results[
            filtered_results["Health Status"] == selected_tier
        ]

    if search_value.strip():

        filtered_results = filtered_results[
            filtered_results["Engine Number"]
            .astype(str)
            .str.contains(search_value.strip(), na=False)
        ]

    st.caption(
        f"Showing {len(filtered_results)} of {total_engines} engines."
    )

    display_results = filtered_results.rename(
        columns={
            "Predicted RUL": "Predicted RUL (Cycles)"
        }
    )

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True,
    )

    csv_data = filtered_results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "↓ Export Filtered Predictions (CSV)",
        data=csv_data,
        file_name="engine_rul_predictions.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# 12. OVERVIEW VIEW
# ============================================================

def show_overview(sensor_data, results):

    st.markdown(
        "## System Overview"
    )

    st.caption(
        "Fleet health distribution, prediction summaries, "
        "and machine learning configuration."
    )

    total_engines = len(results)

    critical_count = int(
        (results["Health Status"] == "Critical").sum()
    )

    monitor_count = int(
        (results["Health Status"] == "Monitor").sum()
    )

    healthy_count = int(
        (results["Health Status"] == "Healthy").sum()
    )

    average_rul = float(
        results["Predicted RUL"].mean()
    )

    average_cycle = float(
        results["Current Cycle"].mean()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Analysed Engines", total_engines)

    with col2:
        st.metric("Average Predicted RUL", f"{average_rul:.2f}")

    with col3:
        st.metric("Average Current Cycle", f"{average_cycle:.1f}")

    with col4:
        st.metric("Sensor Records", len(sensor_data))

    st.write("")

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">
                    Fleet Health Distribution
                </div>
                <div class="panel-description">
                    Number of engines in each project health category.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        health_data = pd.DataFrame({
            "Health Category": [
                "Critical",
                "Monitor",
                "Healthy",
            ],
            "Engine Count": [
                critical_count,
                monitor_count,
                healthy_count,
            ],
        })

        st.bar_chart(
            health_data.set_index("Health Category"),
            height=320,
        )

    with right:

        st.markdown(
            """
            <div class="panel">
                <div class="panel-title">
                    Prediction Summary
                </div>
                <div class="panel-description">
                    Distribution of estimated remaining useful life.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.bar_chart(
            results.set_index("Engine Number")[
                ["Predicted RUL"]
            ],
            height=320,
        )

    st.write("")

    st.markdown(
        """
        <div class="panel">
            <div class="section-label">
                MODEL CONFIGURATION
            </div>
            <br>
            <b>Prediction Algorithm</b>
            <p class="panel-description">
                XGBoost Regression
            </p>

            <b>Dataset</b>
            <p class="panel-description">
                NASA C-MAPSS FD001
            </p>

            <b>Input Features</b>
            <p class="panel-description">
                22 engineered features: 17 selected original features
                and 5 rolling-window features.
            </p>

            <b>Feature Preparation</b>
            <p class="panel-description">
                Existing preprocessing module with five-cycle
                rolling calculations.
            </p>

            <b>Prediction Output</b>
            <p class="panel-description">
                Remaining Useful Life in operating cycles,
                capped at 125 cycles.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 13. MAIN APPLICATION
# ============================================================

if st.session_state.sensor_data is None:

    show_welcome_page()

else:

    try:

        if not model_loaded:
            raise RuntimeError(
                f"Unable to load model or features: {model_error}"
            )

        processed_data, engine_features, prediction_results = (
            prepare_predictions(
                st.session_state.sensor_data
            )
        )

        show_dashboard(
            processed_data,
            prediction_results
        )

    except Exception as error:

        show_topbar()

        st.error(
            f"Unable to process the engine dataset: {error}"
        )

        st.info(
            "Please check that the uploaded CSV contains the "
            "required engine identifiers, operating cycles, "
            "and sensor columns expected by preprocessing.py."
        )

        if st.button("Return to Welcome Page"):
            st.session_state.sensor_data = None
            st.session_state.dataset_name = None
            st.session_state.active_view = "Welcome"
            st.rerun()
