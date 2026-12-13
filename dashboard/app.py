
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocessing import prepare_engine_features


# ============================================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# ============================================================

st.set_page_config(
    page_title="AeroVision Analytics | Engine Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_final.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_list.json"
SAMPLE_DATA_PATH = BASE_DIR / "assets" / "sample_engine_sensor_data.csv"


# ============================================================
# 2. AEROVISION DESIGN SYSTEM
# ============================================================

def inject_design_system():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --av-ink: #0F1D33;
            --av-muted: #64748B;
            --av-blue: #0284C7;
            --av-blue-dark: #0369A1;
            --av-line: rgba(203, 213, 225, 0.82);
            --av-surface: rgba(255, 255, 255, 0.92);
            --av-canvas: #F5F8FC;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background-color: var(--av-canvas);
            background-image:
                radial-gradient(ellipse 65% 48% at 18% 12%,
                    rgba(14,165,233,.12), transparent 70%),
                radial-gradient(ellipse 55% 45% at 85% 22%,
                    rgba(56,189,248,.09), transparent 68%),
                linear-gradient(180deg,
                    rgba(224,242,254,.48) 0%,
                    rgba(248,250,252,.22) 48%,
                    rgba(241,245,249,.68) 100%),
                radial-gradient(rgba(148,163,184,.25) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 100% 100%, 24px 24px;
            color: var(--av-ink);
        }

        /* Full-width page layout */
        .block-container {
            max-width: 100% !important;
            width: 100% !important;
            padding-top: 2.4rem !important;
            padding-bottom: 2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            margin: 0 !important;
        }

        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {
            width: 100% !important;
            max-width: 100% !important;
        }

        [data-testid="stHorizontalBlock"] {
            width: 100% !important;
            max-width: 100% !important;
        }

        [data-testid="column"] {
            min-width: 0 !important;
        }

        /* Typography */
        h1, h2, h3, h4 {
            color: var(--av-ink) !important;
            font-family: 'Inter', sans-serif !important;
            letter-spacing: -0.035em;
        }

        h1 {
            font-size: clamp(2.2rem, 3.6vw, 2.85rem) !important;
            font-weight: 800 !important;
            line-height: 1.14 !important;
        }

        h2 {
            font-size: 1.5rem !important;
            font-weight: 750 !important;
        }

        h3 {
            font-size: 1.05rem !important;
            font-weight: 700 !important;
        }

        p, label, .stCaption {
            color: var(--av-muted);
        }

        [data-testid="stVerticalBlock"] {
            gap: 0.85rem;
        }

        [data-testid="stHorizontalBlock"] {
            gap: 1rem;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background: rgba(255,255,255,.94);
            border: 1px solid var(--av-line);
            border-radius: 14px;
            padding: 16px 17px;
            min-height: 108px;
            box-shadow: 0 5px 16px rgba(15,35,60,.045);
        }

        [data-testid="stMetricLabel"] {
            color: #64748B !important;
            font-size: .72rem !important;
            font-family: 'JetBrains Mono', monospace;
            text-transform: uppercase;
            letter-spacing: .055em;
        }

        [data-testid="stMetricValue"] {
            color: #14243A !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.25rem !important;
            font-weight: 700;
        }

        /* Buttons */
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 10px;
            min-height: 2.7rem;
            font-weight: 700;
            border: 1px solid #D5E0ED;
            transition: all 160ms ease;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(105deg, #0284C7, #2563EB);
            border: 0;
            color: white;
            box-shadow: 0 6px 16px rgba(2,132,199,.18);
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: #0284C7;
            transform: translateY(-1px);
        }

        /* File uploader */
        [data-testid="stFileUploader"] {
            background: rgba(248,250,252,.92);
            border: 1.5px dashed #AFC3D8;
            border-radius: 13px;
            padding: 10px 12px;
        }

        [data-testid="stFileUploader"]:hover {
            border-color: #0284C7;
        }

        /* Welcome page navigation */
        .av-topbar {
            background: rgba(255,255,255,.88);
            border: 1px solid rgba(203,213,225,.82);
            border-radius: 15px;
            padding: 12px 17px;
            min-height: 58px;
            box-shadow: 0 5px 18px rgba(15,35,60,.045);
            backdrop-filter: blur(14px);
        }

        .av-brand {
            color: #10233E;
            font-size: 1.02rem;
            font-weight: 800;
            letter-spacing: -.035em;
        }

        .av-brand-mark {
            display: inline-flex;
            width: 32px;
            height: 32px;
            align-items: center;
            justify-content: center;
            margin-right: 9px;
            border-radius: 10px;
            color: white;
            background: linear-gradient(135deg,#0284C7,#2563EB);
            vertical-align: middle;
        }

        .av-nav-meta {
            color: #64748B;
            font-family: 'JetBrains Mono', monospace;
            font-size: .67rem;
            font-weight: 600;
            letter-spacing: .045em;
            text-align: right;
        }

        /* Labels and chips */
        .av-eyebrow {
            color: #0369A1;
            font-family: 'JetBrains Mono', monospace;
            font-size: .69rem;
            font-weight: 700;
            letter-spacing: .105em;
            line-height: 1.6;
            text-transform: uppercase;
            margin-bottom: .55rem;
        }

        .av-lead {
            color: #586A80;
            font-size: .96rem;
            line-height: 1.75;
            max-width: 650px;
        }

        .av-chip {
            display: inline-block;
            padding: 6px 10px;
            margin: 3px 5px 3px 0;
            border-radius: 8px;
            background: #EAF5FC;
            border: 1px solid #D4EAF8;
            color: #075985;
            font-family: 'JetBrains Mono', monospace;
            font-size: .65rem;
            font-weight: 700;
            letter-spacing: .02em;
        }

        .av-section-kicker {
            color: #64748B;
            font-family: 'JetBrains Mono', monospace;
            font-size: .68rem;
            font-weight: 700;
            letter-spacing: .09em;
            text-transform: uppercase;
        }

        /* Cards */
        .av-card {
            background: var(--av-surface);
            border: 1px solid var(--av-line);
            border-radius: 14px;
            padding: 17px 16px;
            box-shadow: 0 5px 18px rgba(15,35,60,.045);
        }

        .av-capability {
            min-height: 150px;
            height: 100%;
            background: rgba(255,255,255,.91);
            border: 1px solid var(--av-line);
            border-radius: 14px;
            padding: 17px 16px;
            box-shadow: 0 5px 15px rgba(15,35,60,.035);
            transition: transform 160ms ease, box-shadow 160ms ease;
        }

        .av-capability:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 23px rgba(15,35,60,.07);
        }

        .av-cap-number {
            color: #0284C7;
            font-family: 'JetBrains Mono', monospace;
            font-size: .70rem;
            font-weight: 800;
            letter-spacing: .06em;
        }

        .av-cap-title {
            color: #152943;
            font-size: .91rem;
            font-weight: 750;
            margin: 10px 0 6px;
        }

        .av-cap-desc {
            color: #64748B;
            font-size: .77rem;
            line-height: 1.55;
            min-height: 38px;
        }

        .av-cap-foot {
            color: #94A3B8;
            border-top: 1px solid #EDF1F5;
            margin-top: 13px;
            padding-top: 10px;
            font-family: 'JetBrains Mono', monospace;
            font-size: .58rem;
            letter-spacing: .065em;
        }

        /* Dashboard active dataset banner */
        .av-status-banner {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 20px;
            background: linear-gradient(110deg, #10243F, #16466D);
            border: 1px solid rgba(125, 211, 252, .25);
            border-radius: 15px;
            padding: 19px 23px;
            color: white;
            box-shadow: 0 8px 24px rgba(15, 35, 60, .10);
        }

        .av-status-item {
            min-width: 130px;
            flex: 1;
        }

        .av-status-label {
            color: #93C5FD;
            font-family: 'JetBrains Mono', monospace;
            font-size: .64rem;
            font-weight: 700;
            letter-spacing: .10em;
            text-transform: uppercase;
        }

        .av-status-value {
            color: white;
            font-size: .98rem;
            font-weight: 750;
            margin-top: 6px;
            overflow-wrap: anywhere;
        }

        .av-status-detail {
            color: #B8C9DC;
            font-size: .70rem;
            margin-top: 4px;
        }

        /* Dashboard navigation */
        div[role="radiogroup"] {
            gap: 8px;
        }

        div[role="radiogroup"] label {
            background: rgba(255,255,255,.91);
            border: 1px solid #D8E3EE;
            border-radius: 9px;
            padding: 8px 15px;
            transition: all .18s ease;
        }

        div[role="radiogroup"] label:hover {
            border-color: #0284C7;
            background: #EFF8FF;
        }

        /* Data tables */
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--av-line);
            border-radius: 13px;
            overflow: hidden;
        }

        /* Footer */
        .av-footer {
            color: #8290A3;
            font-size: .72rem;
            line-height: 1.65;
            text-align: center;
            padding-top: .4rem;
        }

        hr {
            border-color: rgba(203,213,225,.72);
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.5rem !important;
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }

            h1 {
                font-size: 2rem !important;
            }

            .av-nav-meta {
                font-size: .58rem;
            }

            .av-status-banner {
                gap: 14px;
                padding: 16px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_design_system()


# ============================================================
# 3. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "page": "welcome",
    "sensor_data": None,
    "results": None,
    "uploaded_filename": None,
    "active_section": "Overview",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 4. LOAD TRAINED MODEL AND FEATURE LIST
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_list():
    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        features = json.load(file)

    if not isinstance(features, list) or len(features) != 22:
        raise ValueError(
            "The feature list must contain exactly 22 features."
        )

    if not all(isinstance(feature, str) for feature in features):
        raise ValueError("Every feature name must be a string.")

    if len(set(features)) != len(features):
        raise ValueError(
            "Duplicate feature names were found in feature_list.json."
        )

    return features


try:
    xgb_model = load_model()
    model_error = None
except Exception as error:
    xgb_model = None
    model_error = str(error)

try:
    feature_list = load_feature_list()
    feature_error = None
except Exception as error:
    feature_list = None
    feature_error = str(error)

model_loaded = xgb_model is not None


# ============================================================
# 5. PREDICTION AND DATA VALIDATION
# ============================================================

def get_engine_status(rul):
    if rul <= 20:
        return "Critical"
    if rul <= 50:
        return "Warning"
    return "Healthy"


def process_sensor_data(sensor_data):

    if sensor_data.empty:
        raise ValueError(
            "The uploaded CSV file contains no data."
        )

    if not model_loaded:
        raise ValueError(
            f"The XGBoost model is unavailable: {model_error}"
        )

    if feature_list is None:
        raise ValueError(
            f"The model feature list is unavailable: {feature_error}"
        )

    required_columns = [
        "unit_number",
        "time_in_cycles",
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

    data = sensor_data.copy()

    data["unit_number"] = pd.to_numeric(
        data["unit_number"],
        errors="coerce",
    )

    data["time_in_cycles"] = pd.to_numeric(
        data["time_in_cycles"],
        errors="coerce",
    )

    data = data.dropna(subset=required_columns)

    if data.empty:
        raise ValueError("No valid engine records were found.")

    if (data["unit_number"] <= 0).any():
        raise ValueError("Engine numbers must be positive.")

    if (data["time_in_cycles"] <= 0).any():
        raise ValueError("Operating cycles must be positive.")

    if not (data["unit_number"] % 1 == 0).all():
        raise ValueError("Engine numbers must be whole numbers.")

    engine_features = prepare_engine_features(data)

    if engine_features.empty:
        raise ValueError(
            "No valid engine features were generated."
        )

    missing_features = [
        feature
        for feature in feature_list
        if feature not in engine_features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_input = engine_features[feature_list]

    predictions = pd.Series(
        xgb_model.predict(X_input)
    ).clip(0, 125)

    results = pd.DataFrame(
        {
            "Engine Number": engine_features[
                "unit_number"
            ].astype(int).values,

            "Current Cycle": engine_features[
                "time_in_cycles"
            ].astype(int).values,

            "Predicted RUL (Cycles)": predictions.round(
                2
            ).values,
        }
    )

    if results.empty:
        raise ValueError(
            "The model did not generate predictions."
        )

    results["Health Status"] = (
        results["Predicted RUL (Cycles)"]
        .apply(get_engine_status)
    )

    return data, results


# ============================================================
# 6. SHARED UI COMPONENTS
# ============================================================

def show_brand_header(compact=False):

    left, right = st.columns(
        [3, 1],
        vertical_alignment="center",
    )

    with left:
        st.markdown(
            '<div class="av-eyebrow">'
            'AEROVISION ANALYTICS · ENGINE INTELLIGENCE'
            '</div>',
            unsafe_allow_html=True,
        )

        if compact:
            st.markdown("### ✈️ AeroVision Analytics")
        else:
            st.markdown("# ✈️ AeroVision Analytics")

        st.caption(
            "Predictive engine health monitoring · "
            "Remaining Useful Life estimation"
        )

    with right:
        st.markdown(
            """
            <div style="
                text-align:right;
                padding-top:14px;
                color:#64748B;
                font-size:0.82rem;
                font-weight:700;
            ">
                NASA C-MAPSS · FD001
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()


def show_footer():

    st.divider()

    st.markdown(
        """
        <div class="av-footer">
            ACADEMIC MACHINE LEARNING PROJECT · AEROVISION ANALYTICS
            <br>
            Predictions are research estimates, not certified
            aviation maintenance assessments.
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(status):

    styles = {
        "Healthy": ("#E6F6F1", "#087F68"),
        "Warning": ("#FFF4DD", "#A76508"),
        "Critical": ("#FDECEC", "#B42318"),
    }

    background, foreground = styles.get(
        status,
        ("#EEF2F7", "#475569"),
    )

    st.markdown(
        f"""
        <span style="
            display:inline-block;
            padding:7px 13px;
            border-radius:999px;
            background:{background};
            color:{foreground};
            font-weight:800;
            font-size:0.82rem;
        ">
            {status}
        </span>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 7. WELCOME PAGE
# ============================================================

def show_welcome_page():

    # Top navigation
    brand_col, meta_col = st.columns(
        [3.2, 1],
        vertical_alignment="center",
    )

    with brand_col:
        st.markdown(
            """
            <div class="av-topbar">
                <span class="av-brand-mark">✈</span>
                <span class="av-brand">AeroVision Analytics</span>
                <span style="
                    color:#94A3B8;
                    font-size:.72rem;
                    margin-left:10px;
                ">
                    ENGINE INTELLIGENCE
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with meta_col:
        st.markdown(
            """
            <div class="av-nav-meta">
                NASA C-MAPSS&nbsp; / &nbsp;FD001
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # Hero section
    hero_col, action_col = st.columns(
        [7, 5],
        gap="large",
        vertical_alignment="top",
    )

    with hero_col:

        st.markdown(
            """
            <div class="av-eyebrow">
                INTELLIGENT JET ENGINE HEALTH MONITORING
                &amp; RUL ESTIMATION
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("# Predict Before Failure Happens.")

        st.markdown(
            """
            <div class="av-lead">
                Estimate jet engine Remaining Useful Life using
                machine learning and historical sensor readings.
                Explore engine health and identify potential
                maintenance needs through an interactive
                analytical workspace.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="margin-top:13px;margin-bottom:20px;">
                <span class="av-chip">XGBOOST MODEL</span>
                <span class="av-chip">22 ENGINEERED FEATURES</span>
                <span class="av-chip">NASA C-MAPSS FD001</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="av-section-kicker">SYSTEM OVERVIEW</div>
            <div style="
                color:#8290A3;
                font-size:.76rem;
                margin-top:3px;
                margin-bottom:10px;
            ">
                A quick look at the machine learning system configuration.
            </div>
            """,
            unsafe_allow_html=True,
        )

        stat1, stat2, stat3 = st.columns(
            3,
            gap="small",
        )

        stat_cards = [
            (
                stat1,
                "DATASET",
                "NASA FD001",
                "100 Training Engines",
                "#0369A1",
            ),
            (
                stat2,
                "MODEL INPUT FEATURES",
                "22",
                "17 Original + 5 Rolling",
                "#2563EB",
            ),
            (
                stat3,
                "PREDICTION MODEL",
                "XGBoost",
                "Trained Model",
                "#0F9D91",
            ),
        ]

        for column, label, value, detail, accent in stat_cards:

            with column:
                st.markdown(
                    f"""
                    <div class="av-card"
                         style="min-height:111px;padding:13px;">
                        <div style="
                            font-family:JetBrains Mono,monospace;
                            font-size:.62rem;
                            font-weight:700;
                            letter-spacing:.055em;
                            color:#8290A3;
                        ">
                            {label}
                        </div>

                        <div style="
                            font-family:JetBrains Mono,monospace;
                            font-size:1.05rem;
                            font-weight:800;
                            color:#14243A;
                            margin-top:7px;
                        ">
                            {value}
                        </div>

                        <div style="
                            font-size:.68rem;
                            font-weight:700;
                            color:{accent};
                            margin-top:5px;
                        ">
                            {detail}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Upload panel
    with action_col:

        with st.container(border=True):

            top_left, top_right = st.columns(
                [4, 1],
                vertical_alignment="center",
            )

            with top_left:
                st.markdown("### Start Engine Analysis")

            with top_right:
                st.markdown(
                    """
                    <div style="text-align:right;">
                        <span class="av-chip">STEP 1</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                """
                <div style="
                    font-size:.82rem;
                    color:#64748B;
                    line-height:1.5;
                    margin-top:-7px;
                ">
                    Upload historical engine sensor readings to
                    generate Remaining Useful Life predictions.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div style="
                    background:#F4F9FD;
                    border:1px dashed #AFC7DD;
                    border-radius:12px;
                    padding:11px 12px 4px;
                    margin-top:7px;
                    margin-bottom:8px;
                ">
                    <div style="
                        font-size:.88rem;
                        font-weight:750;
                        color:#14243A;
                    ">
                        Upload Engine Sensor Data
                    </div>
                    <div style="
                        font-size:.73rem;
                        color:#64748B;
                        margin-top:3px;
                    ">
                        Choose a CSV containing engine operating
                        cycles and sensor readings.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type=["csv"],
                help=(
                    "The CSV must contain unit_number and "
                    "time_in_cycles, plus the sensor columns "
                    "expected by the preprocessing pipeline."
                ),
                key="welcome_upload",
                label_visibility="collapsed",
            )

            if uploaded_file is not None:

                file_size_mb = uploaded_file.size / (
                    1024 * 1024
                )

                st.markdown(
                    f"""
                    <div style="
                        font-family:JetBrains Mono,monospace;
                        font-size:.69rem;
                        color:#334155;
                        background:#F8FAFC;
                        border:1px solid #E2E8F0;
                        border-radius:8px;
                        padding:8px 10px;
                        margin:4px 0 8px;
                    ">
                        ● &nbsp;{uploaded_file.name}
                        &nbsp;·&nbsp; {file_size_mb:.2f} MB
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if file_size_mb > 200:
                    st.error(
                        "The file exceeds the 200 MB application limit."
                    )

                elif st.button(
                    "Run RUL Prediction  →",
                    type="primary",
                    use_container_width=True,
                    key="run_uploaded_analysis",
                ):

                    try:
                        uploaded_file.seek(0)
                        raw_data = pd.read_csv(uploaded_file)

                        with st.spinner(
                            "Preparing sensor features and "
                            "generating predictions..."
                        ):
                            cleaned_data, prediction_results = (
                                process_sensor_data(raw_data)
                            )

                        st.session_state.sensor_data = cleaned_data
                        st.session_state.results = prediction_results
                        st.session_state.uploaded_filename = (
                            uploaded_file.name
                        )
                        st.session_state.page = "dashboard"
                        st.session_state.active_section = "Overview"

                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Unable to process the uploaded file: {error}"
                        )

            st.markdown(
                """
                <div style="
                    font-family:JetBrains Mono,monospace;
                    font-size:.63rem;
                    color:#8290A3;
                    margin:2px 0 7px;
                ">
                    MAXIMUM FILE SIZE: 200 MB &nbsp;·&nbsp; CSV FORMAT
                </div>
                """,
                unsafe_allow_html=True,
            )

            sample_col, download_col = st.columns(
                2,
                gap="small",
            )

            with sample_col:

                if SAMPLE_DATA_PATH.exists():

                    if st.button(
                        "Load Sample FD001 Data",
                        use_container_width=True,
                        key="load_sample_analysis",
                    ):

                        try:
                            with st.spinner(
                                "Loading the project's sample dataset "
                                "and generating predictions..."
                            ):
                                sample_data = pd.read_csv(
                                    SAMPLE_DATA_PATH
                                )

                                cleaned_data, prediction_results = (
                                    process_sensor_data(sample_data)
                                )

                            st.session_state.sensor_data = cleaned_data
                            st.session_state.results = prediction_results
                            st.session_state.uploaded_filename = (
                                SAMPLE_DATA_PATH.name
                            )
                            st.session_state.page = "dashboard"
                            st.session_state.active_section = "Overview"

                            st.rerun()

                        except Exception as error:
                            st.error(
                                f"Unable to process the sample dataset: {error}"
                            )

                else:
                    st.button(
                        "Sample Data Unavailable",
                        disabled=True,
                        use_container_width=True,
                    )

            with download_col:

                if SAMPLE_DATA_PATH.exists():

                    with open(SAMPLE_DATA_PATH, "rb") as sample_file:
                        st.download_button(
                            "↓ Download Sample",
                            data=sample_file,
                            file_name="sample_engine_sensor_data.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

            st.markdown(
                """
                <div style="
                    font-size:.68rem;
                    color:#8290A3;
                    margin-top:4px;
                ">
                    Your uploaded data is processed by the saved
                    feature pipeline and trained XGBoost model.
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Platform capabilities
    st.markdown("---")

    cap_heading, cap_meta = st.columns(
        [3, 1],
        vertical_alignment="center",
    )

    with cap_heading:
        st.markdown("## Platform Capabilities")

    with cap_meta:
        st.markdown(
            """
            <div style="
                text-align:right;
                font-family:JetBrains Mono,monospace;
                font-size:.66rem;
                color:#8290A3;
            ">
                4 ANALYTICAL DASHBOARD VIEWS
            </div>
            """,
            unsafe_allow_html=True,
        )

    capabilities = [
        (
            "01",
            "RUL Prediction",
            "Estimate remaining engine operating cycles.",
            "CYCLE PROGNOSTICS",
        ),
        (
            "02",
            "Sensor Analysis",
            "Examine historical sensor trends.",
            "TELEMETRY SIGNALS",
        ),
        (
            "03",
            "Engine Results",
            "Review predictions across all analysed engines.",
            "FLEET DIAGNOSTICS",
        ),
        (
            "04",
            "Overview",
            "Explore system and prediction summaries.",
            "EXECUTIVE SUMMARY",
        ),
    ]

    capability_columns = st.columns(
        4,
        gap="small",
    )

    for column, (
        number,
        title,
        description,
        footer,
    ) in zip(capability_columns, capabilities):

        with column:
            st.markdown(
                f"""
                <div class="av-capability">
                    <div class="av-cap-number">
                        {number} &nbsp;—&nbsp; {title.upper()}
                    </div>

                    <div class="av-cap-title">
                        {title}
                    </div>

                    <div class="av-cap-desc">
                        {description}
                    </div>

                    <div class="av-cap-foot">
                        {footer}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    active_col, planned_col = st.columns(
        2,
        gap="small",
    )

    with active_col:

        with st.container(border=True):

            st.markdown(
                """
                <div class="av-section-kicker"
                     style="color:#0F9D75;">
                    ● &nbsp; ABOUT THE PLATFORM · ACTIVE CORE
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Engine RUL Prediction**")
            st.caption(
                "Estimate the remaining useful life of an engine "
                "using a trained XGBoost machine learning model."
            )

            st.markdown("**Sensor Monitoring**")
            st.caption(
                "Examine historical engine sensor readings and "
                "their operating-cycle trends."
            )

    with planned_col:

        with st.container(border=True):

            st.markdown(
                """
                <div class="av-section-kicker"
                     style="color:#B7791F;">
                    ● &nbsp; PLANNED ENHANCEMENTS
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Model Comparison**  ·  `PLANNED`")
            st.caption(
                "Future enhancement for comparing multiple "
                "machine learning models."
            )

            st.markdown("**Explainable AI**  ·  `PLANNED`")
            st.caption(
                "Future enhancement for understanding factors "
                "influencing model predictions."
            )

    if not model_loaded:
        st.error(f"Model loading issue: {model_error}")

    if feature_list is None:
        st.error(f"Feature-list loading issue: {feature_error}")

    show_footer()


# ============================================================
# 8. DASHBOARD NAVIGATION
# ============================================================

def show_dashboard():

    if (
        st.session_state.results is None
        or st.session_state.sensor_data is None
    ):

        st.warning(
            "No engine data is available. Upload a CSV file to begin."
        )

        if st.button("Return to welcome page"):
            st.session_state.page = "welcome"
            st.rerun()

        return

    results = st.session_state.results
    sensor_data = st.session_state.sensor_data

    show_brand_header(compact=True)

    # Dashboard title
    title_col, action_col = st.columns(
        [3, 1],
        vertical_alignment="center",
    )

    with title_col:

        st.markdown("## Engine Intelligence Dashboard")

        st.caption(
            "Monitor engine health, inspect sensor behaviour, "
            "and review machine learning predictions."
        )

    with action_col:

        if st.button(
            "← Welcome page",
            use_container_width=True,
        ):
            st.session_state.page = "welcome"
            st.rerun()

    # Actual uploaded dataset information
    dataset_name = (
        st.session_state.uploaded_filename
        or "Uploaded dataset"
    )

    total_engines = len(results)

    latest_cycle = int(
        sensor_data["time_in_cycles"].max()
    )

    # Dashboard status banner
    st.markdown(
        f"""
        <div class="av-status-banner">

            <div class="av-status-item">
                <div class="av-status-label">
                    ACTIVE DATASET
                </div>
                <div class="av-status-value">
                    ● {dataset_name}
                </div>
                <div class="av-status-detail">
                    NASA C-MAPSS · FD001 compatible input
                </div>
            </div>

            <div class="av-status-item">
                <div class="av-status-label">
                    ENGINES ANALYSED
                </div>
                <div class="av-status-value">
                    {total_engines:,}
                </div>
                <div class="av-status-detail">
                    Engine predictions generated
                </div>
            </div>

            <div class="av-status-item">
                <div class="av-status-label">
                    LATEST RECORDED CYCLE
                </div>
                <div class="av-status-value">
                    {latest_cycle:,}
                </div>
                <div class="av-status-detail">
                    Maximum cycle in uploaded data
                </div>
            </div>

            <div class="av-status-item">
                <div class="av-status-label">
                    MODEL STATUS
                </div>
                <div class="av-status-value">
                    ● XGBoost Active
                </div>
                <div class="av-status-detail">
                    22 engineered input features
                </div>
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # Dashboard navigation
    sections = [
        "Overview",
        "RUL Prediction",
        "Sensor Analysis",
        "Engine Results",
    ]

    selected_section = st.radio(
        "Dashboard sections",
        sections,
        horizontal=True,
        label_visibility="collapsed",
        key="active_section",
    )

    st.divider()

    # Display selected section
    if selected_section == "Overview":
        show_overview(results)

    elif selected_section == "RUL Prediction":
        show_rul_prediction(results)

    elif selected_section == "Sensor Analysis":
        show_sensor_analysis(results, sensor_data)

    elif selected_section == "Engine Results":
        show_engine_results(results)

    show_footer()


# ============================================================
# 9. OVERVIEW DASHBOARD
# ============================================================

def show_overview(results):

    st.markdown(
        '<div class="av-eyebrow">FLEET INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## Engine fleet overview")

    st.caption(
        "A consolidated view of the latest RUL estimates "
        "generated from the uploaded dataset."
    )

    total_engines = len(results)

    average_rul = results[
        "Predicted RUL (Cycles)"
    ].mean()

    critical_count = int(
        (results["Health Status"] == "Critical").sum()
    )

    warning_count = int(
        (results["Health Status"] == "Warning").sum()
    )

    healthy_count = int(
        (results["Health Status"] == "Healthy").sum()
    )

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Engines analysed",
        f"{total_engines:,}",
    )

    c2.metric(
        "Average predicted RUL",
        f"{average_rul:.1f} cycles",
    )

    c3.metric(
        "Critical category",
        f"{critical_count:,}",
    )

    c4.metric(
        "Healthy category",
        f"{healthy_count:,}",
    )

    st.write("")

    left, right = st.columns(
        [1, 1],
        gap="large",
    )

    with left:

        st.markdown("### Health category distribution")

        distribution = pd.DataFrame(
            {
                "Engines": [
                    healthy_count,
                    warning_count,
                    critical_count,
                ]
            },
            index=[
                "Healthy",
                "Warning",
                "Critical",
            ],
        )

        st.bar_chart(
            distribution,
            color="#2563EB",
        )

        st.caption(
            "Categories are based on the project's demonstration "
            "thresholds, not certified maintenance limits."
        )

    with right:

        st.markdown("### RUL range snapshot")

        st.metric(
            "Highest predicted RUL",
            f"{results['Predicted RUL (Cycles)'].max():.1f} cycles",
        )

        st.metric(
            "Lowest predicted RUL",
            f"{results['Predicted RUL (Cycles)'].min():.1f} cycles",
        )

        st.metric(
            "Median predicted RUL",
            f"{results['Predicted RUL (Cycles)'].median():.1f} cycles",
        )

    st.write("")

    st.markdown("### Latest engine predictions")

    display = results.sort_values(
        "Predicted RUL (Cycles)"
    ).head(10)

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# 10. INDIVIDUAL RUL PREDICTION
# ============================================================

def show_rul_prediction(results):

    st.markdown(
        '<div class="av-eyebrow">INDIVIDUAL ENGINE ASSESSMENT</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## Remaining Useful Life prediction")

    st.caption(
        "Select an engine to inspect its latest model-estimated "
        "remaining operating cycles."
    )

    engine_options = sorted(
        results["Engine Number"].unique().tolist()
    )

    selected_engine = st.selectbox(
        "Select engine",
        engine_options,
        key="rul_engine_select",
    )

    selected = results[
        results["Engine Number"] == selected_engine
    ].iloc[0]

    rul = float(
        selected["Predicted RUL (Cycles)"]
    )

    cycle = int(
        selected["Current Cycle"]
    )

    status = get_engine_status(rul)

    left, right = st.columns(
        [1.15, 0.85],
        gap="large",
    )

    with left:

        st.markdown("### Estimated remaining life")

        st.metric(
            "Predicted RUL",
            f"{rul:.2f} cycles",
        )

        progress = min(
            max(rul / 125, 0.0),
            1.0,
        )

        st.progress(
            progress,
            text="Position within the displayed 0–125 cycle range",
        )

        st.caption(
            "The progress bar is a visual scale for the model "
            "output, not a certified engine-life gauge."
        )

    with right:

        st.markdown("### Engine health category")

        status_badge(status)

        st.write("")

        st.metric(
            "Engine number",
            int(selected_engine),
        )

        st.metric(
            "Current operating cycle",
            cycle,
        )

    if status == "Critical":

        st.error(
            "This engine falls within the project's Critical "
            "demonstration category (20 cycles or fewer)."
        )

    elif status == "Warning":

        st.warning(
            "This engine falls within the project's Warning "
            "demonstration category (21–50 cycles)."
        )

    else:

        st.success(
            "This engine falls within the project's Healthy "
            "demonstration category (more than 50 cycles)."
        )

    st.info(
        "These categories are illustrative project thresholds, "
        "not official aviation maintenance standards. Predictions "
        "are research estimates and should not be used as the sole "
        "basis for maintenance decisions."
    )


# ============================================================
# 11. SENSOR ANALYSIS
# ============================================================

def show_sensor_analysis(results, sensor_data):

    st.markdown(
        '<div class="av-eyebrow">SENSOR INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## Historical sensor analysis")

    st.caption(
        "Explore how a selected sensor changed over the "
        "operating cycles recorded for an engine."
    )

    engine_options = sorted(
        results["Engine Number"].unique().tolist()
    )

    controls1, controls2 = st.columns(2)

    with controls1:

        selected_engine = st.selectbox(
            "Select engine",
            engine_options,
            key="sensor_engine_select",
        )

    engine_history = sensor_data[
        sensor_data["unit_number"] == selected_engine
    ].sort_values(
        "time_in_cycles"
    ).copy()

    preferred_sensors = [
        "sensor_11",
        "sensor_4",
        "sensor_12",
        "sensor_7",
        "sensor_15",
    ]

    sensor_options = [
        sensor
        for sensor in preferred_sensors
        if sensor in engine_history.columns
    ]

    if not sensor_options:

        sensor_options = [
            column
            for column in engine_history.columns
            if column.startswith("sensor_")
        ]

    if engine_history.empty or not sensor_options:

        st.info(
            "No supported sensor readings are available "
            "for the selected engine."
        )

        return

    with controls2:

        selected_sensor = st.selectbox(
            "Select sensor",
            sensor_options,
            key="sensor_choice_select",
        )

    chart_data = engine_history[
        [
            "time_in_cycles",
            selected_sensor,
        ]
    ].copy()

    chart_data[selected_sensor] = pd.to_numeric(
        chart_data[selected_sensor],
        errors="coerce",
    )

    chart_data = chart_data.dropna().set_index(
        "time_in_cycles"
    )

    if chart_data.empty:

        st.info(
            "No valid readings are available for this sensor."
        )

        return

    st.markdown(
        f"### {selected_sensor.replace('_', ' ').title()} "
        f"· Engine {int(selected_engine)}"
    )

    st.line_chart(
        chart_data,
        color="#0F9D91",
        height=360,
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Recorded readings",
        f"{len(chart_data):,}",
    )

    m2.metric(
        "Minimum reading",
        f"{chart_data[selected_sensor].min():.3f}",
    )

    m3.metric(
        "Maximum reading",
        f"{chart_data[selected_sensor].max():.3f}",
    )

    st.caption(
        "The chart displays historical sensor readings across "
        "the selected engine's recorded operating cycles. "
        "Sensor values are shown as recorded; no additional "
        "diagnosis is inferred here."
    )


# ============================================================
# 12. ENGINE RESULTS AND EXPORT
# ============================================================

def show_engine_results(results):

    st.markdown(
        '<div class="av-eyebrow">PREDICTION REGISTER</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## Engine prediction results")

    st.caption(
        "Review the latest prediction generated for each engine "
        "and export the results as a CSV file."
    )

    filter_col, search_col = st.columns(
        [1, 1]
    )

    with filter_col:

        status_filter = st.selectbox(
            "Filter by health category",
            [
                "All",
                "Healthy",
                "Warning",
                "Critical",
            ],
        )

    with search_col:

        engine_search = st.text_input(
            "Find engine number",
            placeholder="Enter an engine number",
        )

    display_results = results.copy()

    if status_filter != "All":

        display_results = display_results[
            display_results["Health Status"] == status_filter
        ]

    if engine_search.strip():

        if not engine_search.strip().isdigit():

            st.warning(
                "Enter a whole-number engine identifier to search."
            )

            display_results = display_results.iloc[0:0]

        else:

            display_results = display_results[
                display_results["Engine Number"]
                == int(engine_search.strip())
            ]

    st.caption(
        f"Showing {len(display_results):,} "
        f"of {len(results):,} engines"
    )

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True,
    )

    csv_data = display_results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "↓  Download displayed results (CSV)",
        data=csv_data,
        file_name="engine_rul_predictions.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# 13. APPLICATION ROUTING
# ============================================================

if st.session_state.page == "welcome":

    show_welcome_page()

else:

    show_dashboard()
