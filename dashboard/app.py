import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st



# ============================================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# ============================================================
st.set_page_config(
    page_title="AeroVision Analytics | Engine Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# app.py is inside /dashboard, while models/, assets/, and preprocessing.py
# are stored at the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing import prepare_engine_features

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_final.joblib"
FEATURE_PATH = PROJECT_ROOT / "models" / "feature_list.json"
SAMPLE_DATA_PATH = PROJECT_ROOT / "assets" / "sample_engine_sensor_data.csv"
IMAGE_PATH = PROJECT_ROOT / "assets" / "jet_engine_image.png"


# ============================================================
# 2. VISUAL DESIGN SYSTEM
# ============================================================

def inject_design_system():
    """Apply the AeroVision landing-page design system to Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --av-ink: #0F1D33;
            --av-muted: #5E6D82;
            --av-blue: #0284C7;
            --av-blue-dark: #0369A1;
            --av-teal: #0F9D91;
            --av-line: rgba(203, 213, 225, 0.78);
            --av-surface: rgba(255, 255, 255, 0.88);
            --av-canvas: #F8FAFC;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background-color: var(--av-canvas);
            background-image:
                radial-gradient(ellipse 65% 48% at 18% 12%, rgba(14,165,233,.11) 0%, transparent 70%),
                radial-gradient(ellipse 55% 45% at 85% 22%, rgba(56,189,248,.08) 0%, transparent 68%),
                linear-gradient(180deg, rgba(224,242,254,.42) 0%, rgba(248,250,252,.18) 48%, rgba(241,245,249,.62) 100%),
                radial-gradient(rgba(148,163,184,.24) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 100% 100%, 24px 24px;
            background-position: center top, center top, center top, 0 0;
            color: var(--av-ink);
        }

        .block-container {
            width: 100%;
            max-width: 100%;
            padding-top: 2.15rem;
            padding-bottom: 2.0rem;
            padding-left: clamp(1.1rem, 2.4vw, 2.5rem);
            padding-right: clamp(1.1rem, 2.4vw, 2.5rem);
        }

        [data-testid="stAppViewContainer"] > .main {
            width: 100%;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 100%;
        }
        .stApp, .stApp p, .stApp label, .stApp input, .stApp button {
            font-family: 'Inter', sans-serif;
        }
        .stApp { font-size: 16px; }
        .stApp p { font-size: .94rem; line-height: 1.58; }

        h1, h2, h3, h4 {
            color: var(--av-ink) !important;
            font-family: 'Inter', sans-serif !important;
            letter-spacing: -0.035em;
        }
        h1 { font-size: clamp(2.55rem, 4.0vw, 3.65rem) !important; font-weight: 800 !important; line-height: 1.06 !important; }
        h2 { font-size: 1.55rem !important; font-weight: 750 !important; }
        h3 { font-size: 1.12rem !important; font-weight: 700 !important; }
        p, label, .stCaption { color: var(--av-muted); }

        [data-testid="stVerticalBlock"] { gap: .72rem; }
        [data-testid="stHorizontalBlock"] { gap: 1.05rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] { min-width: 0; }

        [data-testid="stMetric"] {
            background: rgba(255,255,255,.9);
            border: 1px solid var(--av-line);
            border-radius: 13px;
            padding: 17px 18px;
            min-height: 116px;
            box-shadow: 0 4px 14px rgba(15, 35, 60, .035);
        }
        [data-testid="stMetricLabel"] {
            color: #64748B !important;
            font-size: .76rem !important;
            font-family: 'JetBrains Mono', monospace;
            text-transform: uppercase;
            letter-spacing: .055em;
        }
        [data-testid="stMetricValue"] {
            color: #14243A !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.42rem !important;
            font-weight: 700;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--av-line);
            border-radius: 13px;
            overflow: hidden;
        }

        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            min-height: 2.65rem;
            font-weight: 700;
            border: 1px solid #D5E0ED;
            transition: all 150ms ease;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(105deg, #0284C7, #2563EB);
            border: 0;
            color: white;
            box-shadow: 0 6px 16px rgba(2,132,199,.18);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #0284C7;
            transform: translateY(-1px);
        }

        [data-testid="stFileUploader"] {
            background: rgba(248,250,252,.9);
            border: 1.5px dashed #AFC3D8;
            border-radius: 13px;
            padding: 9px 11px;
        }
        [data-testid="stFileUploader"]:hover { border-color: #0284C7; }

        .av-topbar {
            background: rgba(255,255,255,.82);
            border: 1px solid rgba(203,213,225,.72);
            border-radius: 13px;
            padding: 10px 15px;
            box-shadow: 0 4px 14px rgba(15,35,60,.035);
            backdrop-filter: blur(12px);
        }
        .av-brand {
            color: #10233E;
            font-size: 1.03rem;
            font-weight: 800;
            letter-spacing: -.035em;
        }
        .av-brand-mark {
            display: inline-flex;
            width: 30px;
            height: 30px;
            align-items: center;
            justify-content: center;
            margin-right: 8px;
            border-radius: 9px;
            color: white;
            background: linear-gradient(135deg,#0284C7,#2563EB);
            vertical-align: middle;
        }
        .av-nav-meta {
            color: #64748B;
            font-family: 'JetBrains Mono', monospace;
            font-size: .68rem;
            font-weight: 600;
            letter-spacing: .045em;
            text-align: right;
            padding-top: 7px;
        }
        .av-eyebrow {
            color: #0369A1;
            font-family: 'JetBrains Mono', monospace;
            font-size: .74rem;
            font-weight: 700;
            letter-spacing: .105em;
            text-transform: uppercase;
            margin-bottom: .42rem;
        }
        .av-lead {
            color: #586A80;
            font-size: 1.04rem;
            line-height: 1.7;
            max-width: 650px;
        }
        .av-chip {
            display: inline-block;
            padding: 5px 9px;
            margin: 3px 5px 2px 0;
            border-radius: 7px;
            background: #EAF5FC;
            border: 1px solid #D4EAF8;
            color: #075985;
            font-family: 'JetBrains Mono', monospace;
            font-size: .72rem;
            font-weight: 700;
        }
        .av-card {
            background: var(--av-surface);
            border: 1px solid var(--av-line);
            border-radius: 16px;
            padding: 19px 20px;
            box-shadow: 0 5px 18px rgba(15,35,60,.045);
        }
        .av-upload-card {
            background: rgba(255,255,255,.94);
            border: 1px solid rgba(203,213,225,.9);
            border-radius: 17px;
            padding: 19px 19px 15px 19px;
            box-shadow: 0 12px 30px rgba(15,35,60,.065);
        }
        .av-section-kicker {
            color: #64748B;
            font-family: 'JetBrains Mono', monospace;
            font-size: .68rem;
            font-weight: 700;
            letter-spacing: .09em;
            text-transform: uppercase;
        }
        .av-capability {
            min-height: 154px;
            height: 100%;
            background: rgba(255,255,255,.87);
            border: 1px solid var(--av-line);
            border-radius: 13px;
            padding: 15px 15px 13px 15px;
            box-shadow: 0 4px 13px rgba(15,35,60,.028);
        }
        .av-cap-number {
            color: #0284C7;
            font-family: 'JetBrains Mono', monospace;
            font-size: .72rem;
            font-weight: 800;
            letter-spacing: .06em;
        }
        .av-cap-title { color: #152943; font-size: .98rem; font-weight: 750; margin: 8px 0 5px; }
        .av-cap-desc { color: #64748B; font-size: .84rem; line-height: 1.55; min-height: 36px; }
        .av-cap-foot {
            color: #94A3B8;
            border-top: 1px solid #EDF1F5;
            margin-top: 12px;
            padding-top: 9px;
            font-family: 'JetBrains Mono', monospace;
            font-size: .59rem;
            letter-spacing: .065em;
        }
        .av-footer {
            color: #8290A3;
            font-size: .72rem;
            line-height: 1.55;
            text-align: center;
            padding-top: .2rem;
        }
        hr { border-color: rgba(203,213,225,.72); }

        /* Welcome page geometry copied from the supplied HTML layout. */
        .av-nav { display:flex; align-items:center; gap:10px; min-height:48px; }
        .av-logo { display:inline-flex; align-items:center; justify-content:center; width:38px; height:38px; border-radius:11px; color:#fff; background:linear-gradient(135deg,#1d4ed8,#4f46e5); font-size:1.2rem; }
        .av-nav-title { color:#0f172a; font-size:1.08rem; font-weight:800; letter-spacing:-.035em; }
        .av-nav-subtitle { color:#64748b; font-family:'JetBrains Mono',monospace; font-size:.66rem; letter-spacing:.08em; margin-left:7px; }
        .av-nav-meta { text-align:right; color:#64748b; font-family:'JetBrains Mono',monospace; font-size:.72rem; font-weight:700; padding-top:8px; }
        .av-hero { width:100%; background:rgba(255,255,255,.96); border:1px solid rgba(203,213,225,.85); border-radius:18px; padding:30px 34px 28px; box-shadow:0 8px 26px rgba(15,23,42,.045); }
        .av-hero .av-eyebrow { color:#4338ca; font-size:.76rem; margin:0 0 12px; }
        .av-hero h1 { color:#0f172a !important; font-size:clamp(2.35rem,4vw,3.25rem) !important; line-height:1.1 !important; margin:0 0 14px; }
        .av-hero-copy { color:#475569 !important; font-size:1.02rem !important; line-height:1.72 !important; max-width:900px; margin:0 0 18px; }
        .av-chip-row { display:flex; flex-wrap:wrap; gap:10px; margin-top:4px; }
        .av-chip { display:inline-flex; align-items:center; padding:7px 12px; border-radius:8px; background:#f1f5f9; border:1px solid #e2e8f0; color:#334155; font-family:'JetBrains Mono',monospace; font-size:.7rem; font-weight:700; letter-spacing:.02em; }
        .av-chip-indigo { background:#eef2ff; border-color:#c7d2fe; color:#3730a3; }
        .av-section-heading { display:flex; align-items:baseline; justify-content:space-between; gap:14px; margin:4px 0 13px; }
        .av-section-heading > span:first-child { color:#0f172a; font-family:'JetBrains Mono',monospace; font-size:.82rem; font-weight:800; letter-spacing:.09em; }
        .av-section-note { color:#64748b; font-size:.84rem; }
        .av-overview-card { min-height:142px; padding:23px 24px; border:1px solid rgba(203,213,225,.88); border-radius:15px; background:rgba(255,255,255,.96); box-shadow:0 5px 18px rgba(15,23,42,.035); }
        .av-card-label { color:#64748b; font-family:'JetBrains Mono',monospace; font-size:.74rem; font-weight:700; letter-spacing:.07em; }
        .av-card-value { color:#0f172a; font-family:'JetBrains Mono',monospace; font-size:1.75rem; font-weight:800; margin-top:8px; letter-spacing:-.03em; }
        .av-card-detail { color:#4338ca; font-size:.83rem; font-weight:650; margin-top:5px; }
        .av-panel-heading { display:flex; align-items:center; justify-content:space-between; gap:10px; margin:0 0 8px; }
        .av-panel-heading > span:first-child { color:#0f172a; font-size:1.25rem; font-weight:800; letter-spacing:-.025em; }
        .av-step { color:#475569; background:#f1f5f9; border:1px solid #e2e8f0; border-radius:7px; padding:5px 9px; font-family:'JetBrains Mono',monospace; font-size:.68rem; font-weight:700; white-space:nowrap; }
        .av-panel-copy { color:#475569 !important; font-size:.92rem !important; line-height:1.65 !important; margin:0 0 12px; }
        .av-upload-intro { text-align:center; padding:8px 0 12px; }
        .av-upload-title { color:#0f172a; font-size:1rem; font-weight:800; }
        .av-upload-copy { color:#64748b; font-size:.82rem; margin-top:4px; }
        .av-capability-row { display:flex; gap:15px; align-items:flex-start; padding:16px 15px; margin-bottom:11px; border:1px solid #e2e8f0; border-radius:13px; background:rgba(255,255,255,.94); }
        .av-cap-index { display:inline-flex; flex:0 0 36px; width:36px; height:36px; align-items:center; justify-content:center; border-radius:10px; color:#3730a3; background:#eef2ff; font-family:'JetBrains Mono',monospace; font-size:.78rem; font-weight:800; }
        .av-cap-title { color:#0f172a; font-size:.98rem; font-weight:800; margin:0 0 3px; }
        .av-cap-desc { color:#64748b; font-size:.82rem; line-height:1.55; }
        .av-active { color:#0f9d75 !important; }
        .av-planned { color:#b7791f !important; }
        [data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; border-color:rgba(203,213,225,.88); background:rgba(255,255,255,.94); }
        [data-testid="stFileUploader"] { background:#f8fafc; border:1.5px dashed #cbd5e1; border-radius:13px; padding:10px 12px; }
        .stButton > button, .stDownloadButton > button { min-height:2.75rem; border-radius:11px; font-weight:700; }
        .stButton > button[kind="primary"] { background:#4338ca; border-color:#4338ca; }
        @media (max-width: 760px) { .av-hero { padding:23px 20px; } .av-section-heading { display:block; } .av-section-note { margin-top:5px; } .av-nav-subtitle { display:none; } }


        /* Keep Streamlit widgets visually consistent with the HTML reference. */
        [data-testid="stFileUploader"] section { padding: .55rem .7rem; }
        [data-testid="stFileUploader"] small { font-size: .78rem; }
        .stSelectbox [data-baseweb="select"], .stTextInput input { min-height: 2.75rem; }
        .stRadio [role="radiogroup"] { gap: .55rem; }
        .stRadio [role="radio"] { padding: .55rem .85rem; }
        div[data-testid="stDataFrame"] { border-radius: 14px; }
        @media (max-width: 900px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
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
        raise ValueError("The feature list must contain exactly 22 features.")
    if not all(isinstance(feature, str) for feature in features):
        raise ValueError("Every feature name must be a string.")
    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names were found in feature_list.json.")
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
# 5. PREDICTION AND DATA VALIDATION LOGIC
# ============================================================
def get_engine_status(rul):
    if rul <= 20:
        return "Critical"
    if rul <= 50:
        return "Warning"
    return "Healthy"


def process_sensor_data(sensor_data):
    if sensor_data.empty:
        raise ValueError("The uploaded CSV file contains no data.")
    if not model_loaded:
        raise ValueError(f"The XGBoost model is unavailable: {model_error}")
    if feature_list is None:
        raise ValueError(f"The model feature list is unavailable: {feature_error}")

    required_columns = ["unit_number", "time_in_cycles"]
    missing_columns = [column for column in required_columns if column not in sensor_data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data = sensor_data.copy()
    data["unit_number"] = pd.to_numeric(data["unit_number"], errors="coerce")
    data["time_in_cycles"] = pd.to_numeric(data["time_in_cycles"], errors="coerce")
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
        raise ValueError("No valid engine features were generated.")

    missing_features = [feature for feature in feature_list if feature not in engine_features.columns]
    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")

    X_input = engine_features[feature_list]
    predictions = pd.Series(xgb_model.predict(X_input)).clip(0, 125)

    results = pd.DataFrame(
        {
            "Engine Number": engine_features["unit_number"].astype(int).values,
            "Current Cycle": engine_features["time_in_cycles"].astype(int).values,
            "Predicted RUL (Cycles)": predictions.round(2).values,
        }
    )
    if results.empty:
        raise ValueError("The model did not generate predictions.")
    results["Health Status"] = results["Predicted RUL (Cycles)"].apply(get_engine_status)
    return data, results


# ============================================================
# 6. SHARED UI COMPONENTS
# ============================================================
def show_brand_header(compact=False):
    left, right = st.columns([3, 1])
    with left:
        st.markdown('<div class="av-eyebrow">AEROVISION ANALYTICS · ENGINE INTELLIGENCE</div>', unsafe_allow_html=True)
        if compact:
            st.markdown("### ✈️ AeroVision Analytics")
        else:
            st.markdown("# ✈️ AeroVision Analytics")
        st.caption("Predictive engine health monitoring · Remaining Useful Life estimation")
    with right:
        st.markdown("<div style='text-align:right;padding-top:14px;color:#64748B;font-size:0.82rem;font-weight:700;'>NASA C-MAPSS · FD001</div>", unsafe_allow_html=True)
    st.divider()


def show_footer():
    st.divider()
    st.markdown(
        '<div class="av-footer">ACADEMIC MACHINE LEARNING PROJECT · AEROVISION ANALYTICS<br>Predictions are research estimates, not certified aviation maintenance assessments.</div>',
        unsafe_allow_html=True,
    )


def status_badge(status):
    styles = {
        "Healthy": ("#E6F6F1", "#087F68"),
        "Warning": ("#FFF4DD", "#A76508"),
        "Critical": ("#FDECEC", "#B42318"),
    }
    background, foreground = styles.get(status, ("#EEF2F7", "#475569"))
    st.markdown(
        f'<span style="display:inline-block;padding:7px 13px;border-radius:999px;background:{background};color:{foreground};font-weight:800;font-size:0.82rem;">{status}</span>',
        unsafe_allow_html=True,
    )


# ============================================================
# 7. WELCOME PAGE
# ============================================================

def show_welcome_page():
    """Welcome page arranged to follow the supplied HTML reference layout."""

    # Top navigation
    nav_left, nav_right = st.columns([3, 1], vertical_alignment="center")
    with nav_left:
        st.markdown(
            '<div class="av-nav"><span class="av-logo">✈</span>'
            '<span class="av-nav-title">AeroVision Analytics</span>'
            '<span class="av-nav-subtitle">ENGINE INTELLIGENCE</span></div>',
            unsafe_allow_html=True,
        )
    with nav_right:
        st.markdown(
            '<div class="av-nav-meta">NASA C-MAPSS&nbsp; / &nbsp;FD001</div>',
            unsafe_allow_html=True,
        )

    # 1. Full-width hero card — same order and hierarchy as the HTML reference.
    st.markdown(
        """
        <section class="av-hero">
          <div class="av-eyebrow">INTELLIGENT JET ENGINE HEALTH MONITORING &amp; REMAINING USEFUL LIFE ESTIMATION</div>
          <h1>Predict Before Failure Happens.</h1>
          <p class="av-hero-copy">Catch gradual turbofan degradation early by estimating Remaining Useful Life from historical operating cycles and sensor readings. Inspect engine health trends and plan maintenance ahead of run-to-failure limits.</p>
          <div class="av-chip-row">
            <span class="av-chip">XGBOOST MODEL</span>
            <span class="av-chip av-chip-indigo">22 ENGINEERED FEATURES (17 BASE + 5 ROLLING)</span>
            <span class="av-chip">NASA C-MAPSS FD001</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    # 2. System overview — three equal cards.
    st.markdown(
        '<div class="av-section-heading"><span>SYSTEM OVERVIEW</span>'
        '<span class="av-section-note">Model configuration tuned for single-fault turbofan wear progression.</span></div>',
        unsafe_allow_html=True,
    )
    overview_cols = st.columns(3, gap="medium")
    overview_cards = [
        ("DATASET", "NASA FD001", "100 Training Engines"),
        ("MODEL INPUT FEATURES", "22", "17 Original + 5 Rolling Window"),
        ("PREDICTION MODEL", "XGBoost", "Trained RUL Regressor"),
    ]
    for col, (label, value, detail) in zip(overview_cols, overview_cards):
        with col:
            st.markdown(
                f'<div class="av-overview-card"><div class="av-card-label">{label}</div>'
                f'<div class="av-card-value">{value}</div><div class="av-card-detail">{detail}</div></div>',
                unsafe_allow_html=True,
            )

    # 3. Two equal panels: upload workflow and capabilities.
    left, right = st.columns(2, gap="large", vertical_alignment="top")
    with left:
        st.markdown(
            '<div class="av-panel-heading"><span>Start Engine Analysis</span><span class="av-step">STEP 1</span></div>'
            '<p class="av-panel-copy">Upload a telemetry CSV or load the sample FD001 dataset to inspect remaining useful life estimates.</p>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown(
                '<div class="av-upload-intro"><div class="av-upload-title">Upload Engine Sensor Data</div>'
                '<div class="av-upload-copy">Select a CSV file containing engine operating cycles and sensor channels.</div></div>',
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Choose a CSV file", type=["csv"], key="welcome_upload",
                label_visibility="collapsed",
                help="The file must include unit_number, time_in_cycles, and the sensor columns required by the saved preprocessing pipeline.",
            )
            if uploaded_file is None:
                st.caption("No file chosen · Maximum 200 MB · CSV format")
            else:
                file_size_mb = uploaded_file.size / (1024 * 1024)
                st.caption(f"Selected: {uploaded_file.name} · {file_size_mb:.2f} MB")
                if file_size_mb > 200:
                    st.error("The file exceeds the 200 MB application limit.")
                elif st.button("Analyse Uploaded Dataset  →", type="primary", use_container_width=True, key="run_uploaded_analysis"):
                    try:
                        uploaded_file.seek(0)
                        raw_data = pd.read_csv(uploaded_file)
                        with st.spinner("Preparing sensor features and generating predictions..."):
                            cleaned_data, prediction_results = process_sensor_data(raw_data)
                        st.session_state.sensor_data = cleaned_data
                        st.session_state.results = prediction_results
                        st.session_state.uploaded_filename = uploaded_file.name
                        st.session_state.page = "dashboard"
                        st.session_state.active_section = "Overview"
                        st.rerun()
                    except Exception as error:
                        st.error(f"Unable to process the uploaded file: {error}")

            with st.expander("View required CSV format"):
                st.markdown(
                    "**Required identifier columns**\n\n"
                    "- `unit_number` — engine identifier\n"
                    "- `time_in_cycles` — operating cycle\n\n"
                    "**Sensor columns**\n\n"
                    "Include the sensor columns used by the training pipeline (for example `sensor_2`, `sensor_3`, etc.). The saved preprocessing configuration validates the exact feature requirements."
                )

            sample_a, sample_b = st.columns(2, gap="small")
            with sample_a:
                if SAMPLE_DATA_PATH.exists():
                    if st.button("Load Sample FD001 Data", use_container_width=True, key="load_sample_analysis"):
                        try:
                            with st.spinner("Loading sample data and generating predictions..."):
                                sample_data = pd.read_csv(SAMPLE_DATA_PATH)
                                cleaned_data, prediction_results = process_sensor_data(sample_data)
                            st.session_state.sensor_data = cleaned_data
                            st.session_state.results = prediction_results
                            st.session_state.uploaded_filename = SAMPLE_DATA_PATH.name
                            st.session_state.page = "dashboard"
                            st.session_state.active_section = "Overview"
                            st.rerun()
                        except Exception as error:
                            st.error(f"Unable to process the sample dataset: {error}")
                else:
                    st.button("Sample data unavailable", disabled=True, use_container_width=True)
            with sample_b:
                if SAMPLE_DATA_PATH.exists():
                    with open(SAMPLE_DATA_PATH, "rb") as sample_file:
                        st.download_button(
                            "↓ Download Sample", data=sample_file,
                            file_name="sample_engine_sensor_data.csv", mime="text/csv",
                            use_container_width=True,
                        )

    with right:
        st.markdown(
            '<div class="av-panel-heading"><span>Platform Capabilities</span><span class="av-step">4 DASHBOARD VIEWS</span></div>'
            '<p class="av-panel-copy">Explore the main analytical tools available after loading engine telemetry.</p>',
            unsafe_allow_html=True,
        )
        capability_items = [
            ("01", "RUL Prediction", "Estimate remaining engine operating cycles from the latest sensor readings."),
            ("02", "Sensor Analysis", "Inspect historical sensor behaviour across recorded operating cycles."),
            ("03", "Engine Results", "Filter, search, and export predictions for the analysed engine fleet."),
            ("04", "Overview", "Review fleet health categories and prediction summaries."),
        ]
        for number, title, description in capability_items:
            st.markdown(
                f'<div class="av-capability-row"><span class="av-cap-index">{number}</span>'
                f'<div><div class="av-cap-title">{title}</div><div class="av-cap-desc">{description}</div></div></div>',
                unsafe_allow_html=True,
            )

    # 4. Platform status cards
    st.markdown('<div class="av-bottom-grid">', unsafe_allow_html=True)
    bottom_left, bottom_right = st.columns(2, gap="large")
    with bottom_left:
        with st.container(border=True):
            st.markdown('<div class="av-section-kicker av-active">● &nbsp; ACTIVE CORE</div>', unsafe_allow_html=True)
            st.markdown("**Engine RUL Prediction**")
            st.caption("Uses the trained XGBoost model and the same 22-feature preprocessing pipeline used during model development.")
            st.markdown("**Sensor Monitoring**")
            st.caption("Displays historical readings from the uploaded engine telemetry dataset.")
    with bottom_right:
        with st.container(border=True):
            st.markdown('<div class="av-section-kicker av-planned">● &nbsp; PLANNED ENHANCEMENTS</div>', unsafe_allow_html=True)
            st.markdown("**Model Comparison** · `PLANNED`")
            st.caption("Future extension for comparing multiple machine learning models.")
            st.markdown("**Explainable AI** · `PLANNED`")
            st.caption("Future extension for explaining factors influencing model predictions.")

    if not model_loaded:
        st.error(f"Model loading issue: {model_error}")
    if feature_list is None:
        st.error(f"Feature-list loading issue: {feature_error}")
    show_footer()

# ============================================================
# 8. DASHBOARD NAVIGATION AND OVERVIEW
# ============================================================
def show_dashboard():
    if st.session_state.results is None or st.session_state.sensor_data is None:
        st.warning("No engine data is available. Upload a CSV file to begin.")
        if st.button("Return to welcome page"):
            st.session_state.page = "welcome"
            st.rerun()
        return

    results = st.session_state.results
    sensor_data = st.session_state.sensor_data
    show_brand_header(compact=True)

    title_col, action_col = st.columns([3, 1])
    with title_col:
        st.markdown("## Engine monitoring workspace")
        st.caption(f"Dataset: {st.session_state.uploaded_filename} · {len(results)} engines with predictions")
    with action_col:
        if st.button("← Welcome page", use_container_width=True):
            st.session_state.page = "welcome"
            st.rerun()

    sections = ["Overview", "RUL Prediction", "Sensor Analysis", "Engine Results"]
    selected_section = st.radio(
        "Workspace navigation",
        sections,
        horizontal=True,
        label_visibility="collapsed",
        key="active_section",
    )
    st.divider()

    if selected_section == "Overview":
        show_overview(results)
    elif selected_section == "RUL Prediction":
        show_rul_prediction(results)
    elif selected_section == "Sensor Analysis":
        show_sensor_analysis(results, sensor_data)
    elif selected_section == "Engine Results":
        show_engine_results(results)

    show_footer()


def show_overview(results):
    st.markdown('<div class="av-eyebrow">FLEET INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown("## Engine fleet overview")
    st.caption("A consolidated view of the latest RUL estimates generated from the uploaded dataset.")

    total_engines = len(results)
    average_rul = results["Predicted RUL (Cycles)"].mean()
    critical_count = int((results["Health Status"] == "Critical").sum())
    warning_count = int((results["Health Status"] == "Warning").sum())
    healthy_count = int((results["Health Status"] == "Healthy").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engines analysed", f"{total_engines:,}")
    c2.metric("Average predicted RUL", f"{average_rul:.1f} cycles")
    c3.metric("Critical category", f"{critical_count:,}")
    c4.metric("Healthy category", f"{healthy_count:,}")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### Health category distribution")
        distribution = pd.DataFrame(
            {"Engines": [healthy_count, warning_count, critical_count]},
            index=["Healthy", "Warning", "Critical"],
        )
        st.bar_chart(distribution, color="#2563EB")
        st.caption("Categories are based on the project's demonstration thresholds, not certified maintenance limits.")
    with right:
        st.markdown("### RUL range snapshot")
        st.metric("Highest predicted RUL", f"{results['Predicted RUL (Cycles)'].max():.1f} cycles")
        st.metric("Lowest predicted RUL", f"{results['Predicted RUL (Cycles)'].min():.1f} cycles")
        st.metric("Median predicted RUL", f"{results['Predicted RUL (Cycles)'].median():.1f} cycles")

    st.markdown("### Latest engine predictions")
    display = results.sort_values("Predicted RUL (Cycles)").head(10)
    st.dataframe(display, use_container_width=True, hide_index=True)


# ============================================================
# 9. INDIVIDUAL RUL PREDICTION
# ============================================================
def show_rul_prediction(results):
    st.markdown('<div class="av-eyebrow">INDIVIDUAL ENGINE ASSESSMENT</div>', unsafe_allow_html=True)
    st.markdown("## Remaining Useful Life prediction")
    st.caption("Select an engine to inspect its latest model-estimated remaining operating cycles.")

    engine_options = sorted(results["Engine Number"].unique().tolist())
    selected_engine = st.selectbox("Select engine", engine_options, key="rul_engine_select")
    selected = results[results["Engine Number"] == selected_engine].iloc[0]
    rul = float(selected["Predicted RUL (Cycles)"])
    cycle = int(selected["Current Cycle"])
    status = get_engine_status(rul)

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("### Estimated remaining life")
        st.metric("Predicted RUL", f"{rul:.2f} cycles")
        progress = min(max(rul / 125, 0.0), 1.0)
        st.progress(progress, text="Position within the displayed 0–125 cycle range")
        st.caption("The progress bar is a visual scale for the model output, not a certified engine-life gauge.")
    with right:
        st.markdown("### Engine health category")
        status_badge(status)
        st.write("")
        st.metric("Engine number", int(selected_engine))
        st.metric("Current operating cycle", cycle)

    if status == "Critical":
        st.error("This engine falls within the project's Critical demonstration category (20 cycles or fewer).")
    elif status == "Warning":
        st.warning("This engine falls within the project's Warning demonstration category (21–50 cycles).")
    else:
        st.success("This engine falls within the project's Healthy demonstration category (more than 50 cycles).")

    st.info("These categories are illustrative project thresholds, not official aviation maintenance standards. Predictions are research estimates and should not be used as the sole basis for maintenance decisions.")


# ============================================================
# 10. SENSOR ANALYSIS
# ============================================================
def show_sensor_analysis(results, sensor_data):
    st.markdown('<div class="av-eyebrow">SENSOR INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown("## Historical sensor analysis")
    st.caption("Explore how a selected sensor changed over the operating cycles recorded for an engine.")

    engine_options = sorted(results["Engine Number"].unique().tolist())
    controls1, controls2 = st.columns(2)
    with controls1:
        selected_engine = st.selectbox("Select engine", engine_options, key="sensor_engine_select")

    engine_history = sensor_data[sensor_data["unit_number"] == selected_engine].sort_values("time_in_cycles").copy()
    preferred_sensors = ["sensor_11", "sensor_4", "sensor_12", "sensor_7", "sensor_15"]
    sensor_options = [sensor for sensor in preferred_sensors if sensor in engine_history.columns]
    if not sensor_options:
        sensor_options = [column for column in engine_history.columns if column.startswith("sensor_")]

    if engine_history.empty or not sensor_options:
        st.info("No supported sensor readings are available for the selected engine.")
        return

    with controls2:
        selected_sensor = st.selectbox("Select sensor", sensor_options, key="sensor_choice_select")

    chart_data = engine_history[["time_in_cycles", selected_sensor]].copy()
    chart_data[selected_sensor] = pd.to_numeric(chart_data[selected_sensor], errors="coerce")
    chart_data = chart_data.dropna().set_index("time_in_cycles")
    if chart_data.empty:
        st.info("No valid readings are available for this sensor.")
        return

    st.markdown(f"### {selected_sensor.replace('_', ' ').title()} · Engine {int(selected_engine)}")
    st.line_chart(chart_data, color="#0F9D91", height=360)
    m1, m2, m3 = st.columns(3)
    m1.metric("Recorded readings", f"{len(chart_data):,}")
    m2.metric("Minimum reading", f"{chart_data[selected_sensor].min():.3f}")
    m3.metric("Maximum reading", f"{chart_data[selected_sensor].max():.3f}")
    st.caption("The chart displays historical sensor readings across the selected engine's recorded operating cycles. Sensor values are shown as recorded; no additional diagnosis is inferred here.")


# ============================================================
# 11. ENGINE RESULTS AND EXPORT
# ============================================================
def show_engine_results(results):
    st.markdown('<div class="av-eyebrow">PREDICTION REGISTER</div>', unsafe_allow_html=True)
    st.markdown("## Engine prediction results")
    st.caption("Review the latest prediction generated for each engine and export the results as a CSV file.")

    filter_col, search_col = st.columns([1, 1])
    with filter_col:
        status_filter = st.selectbox("Filter by health category", ["All", "Healthy", "Warning", "Critical"])
    with search_col:
        engine_search = st.text_input("Find engine number", placeholder="Enter an engine number")

    display_results = results.copy()
    if status_filter != "All":
        display_results = display_results[display_results["Health Status"] == status_filter]
    if engine_search.strip():
        if not engine_search.strip().isdigit():
            st.warning("Enter a whole-number engine identifier to search.")
            display_results = display_results.iloc[0:0]
        else:
            display_results = display_results[display_results["Engine Number"] == int(engine_search.strip())]

    st.caption(f"Showing {len(display_results):,} of {len(results):,} engines")
    st.dataframe(display_results, use_container_width=True, hide_index=True)

    csv_data = display_results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "↓  Download displayed results (CSV)",
        data=csv_data,
        file_name="engine_rul_predictions.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ============================================================
# 12. APPLICATION ROUTING
# ============================================================
if st.session_state.page == "welcome":
    show_welcome_page()
else:
    show_dashboard()
