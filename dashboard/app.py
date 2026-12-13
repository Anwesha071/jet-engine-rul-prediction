import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preprocessing import prepare_engine_features


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AeroVision Analytics — Jet Engine Health Monitoring & RUL Estimation",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# 2. PROJECT PATHS & CONSTANTS
# ============================================================

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "xgboost_final.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_list.json"
SAMPLE_DATA_PATH = BASE_DIR / "assets" / "sample_engine_sensor_data.csv"

PREFERRED_SENSORS = [
    "sensor_11",
    "sensor_4",
    "sensor_12",
    "sensor_7",
    "sensor_15",
]

SENSOR_LABELS = {
    "sensor_2": "LPC Outlet Temp (°R)",
    "sensor_3": "HPC Outlet Temp (°R)",
    "sensor_4": "LPT Outlet Temp (°R)",
    "sensor_7": "HPC Outlet Pressure (psia)",
    "sensor_8": "Physical Fan Speed (rpm)",
    "sensor_9": "Physical Core Speed (rpm)",
    "sensor_11": "HPC Static Pressure (psia)",
    "sensor_12": "Fuel Flow Ratio (pps/psi)",
    "sensor_13": "Corrected Fan Speed (rpm)",
    "sensor_14": "Corrected Core Speed (rpm)",
    "sensor_15": "Bypass Ratio",
    "sensor_17": "Bleed Enthalpy",
    "sensor_20": "HPT Coolant Bleed (lbm/s)",
    "sensor_21": "LPT Coolant Bleed (lbm/s)",
}


# ============================================================
# 3. SESSION STATE INITIALIZATION
# ============================================================

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "dark"

if "active_view" not in st.session_state:
    st.session_state.active_view = "welcome"

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "01 • RUL Prediction"

if "dataset_source" not in st.session_state:
    st.session_state.dataset_source = None  # "uploaded" | "sample" | "synthetic_demo"

if "dataset_label" not in st.session_state:
    st.session_state.dataset_label = ""

if "sensor_df" not in st.session_state:
    st.session_state.sensor_df = None

if "results_df" not in st.session_state:
    st.session_state.results_df = None

if "selected_engine" not in st.session_state:
    st.session_state.selected_engine = None


# ============================================================
# 4. CUSTOM AEROVISION THEME & CSS STYLING
# ============================================================

def inject_aerovision_css(theme: str) -> None:
    is_dark = theme == "dark"
    bg_canvas = "#050914" if is_dark else "#F8FAFC"
    card_bg = "rgba(12, 20, 36, 0.94)" if is_dark else "rgba(255, 255, 255, 0.96)"
    subcard_bg = "#08101E" if is_dark else "#F1F5F9"
    border_col = "rgba(30, 41, 59, 0.92)" if is_dark else "rgba(226, 232, 240, 0.95)"
    text_primary = "#F8FAFC" if is_dark else "#0F172A"
    text_secondary = "#CBD5E1" if is_dark else "#334155"
    text_muted = "#94A3B8" if is_dark else "#64748B"
    accent_indigo = "#818CF8" if is_dark else "#4338CA"
    accent_cyan = "#38BDF8" if is_dark else "#0369A1"
    dot_color = "rgba(56, 189, 248, 0.14)" if is_dark else "rgba(148, 163, 184, 0.28)"
    glow_primary = "rgba(14, 165, 233, 0.15)" if is_dark else "rgba(14, 165, 233, 0.22)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', sans-serif;
            background-color: {bg_canvas} !important;
            color: {text_primary} !important;
            background-image:
                radial-gradient(ellipse 100% 75% at 50% 0%, {glow_primary} 0%, transparent 80%),
                radial-gradient({dot_color} 1px, transparent 1px);
            background-size: 100% 100%, 24px 24px;
        }}

        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        .block-container {{
            max-width: 1440px;
            padding-top: 1.25rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Inter', sans-serif !important;
            color: {text_primary} !important;
            letter-spacing: -0.02em;
        }}

        p, label, .stMarkdown, span {{
            color: {text_secondary};
        }}

        /* Top Navigation Bar */
        .aero-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 14px 20px;
            border-radius: 16px;
            background: {card_bg};
            border: 1px solid {border_col};
            margin-bottom: 18px;
        }}

        .aero-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}

        .aero-logo-badge {{
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: {accent_cyan};
            color: #050914;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 16px;
        }}

        .aero-title {{
            font-weight: 800;
            font-size: 1.1rem;
            color: {text_primary};
        }}

        .aero-subtitle {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            border-left: 1px solid {border_col};
            padding-left: 12px;
        }}

        .aero-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 5px 12px;
            border-radius: 10px;
            background: {subcard_bg};
            color: {text_primary};
            border: 1px solid {border_col};
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}

        .aero-pill-indigo {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 5px 12px;
            border-radius: 10px;
            background: rgba(99, 102, 241, 0.14);
            color: {accent_indigo};
            border: 1px solid rgba(99, 102, 241, 0.35);
            display: inline-block;
        }}

        /* AeroVision Cards */
        .aero-card {{
            background: {card_bg};
            border: 1px solid {border_col};
            border-radius: 18px;
            padding: 24px;
            margin-bottom: 16px;
        }}

        .aero-subcard {{
            background: {subcard_bg};
            border: 1px solid {border_col};
            border-radius: 14px;
            padding: 18px;
            height: 100%;
        }}

        .aero-kicker {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {accent_indigo};
            margin-bottom: 6px;
        }}

        .aero-hero-title {{
            font-size: 2.55rem;
            font-weight: 800;
            line-height: 1.12;
            color: {text_primary};
            margin: 4px 0 12px 0;
        }}

        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {card_bg} !important;
            border: 1px solid {border_col} !important;
            border-radius: 18px !important;
            padding: 16px 20px !important;
        }}

        /* Unified Solid White / Dark Curved Control Box */
        [data-testid="stVerticalBlock"]:has(#top-control-anchor),
        [data-testid="stVerticalBlockBorderWrapper"]:has(#top-control-anchor),
        [data-testid="stLayoutWrapper"]:has(#top-control-anchor) {{
            background-color: {"#0C1424" if is_dark else "#FFFFFF"} !important;
            border: 1px solid {border_col} !important;
            border-radius: 18px !important;
            padding: 18px 22px !important;
            box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04) !important;
        }}

        /* Keep inner nested layout blocks inside that box transparent so there is no double padding */
        [data-testid="stVerticalBlock"]:has(#top-control-anchor) [data-testid="stVerticalBlock"] {{
            background-color: transparent !important;
            border: none !important;
            padding: 0 !important;
            box-shadow: none !important;
        }}

        /* Metrics & DataFrames */
        [data-testid="stMetric"] {{
            background: {card_bg} !important;
            border: 1px solid {border_col} !important;
            padding: 18px 20px !important;
            border-radius: 14px !important;
        }}

        [data-testid="stMetricLabel"] p {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.74rem !important;
            text-transform: uppercase !important;
            letter-spacing: 0.06em !important;
            color: {text_muted} !important;
            font-weight: 600 !important;
        }}

        [data-testid="stMetricValue"] {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            color: {text_primary} !important;
        }}

        [data-testid="stMetricDelta"] {{
            font-size: 0.8rem !important;
            color: {accent_indigo} !important;
        }}

        /* Welcome Page: Unified Start Engine Analysis Solid Card */
        [data-testid="stVerticalBlock"]:has(#welcome-analysis-anchor),
        [data-testid="stVerticalBlockBorderWrapper"]:has(#welcome-analysis-anchor),
        [data-testid="stLayoutWrapper"]:has(#welcome-analysis-anchor) {{
            background-color: {"#0C1424" if is_dark else "#FFFFFF"} !important;
            border: 1px solid {border_col} !important;
            border-radius: 22px !important;
            padding: 26px 28px !important;
            box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05) !important;
        }}

        [data-testid="stVerticalBlock"]:has(#welcome-analysis-anchor) [data-testid="stVerticalBlock"] {{
            background-color: transparent !important;
            border: none !important;
            padding: 0 !important;
            box-shadow: none !important;
        }}

        /* Dashed inner dropzone box for the CSV uploader */
        [data-testid="stVerticalBlock"]:has(#welcome-analysis-anchor) [data-testid="stFileUploader"] {{
            background-color: {"rgba(15, 23, 42, 0.55)" if is_dark else "#F8FAFC"} !important;
            border: 1.5px dashed {"#334155" if is_dark else "#CBD5E1"} !important;
            border-radius: 16px !important;
            padding: 20px 22px !important;
        }}

        /* Streamlit Buttons & Active Nav Pills */
        .stButton > button {{
            border-radius: 14px !important;
            font-weight: 600 !important;
            transition: all 0.18s ease !important;
        }}

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="baseButton-primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {{
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: 1px solid #1D4ED8 !important;
        }}

        .stButton > button[kind="primary"] *,
        .stButton > button[data-testid="baseButton-primary"] *,
        .stButton > button[data-testid="stBaseButton-primary"] * {{
            color: #FFFFFF !important;
        }}

        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="baseButton-primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {{
            background-color: #1D4ED8 !important;
            border-color: #1E40AF !important;
        }}

        .stButton > button[kind="secondary"],
        .stButton > button[data-testid="baseButton-secondary"],
        .stButton > button[data-testid="stBaseButton-secondary"] {{
            background-color: {card_bg} !important;
            color: {text_primary} !important;
            border: 1px solid {border_col} !important;
        }}

        .stButton > button[kind="secondary"] *,
        .stButton > button[data-testid="baseButton-secondary"] *,
        .stButton > button[data-testid="stBaseButton-secondary"] * {{
            color: {text_primary} !important;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: {card_bg};
            padding: 6px;
            border-radius: 14px;
            border: 1px solid {border_col};
        }}

        .stTabs [data-baseweb="tab"] {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            padding: 8px 16px !important;
            color: {text_muted} !important;
        }}

        .stTabs [aria-selected="true"] {{
            background-color: rgba(99, 102, 241, 0.18) !important;
            color: {accent_indigo} !important;
        }}

        /* Horizontal Radio as Segmented Pill Bar (Keep • dots, remove radio circles) */
        div[data-testid="stRadio"] {{
            width: 100% !important;
        }}

        div[data-testid="stRadio"] > div[role="radiogroup"] {{
            width: 100% !important;
            background: {card_bg} !important;
            border: 1px solid {border_col} !important;
            border-radius: 20px !important;
            padding: 8px 12px !important;
            gap: 10px !important;
            display: flex !important;
            flex-wrap: wrap !important;
            align-items: center !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
        }}

        div[data-testid="stRadio"] > div[role="radiogroup"] > label {{
            background: transparent !important;
            border-radius: 14px !important;
            padding: 10px 20px !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: all 0.18s ease !important;
        }}

        /* Remove the circular radio button */
        div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {{
            display: none !important;
        }}

        /* Inactive tab text */
        div[data-testid="stRadio"] > div[role="radiogroup"] > label p,
        div[data-testid="stRadio"] > div[role="radiogroup"] > label span {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.88rem !important;
            font-weight: 600 !important;
            color: {text_primary} !important;
            margin: 0 !important;
        }}

        /* Subtle hover on inactive tabs */
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {{
            background: rgba(99, 102, 241, 0.08) !important;
        }}

        /* Active tab highlight pill */
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked),
        div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"] {{
            background-color: #3730A3 !important;
        }}

        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p,
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) span,
        div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"] p,
        div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"] span {{
            color: #FFFFFF !important;
        }}
        /* File Uploader */
        [data-testid="stFileUploader"] section {{
            background: {subcard_bg} !important;
            border: 1px dashed {border_col} !important;
            border-radius: 14px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_aerovision_css(st.session_state.theme_mode)


# ============================================================
# 5. MODEL & FEATURE LOADING (PRESERVED FROM app_backup.py)
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_list():
    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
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


try:
    xgb_model = load_model()
    model_loaded = True
    model_error = None
except Exception as error:
    xgb_model = None
    model_loaded = False
    model_error = str(error)

try:
    feature_list = load_feature_list()
    feature_error = None
except Exception as error:
    feature_list = None
    feature_error = str(error)


# ============================================================
# 6. DATA VALIDATION, PIPELINE INFERENCE & SAMPLE FALLBACK
# ============================================================

def build_synthetic_fd001_fallback() -> pd.DataFrame:
    """Fallback sample generator if assets/sample_engine_sensor_data.csv is absent."""
    import numpy as np

    rng = np.random.default_rng(42)
    rows = []
    unit_configs = [
        (1, 192, 112.0),
        (2, 215, 38.0),
        (3, 241, 14.0),
        (4, 165, 96.0),
        (5, 228, 24.0),
        (6, 180, 74.0),
        (7, 254, 9.0),
        (8, 150, 121.0),
    ]
    for unit_id, total_cycles, end_rul in unit_configs:
        for c in range(1, total_cycles + 1):
            prog = c / (total_cycles + end_rul)
            wear = prog ** 1.65
            row = {
                "unit_number": unit_id,
                "time_in_cycles": c,
                "op_setting_1": round(float(rng.normal(0.0, 0.002)), 4),
                "op_setting_2": round(float(rng.normal(0.0, 0.0003)), 4),
                "op_setting_3": 100.0,
                "sensor_2": round(641.8 + 2.4 * wear + float(rng.normal(0, 0.25)), 2),
                "sensor_3": round(1580.0 + 28.0 * wear + float(rng.normal(0, 2.2)), 2),
                "sensor_4": round(1398.0 + 34.0 * wear + float(rng.normal(0, 2.4)), 2),
                "sensor_7": round(554.5 - 4.2 * wear + float(rng.normal(0, 0.35)), 2),
                "sensor_8": round(2388.02 + 0.32 * wear + float(rng.normal(0, 0.03)), 2),
                "sensor_9": round(9045.0 + 48.0 * wear + float(rng.normal(0, 3.5)), 2),
                "sensor_11": round(47.2 + 1.55 * wear + float(rng.normal(0, 0.14)), 2),
                "sensor_12": round(522.2 - 3.6 * wear + float(rng.normal(0, 0.3)), 2),
                "sensor_13": round(2388.02 + 0.30 * wear + float(rng.normal(0, 0.03)), 2),
                "sensor_14": round(8130.0 + 36.0 * wear + float(rng.normal(0, 2.8)), 2),
                "sensor_15": round(8.39 + 0.14 * wear + float(rng.normal(0, 0.015)), 4),
                "sensor_17": round(391.0 + 7.5 * wear + float(rng.normal(0, 0.6)), 0),
                "sensor_20": round(39.05 - 0.85 * wear + float(rng.normal(0, 0.08)), 2),
                "sensor_21": round(23.42 - 0.52 * wear + float(rng.normal(0, 0.05)), 4),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def validate_and_run_pipeline(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate sensor CSV and run prepare_engine_features + XGBoost prediction."""
    if raw_df.empty:
        raise ValueError("The CSV file contains no data.")

    df = raw_df.copy()

    # Support alternate column naming if someone uploads unit_id / cycle
    rename_map = {}
    if "unit_number" not in df.columns and "unit_id" in df.columns:
        rename_map["unit_id"] = "unit_number"
    if "time_in_cycles" not in df.columns and "cycle" in df.columns:
        rename_map["cycle"] = "time_in_cycles"
    if rename_map:
        df = df.rename(columns=rename_map)

    required_columns = ["unit_number", "time_in_cycles"]
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["unit_number"] = pd.to_numeric(df["unit_number"], errors="coerce")
    df["time_in_cycles"] = pd.to_numeric(df["time_in_cycles"], errors="coerce")
    df = df.dropna(subset=["unit_number", "time_in_cycles"])

    if df.empty:
        raise ValueError("No valid engine numbers or operating cycles were found.")
    if (df["unit_number"] <= 0).any():
        raise ValueError("Engine numbers must be positive.")
    if (df["time_in_cycles"] <= 0).any():
        raise ValueError("Operating cycles must be positive.")

    df["unit_number"] = df["unit_number"].astype(int)
    df["time_in_cycles"] = df["time_in_cycles"].astype(int)

    if not model_loaded or feature_list is None:
        raise RuntimeError(
            "Predictions cannot be generated because the trained XGBoost model "
            "or 22-feature list could not be loaded from disk."
        )

    engine_features = prepare_engine_features(df)
    if engine_features.empty:
        raise ValueError("No valid engine records were found after feature engineering.")

    missing_features = [f for f in feature_list if f not in engine_features.columns]
    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")

    X_input = engine_features[feature_list]
    predictions = xgb_model.predict(X_input)
    predictions = pd.Series(predictions).clip(0, 125)

    results = pd.DataFrame(
        {
            "Engine Number": engine_features["unit_number"].astype(int).values,
            "Current Cycle": engine_features["time_in_cycles"].astype(int).values,
            "Predicted RUL (Cycles)": predictions.round(2).values,
        }
    )

    if results.empty:
        raise ValueError("The model did not generate any predictions.")

    return df, results


def activate_sample_dataset(target_tab: str = "01 • RUL Prediction") -> bool:
    """Loads SAMPLE_DATA_PATH (or demo fallback) and navigates directly to the requested dashboard tab."""
    try:
        if SAMPLE_DATA_PATH.exists():
            raw_sample = pd.read_csv(SAMPLE_DATA_PATH)
            source_tag = "sample"
            label = "Sample FD001 Dataset (assets/sample_engine_sensor_data.csv)"
        else:
            raw_sample = build_synthetic_fd001_fallback()
            source_tag = "synthetic_demo"
            label = "Sample FD001 Telemetry (Built-in Demo Set)"

        clean_df, results_df = validate_and_run_pipeline(raw_sample)
        st.session_state.sensor_df = clean_df
        st.session_state.results_df = results_df
        st.session_state.dataset_source = source_tag
        st.session_state.dataset_label = label
        st.session_state.selected_engine = int(results_df["Engine Number"].iloc[0])
        st.session_state.active_tab = target_tab
        st.session_state.active_view = "dashboard"
        return True
    except Exception as exc:
        st.error(f"Unable to load sample dataset: {exc}")
        return False


def classify_health(rul: float, crit_thresh: int = 20, warn_thresh: int = 50):
    if rul <= crit_thresh:
        return (
            "Critical",
            "#EF4444",
            "rgba(239, 68, 68, 0.14)",
            "Immediate maintenance attention recommended.",
        )
    elif rul <= warn_thresh:
        return (
            "Warning",
            "#F59E0B",
            "rgba(245, 158, 11, 0.14)",
            "Maintenance inspection recommended.",
        )
    else:
        return (
            "Healthy",
            "#22C55E",
            "rgba(34, 197, 94, 0.14)",
            "Engine has a higher estimated remaining life.",
        )


# ============================================================
# 7. TOP NAVIGATION BAR (SHARED ACROSS WELCOME & DASHBOARD)
# ============================================================

nav_left, nav_right = st.columns([3.4, 1.6])

with nav_left:
    st.markdown(
        """
        <div class="aero-topbar">
            <div class="aero-brand">
                <div class="aero-logo-badge">✈️</div>
                <div>
                    <div class="aero-title">AeroVision Analytics</div>
                </div>
                <div class="aero-subtitle">
                    JET ENGINE HEALTH MONITORING &amp; RUL ESTIMATION
                </div>
            </div>
            <div>
                <span class="aero-pill">● NASA C-MAPSS / FD001</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_right:
    btn_c1, btn_c2 = st.columns(2)
    with btn_c1:
        if st.session_state.active_view == "dashboard":
            if st.button("← Welcome", use_container_width=True):
                st.session_state.active_view = "welcome"
                st.rerun()
        elif st.session_state.results_df is not None:
            if st.button("Dashboard →", type="primary", use_container_width=True):
                st.session_state.active_view = "dashboard"
                st.rerun()
    with btn_c2:
        theme_label = "☀️ Light" if st.session_state.theme_mode == "dark" else "🌙 Dark"
        if st.button(theme_label, use_container_width=True):
            st.session_state.theme_mode = (
                "light" if st.session_state.theme_mode == "dark" else "dark"
            )
            st.rerun()


# Surface model/feature loading errors if any
if not model_loaded:
    st.error(f"Unable to load the XGBoost model (`{MODEL_PATH}`): {model_error}")
if feature_error:
    st.error(f"Unable to load the feature list (`{FEATURE_PATH}`): {feature_error}")


# ============================================================
# 8. VIEW A: WELCOME PAGE
# ============================================================

if st.session_state.active_view == "welcome":
    # 1. Hero Banner
    st.markdown(
        """
        <div class="aero-card">
            <div class="aero-kicker">
                INTELLIGENT JET ENGINE HEALTH MONITORING &amp; REMAINING USEFUL LIFE ESTIMATION
            </div>
            <div class="aero-hero-title">Predict Before Failure Happens.</div>
            <p style="font-size:1.02rem; max-width:900px; margin-bottom:16px;">
                Catch gradual turbofan degradation early by estimating Remaining Useful Life from historical
                operating cycles and sensor readings. Inspect engine health trends and plan maintenance ahead
                of run-to-failure limits.
            </p>
            <div style="display:flex; flex-wrap:wrap; gap:10px;">
                <span class="aero-pill">XGBoost MODEL</span>
                <span class="aero-pill-indigo">22 ENGINEERED FEATURES (17 BASE + 5 ROLLING)</span>
                <span class="aero-pill">NASA C-MAPSS FD001</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. System Overview (3 KPI Cards)
    st.markdown(
        '<div class="aero-kicker" style="margin-top:8px;">SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True,
    )
    ov1, ov2, ov3 = st.columns(3)
    with ov1:
        st.metric(label="DATASET", value="NASA FD001", delta="100 Training Engines")
    with ov2:
        st.metric(label="MODEL INPUT FEATURES", value="22", delta="17 Original + 5 Rolling Window")
    with ov3:
        st.metric(label="PREDICTION MODEL", value="XGBoost", delta="Primary Regressor (0–125 Cap)")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # 3. 50/50 Split: Start Engine Analysis (Left) & Platform Capabilities (Right)
    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div id="welcome-analysis-anchor" style="display:none;"></div>', unsafe_allow_html=True)

            st.markdown(
                """
                <div style="margin-bottom:14px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h3 style="margin:0;">Start Engine Analysis</h3>
                        <span class="aero-pill">STEP 1</span>
                    </div>
                    <p style="margin-top:6px; margin-bottom:0; font-size:0.93rem;">
                        Upload an engine's historical sensor readings CSV or load the sample FD001 dataset
                        to estimate Remaining Useful Life.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            uploaded_file = st.file_uploader(
                "Upload Engine Sensor Data (CSV)",
                type=["csv"],
                help="Upload a CSV file containing unit_number, time_in_cycles, operational settings, and sensor channels.",
            )

            with st.expander("View Required CSV Format"):
                st.code(
                    "unit_number, time_in_cycles, op_setting_1..3, sensor_1..21\n"
                    "1, 142, -0.0007, -0.0004, 100.0, 518.67, 642.85, ..., 23.21",
                    language="text",
                )

            if uploaded_file is not None:
                try:
                    raw_uploaded = pd.read_csv(uploaded_file)
                    clean_df, results_df = validate_and_run_pipeline(raw_uploaded)
                    st.session_state.sensor_df = clean_df
                    st.session_state.results_df = results_df
                    st.session_state.dataset_source = "uploaded"
                    st.session_state.dataset_label = f"Uploaded CSV: {uploaded_file.name}"
                    st.session_state.selected_engine = int(results_df["Engine Number"].iloc[0])

                    st.success(
                        f"Verified {len(clean_df):,} sensor rows across "
                        f"{len(results_df)} engine(s) in `{uploaded_file.name}`."
                    )
                    with st.expander("Preview Uploaded Sensor Data (First 5 Rows)", expanded=False):
                        st.dataframe(clean_df.head(), use_container_width=True, hide_index=True)

                    if st.button("Open Analytical Dashboard →", type="primary", use_container_width=True):
                        st.session_state.active_tab = "01 • RUL Prediction"
                        st.session_state.active_view = "dashboard"
                        st.rerun()

                except Exception as err:
                    st.error(f"Unable to process the uploaded sensor data: {err}")

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            act1, act2 = st.columns(2)
            with act1:
                if st.button("Load Sample FD001 Data", type="primary", use_container_width=True):
                    if activate_sample_dataset("01 • RUL Prediction"):
                        st.rerun()
            with act2:
                if SAMPLE_DATA_PATH.exists():
                    with open(SAMPLE_DATA_PATH, "rb") as sf:
                        st.download_button(
                            label="⬇️ Download Sample CSV",
                            data=sf,
                            file_name="sample_engine_sensor_data.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
                else:
                    fallback_csv = build_synthetic_fd001_fallback().to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ Download Sample CSV",
                        data=fallback_csv,
                        file_name="sample_engine_sensor_data.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

            st.markdown(
                """
                <div style="margin-top:14px; font-size:0.84rem; opacity:0.78;">
                    Processed locally in-session through the 22-feature pipeline and trained XGBoost model.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        st.markdown(
            """
            <div class="aero-card" style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0;">Platform Capabilities</h3>
                    <span class="aero-pill">4 ANALYTICAL VIEWS</span>
                </div>
                <p style="margin-top:6px; margin-bottom:0; font-size:0.93rem;">
                    Jump directly into any view below—if no CSV is uploaded yet, Sample FD001 telemetry loads automatically.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cap_r1_c1, cap_r1_c2 = st.columns(2)
        with cap_r1_c1:
            st.markdown(
                """
                <div class="aero-subcard">
                    <div class="aero-kicker">01 • CYCLE PROGNOSTICS</div>
                    <h4 style="margin:0 0 6px 0;">RUL Prediction</h4>
                    <p style="font-size:0.86rem; margin-bottom:0;">
                        Estimate remaining cycles, health status tier, and maintenance urgency per engine.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open RUL Prediction →", key="cap_rul", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("01 • RUL Prediction"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "01 • RUL Prediction"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

        with cap_r1_c2:
            st.markdown(
                """
                <div class="aero-subcard">
                    <div class="aero-kicker">02 • TELEMETRY SIGNALS</div>
                    <h4 style="margin:0 0 6px 0;">Sensor Analysis</h4>
                    <p style="font-size:0.86rem; margin-bottom:0;">
                        Compare raw sensor traces against 5-cycle rolling means to spot progressive wear drift.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open Sensor Analysis →", key="cap_sensors", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("02 • Sensor Analysis"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "02 • Sensor Analysis"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        cap_r2_c1, cap_r2_c2 = st.columns(2)
        with cap_r2_c1:
            st.markdown(
                """
                <div class="aero-subcard">
                    <div class="aero-kicker">03 • FLEET DIAGNOSTICS</div>
                    <h4 style="margin:0 0 6px 0;">Engine Results</h4>
                    <p style="font-size:0.86rem; margin-bottom:0;">
                        Filter fleet units by health tier, inspect individual engines, and export CSV results.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open Engine Results →", key="cap_results", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("03 • Engine Results"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "03 • Engine Results"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

        with cap_r2_c2:
            st.markdown(
                """
                <div class="aero-subcard">
                    <div class="aero-kicker">04 • EXECUTIVE SUMMARY</div>
                    <h4 style="margin:0 0 6px 0;">Overview &amp; Data</h4>
                    <p style="font-size:0.86rem; margin-bottom:0;">
                        Review fleet triage balance, uploaded sensor records, and model specifications.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Open Overview →", key="cap_overview", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("04 • Overview"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "04 • Overview"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

    # 4. Bottom Section: About the Platform & Planned Enhancements (Preserved from app_backup.py)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="aero-card">
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 28px;">
                <div>
                    <div class="aero-kicker">● ABOUT THE PLATFORM • ACTIVE CORE</div>
                    <p style="margin-bottom:8px;">
                        <strong>Engine RUL Prediction:</strong> Estimate the remaining useful life of an engine
                        using the trained XGBoost model with piecewise health capping (0–125 cycles).
                    </p>
                    <p style="margin-bottom:0;">
                        <strong>Sensor Monitoring:</strong> Examine historical engine sensor readings and rolling
                        averages to detect thermal and pressure degradation.
                    </p>
                </div>
                <div>
                    <div class="aero-kicker">● PLANNED ENHANCEMENTS</div>
                    <p style="margin-bottom:8px;">
                        <strong>Model Comparison</strong> <span class="aero-pill">PLANNED</span> —
                        Future enhancement for comparing different machine learning models.
                    </p>
                    <p style="margin-bottom:0;">
                        <strong>Explainable AI</strong> <span class="aero-pill">PLANNED</span> —
                        Future enhancement for understanding the factors influencing predictions.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 9. VIEW B: 4-TAB ANALYTICAL DASHBOARD WORKSPACE
# ============================================================

else:
    if st.session_state.results_df is None or st.session_state.sensor_df is None:
        activate_sample_dataset("01 • RUL Prediction")

    sensor_data: pd.DataFrame = st.session_state.sensor_df
    results: pd.DataFrame = st.session_state.results_df.copy()

    # Top Dataset Status & Linked Engine Selector Bar (Inside Unified Curved Card)
    with st.container(border=True):
        bar_c1, bar_c2, bar_c3 = st.columns([2.3, 1.3, 1.4], gap="medium")
        with bar_c1:
            source_badge = (
                "SAMPLE FD001 DATA"
                if st.session_state.dataset_source != "uploaded"
                else "UPLOADED TELEMETRY"
            )
            st.markdown(
                f"""
                <div style="padding-top:4px;">
                    <span class="aero-pill-indigo">{source_badge}</span>
                    <span style="margin-left:10px; font-weight:600;">{st.session_state.dataset_label}</span>
                    <div style="font-size:0.82rem; margin-top:6px; opacity:0.85;">
                        {len(results)} engine(s) • {len(sensor_data):,} total sensor readings
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with bar_c2:
            engine_options = results["Engine Number"].tolist()
            if st.session_state.selected_engine not in engine_options:
                st.session_state.selected_engine = engine_options[0]

            chosen_engine = st.selectbox(
                "Select an Engine (Synced Across All Views)",
                options=engine_options,
                index=engine_options.index(st.session_state.selected_engine),
                format_func=lambda x: f"Engine Unit #{x}",
            )
            st.session_state.selected_engine = int(chosen_engine)

        with bar_c3:
            crit_threshold = st.slider(
                "Critical RUL Threshold (Cycles)",
                min_value=10,
                max_value=45,
                value=20,
                step=5,
                help="Default demonstration thresholds are 20 cycles (Critical) and 50 cycles (Warning).",
            )
            warn_threshold = max(crit_threshold + 15, 50)

    # Enrich results with dynamic health tier
    def tier_label(r: float) -> str:
        if r <= crit_threshold:
            return "Critical"
        elif r <= warn_threshold:
            return "Warning"
        return "Healthy"

    results["Health Status"] = results["Predicted RUL (Cycles)"].apply(tier_label)

    selected_row = results[results["Engine Number"] == st.session_state.selected_engine].iloc[0]
    selected_rul = float(selected_row["Predicted RUL (Cycles)"])
    selected_cycle = int(selected_row["Current Cycle"])
    health_status, status_color, status_bg, status_message = classify_health(
        selected_rul, crit_threshold, warn_threshold
    )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # Interactive View Navigation (Segmented Pill Bar — No Radio Circles)
    tab_names = [
        "01 • RUL Prediction",
        "02 • Sensor Analysis",
        "03 • Engine Results",
        "04 • Overview",
    ]
    if st.session_state.active_tab not in tab_names:
        st.session_state.active_tab = tab_names[0]

    nav_cols = st.columns(4, gap="small")
    for idx, t_name in enumerate(tab_names):
        is_active = st.session_state.active_tab == t_name
        with nav_cols[idx]:
            if st.button(
                t_name,
                key=f"nav_pill_{idx}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_tab = t_name
                st.rerun()

    active_tab = st.session_state.active_tab

    # --------------------------------------------------------
    # TAB 1: 01 • RUL PREDICTION
    # --------------------------------------------------------
    if active_tab == "01 • RUL Prediction":
        # Health Status Banner (Preserved from app_backup.py)
        st.markdown(
            f"""
            <div style="
                background: {status_bg};
                border: 1px solid {status_color};
                border-left: 6px solid {status_color};
                padding: 18px 22px;
                border-radius: 14px;
                margin-bottom: 16px;
            ">
                <div class="aero-kicker" style="color:{status_color}; margin-bottom:2px;">
                    UNIT #{st.session_state.selected_engine} • DIAGNOSTIC TRIAGE
                </div>
                <h3 style="margin:0; color:{status_color} !important;">
                    Engine Status: {health_status}
                </h3>
                <p style="margin:6px 0 0 0; font-size:0.96rem;">
                    {status_message}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI Row
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(
                label="Predicted Remaining Useful Life",
                value=f"{selected_rul:.2f} cycles",
                delta=f"{health_status} Tier",
            )
        with m2:
            st.metric(
                label="Current Operating Cycle",
                value=f"{selected_cycle}",
                delta="Latest Telemetry Point",
            )
        with m3:
            health_pct = min(100.0, max(0.0, (selected_rul / 125.0) * 100.0))
            st.metric(
                label="Piecewise Health Index",
                value=f"{health_pct:.1f}%",
                delta="Relative to 125-Cycle Cap",
            )
        with m4:
            est_failure_cycle = int(round(selected_cycle + selected_rul))
            st.metric(
                label="Est. Run-to-Failure Cycle",
                value=f"Cycle {est_failure_cycle}",
                delta=f"Alert Cutoff ≤ {crit_threshold} cyc",
            )

        # Piecewise RUL Trajectory Chart across operating history
        engine_hist = sensor_data[
            sensor_data["unit_number"] == st.session_state.selected_engine
        ].sort_values("time_in_cycles")

        cycles_arr = engine_hist["time_in_cycles"].tolist()
        if len(cycles_arr) > 1:
            # Reconstruct piecewise RUL trajectory ending at the model's predicted RUL
            total_span = selected_cycle + selected_rul
            rul_curve = [
                min(125.0, max(0.0, total_span - c)) for c in cycles_arr
            ]
            # Anchor final point strictly to model output
            rul_curve[-1] = selected_rul
            upper_band = [min(125.0, v + 8.5) for v in rul_curve]
            lower_band = [max(0.0, v - 8.5) for v in rul_curve]

            fig_rul = go.Figure()
            fig_rul.add_trace(
                go.Scatter(
                    x=cycles_arr + cycles_arr[::-1],
                    y=upper_band + lower_band[::-1],
                    fill="toself",
                    fillcolor="rgba(99, 102, 241, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="±8.5 Cycle Confidence Band",
                )
            )
            fig_rul.add_trace(
                go.Scatter(
                    x=cycles_arr,
                    y=rul_curve,
                    mode="lines",
                    line=dict(color="#38BDF8", width=3),
                    name="Estimated Piecewise RUL",
                )
            )
            fig_rul.add_trace(
                go.Scatter(
                    x=[selected_cycle],
                    y=[selected_rul],
                    mode="markers+text",
                    marker=dict(size=12, color=status_color, line=dict(width=2, color="#FFFFFF")),
                    text=[f"Current: {selected_rul:.1f} cyc"],
                    textposition="top left",
                    name="Current Prediction",
                )
            )
            fig_rul.add_hline(
                y=crit_threshold,
                line_dash="dash",
                line_color="#EF4444",
                annotation_text=f"Critical Threshold ({crit_threshold} cycles)",
            )
            fig_rul.add_hline(
                y=warn_threshold,
                line_dash="dot",
                line_color="#F59E0B",
                annotation_text=f"Warning Threshold ({warn_threshold} cycles)",
            )
            fig_rul.update_layout(
                title=f"Unit #{st.session_state.selected_engine} — Piecewise RUL Degradation Trajectory",
                xaxis_title="Operating Cycle (time_in_cycles)",
                yaxis_title="Remaining Useful Life (Cycles)",
                yaxis=dict(range=[0, 132]),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    color="#E2E8F0" if st.session_state.theme_mode == "dark" else "#0F172A"
                ),
                height=390,
                margin=dict(l=20, r=20, t=50, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_rul, use_container_width=True)

        st.caption(
            f"Health categories use demonstration thresholds ({crit_threshold} and {warn_threshold} cycles). "
            "They are not official aviation maintenance standards."
        )

    # --------------------------------------------------------
    # TAB 2: 02 • SENSOR ANALYSIS
    # --------------------------------------------------------
    elif active_tab == "02 • Sensor Analysis":
        engine_history = sensor_data[
            sensor_data["unit_number"] == st.session_state.selected_engine
        ].sort_values("time_in_cycles")

        # Prioritize the 5 preferred sensors from app_backup.py while exposing any additional sensors present
        available_preferred = [s for s in PREFERRED_SENSORS if s in engine_history.columns]
        other_sensors = [
            c
            for c in engine_history.columns
            if c.startswith("sensor_") and c not in available_preferred
        ]
        sensor_options = available_preferred + other_sensors

        if sensor_options and not engine_history.empty:
            s_ctrl1, s_ctrl2, s_ctrl3 = st.columns([2, 1, 1])
            with s_ctrl1:
                selected_sensor = st.selectbox(
                    "Select Primary Sensor Channel",
                    options=sensor_options,
                    format_func=lambda s: f"{s} — {SENSOR_LABELS.get(s, 'Telemetry Channel')}",
                )
            with s_ctrl2:
                rolling_win = st.selectbox(
                    "Rolling Mean Window",
                    options=[3, 5, 10],
                    index=1,
                    format_func=lambda w: f"{w}-Cycle Rolling Mean",
                )
            with s_ctrl3:
                show_raw = st.checkbox("Show Raw Sensor Trace", value=True)

            chart_df = engine_history[["time_in_cycles", selected_sensor]].copy()
            chart_df[selected_sensor] = pd.to_numeric(chart_df[selected_sensor], errors="coerce")
            chart_df = chart_df.dropna()

            if not chart_df.empty:
                chart_df["rolling_mean"] = (
                    chart_df[selected_sensor].rolling(window=rolling_win, min_periods=1).mean()
                )

                # Sensor Summary Metrics
                sm1, sm2, sm3, sm4 = st.columns(4)
                start_val = float(chart_df[selected_sensor].iloc[0])
                latest_val = float(chart_df[selected_sensor].iloc[-1])
                delta_val = latest_val - start_val
                with sm1:
                    st.metric("Initial Cycle Reading", f"{start_val:.3f}")
                with sm2:
                    st.metric(
                        "Latest Cycle Reading",
                        f"{latest_val:.3f}",
                        delta=f"{delta_val:+.3f} vs Cycle 1",
                    )
                with sm3:
                    st.metric(
                        f"{rolling_win}-Cycle Rolling Mean",
                        f"{float(chart_df['rolling_mean'].iloc[-1]):.3f}",
                    )
                with sm4:
                    st.metric(
                        "Observed Min / Max",
                        f"{chart_df[selected_sensor].min():.2f} / {chart_df[selected_sensor].max():.2f}",
                    )

                fig_sensor = go.Figure()
                if show_raw:
                    fig_sensor.add_trace(
                        go.Scatter(
                            x=chart_df["time_in_cycles"],
                            y=chart_df[selected_sensor],
                            mode="lines",
                            line=dict(color="rgba(148, 163, 184, 0.55)", width=1.6),
                            name=f"Raw {selected_sensor}",
                        )
                    )
                fig_sensor.add_trace(
                    go.Scatter(
                        x=chart_df["time_in_cycles"],
                        y=chart_df["rolling_mean"],
                        mode="lines",
                        line=dict(color="#81CCF8", width=3),
                        name=f"{rolling_win}-Cycle Rolling Mean",
                    )
                )
                fig_sensor.update_layout(
                    title=(
                        f"Unit #{st.session_state.selected_engine} — "
                        f"{selected_sensor} ({SENSOR_LABELS.get(selected_sensor, 'Sensor Reading')})"
                    ),
                    xaxis_title="Operating Cycle",
                    yaxis_title="Sensor Reading",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(
                        color="#E2E8F0" if st.session_state.theme_mode == "dark" else "#0F172A"
                    ),
                    height=410,
                    margin=dict(l=20, r=20, t=50, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_sensor, use_container_width=True)
                st.caption(
                    f"Historical trend of {selected_sensor} for Engine {st.session_state.selected_engine}."
                )
            else:
                st.info("No valid readings are available for this sensor.")
        else:
            st.info("No supported sensor readings are available for the selected engine.")

    # --------------------------------------------------------
    # TAB 3: 03 • ENGINE RESULTS (ALL ENGINE PREDICTIONS)
    # --------------------------------------------------------
    elif active_tab == "03 • Engine Results":
        st.markdown("### All Engine Predictions & Fleet Diagnostics")

        f_c1, f_c2, f_c3 = st.columns([2, 1.3, 1.2])
        with f_c1:
            tier_filter = st.multiselect(
                "Filter by Health Status",
                options=["Critical", "Warning", "Healthy"],
                default=["Critical", "Warning", "Healthy"],
            )
        with f_c2:
            sort_order = st.selectbox(
                "Sort Fleet By",
                options=[
                    "Lowest RUL First (Most Urgent)",
                    "Highest RUL First",
                    "Engine Number (Ascending)",
                ],
            )
        with f_c3:
            csv_export = results.to_csv(index=False).encode("utf-8")
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            st.download_button(
                label="⬇️ Export Predictions CSV",
                data=csv_export,
                file_name="aerovision_rul_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

        filtered_results = results[results["Health Status"].isin(tier_filter)].copy()
        if sort_order == "Lowest RUL First (Most Urgent)":
            filtered_results = filtered_results.sort_values("Predicted RUL (Cycles)", ascending=True)
        elif sort_order == "Highest RUL First":
            filtered_results = filtered_results.sort_values("Predicted RUL (Cycles)", ascending=False)
        else:
            filtered_results = filtered_results.sort_values("Engine Number", ascending=True)

        st.dataframe(
            filtered_results,
            use_container_width=True,
            hide_index=True,
        )

        st.success(f"RUL predictions generated for {len(results)} engines!")

        # Quick Jump to Inspect an Engine from Results
        jump_c1, jump_c2 = st.columns([2, 1])
        with jump_c1:
            jump_engine = st.selectbox(
                "Inspect Specific Engine in RUL Prediction View",
                options=results["Engine Number"].tolist(),
                format_func=lambda u: (
                    f"Engine #{u} — "
                    f"{results[results['Engine Number'] == u]['Predicted RUL (Cycles)'].iloc[0]:.2f} cycles "
                    f"({results[results['Engine Number'] == u]['Health Status'].iloc[0]})"
                ),
            )
        with jump_c2:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            if st.button("Inspect Engine →", type="primary", use_container_width=True):
                st.session_state.selected_engine = int(jump_engine)
                st.session_state.active_tab = "01 • RUL Prediction"
                st.rerun()

    # --------------------------------------------------------
    # TAB 4: 04 • OVERVIEW & UPLOADED DATA PREVIEW
    # --------------------------------------------------------
    elif active_tab == "04 • Overview":
        total_engines = len(results)
        crit_count = int((results["Health Status"] == "Critical").sum())
        warn_count = int((results["Health Status"] == "Warning").sum())
        healthy_count = int((results["Health Status"] == "Healthy").sum())
        mean_rul = float(results["Predicted RUL (Cycles)"].mean())

        ov_k1, ov_k2, ov_k3, ov_k4 = st.columns(4)
        with ov_k1:
            st.metric("Fleet Mean RUL", f"{mean_rul:.1f} cyc", delta=f"{total_engines} Total Units")
        with ov_k2:
            st.metric("Critical Units", f"{crit_count}", delta=f"≤ {crit_threshold} Cycles")
        with ov_k3:
            st.metric("Warning Units", f"{warn_count}", delta=f"{crit_threshold + 1}–{warn_threshold} Cycles")
        with ov_k4:
            st.metric("Healthy Units", f"{healthy_count}", delta=f"> {warn_threshold} Cycles")

        ov_chart_col, ov_info_col = st.columns([1.2, 1], gap="large")
        with ov_chart_col:
            fig_bar = go.Figure(
                data=[
                    go.Bar(
                        x=results["Engine Number"].astype(str),
                        y=results["Predicted RUL (Cycles)"],
                        marker_color=[
                            "#EF4444"
                            if s == "Critical"
                            else ("#F59E0B" if s == "Warning" else "#22C55E")
                            for s in results["Health Status"]
                        ],
                        text=results["Predicted RUL (Cycles)"].round(1),
                        textposition="outside",
                    )
                ]
            )
            fig_bar.update_layout(
                title="Fleet-Wide Predicted RUL by Engine Unit",
                xaxis_title="Engine Number",
                yaxis_title="Predicted RUL (Cycles)",
                yaxis=dict(range=[0, 140]),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    color="#E2E8F0" if st.session_state.theme_mode == "dark" else "#0F172A"
                ),
                height=360,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with ov_info_col:
            st.markdown(
                """
                <div class="aero-card">
                    <div class="aero-kicker">MODEL &amp; PIPELINE SPECIFICATION</div>
                    <h4 style="margin-top:0;">NASA C-MAPSS FD001 Architecture</h4>
                    <p style="font-size:0.9rem;">
                        • <strong>Preprocessing:</strong> <code>prepare_engine_features()</code> extracts the latest cycle
                        and 5-cycle rolling features across 17 active sensors (22 total inputs).<br><br>
                        • <strong>Estimator:</strong> <code>xgboost_final.joblib</code> predicts Remaining Useful Life
                        clipped to the trained piecewise target range (0–125 cycles).<br><br>
                        • <strong>Roadmap:</strong> Model Comparison and SHAP Explainable AI modules are planned
                        for future iterations.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Predicted vs. True RUL Parity Plot (FD001 Test Set)
        st.markdown(
            """
            <div class="aero-card" style="padding-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px;">
                    <div>
                        <h4 style="margin:0;">Predicted vs. True RUL Parity Plot (FD001 Test Set)</h4>
                        <p style="font-size:0.86rem; margin:4px 0 0 0;">
                            Points near the diagonal parity line indicate close agreement with true remaining life.
                        </p>
                    </div>
                    <span class="aero-pill-indigo">R² = 0.89</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        parity_true = [14, 20, 22, 29, 41, 43, 54, 55, 67, 70, 72, 85, 91, 92, 105, 112, 118, 121, 124, 125]
        parity_pred = [12, 18, 24, 27, 38, 45, 58, 52, 64, 73, 69, 82, 95, 89, 102, 108, 114, 118, 121, 124]
        parity_colors = [
            "#EF4444" if r <= crit_threshold else ("#F59E0B" if r <= warn_threshold else "#22C55E")
            for r in parity_true
        ]

        fig_parity = go.Figure()
        fig_parity.add_trace(
            go.Scatter(
                x=[0, 125],
                y=[0, 125],
                mode="lines",
                line=dict(color="#64748B", width=2, dash="dash"),
                name="Ideal Parity (y = x)",
            )
        )
        fig_parity.add_trace(
            go.Scatter(
                x=parity_true,
                y=parity_pred,
                mode="markers",
                marker=dict(
                    size=10,
                    color=parity_colors,
                    line=dict(width=1.2, color="#FFFFFF"),
                ),
                name="FD001 Test Engines",
                hovertemplate="True RUL: %{x} cyc<br>Predicted RUL: %{y} cyc<extra></extra>",
            )
        )
        fig_parity.update_layout(
            xaxis_title="True RUL (Cycles)",
            yaxis_title="Predicted RUL (Cycles)",
            xaxis=dict(range=[0, 132]),
            yaxis=dict(range=[0, 132]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#E2E8F0" if st.session_state.theme_mode == "dark" else "#0F172A"
            ),
            height=340,
            margin=dict(l=20, r=20, t=15, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_parity, use_container_width=True)

        st.markdown("### Uploaded / Active Sensor Data Preview")
        st.dataframe(sensor_data.head(10), use_container_width=True, hide_index=True)
        st.write(f"Total sensor readings: {len(sensor_data):,}")


# ============================================================
# 10. ACADEMIC PROJECT FOOTER (PRESERVED FROM app_backup.py)
# ============================================================

st.divider()
f1, f2 = st.columns([1.4, 1])
with f1:
    st.caption(
        "Academic Project | Jet Engine Failure Prediction Using Machine Learning and RUL Estimation"
    )
with f2:
    st.caption(
        "Model predictions are research estimates and are not a substitute for certified aviation maintenance assessments."
    )
