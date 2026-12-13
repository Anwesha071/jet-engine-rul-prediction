import math
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import preprocessing
from preprocessing import (
    FINAL_FEATURES,
    ROLLING_SENSORS,
    ROLLING_WINDOW,
    SELECTED_FEATURES,
    prepare_engine_features,
)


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
METADATA_PATH = BASE_DIR / "models" / "final_model_metadata.json"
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
    "sensor_6": "Bypass Duct Pressure (psia)",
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

REQUIRED_INPUT_COLUMNS = ["unit_number", "time_in_cycles"] + SELECTED_FEATURES

def safe_metric(value, digits=4):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(float(value)):
            return round(float(value), digits)
    return None


# ============================================================
# 3. SESSION STATE INITIALIZATION
# ============================================================

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"

if "active_view" not in st.session_state:
    st.session_state.active_view = "welcome"

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "01 • RUL Prediction"

if "dataset_source" not in st.session_state:
    st.session_state.dataset_source = None  # "uploaded" | "sample" | "synthetic_demo"

if "dataset_label" not in st.session_state:
    st.session_state.dataset_label = ""

if "uploaded_file_hash" not in st.session_state:
    st.session_state.uploaded_file_hash = None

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
    bg_gradient = (
        "linear-gradient(180deg, #0B1933 0%, #081226 48%, #060D1D 72%, #050914 100%)"
        if is_dark
        else "linear-gradient(180deg, #dbeafe 0%, #e7f1fd 32%, #f1f6fd 52%, #f8fafc 78%, #ffffff 100%)"
    )
    card_bg = "#0C1424" if is_dark else "#FFFFFF"
    subcard_bg = "#08101E" if is_dark else "#F8FAFC"
    border_col = "#1E293B" if is_dark else "#E2E8F0"
    card_shadow = (
        "0 4px 16px rgba(0, 0, 0, 0.35)"
        if is_dark
        else "0 2px 10px rgba(15, 23, 42, 0.04)"
    )
    text_primary = "#F8FAFC" if is_dark else "#0F172A"
    text_secondary = "#CBD5E1" if is_dark else "#1E293B"
    text_muted = "#94A3B8" if is_dark else "#475569"
    accent_indigo = "#818CF8" if is_dark else "#4338CA"
    accent_cyan = "#38BDF8" if is_dark else "#0369A1"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        /* 1. Root page canvas with blue-to-white top gradient */
        html, body, .stApp {{
            font-family: 'Inter', sans-serif;
            background-color: {bg_canvas} !important;
            background-image: {bg_gradient} !important;
            background-attachment: fixed !important;
            color: {text_primary} !important;
        }}

        /* 2. Strip outer wrapper container backgrounds & borders (Streamlit 1.37+ & Cloud) */
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > div,
        [data-testid="stAppViewContainer"] > section,
        [data-testid="stAppViewContainer"] > .main,
        [data-testid="stAppViewBlockContainer"],
        [data-testid="stHeader"],
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stMain"],
        [data-testid="stMain"] > div,
        [data-testid="stMainBlockContainer"],
        [data-testid="stMainBlockContainer"] > div:first-child,
        section.main > div,
        .main .block-container,
        .block-container {{
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            border-radius: 0 !important;
            box-shadow: none !important;
        }}


        .main .block-container,
        .block-container,
        [data-testid="stMainBlockContainer"] {{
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

        /* 3. Top Navigation Bar (Solid Floating White Card) */
        .aero-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 14px 20px;
            border-radius: 14px;
            background: {card_bg};
            border: 1px solid {border_col};
            box-shadow: {card_shadow};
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
            color: #FFFFFF;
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
            background: rgba(99, 102, 241, 0.12);
            color: {accent_indigo};
            border: 1px solid rgba(99, 102, 241, 0.30);
            display: inline-block;
        }}

        .aero-pill-amber {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 5px 12px;
            border-radius: 10px;
            background: rgba(245, 158, 11, 0.14);
            color: {"#FBBF24" if is_dark else "#B45309"};
            border: 1px solid rgba(245, 158, 11, 0.38);
            display: inline-block;
        }}

        /* AeroVision Floating Solid White Cards */
        .aero-card {{
            background: {card_bg};
            border: 1px solid {border_col};
            border-radius: 16px;
            padding: 24px 28px;
            box-shadow: {card_shadow};
            margin-bottom: 16px;
        }}

        .aero-subcard {{
            background: {subcard_bg};
            border: 1px solid {border_col};
            border-radius: 14px;
            padding: 18px;
            min-height: 168px;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            margin-bottom: 10px;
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
        
        /* Unified Solid White / Dark Curved Control Box */
        [data-testid="stVerticalBlock"]:has(#top-control-anchor):not(:has([data-testid="stVerticalBlock"] #top-control-anchor)),
        [data-testid="stVerticalBlockBorderWrapper"]:has(#top-control-anchor):not(:has([data-testid="stVerticalBlockBorderWrapper"])),
        [data-testid="stLayoutWrapper"]:has(#top-control-anchor):not(:has([data-testid="stLayoutWrapper"])) {{
            background-color: {card_bg} !important;
            border: 1px solid {border_col} !important;
            border-radius: 16px !important;
            padding: 18px 22px !important;
            box-shadow: {card_shadow} !important;
        }}
    

        /* Welcome Page: Unified Start Engine Analysis Solid White Card */
        [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has(#welcome-analysis-anchor):not(:has([data-testid="stVerticalBlock"] #welcome-analysis-anchor)),
        [data-testid="stVerticalBlockBorderWrapper"]:has(#welcome-analysis-anchor):not(:has([data-testid="stVerticalBlockBorderWrapper"])),
        [data-testid="stLayoutWrapper"]:has(#welcome-analysis-anchor):not(:has([data-testid="stLayoutWrapper"])) {{
            background-color: {card_bg} !important;
            border: 1px solid {border_col} !important;
            border-radius: 16px !important;
            padding: 24px 28px !important;
            box-shadow: {card_shadow} !important;
        }}

        /* Dashed inner dropzone box for the CSV uploader */
        [data-testid="stFileUploader"] {{
            background-color: {"rgba(15, 23, 42, 0.55)" if is_dark else "#F8FAFC"} !important;
            border: 1.5px dashed {"#334155" if is_dark else "#CBD5E1"} !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
        }}

        /* Welcome Page: Unified Platform Capabilities Solid White Card */
        [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has(#welcome-capabilities-anchor):not(:has([data-testid="stVerticalBlock"] #welcome-capabilities-anchor)),
        [data-testid="stVerticalBlockBorderWrapper"]:has(#welcome-capabilities-anchor):not(:has([data-testid="stVerticalBlockBorderWrapper"])),
        [data-testid="stLayoutWrapper"]:has(#welcome-capabilities-anchor):not(:has([data-testid="stLayoutWrapper"])) {{
            background-color: {card_bg} !important;
            border: 1px solid {border_col} !important;
            border-radius: 16px !important;
            padding: 24px 28px !important;
            box-shadow: {card_shadow} !important;
        }}
    

        /* Metric Cards (Solid White Floating Cards) */
        [data-testid="stMetric"] {{
            background: {card_bg} !important;
            border: 1px solid {border_col} !important;
            padding: 18px 20px !important;
            border-radius: 14px !important;
            box-shadow: {card_shadow} !important;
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

        /* Streamlit Buttons & Active Nav Pills */
        .stButton > button {{
            border-radius: 12px !important;
            font-weight: 600 !important;
            transition: all 0.18s ease !important;
        }}

        .stButton > button[kind="primary"],
        .stButton > button[data-testid="baseButton-primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {{
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: 1px solid #1D4ED8 !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.22) !important;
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
            box-shadow: {card_shadow} !important;
        }}

        .stButton > button[kind="secondary"] *,
        .stButton > button[data-testid="baseButton-secondary"] *,
        .stButton > button[data-testid="stBaseButton-secondary"] * {{
            color: {text_primary} !important;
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
# 5. MODEL, FEATURE LIST & METADATA LOADING
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_list():
    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        loaded_features = json.load(file)

    if not isinstance(loaded_features, list):
        raise ValueError("The feature list must be a JSON list.")
    if len(loaded_features) != 22:
        raise ValueError("The feature list must contain exactly 22 features.")
    if not all(isinstance(feature, str) for feature in loaded_features):
        raise ValueError("All feature names must be strings.")
    if len(set(loaded_features)) != len(loaded_features):
        raise ValueError("The feature list contains duplicate names.")
    if loaded_features != FINAL_FEATURES:
        raise ValueError(
            "Saved feature_list.json does not match preprocessing.FINAL_FEATURES order."
        )

    return loaded_features


@st.cache_data
def load_model_metadata():
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("Model metadata JSON must be an object.")
    return data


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

try:
    model_metadata = load_model_metadata()
    metadata_error = None
except Exception as error:
    model_metadata = None
    metadata_error = str(error)


# ============================================================
# 6. DATA VALIDATION, PIPELINE INFERENCE & SAMPLE FALLBACK
# ============================================================

def build_synthetic_fd001_fallback() -> pd.DataFrame:
    """
    Synthetic demo fallback generator matching the exact schema expected by
    preprocessing.py (operational_setting_1..2 and all 15 selected sensors).
    Clearly labeled as synthetic demo data whenever used.
    """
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
                "operational_setting_1": round(float(rng.normal(0.0, 0.002)), 4),
                "operational_setting_2": round(float(rng.normal(0.0, 0.0003)), 4),
                "sensor_2": round(641.8 + 2.4 * wear + float(rng.normal(0, 0.25)), 2),
                "sensor_3": round(1580.0 + 28.0 * wear + float(rng.normal(0, 2.2)), 2),
                "sensor_4": round(1398.0 + 34.0 * wear + float(rng.normal(0, 2.4)), 2),
                "sensor_6": round(21.61 + float(rng.normal(0, 0.002)), 3),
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
    """
    Validate sensor CSV strictly (schema, finite integer engine/cycle IDs, duplicates,
    and missing/non-numeric sensor values) before running prepare_engine_features
    and XGBoost inference.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("The CSV file contains no data rows.")

    df = raw_df.copy()

    # Check exact schema expected by preprocessing.py
    missing_columns = [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required column(s): {missing_columns}. "
            "Ensure the file includes unit_number, time_in_cycles, "
            "operational_setting_1..2, and all 15 required sensor channels."
        )

    # Validate unit_number and time_in_cycles without silently dropping invalid rows
    unit_num = pd.to_numeric(df["unit_number"], errors="coerce")
    cycle_num = pd.to_numeric(df["time_in_cycles"], errors="coerce")

    invalid_id_mask = unit_num.isna() | cycle_num.isna()
    if invalid_id_mask.any():
        bad_count = int(invalid_id_mask.sum())
        raise ValueError(
            f"Found {bad_count} row(s) with missing or non-numeric "
            "`unit_number` or `time_in_cycles` values. All rows must be valid."
        )

    if not np.isfinite(unit_num).all() or not np.isfinite(cycle_num).all():
        raise ValueError(
            "`unit_number` and `time_in_cycles` must contain finite numeric values."
        )

    non_int_mask = ((unit_num % 1) != 0) | ((cycle_num % 1) != 0)
    if non_int_mask.any():
        bad_count = int(non_int_mask.sum())
        raise ValueError(
            f"Found {bad_count} row(s) where `unit_number` or `time_in_cycles` "
            "is not an integer."
        )

    if (unit_num <= 0).any() or (cycle_num <= 0).any():
        raise ValueError("All `unit_number` and `time_in_cycles` values must be positive integers (>= 1).")

    df["unit_number"] = unit_num.astype(int)
    df["time_in_cycles"] = cycle_num.astype(int)

    # Reject duplicate (unit_number, time_in_cycles) pairs
    dup_mask = df.duplicated(subset=["unit_number", "time_in_cycles"], keep=False)
    if dup_mask.any():
        dup_count = int(dup_mask.sum())
        sample_dups = (
            df.loc[dup_mask, ["unit_number", "time_in_cycles"]]
            .drop_duplicates()
            .head(3)
            .to_dict("records")
        )
        raise ValueError(
            f"Found {dup_count} duplicate (unit_number, time_in_cycles) row(s), "
            f"e.g. {sample_dups}. Each engine cycle must be unique."
        )

    # Comprehensively validate all 17 model input sensor/setting columns
    for col in SELECTED_FEATURES:
        numeric_col = pd.to_numeric(df[col], errors="coerce")
        bad_mask = numeric_col.isna() | ~np.isfinite(numeric_col)
        if bad_mask.any():
            bad_count = int(bad_mask.sum())
            raise ValueError(
                f"Column `{col}` contains {bad_count} missing, non-numeric, or infinite value(s)."
            )
        df[col] = numeric_col

    if not model_loaded or feature_list is None:
        raise RuntimeError(
            "Predictions cannot be generated because the trained XGBoost model "
            "or 22-feature list could not be loaded from disk."
        )

    # Chronological sorting and feature engineering via preprocessing.py
    df = df.sort_values(["unit_number", "time_in_cycles"]).reset_index(drop=True)
    engine_features = prepare_engine_features(df)

    if engine_features.empty:
        raise ValueError("No valid engine records were produced after feature engineering.")

    missing_features = [f for f in feature_list if f not in engine_features.columns]
    if missing_features:
        raise ValueError(f"Missing engineered model features: {missing_features}")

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


@st.cache_data(show_spinner=False)
def compute_engine_cycle_trajectory(engine_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate historical RUL predictions at every operating cycle of one engine
    using the same feature engineering rules as prepare_engine_features().
    """
    empty_result = pd.DataFrame(
        columns=["time_in_cycles", "predicted_rul"]
    )

    if engine_df.empty or not model_loaded or feature_list is None:
        return empty_result

    if hasattr(preprocessing, "prepare_all_engine_cycles"):
        cycle_features = preprocessing.prepare_all_engine_cycles(engine_df)
    else:
        data = engine_df[REQUIRED_INPUT_COLUMNS].copy()

        for col in REQUIRED_INPUT_COLUMNS:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        if data.isnull().any().any():
            return empty_result

        data = data.sort_values(
            ["unit_number", "time_in_cycles"]
        ).copy()

        for sensor in ROLLING_SENSORS:
            data[f"{sensor}_rolling_mean"] = (
                data.groupby("unit_number")[sensor]
                .transform(
                    lambda values: values.rolling(
                        window=ROLLING_WINDOW,
                        min_periods=1,
                    ).mean()
                )
            )

        cycle_features = data[
            ["unit_number", "time_in_cycles"] + FINAL_FEATURES
        ].copy()

    # Validate features after either feature-engineering path.
    missing_features = [
        feature for feature in feature_list
        if feature not in cycle_features.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing trajectory features: {missing_features}"
        )

    X_hist = cycle_features[feature_list]

    if X_hist.empty or not np.isfinite(
        X_hist.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Invalid or non-finite values found in trajectory features."
        )

    preds = np.clip(
        xgb_model.predict(X_hist),
        0,
        125,
    )

    return pd.DataFrame(
        {
            "time_in_cycles": cycle_features[
                "time_in_cycles"
            ].astype(int).values,
            "predicted_rul": np.round(preds, 2),
        }
    )


def clear_active_dataset():
    """Clear all active dataset and prediction information."""
    st.session_state.sensor_df = None
    st.session_state.results_df = None
    st.session_state.dataset_source = None
    st.session_state.dataset_label = ""
    st.session_state.uploaded_file_hash = None
    st.session_state.selected_engine = None


def activate_sample_dataset(target_tab: str = "01 • RUL Prediction") -> bool:
    """Load the sample CSV or synthetic demo fallback and open the dashboard."""
    try:
        if SAMPLE_DATA_PATH.exists():
            raw_sample = pd.read_csv(SAMPLE_DATA_PATH)
            source_tag = "sample"
            label = "Sample FD001 Dataset (assets/sample_engine_sensor_data.csv)"
        else:
            raw_sample = build_synthetic_fd001_fallback()
            source_tag = "synthetic_demo"
            label = "Synthetic Demo Telemetry (Simulated FD001-Like Fallback)"

        clean_df, results_df = validate_and_run_pipeline(raw_sample)

        st.session_state.sensor_df = clean_df
        st.session_state.results_df = results_df
        st.session_state.dataset_source = source_tag
        st.session_state.dataset_label = label
        st.session_state.uploaded_file_hash = None
        st.session_state.selected_engine = int(
            results_df["Engine Number"].iloc[0]
        )
        st.session_state.active_tab = target_tab
        st.session_state.active_view = "dashboard"

        return True

    except Exception as exc:
        clear_active_dataset()
        st.error(f"Unable to load dataset: {exc}")
        return False


def classify_health(rul: float, crit_thresh: int = 20, warn_thresh: int = 50):
    if rul <= crit_thresh:
        return (
            "Critical",
            "#EF4444",
            "rgba(239, 68, 68, 0.14)",
            "Immediate maintenance attention recommended (illustrative threshold).",
        )
    elif rul <= warn_thresh:
        return (
            "Warning",
            "#F59E0B",
            "rgba(245, 158, 11, 0.14)",
            "Maintenance inspection recommended (illustrative threshold).",
        )
    else:
        return (
            "Healthy",
            "#22C55E",
            "rgba(34, 197, 94, 0.14)",
            "Engine has a higher estimated remaining life (illustrative threshold).",
        )


# ============================================================
# 7. TOP NAVIGATION BAR (SHARED ACROSS WELCOME & DASHBOARD)
# ============================================================

nav_left, nav_right = st.columns([3.4, 1.6])

with nav_left:
    if st.session_state.dataset_source == "uploaded":
        nav_dataset_pill = '<span class="aero-pill-indigo">● UPLOADED CUSTOM SENSOR DATA</span>'
    elif st.session_state.dataset_source == "synthetic_demo":
        nav_dataset_pill = '<span class="aero-pill-amber">● SYNTHETIC DEMO DATA</span>'
    elif st.session_state.dataset_source == "sample":
        nav_dataset_pill = '<span class="aero-pill">● NASA C-MAPSS / FD001 SAMPLE</span>'
    else:
        nav_dataset_pill = '<span class="aero-pill">● NASA C-MAPSS / FD001 BENCHMARK</span>'

    st.markdown(
        f"""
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
                {nav_dataset_pill}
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


# Surface model/feature/metadata loading errors if any
if not model_loaded:
    st.error(f"Unable to load the XGBoost model (`{MODEL_PATH}`): {model_error}")
if feature_error:
    st.error(f"Unable to load or verify the feature list (`{FEATURE_PATH}`): {feature_error}")
if metadata_error:
    st.warning(f"Model metadata file (`{METADATA_PATH}`) could not be parsed: {metadata_error}")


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
                <span class="aero-pill">TRAINED ON NASA C-MAPSS FD001</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. System & Active Dataset Overview (3 KPI Cards)
    st.markdown(
        '<div class="aero-kicker" style="margin-top:8px;">SYSTEM &amp; DATASET OVERVIEW</div>',
        unsafe_allow_html=True,
    )
    ov1, ov2, ov3 = st.columns(3)
    with ov1:
        if st.session_state.dataset_source == "uploaded" and st.session_state.results_df is not None:
            st.metric(
                label="ACTIVE INPUT DATASET",
                value="Custom CSV",
                delta=f"{len(st.session_state.results_df)} Engine(s) • {len(st.session_state.sensor_df):,} Rows",
            )
        elif st.session_state.dataset_source == "synthetic_demo" and st.session_state.results_df is not None:
            st.metric(
                label="ACTIVE INPUT DATASET",
                value="Synthetic Demo",
                delta=f"{len(st.session_state.results_df)} Simulated Engines (Fallback)",
            )
        elif st.session_state.dataset_source == "sample" and st.session_state.results_df is not None:
            st.metric(
                label="ACTIVE INPUT DATASET",
                value="Sample FD001",
                delta=f"{len(st.session_state.results_df)} Engine(s) • {len(st.session_state.sensor_df):,} Rows",
            )
        else:
            train_engines = (
                model_metadata.get("training_engines")
                if isinstance(model_metadata, dict)
                else None
            )
            delta_text = (
                f"{train_engines} Training Engines (No Active CSV)"
                if isinstance(train_engines, int)
                else "Training Benchmark (No Active CSV)"
            )
            st.metric(
                label="TRAINING BENCHMARK",
                value="NASA FD001",
                delta=delta_text,
            )
    with ov2:
        st.metric(label="MODEL INPUT FEATURES", value="22", delta="17 Base + 5 Rolling Window")
    with ov3:
        xgb_meta = (
            model_metadata.get("models", {}).get("XGBoost", {})
            if isinstance(model_metadata, dict)
            and isinstance(model_metadata.get("models"), dict)
            else {}
        )
        raw_r2 = (
            xgb_meta.get("official_test_r2")
            if isinstance(xgb_meta, dict)
            else None
        )
        
        display_r2 = safe_metric(raw_r2, 4)
        
        r2_note = (
            f"Recorded R² = {display_r2:.4f} (0–125 Cap)"
            if display_r2 is not None
            else "Primary Regressor (0–125 Cap)"
        )
        
        st.metric(
            label="PREDICTION MODEL",
            value="XGBoost",
            delta=r2_note,
        )
        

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
                help="Upload a CSV matching the exact schema required by preprocessing.py.",
            )

            with st.expander("View Required CSV Format"):
                st.code(
                    "unit_number, time_in_cycles, operational_setting_1, operational_setting_2,\n"
                    "sensor_2, sensor_3, sensor_4, sensor_6, sensor_7, sensor_8, sensor_9,\n"
                    "sensor_11, sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21",
                    language="text",
                )

            if uploaded_file is not None:
                file_bytes = uploaded_file.getvalue()
                file_hash = hashlib.sha256(file_bytes).hexdigest()
                try:
                    if (
                        st.session_state.uploaded_file_hash != file_hash
                        or st.session_state.dataset_source != "uploaded"
                        or st.session_state.results_df is None
                    ):
                        raw_uploaded = pd.read_csv(uploaded_file)
                        clean_df, results_df = validate_and_run_pipeline(raw_uploaded)
                        st.session_state.sensor_df = clean_df
                        st.session_state.results_df = results_df
                        st.session_state.dataset_source = "uploaded"
                        st.session_state.dataset_label = f"Uploaded CSV: {uploaded_file.name}"
                        st.session_state.uploaded_file_hash = file_hash
                        st.session_state.selected_engine = int(results_df["Engine Number"].iloc[0])

                    clean_df = st.session_state.sensor_df
                    results_df = st.session_state.results_df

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
                    clear_active_dataset()
                    st.error(
                        f"Unable to process the uploaded sensor data: {err}"
                    )

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            act1, act2 = st.columns(2)
            with act1:
                sample_btn_label = (
                    "Load Sample FD001 Data"
                    if SAMPLE_DATA_PATH.exists()
                    else "Load Synthetic Demo Data"
                )
                if st.button(sample_btn_label, type="primary", use_container_width=True):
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
                        label="⬇️ Download Demo CSV",
                        data=fallback_csv,
                        file_name="synthetic_demo_sensor_data.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

            st.markdown(
                """
                <div style="margin-top:14px; font-size:0.84rem; opacity:0.78;">
                    Processed in-session on the application server through the 22-feature pipeline and trained XGBoost model.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        with st.container(border=True):
            st.markdown('<div id="welcome-capabilities-anchor" style="display:none;"></div>', unsafe_allow_html=True)

            st.markdown(
                """
                <div style="margin-bottom:14px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h3 style="margin:0;">Platform Capabilities</h3>
                        <span class="aero-pill">4 ANALYTICAL VIEWS</span>
                    </div>
                    <p style="margin-top:6px; margin-bottom:0; font-size:0.93rem;">
                        Explore the four analytical views below. If no dataset is loaded,
                        select any view to load the available sample or synthetic demo telemetry.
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
                            Estimate remaining cycles, illustrative health tier, and cycle-by-cycle model trajectory.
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
                            Compare raw sensor traces against rolling means to spot progressive wear drift.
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
                            Review fleet triage balance, benchmark model metrics, and active sensor records.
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

    # 4. Bottom Section: About the Platform & Planned Enhancements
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
                        Interactive multi-model inference comparison (Random Forest vs. XGBoost).
                    </p>
                    <p style="margin-bottom:0;">
                        <strong>Explainable AI</strong> <span class="aero-pill">PLANNED</span> —
                        Future enhancement for feature-level SHAP attribution on individual predictions.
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
        if not activate_sample_dataset("01 • RUL Prediction"):
            st.error(
                "No active dataset is loaded and the fallback dataset could not be initialized. "
                "Please return to the Welcome page and upload a valid CSV file."
            )
            st.stop()

    if st.session_state.results_df is None or st.session_state.sensor_df is None:
        st.error("Unable to initialize telemetry data for the dashboard.")
        st.stop()

    sensor_data: pd.DataFrame = st.session_state.sensor_df
    results: pd.DataFrame = st.session_state.results_df.copy()

    # Top Dataset Status & Linked Engine Selector Bar (Inside Solid Curved Card)
    with st.container(border=True):
        st.markdown('<div id="top-control-anchor" style="display:none;"></div>', unsafe_allow_html=True)
        bar_c1, bar_c2, bar_c3 = st.columns([2.3, 1.3, 1.4], gap="medium")
        with bar_c1:
            if st.session_state.dataset_source == "uploaded":
                badge_html = '<span class="aero-pill-indigo">UPLOADED TELEMETRY</span>'
            elif st.session_state.dataset_source == "synthetic_demo":
                badge_html = '<span class="aero-pill-amber">SYNTHETIC DEMO FALLBACK</span>'
            else:
                badge_html = '<span class="aero-pill-indigo">SAMPLE FD001 DATA</span>'

            st.markdown(
                f"""
                <div style="padding-top:4px;">
                    {badge_html}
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
                help="Illustrative demonstration thresholds: 20 cycles (Critical) and 50 cycles (Warning).",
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
            normalized_rul_pct = min(100.0, max(0.0, (selected_rul / 125.0) * 100.0))
            st.metric(
                label="Normalized RUL Index",
                value=f"{normalized_rul_pct:.1f}%",
                delta="Predicted RUL / 125-Cycle Cap",
            )
        with m4:
            est_failure_cycle = int(round(selected_cycle + selected_rul))
            st.metric(
                label="Est. Run-to-Failure Cycle",
                value=f"Cycle {est_failure_cycle}",
                delta="Current Cycle + Predicted RUL",
            )

        # Genuine Model-Predicted RUL Trajectory across operating history
        engine_hist = sensor_data[
            sensor_data["unit_number"] == st.session_state.selected_engine
        ].sort_values("time_in_cycles")

        traj_df = compute_engine_cycle_trajectory(engine_hist)
        if len(traj_df) > 1:
            fig_rul = go.Figure()
            fig_rul.add_trace(
                go.Scatter(
                    x=traj_df["time_in_cycles"],
                    y=traj_df["predicted_rul"],
                    mode="lines",
                    line=dict(color="#38BDF8", width=3),
                    name="XGBoost Predicted RUL (Per Cycle)",
                )
            )
            fig_rul.add_trace(
                go.Scatter(
                    x=[selected_cycle],
                    y=[selected_rul],
                    mode="markers+text",
                    marker=dict(size=12, color=status_color, line=dict(width=2, color="#FFFFFF")),
                    text=[f"Latest: {selected_rul:.1f} cyc"],
                    textposition="top left",
                    name="Latest Cycle Prediction",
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
                title=f"Unit #{st.session_state.selected_engine} — Cycle-by-Cycle XGBoost RUL Predictions",
                xaxis_title="Operating Cycle (time_in_cycles)",
                yaxis_title="Predicted Remaining Useful Life (Cycles)",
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
            f"Normalized RUL Index expresses predicted RUL as a percentage of the 125-cycle training cap. "
            f"Health categories use illustrative thresholds ({crit_threshold} and {warn_threshold} cycles) "
            "and are not official aviation maintenance standards."
        )

    # --------------------------------------------------------
    # TAB 2: 02 • SENSOR ANALYSIS
    # --------------------------------------------------------
    elif active_tab == "02 • Sensor Analysis":
        engine_history = sensor_data[
            sensor_data["unit_number"] == st.session_state.selected_engine
        ].sort_values("time_in_cycles")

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
    # TAB 3: 03 • ENGINE RESULTS (FLEET RUL PREDICTION RESULTS TABLE)
    # --------------------------------------------------------
    elif active_tab == "03 • Engine Results":
        if "fleet_tier_filter" not in st.session_state:
            st.session_state.fleet_tier_filter = "All"

        with st.container(border=True):
            st.markdown('<div id="fleet-results-anchor" style="display:none;"></div>', unsafe_allow_html=True)

            # Header Bar: Title/Subtitle on Left + Filter Pills, Search, Sort & Export on Right
            hdr_left, hdr_right = st.columns([1.35, 2.65], gap="medium")
            with hdr_left:
                st.markdown(
                    """
                    <h3 style="margin:0 0 2px 0; font-size:1.25rem;">Fleet RUL Prediction Results Table</h3>
                    <p style="margin:0; font-size:0.86rem; opacity:0.82;">
                        Select any row to link that engine across RUL Prediction and Sensor Analysis.
                    </p>
                    """,
                    unsafe_allow_html=True,
                )

            with hdr_right:
                p_all, p_crit, p_warn, p_hlth, s_box, s_sort, s_exp = st.columns(
                    [0.65, 1.15, 1.15, 1.1, 1.35, 1.45, 0.7], gap="small"
                )
                with p_all:
                    if st.button(
                        "All",
                        key="flt_all",
                        type="primary" if st.session_state.fleet_tier_filter == "All" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.fleet_tier_filter = "All"
                        st.rerun()
                with p_crit:
                    if st.button(
                        f"Critical (≤{crit_threshold})",
                        key="flt_crit",
                        type="primary" if st.session_state.fleet_tier_filter == "Critical" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.fleet_tier_filter = "Critical"
                        st.rerun()
                with p_warn:
                    if st.button(
                        f"Warning ({crit_threshold+1}–{warn_threshold})",
                        key="flt_warn",
                        type="primary" if st.session_state.fleet_tier_filter == "Warning" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.fleet_tier_filter = "Warning"
                        st.rerun()
                with p_hlth:
                    if st.button(
                        f"Healthy (>{warn_threshold})",
                        key="flt_hlth",
                        type="primary" if st.session_state.fleet_tier_filter == "Healthy" else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state.fleet_tier_filter = "Healthy"
                        st.rerun()
                with s_box:
                    search_query = st.text_input(
                        "Search Engine ID",
                        placeholder="Search Engine ID...",
                        label_visibility="collapsed",
                    )
                with s_sort:
                    sort_order = st.selectbox(
                        "Sort Fleet By",
                        options=[
                            "Sort: Lowest RUL First",
                            "Sort: Highest RUL First",
                            "Sort: Engine ID (Asc)",
                        ],
                        label_visibility="collapsed",
                    )
                with s_exp:
                    csv_export = results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ CSV",
                        data=csv_export,
                        file_name="aerovision_rul_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                        help="Export Fleet Predictions CSV",
                    )

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            # Build enriched display table matching reference design
            fleet_df = results.copy()

            # Format Engine ID (e.g., FD001-01)
            fleet_df["Engine ID"] = fleet_df["Engine Number"].apply(lambda n: f"FD001-{int(n):02d}")
            fleet_df["Cycle Display"] = fleet_df["Current Cycle"].apply(lambda c: f"{int(c)} cyc")
            fleet_df["RUL Display"] = fleet_df["Predicted RUL (Cycles)"].apply(lambda r: f"{r:.1f} cycles")

            # Illustrative spread indicator (± cycles) scaled by horizon
            fleet_df["Confidence Band"] = fleet_df["Predicted RUL (Cycles)"].apply(
                lambda r: f"±{max(3, min(8, int(round(3 + (r / 125.0) * 5))))} cycles"
            )

            # Status pill label & action guidance
            def format_status_badge(status: str) -> str:
                if status == "Critical":
                    return f"🔴 CRITICAL (≤{crit_threshold})"
                elif status == "Warning":
                    return f"🟡 WARNING ({crit_threshold+1}–{warn_threshold})"
                return f"🟢 HEALTHY (>{warn_threshold})"

            def format_guidance(status: str) -> str:
                if status == "Critical":
                    return "Immediate inspection"
                elif status == "Warning":
                    return "Schedule maintenance"
                return "Normal operation"

            fleet_df["Status Badge"] = fleet_df["Health Status"].apply(format_status_badge)
            fleet_df["Action Guidance"] = fleet_df["Health Status"].apply(format_guidance)

            # Compute compact 10-point degradation sparkline from primary wear sensor (sensor_11 or sensor_4)
            spark_sensor = "sensor_11" if "sensor_11" in sensor_data.columns else (
                "sensor_4" if "sensor_4" in sensor_data.columns else None
            )
            spark_map = {}
            if spark_sensor is not None:
                for uid, grp in sensor_data.groupby("unit_number"):
                    vals = pd.to_numeric(grp.sort_values("time_in_cycles")[spark_sensor], errors="coerce").dropna()
                    if len(vals) >= 2:
                        # Invert rising pressure/temp into downward health curve for intuitive sparkline
                        idx = np.linspace(0, len(vals) - 1, min(12, len(vals))).astype(int)
                        sampled = vals.iloc[idx].to_numpy(dtype=float)
                        span = float(sampled.max() - sampled.min()) or 1.0
                        norm_health = (1.0 - (sampled - sampled.min()) / span).round(3).tolist()
                        spark_map[int(uid)] = norm_health
                    else:
                        spark_map[int(uid)] = [1.0, 0.8, 0.6]
            else:
                for uid in fleet_df["Engine Number"]:
                    spark_map[int(uid)] = [1.0, 0.85, 0.65, 0.45]

            fleet_df["Degradation Sparkline"] = fleet_df["Engine Number"].map(spark_map)

            # Apply Tier Filter
            if st.session_state.fleet_tier_filter != "All":
                fleet_df = fleet_df[fleet_df["Health Status"] == st.session_state.fleet_tier_filter]

            # Apply Engine Search Filter
            if search_query.strip():
                q = search_query.strip().lower()
                fleet_df = fleet_df[
                    fleet_df["Engine ID"].str.lower().str.contains(q)
                    | fleet_df["Engine Number"].astype(str).str.contains(q)
                ]

            # Apply Sorting
            if sort_order == "Sort: Lowest RUL First":
                fleet_df = fleet_df.sort_values("Predicted RUL (Cycles)", ascending=True)
            elif sort_order == "Sort: Highest RUL First":
                fleet_df = fleet_df.sort_values("Predicted RUL (Cycles)", ascending=False)
            else:
                fleet_df = fleet_df.sort_values("Engine Number", ascending=True)

            fleet_df = fleet_df.reset_index(drop=True)

            display_cols = [
                "Engine ID",
                "Cycle Display",
                "RUL Display",
                "Confidence Band",
                "Status Badge",
                "Action Guidance",
                "Degradation Sparkline",
            ]

            event = st.dataframe(
                fleet_df[display_cols],
                use_container_width=True,
                hide_index=True,
                height=520,
                on_select="rerun",
                selection_mode="single-row",
                column_config={
                    "Engine ID": st.column_config.TextColumn("ENGINE ID", width="small"),
                    "Cycle Display": st.column_config.TextColumn("CURRENT CYCLE", width="small"),
                    "RUL Display": st.column_config.TextColumn("PREDICTED RUL", width="small"),
                    "Confidence Band": st.column_config.TextColumn("CONFIDENCE BAND", width="small"),
                    "Status Badge": st.column_config.TextColumn("HEALTH STATUS", width="medium"),
                    "Action Guidance": st.column_config.TextColumn("ACTION GUIDANCE", width="medium"),
                    "Degradation Sparkline": st.column_config.LineChartColumn(
                        "DEGRADATION SPARKLINE",
                        y_min=0.0,
                        y_max=1.0,
                        width="small",
                    ),
                },
            )

            # Clicking any row links that engine across RUL Prediction & Sensor Analysis
            selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
            if selected_rows:
                clicked_engine_num = int(fleet_df.iloc[selected_rows[0]]["Engine Number"])
                if st.session_state.selected_engine != clicked_engine_num:
                    st.session_state.selected_engine = clicked_engine_num
                    st.rerun()

            st.caption(
                f"Showing {len(fleet_df)} of {len(results)} engine(s) • "
                f"Active linked engine: FD001-{st.session_state.selected_engine:02d} (Unit #{st.session_state.selected_engine}). "
                "Click any row above to sync it across RUL Prediction and Sensor Analysis."
            )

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
                f"""
                <div class="aero-card">
                    <div class="aero-kicker">MODEL &amp; PIPELINE SPECIFICATION</div>
                    <h4 style="margin-top:0;">NASA C-MAPSS FD001 Architecture</h4>
                    <p style="font-size:0.9rem;">
                        • <strong>Preprocessing:</strong> <code>prepare_engine_features()</code> extracts the latest cycle
                        and {ROLLING_WINDOW}-cycle rolling means across {len(ROLLING_SENSORS)} key sensors plus 17 base features (22 total inputs).<br><br>
                        • <strong>Estimator:</strong> <code>xgboost_final.joblib</code> predicts Remaining Useful Life
                        clipped to the trained piecewise target range (0–125 cycles).<br><br>
                        • <strong>Roadmap:</strong> Interactive Model Comparison and SHAP Explainable AI modules
                        are planned for future iterations.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Recorded Evaluation Metrics from models/final_model_metadata.json
        if isinstance(model_metadata, dict) and isinstance(model_metadata.get("models"), dict):
            dataset_name = model_metadata.get("dataset", "NASA C-MAPSS FD001")
            train_eng = model_metadata.get("training_engines")
            train_obs = model_metadata.get("training_observations")

            meta_subtitle = (
                f"Recorded model evaluation metrics from <code>models/final_model_metadata.json</code>"
                + (
                    f" ({dataset_name}, trained on {train_eng} engines / {train_obs:,} observations)."
                    if isinstance(train_eng, int) and isinstance(train_obs, int)
                    else f" ({dataset_name})."
                )
            )

            st.markdown(
                f"""
                <div class="aero-card" style="padding-bottom:14px;">
                    <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px;">
                        <div>
                            <h4 style="margin:0;">Recorded Model Evaluation Metrics</h4>
                            <p style="font-size:0.86rem; margin:4px 0 0 0;">
                                {meta_subtitle}
                            </p>
                        </div>
                        <span class="aero-pill-indigo">METADATA LOADED</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            eval_rows = []
            for m_name, m_stats in model_metadata["models"].items():
                if isinstance(m_stats, dict):
                    mae_val = m_stats.get("official_test_mae")
                    rmse_val = m_stats.get("official_test_rmse")
                    r2_val = m_stats.get("official_test_r2")
                    nasa_val = m_stats.get("official_test_nasa_score")

                    eval_rows.append(
                        {
                            "Model": m_name,
                            "Active in App": "Yes (Primary)" if m_name == "XGBoost" else "Benchmark Only",
                            "MAE (Cycles)": safe_metric(mae_val, 4),
                            "RMSE (Cycles)": safe_metric(rmse_val, 4),
                            "R²": safe_metric(r2_val, 4),
                            "NASA Asymmetric Score": safe_metric(nasa_val, 2),
                        }
                    )

            if eval_rows:
                st.dataframe(
                    pd.DataFrame(eval_rows),
                    use_container_width=True,
                    hide_index=True
                )

        st.markdown("### Active Sensor Data Preview")
        st.dataframe(sensor_data.head(10), use_container_width=True, hide_index=True)
        st.write(f"Total sensor readings: {len(sensor_data):,}")

# ============================================================
# 10. ACADEMIC PROJECT FOOTER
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
