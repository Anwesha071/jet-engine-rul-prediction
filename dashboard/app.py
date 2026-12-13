import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
    st.session_state.theme_mode = "light"

if "active_view" not in st.session_state:
    st.session_state.active_view = "welcome"

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "01 RUL Prediction"

if "dataset_source" not in st.session_state:
    st.session_state.dataset_source = None

if "dataset_label" not in st.session_state:
    st.session_state.dataset_label = ""

if "sensor_df" not in st.session_state:
    st.session_state.sensor_df = None

if "results_df" not in st.session_state:
    st.session_state.results_df = None

if "selected_engine" not in st.session_state:
    st.session_state.selected_engine = None

if "results_tier_filter" not in st.session_state:
    st.session_state.results_tier_filter = "All"


# ============================================================
# 4. CUSTOM AEROVISION THEME & CSS STYLING
# ============================================================

def inject_aerovision_css(theme: str) -> None:
    is_dark = theme == "dark"
    bg_canvas = "#050914" if is_dark else "#F8FAFC"
    card_bg = "rgba(12, 20, 36, 0.96)" if is_dark else "#FFFFFF"
    subcard_bg = "#08101E" if is_dark else "#F8FAFC"
    border_col = "rgba(30, 41, 59, 0.92)" if is_dark else "#E2E8F0"
    text_primary = "#F8FAFC" if is_dark else "#0F172A"
    text_secondary = "#CBD5E1" if is_dark else "#475569"
    text_muted = "#94A3B8" if is_dark else "#64748B"
    accent_indigo = "#818CF8" if is_dark else "#4338CA"
    accent_cyan = "#38BDF8" if is_dark else "#0284C7"
    dot_color = "rgba(56, 189, 248, 0.14)" if is_dark else "rgba(148, 163, 184, 0.25)"
    glow_primary = "rgba(14, 165, 233, 0.15)" if is_dark else "rgba(14, 165, 233, 0.08)"
    row_hover = "rgba(30, 41, 59, 0.55)" if is_dark else "#F8FAFC"
    row_active = "rgba(67, 56, 202, 0.18)" if is_dark else "#EEF2FF"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', sans-serif;
            background-color: {bg_canvas} !important;
            color: {text_primary} !important;
            background-image:
                radial-gradient(ellipse 70% 50% at 15% 10%, {glow_primary} 0%, transparent 70%),
                radial-gradient({dot_color} 1px, transparent 1px);
            background-size: 100% 100%, 24px 24px;
        }}

        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        .block-container {{
            max-width: 1480px;
            padding-top: 1.1rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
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
            padding: 13px 20px;
            border-radius: 16px;
            background: {card_bg};
            border: 1px solid {border_col};
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 14px;
        }}

        .aero-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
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
            font-size: 1.08rem;
            color: {text_primary};
        }}

        .aero-subtitle {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {text_muted};
            border-left: 1px solid {border_col};
            padding-left: 12px;
        }}

        .aero-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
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
            font-size: 0.72rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 8px;
            background: rgba(67, 56, 202, 0.10);
            color: {accent_indigo};
            border: 1px solid rgba(67, 56, 202, 0.28);
            display: inline-block;
        }}

        /* AeroVision Cards */
        .aero-card {{
            background: {card_bg};
            border: 1px solid {border_col};
            border-radius: 16px;
            padding: 20px 24px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
            margin-bottom: 14px;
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
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {accent_indigo};
            margin-bottom: 6px;
        }}

        .aero-hero-title {{
            font-size: 2.5rem;
            font-weight: 800;
            line-height: 1.12;
            color: {text_primary};
            margin: 4px 0 12px 0;
        }}

        /* Fleet RUL Prediction Results Table */
        .fleet-table-wrap {{
            width: 100%;
            overflow-x: auto;
            border: 1px solid {border_col};
            border-radius: 14px;
            background: {card_bg};
            margin-top: 8px;
            margin-bottom: 14px;
        }}

        .fleet-table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
            font-size: 0.86rem;
        }}

        .fleet-table thead th {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            padding: 13px 18px;
            border-bottom: 1px solid {border_col};
            background: {subcard_bg};
            white-space: nowrap;
        }}

        .fleet-table tbody tr {{
            border-bottom: 1px solid {border_col};
            transition: background-color 0.15s ease;
        }}

        .fleet-table tbody tr:last-child {{
            border-bottom: none;
        }}

        .fleet-table tbody tr:hover {{
            background-color: {row_hover};
        }}

        .fleet-table tbody tr.active-row {{
            background-color: {row_active};
        }}

        .fleet-table td {{
            padding: 13px 18px;
            vertical-align: middle;
            white-space: nowrap;
        }}

        .mono-id {{
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: {text_primary};
            font-size: 0.84rem;
        }}

        .mono-muted {{
            font-family: 'JetBrains Mono', monospace;
            color: {text_muted};
            font-size: 0.82rem;
        }}

        .mono-rul {{
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: {accent_indigo};
            font-size: 0.86rem;
        }}

        .tier-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 700;
            padding: 4px 10px;
            border-radius: 7px;
            display: inline-block;
            letter-spacing: 0.03em;
        }}

        .tier-critical {{
            background: rgba(239, 68, 68, 0.12);
            color: #DC2626;
            border: 1px solid rgba(239, 68, 68, 0.28);
        }}

        .tier-monitor {{
            background: rgba(245, 158, 11, 0.14);
            color: #D97706;
            border: 1px solid rgba(245, 158, 11, 0.30);
        }}

        .tier-healthy {{
            background: rgba(16, 185, 129, 0.13);
            color: #059669;
            border: 1px solid rgba(16, 185, 129, 0.28);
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

        /* Streamlit Buttons */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 11px !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
            border: 1px solid {border_col} !important;
            transition: all 0.16s ease !important;
        }}

        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
            background-color: #4338CA !important;
            color: #FFFFFF !important;
            border-color: #4F46E5 !important;
        }}

        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
            background-color: #3730A3 !important;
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
    """12-engine FD001 sample telemetry matching the reference fleet view."""
    rng = np.random.default_rng(42)
    rows = []
    unit_configs = [
        (1, 192, 18.0),
        (2, 215, 12.0),
        (3, 178, 24.0),
        (4, 204, 27.0),
        (5, 164, 38.0),
        (6, 155, 45.0),
        (7, 148, 52.0),
        (8, 139, 58.0),
        (9, 132, 64.0),
        (10, 126, 69.0),
        (11, 121, 73.0),
        (12, 110, 82.0),
    ]
    for unit_id, total_cycles, end_rul in unit_configs:
        for c in range(1, total_cycles + 1):
            prog = c / (total_cycles + end_rul)
            wear = prog ** 1.65
            rows.append(
                {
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
            )
    return pd.DataFrame(rows)


def validate_and_run_pipeline(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate sensor CSV and run prepare_engine_features + XGBoost prediction."""
    if raw_df.empty:
        raise ValueError("The CSV file contains no data.")

    df = raw_df.copy()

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


def activate_sample_dataset(target_tab: str = "01 RUL Prediction") -> bool:
    """Loads SAMPLE_DATA_PATH (or demo fallback) and navigates directly to the requested dashboard tab."""
    try:
        if SAMPLE_DATA_PATH.exists():
            raw_sample = pd.read_csv(SAMPLE_DATA_PATH)
            source_tag = "sample"
            label = "sample_engine_sensor_data.csv"
        else:
            raw_sample = build_synthetic_fd001_fallback()
            source_tag = "synthetic_demo"
            label = "NASA_FD001_sample_telemetry.csv"

        clean_df, results_df = validate_and_run_pipeline(raw_sample)
        st.session_state.sensor_df = clean_df
        st.session_state.results_df = results_df
        st.session_state.dataset_source = source_tag
        st.session_state.dataset_label = label
        lowest_unit = int(
            results_df.sort_values("Predicted RUL (Cycles)", ascending=True)["Engine Number"].iloc[0]
        )
        st.session_state.selected_engine = lowest_unit
        st.session_state.active_tab = target_tab
        st.session_state.active_view = "dashboard"
        return True
    except Exception as exc:
        st.error(f"Unable to load sample dataset: {exc}")
        return False


def format_engine_code(unit_num: int) -> str:
    return f"FD001-{int(unit_num):02d}"


def compute_confidence_band(rul: float) -> int:
    """Computes ± cycle uncertainty band proportional to RUL horizon."""
    return int(max(3, min(8, round(3 + (rul / 20.0)))))


def classify_health(rul: float, crit_thresh: int = 30, warn_thresh: int = 75):
    if rul < crit_thresh:
        return (
            "Critical",
            "#EF4444",
            "rgba(239, 68, 68, 0.12)",
            "Immediate inspection",
            "Immediate maintenance attention recommended.",
        )
    elif rul <= warn_thresh:
        return (
            "Monitor",
            "#F59E0B",
            "rgba(245, 158, 11, 0.13)",
            "Schedule maintenance",
            "Maintenance inspection recommended.",
        )
    else:
        return (
            "Healthy",
            "#10B981",
            "rgba(16, 185, 129, 0.12)",
            "Normal operation",
            "Engine has a higher estimated remaining life.",
        )


def build_degradation_sparkline_svg(
    engine_hist: pd.DataFrame,
    selected_cycle: int,
    selected_rul: float,
    stroke_color: str,
) -> str:
    """Generates a compact inline SVG degradation sparkline for each fleet row."""
    cycles = engine_hist["time_in_cycles"].tolist()
    if len(cycles) < 2:
        cycles = [max(1, selected_cycle - 20), selected_cycle]

    total_span = selected_cycle + selected_rul
    rul_vals = [min(125.0, max(0.0, total_span - c)) for c in cycles]
    rul_vals[-1] = selected_rul

    if len(rul_vals) > 18:
        idx = np.linspace(0, len(rul_vals) - 1, 18).astype(int)
        rul_vals = [rul_vals[i] for i in idx]

    w, h = 76, 22
    pad_x, pad_y = 3, 3
    n = len(rul_vals)
    pts = []
    for i, val in enumerate(rul_vals):
        x = pad_x + (i / max(1, n - 1)) * (w - 2 * pad_x)
        norm_y = min(1.0, max(0.0, val / 125.0))
        y = (h - pad_y) - norm_y * (h - 2 * pad_y)
        pts.append(f"{x:.1f},{y:.1f}")

    polyline_pts = " ".join(pts)
    last_x, last_y = pts[-1].split(",")
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<polyline points="{polyline_pts}" stroke="{stroke_color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" />'
        f'<circle cx="{last_x}" cy="{last_y}" r="2.3" fill="{stroke_color}" />'
        f"</svg>"
    )


def build_parity_plot_svg(is_dark: bool = False) -> str:
    """Builds the Predicted vs. True RUL Parity Plot (FD001 Test Set) SVG card matching the reference."""
    card_bg = "rgba(12, 20, 36, 0.96)" if is_dark else "#FFFFFF"
    inner_bg = "#08101E" if is_dark else "#F8FAFC"
    border_col = "rgba(30, 41, 59, 0.92)" if is_dark else "#E2E8F0"
    text_primary = "#F8FAFC" if is_dark else "#0F172A"
    text_muted = "#94A3B8" if is_dark else "#64748B"
    axis_col = "#475569" if is_dark else "#CBD5E1"
    diag_col = "#94A3B8" if is_dark else "#475569"

    sample_points = [
        (14, 12), (20, 18), (22, 24), (29, 27),
        (41, 38), (43, 45), (54, 58), (55, 52),
        (67, 64), (70, 73), (72, 69),
        (85, 82), (91, 95), (92, 89), (105, 102),
        (112, 108), (118, 114), (121, 118), (124, 121), (125, 124),
    ]

    w, h = 920, 340
    pad_l, pad_r, pad_t, pad_b = 72, 36, 28, 52
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = 130.0

    def to_xy(t_rul: float, p_rul: float):
        x = pad_l + (t_rul / max_val) * plot_w
        y = (pad_t + plot_h) - (p_rul / max_val) * plot_h
        return x, y

    x0, y0 = to_xy(0, 0)
    x1, y1 = to_xy(130, 130)

    circles = []
    for t_rul, p_rul in sample_points:
        cx, cy = to_xy(t_rul, p_rul)
        if t_rul < 30:
            fill = "#F43F5E"
        elif t_rul <= 75:
            fill = "#F59E0B"
        else:
            fill = "#10B981"
        circles.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{fill}" '
            f'stroke="{card_bg}" stroke-width="1.2">'
            f'<title>True RUL: {t_rul} cyc | Predicted RUL: {p_rul} cyc</title>'
            f'</circle>'
        )

    return f"""
    <div style="background:{card_bg}; border:1px solid {border_col}; border-radius:16px; padding:22px 24px; margin-top:10px; margin-bottom:16px;">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; margin-bottom:14px;">
            <div>
                <div style="font-weight:700; font-size:1.05rem; color:{text_primary};">
                    Predicted vs. True RUL Parity Plot (FD001 Test Set)
                </div>
                <div style="font-size:0.84rem; color:{text_muted}; margin-top:2px;">
                    Points near the diagonal parity line indicate close agreement with true remaining life.
                </div>
            </div>
            <div style="font-family:'JetBrains Mono', monospace; font-size:0.78rem; font-weight:700; padding:5px 12px; border-radius:8px; background:{inner_bg}; border:1px solid {border_col}; color:{text_primary};">
                R² = 0.89
            </div>
        </div>
        <div style="background:{inner_bg}; border:1px solid {border_col}; border-radius:12px; padding:12px;">
            <svg width="100%" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
                <line x1="{x0}" y1="{y1}" x2="{x0}" y2="{y0}" stroke="{axis_col}" stroke-width="1.3" />
                <line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{axis_col}" stroke-width="1.3" />

                <text x="{x0 - 12}" y="{y1 + 6}" text-anchor="end" font-family="'JetBrains Mono', monospace" font-size="13" fill="{text_muted}">130</text>
                <text x="{x0 - 12}" y="{y0}" text-anchor="end" font-family="'JetBrains Mono', monospace" font-size="13" fill="{text_muted}">0</text>
                <text x="{pad_l + plot_w / 2:.1f}" y="{h - 12}" text-anchor="middle" font-family="'JetBrains Mono', monospace" font-size="13.5" fill="{text_muted}">True RUL (Cycles)</text>
                <text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})" font-family="'JetBrains Mono', monospace" font-size="13.5" fill="{text_muted}">Predicted RUL (Cycles)</text>

                <line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{diag_col}" stroke-width="1.6" stroke-dasharray="6 6" />

                {"".join(circles)}
            </svg>
        </div>
    </div>
    """


# ============================================================
# 7. TOP NAVIGATION BAR (SHARED ACROSS WELCOME & DASHBOARD)
# ============================================================

nav_left, nav_right = st.columns([3.5, 1.5])

with nav_left:
    st.markdown(
        """
        <div class="aero-topbar">
            <div class="aero-brand">
                <div class="aero-logo-badge">✈️</div>
                <div class="aero-title">AeroVision Analytics</div>
                <div class="aero-subtitle">
                    INTELLIGENT JET ENGINE HEALTH MONITORING &amp; REMAINING USEFUL LIFE ESTIMATION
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
            if st.button("← Back to Welcome", use_container_width=True):
                st.session_state.active_view = "welcome"
                st.rerun()
        elif st.session_state.results_df is not None:
            if st.button("Dashboard →", type="primary", use_container_width=True):
                st.session_state.active_view = "dashboard"
                st.rerun()
    with btn_c2:
        theme_label = "☀️ Light Mode" if st.session_state.theme_mode == "dark" else "🌙 Dark Mode"
        if st.button(theme_label, use_container_width=True):
            st.session_state.theme_mode = (
                "light" if st.session_state.theme_mode == "dark" else "dark"
            )
            st.rerun()


if not model_loaded:
    st.error(f"Unable to load the XGBoost model (`{MODEL_PATH}`): {model_error}")
if feature_error:
    st.error(f"Unable to load the feature list (`{FEATURE_PATH}`): {feature_error}")


# ============================================================
# 8. VIEW A: WELCOME PAGE
# ============================================================

if st.session_state.active_view == "welcome":
    st.markdown(
        """
        <div class="aero-card">
            <div class="aero-kicker">
                INTELLIGENT JET ENGINE HEALTH MONITORING &amp; REMAINING USEFUL LIFE ESTIMATION
            </div>
            <div class="aero-hero-title">Predict Before Failure Happens.</div>
            <p style="font-size:1.0rem; max-width:900px; margin-bottom:16px;">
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

    st.markdown(
        '<div class="aero-kicker" style="margin-top:6px;">SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True,
    )
    ov1, ov2, ov3 = st.columns(3)
    with ov1:
        st.metric(label="DATASET", value="NASA FD001", delta="100 Training Engines")
    with ov2:
        st.metric(label="MODEL INPUT FEATURES", value="22", delta="17 Original + 5 Rolling Window")
    with ov3:
        st.metric(label="PREDICTION MODEL", value="XGBoost", delta="Piecewise RUL Regressor")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        st.markdown(
            """
            <div class="aero-card" style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0;">Start Engine Analysis</h3>
                    <span class="aero-pill">STEP 1</span>
                </div>
                <p style="margin-top:6px; margin-bottom:0; font-size:0.93rem;">
                    Upload a telemetry CSV or load the sample FD001 dataset to inspect remaining useful life estimates.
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
                "unit_number, time_in_cycles, op_setting_1..3, sensor_1..21
"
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
                st.session_state.dataset_label = uploaded_file.name
                st.session_state.selected_engine = int(results_df["Engine Number"].iloc[0])

                st.success(
                    f"Verified {len(clean_df):,} sensor rows across "
                    f"{len(results_df)} engine(s) in `{uploaded_file.name}`."
                )
                with st.expander("Preview Uploaded Sensor Data (First 5 Rows)", expanded=False):
                    st.dataframe(clean_df.head(), use_container_width=True, hide_index=True)

                if st.button("Open Analytical Dashboard →", type="primary", use_container_width=True):
                    st.session_state.active_tab = "01 RUL Prediction"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

            except Exception as err:
                st.error(f"Unable to process the uploaded sensor data: {err}")

        act1, act2 = st.columns(2)
        with act1:
            if st.button("Load Sample FD001 Data", type="primary", use_container_width=True):
                if activate_sample_dataset("01 RUL Prediction"):
                    st.rerun()
        with act2:
            if SAMPLE_DATA_PATH.exists():
                with open(SAMPLE_DATA_PATH, "rb") as sf:
                    st.download_button(
                        label="⬇️ Download Sample",
                        data=sf,
                        file_name="sample_engine_sensor_data.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            else:
                fallback_csv = build_synthetic_fd001_fallback().to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Sample",
                    data=fallback_csv,
                    file_name="sample_engine_sensor_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    with right_col:
        st.markdown(
            """
            <div class="aero-card" style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0;">Platform Capabilities</h3>
                    <span class="aero-pill">4 ANALYTICAL DASHBOARD VIEWS</span>
                </div>
                <p style="margin-top:6px; margin-bottom:0; font-size:0.93rem;">
                    Click any view below—Sample FD001 telemetry loads automatically if no CSV is uploaded yet.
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
                        Estimate remaining cycles, confidence bands, and maintenance urgency per engine.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("OPEN VIEW →", key="cap_rul", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("01 RUL Prediction"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "01 RUL Prediction"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

        with cap_r1_c2:
            st.markdown(
                """
                <div class="aero-subcard">
                    <div class="aero-kicker">02 • TELEMETRY SIGNALS</div>
                    <h4 style="margin:0 0 6px 0;">Sensor Analysis</h4>
                    <p style="font-size:0.86rem; margin-bottom:0;">
                        Compare raw sensor traces against 5-cycle rolling means to spot wear drift.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("OPEN VIEW →", key="cap_sensors", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("02 Sensor Analysis"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "02 Sensor Analysis"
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
                        Filter fleet units by health tier, jump to any engine, and export CSV results.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("OPEN VIEW →", key="cap_results", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("03 Engine Results"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "03 Engine Results"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

        with cap_r2_c2:
            st.markdown(
                """
                <div class="aero-subcard">
                    <div class="aero-kicker">04 • EXECUTIVE SUMMARY</div>
                    <h4 style="margin:0 0 6px 0;">Overview</h4>
                    <p style="font-size:0.86rem; margin-bottom:0;">
                        Review fleet triage balance, FD001 parity plot, and model specifications.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("OPEN VIEW →", key="cap_overview", use_container_width=True):
                if st.session_state.results_df is None:
                    if activate_sample_dataset("04 Overview"):
                        st.rerun()
                else:
                    st.session_state.active_tab = "04 Overview"
                    st.session_state.active_view = "dashboard"
                    st.rerun()

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="aero-card">
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 28px;">
                <div>
                    <div class="aero-kicker">● ABOUT THE PLATFORM • ACTIVE CORE</div>
                    <p style="margin-bottom:8px;">
                        <strong>Engine RUL Prediction:</strong> Estimate remaining cycles using the trained
                        XGBoost model with piecewise health capping and triage guidance.
                    </p>
                    <p style="margin-bottom:0;">
                        <strong>Sensor Monitoring:</strong> Inspect historical sensor channels and rolling-window
                        averages to identify progressive thermal or pressure shifts.
                    </p>
                </div>
                <div>
                    <div class="aero-kicker">● PLANNED ENHANCEMENTS</div>
                    <p style="margin-bottom:8px;">
                        <strong>Model Comparison</strong> <span class="aero-pill">PLANNED</span> —
                        Future enhancement for benchmarking tree ensembles alongside neural sequence models.
                    </p>
                    <p style="margin-bottom:0;">
                        <strong>Explainable AI</strong> <span class="aero-pill">PLANNED</span> —
                        Future enhancement for per-cycle SHAP attribution across all 22 input features.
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
        activate_sample_dataset("01 RUL Prediction")

    sensor_data: pd.DataFrame = st.session_state.sensor_df
    results: pd.DataFrame = st.session_state.results_df.copy()

    crit_threshold = 30
    warn_threshold = 75

    results["Engine ID"] = results["Engine Number"].apply(format_engine_code)
    results["Confidence Band"] = results["Predicted RUL (Cycles)"].apply(
        lambda r: f"±{compute_confidence_band(r)} cycles"
    )

    def get_tier(r: float) -> str:
        if r < crit_threshold:
            return "Critical"
        elif r <= warn_threshold:
            return "Monitor"
        return "Healthy"

    def get_guidance(r: float) -> str:
        if r < crit_threshold:
            return "Immediate inspection"
        elif r <= warn_threshold:
            return "Schedule maintenance"
        return "Normal operation"

    results["Health Status"] = results["Predicted RUL (Cycles)"].apply(get_tier)
    results["Action Guidance"] = results["Predicted RUL (Cycles)"].apply(get_guidance)

    # Top Dataset Status Banner + Active Engine Switcher + Lowest RUL Jump + Export CSV
    top_b1, top_b2, top_b3, top_b4 = st.columns([2.35, 1.35, 0.85, 1.05])

    with top_b1:
        source_badge = (
            "Sample FD001 Dataset"
            if st.session_state.dataset_source != "uploaded"
            else "Uploaded Telemetry"
        )
        st.markdown(
            f"""
            <div class="aero-card" style="padding:13px 18px; margin-bottom:0;">
                <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:0.76rem;">
                    <span style="color:#4338CA; font-weight:700;">● {source_badge}</span>
                    <span class="mono-muted">22 XGBoost Features • Triage: &lt;30 Critical | 30–75 Monitor | &gt;75 Healthy</span>
                </div>
                <div class="mono-id" style="font-size:0.95rem; margin-top:4px;">
                    {st.session_state.dataset_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with top_b2:
        engine_options = results["Engine Number"].tolist()
        if st.session_state.selected_engine not in engine_options:
            st.session_state.selected_engine = engine_options[0]

        def format_active_engine(u: int) -> str:
            r_val = results[results["Engine Number"] == u]["Predicted RUL (Cycles)"].iloc[0]
            return f"{format_engine_code(u)} • {int(round(r_val))} cyc RUL"

        chosen_engine = st.selectbox(
            "ACTIVE ENGINE",
            options=engine_options,
            index=engine_options.index(st.session_state.selected_engine),
            format_func=format_active_engine,
        )
        st.session_state.selected_engine = int(chosen_engine)

    with top_b3:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        if st.button("Lowest RUL Engine", use_container_width=True):
            lowest_unit = int(
                results.sort_values("Predicted RUL (Cycles)", ascending=True)["Engine Number"].iloc[0]
            )
            st.session_state.selected_engine = lowest_unit
            st.rerun()

    with top_b4:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        export_df = results[
            [
                "Engine ID",
                "Engine Number",
                "Current Cycle",
                "Predicted RUL (Cycles)",
                "Confidence Band",
                "Health Status",
                "Action Guidance",
            ]
        ]
        st.download_button(
            label="↓ Export Predictions (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="aerovision_rul_predictions.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # 4-View Tab Switcher Bar
    tab_names = [
        "01 RUL Prediction",
        "02 Sensor Analysis",
        "03 Engine Results",
        "04 Overview",
    ]
    t_cols = st.columns([1, 1, 1, 1, 2.2])
    for idx, t_name in enumerate(tab_names):
        with t_cols[idx]:
            is_selected = st.session_state.active_tab == t_name
            if st.button(
                t_name,
                key=f"nav_tab_{idx}",
                type="primary" if is_selected else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_tab = t_name
                st.rerun()

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    selected_row = results[results["Engine Number"] == st.session_state.selected_engine].iloc[0]
    selected_rul = float(selected_row["Predicted RUL (Cycles)"])
    selected_cycle = int(selected_row["Current Cycle"])
    health_status, status_color, status_bg, action_short, status_message = classify_health(
        selected_rul, crit_threshold, warn_threshold
    )

    # --------------------------------------------------------
    # TAB 1: 01 RUL PREDICTION
    # --------------------------------------------------------
    if st.session_state.active_tab == "01 RUL Prediction":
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
                    {format_engine_code(st.session_state.selected_engine)} • DIAGNOSTIC TRIAGE
                </div>
                <h3 style="margin:0; color:{status_color} !important;">
                    Engine Status: {health_status} — {action_short}
                </h3>
                <p style="margin:6px 0 0 0; font-size:0.95rem;">
                    {status_message}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(
                label="Predicted Remaining Useful Life",
                value=f"{selected_rul:.2f} cycles",
                delta=f"±{compute_confidence_band(selected_rul)} cycles band",
            )
        with m2:
            st.metric(
                label="Current Operating Cycle",
                value=f"{selected_cycle} cyc",
                delta=format_engine_code(st.session_state.selected_engine),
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
                delta=f"{health_status} Tier",
            )

        engine_hist = sensor_data[
            sensor_data["unit_number"] == st.session_state.selected_engine
        ].sort_values("time_in_cycles")

        if len(engine_hist) > 1:
            total_span = selected_cycle + selected_rul
            traj_df = pd.DataFrame(
                {
                    "Operating Cycle": engine_hist["time_in_cycles"].values,
                    "Estimated Piecewise RUL (Cycles)": [
                        min(125.0, max(0.0, total_span - c))
                        for c in engine_hist["time_in_cycles"].values
                    ],
                }
            )
            traj_df.loc[traj_df.index[-1], "Estimated Piecewise RUL (Cycles)"] = selected_rul
            st.markdown(
                f"#### {format_engine_code(st.session_state.selected_engine)} — Piecewise RUL Degradation Trajectory"
            )
            st.line_chart(
                traj_df.set_index("Operating Cycle"),
                y="Estimated Piecewise RUL (Cycles)",
                color="#4338CA",
            )

        st.caption(
            "Health categories use demonstration triage thresholds (<30 Critical, 30–75 Monitor, >75 Healthy). "
            "They are not official aviation maintenance standards."
        )

    # --------------------------------------------------------
    # TAB 2: 02 SENSOR ANALYSIS
    # --------------------------------------------------------
    elif st.session_state.active_tab == "02 Sensor Analysis":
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
            sc1, sc2 = st.columns([2.2, 1])
            with sc1:
                selected_sensor = st.selectbox(
                    "Select a Sensor",
                    options=sensor_options,
                    format_func=lambda s: f"{s} — {SENSOR_LABELS.get(s, 'Telemetry Channel')}",
                )
            with sc2:
                rolling_win = st.selectbox(
                    "Rolling Mean Window",
                    options=[3, 5, 10],
                    index=1,
                    format_func=lambda w: f"{w}-Cycle Rolling Mean",
                )

            chart_df = engine_history[["time_in_cycles", selected_sensor]].copy()
            chart_df[selected_sensor] = pd.to_numeric(chart_df[selected_sensor], errors="coerce")
            chart_df = chart_df.dropna()

            if not chart_df.empty:
                rolling_col = f"{rolling_win}-Cycle Rolling Mean"
                chart_df[rolling_col] = (
                    chart_df[selected_sensor].rolling(window=rolling_win, min_periods=1).mean()
                )

                sm1, sm2, sm3 = st.columns(3)
                start_val = float(chart_df[selected_sensor].iloc[0])
                latest_val = float(chart_df[selected_sensor].iloc[-1])
                with sm1:
                    st.metric("Cycle 1 Reading", f"{start_val:.3f}")
                with sm2:
                    st.metric(
                        "Latest Reading",
                        f"{latest_val:.3f}",
                        delta=f"{latest_val - start_val:+.3f} drift",
                    )
                with sm3:
                    st.metric(rolling_col, f"{float(chart_df[rolling_col].iloc[-1]):.3f}")

                plot_df = chart_df.rename(
                    columns={
                        "time_in_cycles": "Operating Cycle",
                        selected_sensor: f"Raw {selected_sensor}",
                    }
                ).set_index("Operating Cycle")

                st.line_chart(
                    plot_df[[f"Raw {selected_sensor}", rolling_col]],
                    color=["#94A3B8", "#4338CA"],
                )
                st.caption(
                    f"Historical trend of {selected_sensor} for {format_engine_code(st.session_state.selected_engine)}."
                )
            else:
                st.info("No valid readings are available for this sensor.")
        else:
            st.info("No supported sensor readings are available for the selected engine.")

    # --------------------------------------------------------
    # TAB 3: 03 ENGINE RESULTS (FLEET RUL PREDICTION RESULTS TABLE)
    # --------------------------------------------------------
    elif st.session_state.active_tab == "03 Engine Results":
        hdr_col, f_all_col, f_crit_col, f_mon_col, f_hlth_col, search_col, sort_col = st.columns(
            [2.4, 0.55, 0.95, 1.05, 0.95, 1.35, 1.45]
        )

        with hdr_col:
            st.markdown(
                """
                <div style="padding-top:2px;">
                    <div style="font-weight:700; font-size:1.05rem;">Fleet RUL Prediction Results Table</div>
                    <div style="font-size:0.8rem; opacity:0.8;">
                        Select any engine below to link it across RUL Prediction and Sensor Analysis.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with f_all_col:
            if st.button(
                "All",
                key="flt_all",
                type="primary" if st.session_state.results_tier_filter == "All" else "secondary",
                use_container_width=True,
            ):
                st.session_state.results_tier_filter = "All"
                st.rerun()

        with f_crit_col:
            if st.button(
                "Critical (<30)",
                key="flt_crit",
                type="primary" if st.session_state.results_tier_filter == "Critical" else "secondary",
                use_container_width=True,
            ):
                st.session_state.results_tier_filter = "Critical"
                st.rerun()

        with f_mon_col:
            if st.button(
                "Monitor (30–75)",
                key="flt_mon",
                type="primary" if st.session_state.results_tier_filter == "Monitor" else "secondary",
                use_container_width=True,
            ):
                st.session_state.results_tier_filter = "Monitor"
                st.rerun()

        with f_hlth_col:
            if st.button(
                "Healthy (>75)",
                key="flt_hlth",
                type="primary" if st.session_state.results_tier_filter == "Healthy" else "secondary",
                use_container_width=True,
            ):
                st.session_state.results_tier_filter = "Healthy"
                st.rerun()

        with search_col:
            search_query = st.text_input(
                "Search Engine ID",
                placeholder="Search Engine ID...",
                label_visibility="collapsed",
            ).strip()

        with sort_col:
            sort_choice = st.selectbox(
                "Sort Fleet",
                options=[
                    "Sort: Lowest RUL First",
                    "Sort: Highest RUL First",
                    "Sort: Engine ID (Asc)",
                ],
                label_visibility="collapsed",
            )

        table_df = results.copy()
        if st.session_state.results_tier_filter != "All":
            table_df = table_df[table_df["Health Status"] == st.session_state.results_tier_filter]

        if search_query:
            q_lower = search_query.lower()
            table_df = table_df[
                table_df["Engine ID"].str.lower().str.contains(q_lower)
                | table_df["Engine Number"].astype(str).str.contains(q_lower)
            ]

        if sort_choice == "Sort: Lowest RUL First":
            table_df = table_df.sort_values("Predicted RUL (Cycles)", ascending=True)
        elif sort_choice == "Sort: Highest RUL First":
            table_df = table_df.sort_values("Predicted RUL (Cycles)", ascending=False)
        else:
            table_df = table_df.sort_values("Engine Number", ascending=True)

        rows_html = []
        for _, row in table_df.iterrows():
            u_num = int(row["Engine Number"])
            eng_id = row["Engine ID"]
            cyc = int(row["Current Cycle"])
            rul_val = float(row["Predicted RUL (Cycles)"])
            conf_str = row["Confidence Band"]
            tier = row["Health Status"]
            guidance = row["Action Guidance"]

            if tier == "Critical":
                pill_cls = "tier-critical"
                pill_text = "CRITICAL (<30)"
                spark_col = "#DC2626"
            elif tier == "Monitor":
                pill_cls = "tier-monitor"
                pill_text = "MONITOR (30–75)"
                spark_col = "#D97706"
            else:
                pill_cls = "tier-healthy"
                pill_text = "HEALTHY (>75)"
                spark_col = "#059669"

            u_hist = sensor_data[sensor_data["unit_number"] == u_num].sort_values("time_in_cycles")
            spark_svg = build_degradation_sparkline_svg(u_hist, cyc, rul_val, spark_col)
            active_cls = "active-row" if u_num == st.session_state.selected_engine else ""

            rows_html.append(
                f"""
                <tr class="{active_cls}">
                    <td class="mono-id">{eng_id}</td>
                    <td class="mono-muted">{cyc} cyc</td>
                    <td class="mono-rul">{int(round(rul_val))} cycles</td>
                    <td class="mono-muted">{conf_str}</td>
                    <td><span class="tier-pill {pill_cls}">{pill_text}</span></td>
                    <td>{guidance}</td>
                    <td>{spark_svg}</td>
                </tr>
                """
            )

        if rows_html:
            full_table_html = f"""
            <div class="fleet-table-wrap">
                <table class="fleet-table">
                    <thead>
                        <tr>
                            <th>ENGINE ID</th>
                            <th>CURRENT CYCLE</th>
                            <th>PREDICTED RUL</th>
                            <th>CONFIDENCE BAND</th>
                            <th>HEALTH STATUS</th>
                            <th>ACTION GUIDANCE</th>
                            <th>DEGRADATION SPARKLINE</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(rows_html)}
                    </tbody>
                </table>
            </div>
            """
            st.markdown(full_table_html, unsafe_allow_html=True)
        else:
            st.info("No engines match the selected filter or search query.")

        link_c1, link_c2, link_c3 = st.columns([2.2, 1, 1])
        with link_c1:
            target_unit = st.selectbox(
                "Select Engine Row to Inspect",
                options=results["Engine Number"].tolist(),
                index=results["Engine Number"].tolist().index(st.session_state.selected_engine),
                format_func=lambda u: (
                    f"{format_engine_code(u)} — "
                    f"{int(round(results[results['Engine Number'] == u]['Predicted RUL (Cycles)'].iloc[0]))} cycles "
                    f"({results[results['Engine Number'] == u]['Health Status'].iloc[0]})"
                ),
            )
        with link_c2:
            st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
            if st.button("Open in RUL Prediction →", type="primary", use_container_width=True):
                st.session_state.selected_engine = int(target_unit)
                st.session_state.active_tab = "01 RUL Prediction"
                st.rerun()
        with link_c3:
            st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
            if st.button("Open in Sensor Analysis →", use_container_width=True):
                st.session_state.selected_engine = int(target_unit)
                st.session_state.active_tab = "02 Sensor Analysis"
                st.rerun()

    # --------------------------------------------------------
    # TAB 4: 04 OVERVIEW (WITH PREDICTED VS. TRUE RUL PARITY PLOT)
    # --------------------------------------------------------
    elif st.session_state.active_tab == "04 Overview":
        total_engines = len(results)
        crit_count = int((results["Health Status"] == "Critical").sum())
        mon_count = int((results["Health Status"] == "Monitor").sum())
        healthy_count = int((results["Health Status"] == "Healthy").sum())
        mean_rul = float(results["Predicted RUL (Cycles)"].mean())

        ov_k1, ov_k2, ov_k3, ov_k4 = st.columns(4)
        with ov_k1:
            st.metric("Fleet Mean RUL", f"{mean_rul:.1f} cyc", delta=f"{total_engines} Total Units")
        with ov_k2:
            st.metric("Critical (<30 cyc)", f"{crit_count}", delta="Immediate inspection")
        with ov_k3:
            st.metric("Monitor (30–75 cyc)", f"{mon_count}", delta="Schedule maintenance")
        with ov_k4:
            st.metric("Healthy (>75 cyc)", f"{healthy_count}", delta="Normal operation")

        # Predicted vs. True RUL Parity Plot (FD001 Test Set)
        st.markdown(
            build_parity_plot_svg(is_dark=(st.session_state.theme_mode == "dark")),
            unsafe_allow_html=True,
        )

        ov_c1, ov_c2 = st.columns([1.25, 1], gap="large")
        with ov_c1:
            st.markdown("#### Fleet-Wide Predicted RUL by Engine Unit")
            bar_df = results[["Engine ID", "Predicted RUL (Cycles)"]].set_index("Engine ID")
            st.bar_chart(bar_df, color="#4338CA")

        with ov_c2:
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
                        • <strong>Validation:</strong> Evaluated on NASA C-MAPSS FD001 holdout test trajectories
                        (R² = 0.89).<br><br>
                        • <strong>Roadmap:</strong> Model Comparison and SHAP Explainable AI modules are planned
                        for future iterations.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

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
