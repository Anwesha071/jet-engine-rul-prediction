
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. LOAD PREPROCESSING CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "models" / "preprocessing_config.json"

if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        f"Preprocessing configuration not found: {CONFIG_PATH}"
    )

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    PREPROCESSING_CONFIG = json.load(file)


ROLLING_WINDOW = PREPROCESSING_CONFIG["rolling_window"]
ROLLING_SENSORS = PREPROCESSING_CONFIG["rolling_sensors"]


# Validate rolling window
if (
    not isinstance(ROLLING_WINDOW, int)
    or isinstance(ROLLING_WINDOW, bool)
    or ROLLING_WINDOW <= 0
):
    raise ValueError(
        "Rolling window must be a positive integer."
    )


# Validate rolling sensors
if not isinstance(ROLLING_SENSORS, list) or not ROLLING_SENSORS:
    raise ValueError(
        "Rolling sensors must be a non-empty list."
    )


# ============================================================
# 2. DEFINE MODEL FEATURES
# ============================================================

SELECTED_FEATURES = [
    "operational_setting_1",
    "operational_setting_2",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]


# Validate rolling sensor names
if not all(
    isinstance(sensor, str) for sensor in ROLLING_SENSORS
):
    raise ValueError(
        "Rolling sensor names must be strings."
    )


if len(ROLLING_SENSORS) != len(set(ROLLING_SENSORS)):
    raise ValueError(
        "Duplicate rolling sensors are not allowed."
    )


if not set(ROLLING_SENSORS).issubset(SELECTED_FEATURES):
    raise ValueError(
        "All rolling sensors must belong to SELECTED_FEATURES."
    )


# Create rolling feature names
ROLLING_COLUMNS = [
    f"{sensor}_rolling_mean"
    for sensor in ROLLING_SENSORS
]


# Combine original and rolling features
FINAL_FEATURES = SELECTED_FEATURES + ROLLING_COLUMNS


# Validate the expected model feature count
if len(FINAL_FEATURES) != 22:
    raise ValueError(
        f"Expected 22 model features, but found {len(FINAL_FEATURES)}. "
        "Check preprocessing_config.json."
    )


# ============================================================
# 3. DEFINE REQUIRED INPUT COLUMNS
# ============================================================

IDENTIFICATION_COLUMNS = [
    "unit_number",
    "time_in_cycles",
]

REQUIRED_COLUMNS = IDENTIFICATION_COLUMNS + SELECTED_FEATURES


# ============================================================
# 4. VALIDATE AND SORT SENSOR DATA
# ============================================================

def _validate_sensor_data(sensor_data):
    """
    Validate and prepare raw engine sensor data.

    This function is shared by both preprocessing functions
    to ensure consistent validation and feature calculations.
    """

    if not isinstance(sensor_data, pd.DataFrame):
        raise TypeError(
            "Sensor data must be provided as a pandas DataFrame."
        )

    if sensor_data.empty:
        raise ValueError(
            "Sensor dataset is empty."
        )

    # Check required columns
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in sensor_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep only required input columns
    data = sensor_data[REQUIRED_COLUMNS].copy()

    # Convert values to numeric
    for column in REQUIRED_COLUMNS:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Check missing or invalid values
    if data.isnull().any().any():
        raise ValueError(
            "Sensor data contains missing or invalid values."
        )

    # Check infinite values
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError(
            "Sensor data contains infinite values."
        )

    # Validate engine numbers and cycle numbers
    for column in IDENTIFICATION_COLUMNS:

        if (data[column] <= 0).any():
            raise ValueError(
                f"{column} must contain positive values."
            )

        if not (data[column] % 1 == 0).all():
            raise ValueError(
                f"{column} must contain whole numbers."
            )

    # Convert identification columns to integers
    data["unit_number"] = data["unit_number"].astype(int)
    data["time_in_cycles"] = data["time_in_cycles"].astype(int)

    # Check duplicate engine-cycle combinations
    if data.duplicated(
        subset=["unit_number", "time_in_cycles"]
    ).any():
        raise ValueError(
            "Duplicate engine-cycle records found."
        )

    # Sort readings chronologically
    data = data.sort_values(
        ["unit_number", "time_in_cycles"]
    ).reset_index(drop=True)

    return data


# ============================================================
# 5. CALCULATE ROLLING-AVERAGE FEATURES
# ============================================================

def _calculate_rolling_features(data):
    """
    Calculate rolling averages separately for each engine.

    Each rolling average uses the current sensor reading
    and the previous readings within the configured window.

    min_periods=1 allows the calculation to work even when
    an engine has fewer readings than the rolling window.
    """

    data = data.copy()

    for sensor in ROLLING_SENSORS:

        rolling_column = f"{sensor}_rolling_mean"

        data[rolling_column] = (
            data.groupby("unit_number")[sensor]
            .transform(
                lambda values: values.rolling(
                    window=ROLLING_WINDOW,
                    min_periods=1
                ).mean()
            )
        )

    # Ensure the complete feature set is present
    missing_features = [
        feature
        for feature in FINAL_FEATURES
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Failed to generate model features: {missing_features}"
        )

    return data


# ============================================================
# 6. PREPARE ALL ENGINE CYCLES
# ============================================================

def prepare_all_engine_cycles(sensor_data):
    """
    Prepare chronological sensor features for every engine cycle.

    Calculates rolling averages and returns every observation
    for every engine.

    Used by the dashboard to generate historical RUL
    trajectories.

    Returns:
        pandas.DataFrame:
        All engine-cycle observations containing identification
        columns and all 22 model features.
    """

    # Validate and sort raw data
    data = _validate_sensor_data(sensor_data)

    # Calculate rolling averages
    data = _calculate_rolling_features(data)

    # Select identification columns and model features
    all_cycle_features = data[
        IDENTIFICATION_COLUMNS + FINAL_FEATURES
    ].copy()

    return all_cycle_features.reset_index(drop=True)


# ============================================================
# 7. PREPARE LATEST ENGINE FEATURES
# ============================================================

def prepare_engine_features(sensor_data):
    """
    Prepare the latest sensor observation for each engine.

    Calculates rolling averages using the current and previous
    readings, then selects the latest observation for each engine.

    Used by the dashboard for current RUL prediction.

    Returns:
        pandas.DataFrame:
        Latest observation for each engine containing
        identification columns and all 22 model features.
    """

    # Prepare all chronological engine cycles
    data = prepare_all_engine_cycles(sensor_data)

    # Select the latest observation for each engine
    latest_rows = (
        data.groupby("unit_number", sort=False)
        .tail(1)
        .copy()
    )

    # Keep identification columns and model features
    latest_features = latest_rows[
        IDENTIFICATION_COLUMNS + FINAL_FEATURES
    ].copy()

    return latest_features.reset_index(drop=True)
