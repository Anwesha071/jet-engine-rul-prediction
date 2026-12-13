
import pandas as pd
import numpy as np
import json
from pathlib import Path


# ============================================================
# 1. LOAD PREPROCESSING CONFIGURATION
# ============================================================

# Locate the saved preprocessing configuration
BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "models" / "preprocessing_config.json"


# Load preprocessing settings
with open(CONFIG_PATH, "r") as file:
    PREPROCESSING_CONFIG = json.load(file)


# Get rolling window and sensor settings
ROLLING_WINDOW = PREPROCESSING_CONFIG["rolling_window"]
ROLLING_SENSORS = PREPROCESSING_CONFIG["rolling_sensors"]


# Validate preprocessing configuration
if (
    not isinstance(ROLLING_WINDOW, int)
    or isinstance(ROLLING_WINDOW, bool)
    or ROLLING_WINDOW <= 0
):
    raise ValueError(
        "Rolling window must be a positive integer."
    )

if not isinstance(ROLLING_SENSORS, list) or not ROLLING_SENSORS:
    raise ValueError(
        "Rolling sensors must be a non-empty list."
    )


# ============================================================
# 2. DEFINE MODEL FEATURES
# ============================================================

# Original sensor and operational-setting features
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
    "sensor_21"
]


# Ensure rolling sensors belong to selected features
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
        "Rolling sensors must belong to SELECTED_FEATURES."
    )


# Create rolling-mean feature names
ROLLING_COLUMNS = [
    f"{sensor}_rolling_mean" for sensor in ROLLING_SENSORS
]


# Create the complete model feature list
FINAL_FEATURES = SELECTED_FEATURES + ROLLING_COLUMNS


# ============================================================
# 3. PREPARE ENGINE SENSOR FEATURES
# ============================================================

def prepare_engine_features(sensor_data):
    """
    Prepare chronological sensor data for RUL prediction.

    Calculates rolling averages using the current and
    previous readings, then selects the latest
    observation for each engine.

    Returns:
        pandas.DataFrame:
        Latest observation for each engine containing
        identification columns and all 22 model features.
    """

    # Check that input is a DataFrame
    if not isinstance(sensor_data, pd.DataFrame):
        raise TypeError(
            "Sensor data must be provided as a pandas DataFrame."
        )

    # Check for empty input
    if sensor_data.empty:
        raise ValueError(
            "Sensor dataset is empty."
        )


    # ========================================================
    # 4. VALIDATE REQUIRED INPUT COLUMNS
    # ========================================================

    # Required identification columns
    required_columns = [
        "unit_number",
        "time_in_cycles"
    ] + SELECTED_FEATURES


    # Check whether all required columns are present
    missing_columns = [
        column for column in required_columns
        if column not in sensor_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


    # ========================================================
    # 5. CLEAN AND VALIDATE INPUT DATA
    # ========================================================

    # Create a copy to protect the original uploaded data
    data = sensor_data[required_columns].copy()


    # Convert sensor values and cycle information to numeric
    for column in required_columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )


    # Check for missing or invalid values
    if data.isnull().any().any():
        raise ValueError(
            "Sensor data contains missing or invalid values."
        )


    # Check for infinite values
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(
            "Sensor data contains infinite values."
        )


    # Validate engine numbers and cycle values
    for column in ["unit_number", "time_in_cycles"]:

        # Check for positive values
        if (data[column] <= 0).any():
            raise ValueError(
                f"{column} must contain positive values."
            )

        # Check for whole numbers
        if not (data[column] % 1 == 0).all():
            raise ValueError(
                f"{column} must contain whole numbers."
            )


    # Check for duplicate engine-cycle combinations
    if data.duplicated(
        subset=["unit_number", "time_in_cycles"]
    ).any():
        raise ValueError(
            "Duplicate engine-cycle records found."
        )


    # ========================================================
    # 6. SORT SENSOR READINGS CHRONOLOGICALLY
    # ========================================================

    data = data.sort_values(
        ["unit_number", "time_in_cycles"]
    ).copy()


    # ========================================================
    # 7. CALCULATE ROLLING AVERAGES
    # ========================================================

    # Calculate rolling averages using saved configuration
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


    # ========================================================
    # 8. SELECT LATEST OBSERVATION FOR EACH ENGINE
    # ========================================================

    latest_rows = (
        data.groupby("unit_number")
        .tail(1)
        .copy()
    )


    # ========================================================
    # 9. RETURN MODEL INPUT FEATURES
    # ========================================================

    # Keep identification information and all model features
    latest_features = latest_rows[
        ["unit_number", "time_in_cycles"] + FINAL_FEATURES
    ].copy()

    return latest_features
