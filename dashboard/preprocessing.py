
import pandas as pd
import json
from pathlib import Path


# Locate the saved preprocessing configuration
BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "models" / "preprocessing_config.json"


# Load preprocessing settings
with open(CONFIG_PATH, "r") as file:
    PREPROCESSING_CONFIG = json.load(file)


# Get rolling window and sensor settings
ROLLING_WINDOW = PREPROCESSING_CONFIG["rolling_window"]
ROLLING_SENSORS = PREPROCESSING_CONFIG["rolling_sensors"]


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


# Create the complete list of 22 model features
ROLLING_COLUMNS = [
    f"{sensor}_rolling_mean" for sensor in ROLLING_SENSORS
]

FINAL_FEATURES = SELECTED_FEATURES + ROLLING_COLUMNS


def prepare_engine_features(sensor_data):
    """
    Prepare chronological sensor data for RUL prediction.

    Calculates rolling averages using the current and
    previous readings, then selects the latest
    observation for each engine.
    """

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

    # Arrange readings in chronological order
    data = data.sort_values(
        ["unit_number", "time_in_cycles"]
    ).copy()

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

    # Select the latest observation for each engine
    latest_rows = (
        data.groupby("unit_number")
        .tail(1)
        .copy()
    )

    # Keep identification information and all 22 model features
    latest_features = latest_rows[
        ["unit_number", "time_in_cycles"] + FINAL_FEATURES
    ].copy()

    return latest_features
