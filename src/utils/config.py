
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# File paths
RAW_DATA = DATA_DIR / "raw.csv"
PROCESSED_DATA = DATA_DIR / "processed" / "train.csv"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.pkl"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold.json"
ANOMALY_PATH = ARTIFACTS_DIR / "anomaly.pkl"

# Columns
NUMERIC_COLS = [
    "amount", "time_since_last_tx", "user_age",
    "num_prev_frauds", "chargeback_ratio", "tx_hour", "tx_dayofweek"
]
CATEGORICAL_COLS = ["merchant_category", "country", "device_type"]
TARGET_COL = "is_fraud"
