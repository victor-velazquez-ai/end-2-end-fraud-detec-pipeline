
from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve
from src.data.make_dataset import main as make_data
from src.features.build_features import split_xy, get_preprocessor
from src.models.train_model import train_and_save
from src.models.anomaly import train_isolation_forest
from src.utils.config import DATA_DIR, RAW_DATA, PROCESSED_DATA, ANOMALY_PATH, PREPROCESSOR_PATH
from src.utils.io import save_pickle

def run():
    # 1) Generate synthetic data
    make_data()

    # 2) Load & split X/y
    import pandas as pd
    df = pd.read_csv(RAW_DATA)
    X_df, y = split_xy(df)

    # 3) Fit preprocessor on full training (pipe trains own preprocessor internally; 
    #    we still fit here for anomaly model and persist a consistent transformer)
    pre = get_preprocessor()
    pre.fit(X_df)
    DATA_DIR.joinpath("processed").mkdir(parents=True, exist_ok=True)
    X_proc = pre.transform(X_df)
    proc_df = pd.DataFrame(X_proc)
    proc_df["is_fraud"] = y
    proc_df.to_csv(PROCESSED_DATA, index=False)

    # 4) Train classifier (includes CV + threshold tuning, saves artifacts)
    metrics = train_and_save(X_df, y)

    # 5) Train anomaly detector on processed features
    anom = train_isolation_forest(X_proc)
    save_pickle(anom, ANOMALY_PATH)

    print("Training complete. Summary:\n", metrics)

if __name__ == "__main__":
    run()
