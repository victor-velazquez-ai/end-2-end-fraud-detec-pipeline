
from pathlib import Path
import pandas as pd

def test_generate_and_train():
    # Import inside test to avoid side-effects
    from src.pipelines.train_pipeline import run
    from src.utils.config import ARTIFACTS_DIR, RAW_DATA

    run()

    assert Path(RAW_DATA).exists()
    assert (ARTIFACTS_DIR / "preprocessor.pkl").exists()
    assert (ARTIFACTS_DIR / "model.pkl").exists()
    assert (ARTIFACTS_DIR / "threshold.json").exists()
    assert (ARTIFACTS_DIR / "anomaly.pkl").exists()
