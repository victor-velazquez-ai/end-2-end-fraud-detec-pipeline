
# Fraud Detection Pipeline (End-to-End)

An applied, work-like repository for **Fraud Detection** featuring:

- **Data preprocessing** + **feature engineering**
- **Model training** with **hyperparameter tuning** (RandomizedSearchCV)
- **Imbalanced classification** handling + **anomaly detection** (IsolationForest)
- **API** (FastAPI) for serving predictions
- **Dashboard** (Streamlit) for non-technical users
- **Tests**, **Makefile**, and **CI** (GitHub Actions)

---

## Quickstart

```bash
# 0) (Optional) Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 1) Install deps
pip install --upgrade pip
pip install -r requirements.txt

# 2) Generate synthetic data, preprocess, train & evaluate
make train

# 3) Run the API (FastAPI + Uvicorn)
make api
# -> http://127.0.0.1:8000/docs

# 4) Run the Streamlit dashboard
make dashboard
# -> http://localhost:8501
```

---

## Project Structure

```
fraud-detection-pipeline/
├── .github/workflows/ci.yml          # CI: lint + tests
├── Makefile
├── README.md
├── requirements.txt
├── .env.example
├── src/
│   ├── api/
│   │   ├── main.py                   # FastAPI service
│   │   └── schemas.py
│   ├── dashboard/
│   │   └── app.py                    # Streamlit app
│   ├── data/
│   │   └── make_dataset.py           # Synthetic, imbalanced data
│   ├── features/
│   │   └── build_features.py         # Preprocess + engineer features
│   ├── models/
│   │   ├── train_model.py            # Train & tune classifier
│   │   ├── evaluate.py               # Metrics & curves
│   │   ├── predict.py                # Load artifacts & predict
│   │   └── anomaly.py                # IsolationForest
│   ├── pipelines/
│   │   └── train_pipeline.py         # Orchestrates the steps
│   └── utils/
│       ├── config.py                 # Paths & constants
│       ├── io.py                     # Save/load artifacts
│       └── metrics.py
├── tests/
│   ├── test_api.py
│   └── test_training.py
├── artifacts/.gitkeep
├── data/.gitkeep
├── models/.gitkeep
└── Dockerfile
```

---

## Features

- **Imbalanced handling:** class weights, threshold tuning, and (optional) SMOTE (commented reference).
- **Anomaly detection:** offline flagging of unusual samples via IsolationForest and exposing the score.
- **FastAPI** schema-validated inputs; batch & single predictions.
- **Streamlit** dashboard supports CSV upload or single-transaction form.

---

## Example API Payload

```json
{
  "amount": 127.5,
  "time_since_last_tx": 3600,
  "merchant_category": "electronics",
  "country": "US",
  "user_age": 34,
  "device_type": "mobile",
  "num_prev_frauds": 0,
  "chargeback_ratio": 0.02,
  "is_international": 0,
  "tx_hour": 14,
  "tx_dayofweek": 2
}
```

The response includes a probability, a thresholded prediction, and the anomaly score.

---

## Makefile Targets

- `make train` — run the full training pipeline.
- `make api` — start the FastAPI server.
- `make dashboard` — launch the Streamlit app.
- `make test` — run tests.
- `make lint` — run flake8.
- `make clean` — remove generated artifacts.

---

## Notes

- Artifacts are saved under `artifacts/` by default:
  - `preprocessor.pkl` (ColumnTransformer)
  - `model.pkl` (sklearn estimator)
  - `threshold.json` (optimal decision threshold)
  - `anomaly.pkl` (IsolationForest)
- To use your own data, drop a CSV into `data/raw.csv` with columns similar to the synthetic generator and re-run `make train`.
