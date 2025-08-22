
from fastapi import FastAPI
from src.api.schemas import Transaction, BatchRequest
from src.models.predict import predict, predict_proba
import pandas as pd

app = FastAPI(title="Fraud Detection API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_one(tx: Transaction):
    df = pd.DataFrame([tx.model_dump()])
    yhat, proba, anom = predict(df)
    return {
        "prediction": int(yhat[0]),
        "probability": float(proba[0]),
        "anomaly_score": float(anom[0]),
    }


@app.post("/predict_batch")
def predict_batch(req: BatchRequest):
    df = pd.DataFrame([item.model_dump() for item in req.items])
    yhat, proba, anom = predict(df)
    return {
        "predictions": [int(x) for x in yhat.tolist()],
        "probabilities": [float(x) for x in proba.tolist()],
        "anomaly_scores": [float(x) for x in anom.tolist()],
    }
