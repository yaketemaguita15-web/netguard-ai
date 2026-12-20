from typing import Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI(title="NetGuard AI", description="API de détection d'intrusions réseau")

bundle = joblib.load("models/netguard.joblib")
model = bundle["model"]
features = bundle["features"]
classes = bundle["classes"]


@app.get("/health")
def health():
    return {"status": "ok", "classes": classes, "n_features": len(features)}


@app.post("/predict")
def predict(flows: List[Dict[str, float]]):
    df = pd.DataFrame(flows).reindex(columns=features, fill_value=0)
    proba = model.predict_proba(df)
    idx = proba.argmax(axis=1)
    return [
        {"prediction": classes[i], "confidence": round(float(proba[n][i]), 4)}
        for n, i in enumerate(idx)
    ]