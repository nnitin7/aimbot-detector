from pathlib import Path
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import kinematic_features, window_sequence
from models import load_lightgbm, load_gru
import json
import torch
import torch.nn.functional as F

ARTIFACTS = Path("artifacts")


class Event(BaseModel):
    dx: float
    dy: float
    dt: float
    dist: float
    target_state: int = Field(ge=0, le=1)


class TraceRequest(BaseModel):
    events: List[Event]


# Load artifacts
scaler = joblib.load(ARTIFACTS / "scaler.pkl")
label_names = json.load(open(ARTIFACTS / "labels.json"))
lgbm_model = load_lightgbm(ARTIFACTS / "lgbm.pkl")

# For GRU we need input_dim and num_classes
input_dim = 5
num_classes = len(label_names)
gru_model = load_gru(ARTIFACTS / "gru.pt", input_dim=input_dim, num_classes=num_classes)
gru_model.eval()

app = FastAPI(title="Aimbot & Macro Detector")


@app.get("/")
def root():
    return {
        "message": "Aimbot/Macro detection API",
        "predict_endpoint": "/predict",
        "docs": "/docs",
    }


@app.post("/predict")
def predict(trace: TraceRequest):
    # Build array
    arr = np.array([[e.dx, e.dy, e.dt, e.dist, e.target_state] for e in trace.events], dtype=np.float32)
    feats = kinematic_features(arr)
    X = np.array([feats[v] for v in sorted(feats.keys())], dtype=np.float32).reshape(1, -1)
    X_scaled = scaler.transform(X)

    lgbm_proba = lgbm_model.predict_proba(X_scaled)[0]

    seq = window_sequence(arr, window=60)[None, ...]
    with torch.no_grad():
        logits = gru_model(torch.tensor(seq, dtype=torch.float32))
        gru_proba = F.softmax(logits, dim=1).numpy()[0]

    avg_proba = (lgbm_proba + gru_proba) / 2.0
    best_idx = int(np.argmax(avg_proba))
    return {
        "prediction": label_names[best_idx],
        "proba": {label: float(avg_proba[i]) for i, label in enumerate(label_names)},
        "lgbm_proba": {label: float(lgbm_proba[i]) for i, label in enumerate(label_names)},
        "gru_proba": {label: float(gru_proba[i]) for i, label in enumerate(label_names)},
    }
