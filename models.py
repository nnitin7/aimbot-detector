import json
from pathlib import Path
from typing import Tuple

import joblib
import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class GRUClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, num_classes: int = 3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        # use last hidden state
        logits = self.head(out[:, -1, :])
        return logits


def train_lightgbm(X, y, artifacts_dir: Path) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(np.unique(y)),
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X, y)
    joblib.dump(model, artifacts_dir / "lgbm.pkl")
    return model


def eval_lightgbm(model, X_val, y_val, label_names):
    proba = model.predict_proba(X_val)
    preds = proba.argmax(axis=1)
    auc = roc_auc_score(y_val, proba, multi_class="ovo")
    report = classification_report(y_val, preds, target_names=label_names, output_dict=True)
    return {"roc_auc": auc, "report": report}


def train_gru(
    X_seq: np.ndarray,
    y: np.ndarray,
    artifacts_dir: Path,
    epochs: int = 10,
    lr: float = 1e-3,
) -> GRUClassifier:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(np.unique(y))
    model = GRUClassifier(input_dim=X_seq.shape[-1], num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    X_train, X_val, y_train, y_val = train_test_split(X_seq, y, test_size=0.2, random_state=42, stratify=y)
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.long).to(device)

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(X_train_t)
        loss = loss_fn(logits, y_train_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_loss = loss_fn(val_logits, y_val_t).item()
        val_preds = val_logits.argmax(dim=1).cpu().numpy()
    report = classification_report(y_val, val_preds, output_dict=True)
    torch.save(model.state_dict(), artifacts_dir / "gru.pt")
    json.dump(report, open(artifacts_dir / "gru_report.json", "w"))
    return model


def save_scaler(scaler: StandardScaler, artifacts_dir: Path):
    joblib.dump(scaler, artifacts_dir / "scaler.pkl")


def load_lightgbm(path: Path) -> lgb.LGBMClassifier:
    return joblib.load(path)


def load_gru(path: Path, input_dim: int, num_classes: int) -> GRUClassifier:
    model = GRUClassifier(input_dim=input_dim, num_classes=num_classes)
    model.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
    return model
