import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from data_gen import generate_dataset
from features import make_feature_table, window_sequence
from models import (
    eval_lightgbm,
    load_lightgbm,
    save_scaler,
    train_gru,
    train_lightgbm,
)


ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def main():
    print("Generating synthetic data...")
    samples = generate_dataset()

    print("Building features...")
    df = make_feature_table(samples)
    label_enc = LabelEncoder()
    y = label_enc.fit_transform(df["label"])
    X = df.drop(columns=["label"]).to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Training LightGBM...")
    lgbm_model = train_lightgbm(X_scaled, y, ARTIFACTS_DIR)
    metrics = eval_lightgbm(lgbm_model, X_scaled, y, label_enc.classes_)
    print("LightGBM metrics:", metrics["roc_auc"])

    # Sequence model
    print("Preparing sequences for GRU...")
    X_seq = np.stack([window_sequence(s.events, window=60) for s in samples])
    y_seq = y
    gru_model = train_gru(X_seq, y_seq, ARTIFACTS_DIR, epochs=5)

    # Save metadata
    save_scaler(scaler, ARTIFACTS_DIR)
    with open(ARTIFACTS_DIR / "labels.json", "w") as f:
        json.dump(label_enc.classes_.tolist(), f)
    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Artifacts saved to artifacts/")


if __name__ == "__main__":
    main()
