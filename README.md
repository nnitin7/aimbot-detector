# aimbot-detector — Synthetic Anti-Cheat Prototype

End-to-end anti-cheat demo: synthetic data generator, kinematic/temporal features, hybrid models (LightGBM + GRU), FastAPI inference, and Streamlit dashboard. Detects aimbot-like reticle snaps and macro-like periodic movement.

## What’s inside
- `data_gen.py` — synthetic human/aimbot/macro traces.
- `features.py` — kinematic/temporal features + sequence windowing.
- `models.py` — LightGBM classifier and GRU sequence model helpers.
- `train.py` — generate → featurize → train → evaluate → save artifacts.
- `serve.py` — FastAPI API (`/` and `/predict`) combining LightGBM+GRU probabilities.
- `dashboard.py` — Streamlit UI with sample traces and API integration.
- `serve_schema.md` — request/response examples.
- `artifacts/` — created after training (models, scaler, labels, metrics).

## Quickstart (Windows PowerShell)
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py                     # generates synthetic data, trains LightGBM+GRU, saves artifacts/
uvicorn serve:app --reload --port 8000   # start API
streamlit run dashboard.py               # open UI (set API URL in sidebar if needed)
```

## API
- `GET /` → info
- `POST /predict` → body: `{"events": [{"dx":..., "dy":..., "dt":..., "dist":..., "target_state":0|1}, ...]}`  
  Returns combined and per-model probabilities for `aimbot`, `human`, `macro`.

## Current metrics (synthetic default)
LightGBM on synthetic traces: ROC-AUC 1.00, per-class precision/recall/F1 = 1.00 (synthetic is linearly separable). Metrics saved to `artifacts/metrics.json`; GRU report saved to `artifacts/gru_report.json`.

## Notes and next steps
- Synthetic, CPU-friendly demo (torch CPU, LightGBM).  
- Widen realism: add noise/lags/evaders to synthetic generator; add anomaly detector for low-FP mode; integrate real telemetry mapper; add adversarial fuzzing.  
- For production: add logging/monitoring, thresholding/abstain policies, and drift checks.
