### Prediction request (POST /predict)

```json
{
  "events": [
    {"dx": 0.5, "dy": -0.2, "dt": 16, "dist": 45.0, "target_state": 1},
    ...
  ]
}
```

### Response
```json
{
  "prediction": "aimbot",
  "proba": {"aimbot": 0.82, "human": 0.05, "macro": 0.13},
  "lgbm_proba": {...},
  "gru_proba": {...}
}
```
