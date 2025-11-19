import numpy as np
import pandas as pd


def kinematic_features(trace: np.ndarray) -> dict:
    # trace: (T, 5) -> dx, dy, dt, dist, target_state
    dx, dy, dt, dist, target = trace.T
    eps = 1e-8
    vel = np.sqrt(dx**2 + dy**2) / (dt + eps)
    acc = np.diff(vel, prepend=vel[0]) / (dt + eps)
    jerk = np.diff(acc, prepend=acc[0]) / (dt + eps)

    ang = np.arctan2(dy, dx)
    ang_vel = np.diff(ang, prepend=ang[0]) / (dt + eps)

    feats = {
        "vel_mean": vel.mean(),
        "vel_std": vel.std(),
        "vel_max": vel.max(),
        "acc_mean": acc.mean(),
        "acc_std": acc.std(),
        "jerk_mean": jerk.mean(),
        "jerk_std": jerk.std(),
        "ang_vel_mean": ang_vel.mean(),
        "ang_vel_std": ang_vel.std(),
        "dist_mean": dist.mean(),
        "dist_std": dist.std(),
        "target_on_frac": target.mean(),
        "endpoint_disp": np.sqrt((dx.sum()) ** 2 + (dy.sum()) ** 2),
    }
    return feats


def make_feature_table(traces):
    rows = []
    for sample in traces:
        feats = kinematic_features(sample.events)
        feats["label"] = sample.label
        rows.append(feats)
    return pd.DataFrame(rows)


def window_sequence(trace: np.ndarray, window: int = 60) -> np.ndarray:
    """Pad/crop to fixed window length for sequence models."""
    T = trace.shape[0]
    if T >= window:
        return trace[:window]
    pad = np.zeros((window - T, trace.shape[1]), dtype=trace.dtype)
    return np.vstack([trace, pad])

