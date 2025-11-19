import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/predict"


def plot_trace(arr: np.ndarray):
    dx, dy, dt, dist, target = arr.T
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes[0, 0].plot(dx, label="dx")
    axes[0, 0].plot(dy, label="dy")
    axes[0, 0].set_title("Delta movements")
    axes[0, 0].legend()

    vel = np.sqrt(dx**2 + dy**2) / (dt + 1e-6)
    axes[0, 1].plot(vel)
    axes[0, 1].set_title("Velocity")

    axes[1, 0].plot(dist)
    axes[1, 0].set_title("Target distance")

    axes[1, 1].plot(target)
    axes[1, 1].set_title("Target state")

    plt.tight_layout()
    return fig


def main():
    st.title("Aimbot/Macro Detector Demo")
    st.write("Upload a CSV with columns: dx, dy, dt, dist, target_state")

    file = st.file_uploader("CSV file", type=["csv"])
    if file:
        df = pd.read_csv(file)
        required = ["dx", "dy", "dt", "dist", "target_state"]
        if not all(c in df.columns for c in required):
            st.error(f"CSV must contain columns: {required}")
            return
        arr = df[required].to_numpy(dtype=np.float32)

        st.pyplot(plot_trace(arr))

        payload = {"events": df[required].to_dict(orient="records")}
        try:
            resp = requests.post(API_URL, json=payload, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                st.subheader(f"Prediction: {data['prediction']}")
                st.json(data)
            else:
                st.error(f"API error: {resp.status_code} {resp.text}")
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")


if __name__ == "__main__":
    main()
