import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from data_gen import _human_trace, _aimbot_trace, _macro_trace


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
    api_url = st.sidebar.text_input("API URL", value=API_URL)
    st.sidebar.write("Start API with: `uvicorn serve:app --reload --port 8000`")

    st.write("Upload a CSV with columns: dx, dy, dt, dist, target_state, or use sample traces below.")

    col1, col2, col3 = st.columns(3)
    sample_arr = None
    if col1.button("Sample Human"):
        sample_arr = _human_trace(T=120)
    if col2.button("Sample Aimbot"):
        sample_arr = _aimbot_trace(T=120)
    if col3.button("Sample Macro"):
        sample_arr = _macro_trace(T=120)

    file = st.file_uploader("CSV file", type=["csv"])
    if file:
        df = pd.read_csv(file)
        sample_arr = df[["dx", "dy", "dt", "dist", "target_state"]].to_numpy(dtype=np.float32)

    if sample_arr is not None:
        st.pyplot(plot_trace(sample_arr))
        payload = {
            "events": [
                {"dx": float(a[0]), "dy": float(a[1]), "dt": float(a[2]), "dist": float(a[3]), "target_state": int(a[4])}
                for a in sample_arr
            ]
        }
        try:
            resp = requests.post(api_url, json=payload, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                st.subheader(f"Prediction: {data['prediction']}")
                st.write("Combined probabilities:")
                st.bar_chart(pd.DataFrame({"probability": data["proba"]}))
                st.write("LightGBM probabilities:")
                st.bar_chart(pd.DataFrame({"probability": data["lgbm_proba"]}))
                st.write("GRU probabilities:")
                st.bar_chart(pd.DataFrame({"probability": data["gru_proba"]}))
            else:
                st.error(f"API error: {resp.status_code} {resp.text}")
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")
    else:
        st.info("Upload a CSV or click a sample button to view a trace and get a prediction.")


if __name__ == "__main__":
    main()
