"""Streamlit dashboard for real-time motor failure inference and data drift monitoring."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEFAULT_DRIFT_REPORT_PATH = Path(
    os.getenv("DRIFT_REPORT_PATH", str(PROJECT_ROOT / "data" / "drift_report.html"))
)


def check_api_health(api_base_url: str, timeout_s: float = 2.0) -> Optional[Dict[str, Any]]:
    """Query FastAPI /health endpoint and return JSON payload if reachable."""
    try:
        response = requests.get(f"{api_base_url.rstrip('/')}/health", timeout=timeout_s)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def request_prediction(
    api_base_url: str,
    temperature_c: float,
    vibration_mm_s: float,
    current_a: float,
    threshold: float,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Send sensor payload to FastAPI /predict and return parsed JSON response."""
    payload = {
        "temperature_c": float(temperature_c),
        "vibration_mm_s": float(vibration_mm_s),
        "current_a": float(current_a),
        "threshold": float(threshold),
    }
    response = requests.post(
        f"{api_base_url.rstrip('/')}/predict",
        json=payload,
        timeout=timeout_s,
    )
    response.raise_for_status()
    return response.json()


def render_inference_tab(api_base_url: str) -> None:
    """Render Tab 1: sensor input sliders and live failure prediction."""
    st.subheader("Real-Time Motor Failure Inference")
    st.caption("Adjust motor telemetry sliders and click **Predict** to query the FastAPI model endpoint.")

    col_inputs, col_result = st.columns([1.15, 1.0], gap="large")

    with col_inputs:
        temperature_c = st.slider(
            "Motor Temperature (°C)",
            min_value=30.0,
            max_value=120.0,
            value=72.0,
            step=0.5,
        )
        vibration_mm_s = st.slider(
            "Vibration Velocity (mm/s)",
            min_value=0.1,
            max_value=10.0,
            value=2.8,
            step=0.05,
        )
        current_a = st.slider(
            "Motor Current (A)",
            min_value=1.0,
            max_value=40.0,
            value=15.0,
            step=0.1,
        )
        threshold = st.slider(
            "Failure Alert Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )

        predict_clicked = st.button("Predict", type="primary", use_container_width=True)

    with col_result:
        st.markdown("#### Prediction Output")
        if predict_clicked:
            try:
                result = request_prediction(
                    api_base_url=api_base_url,
                    temperature_c=temperature_c,
                    vibration_mm_s=vibration_mm_s,
                    current_a=current_a,
                    threshold=threshold,
                )
                prob = float(result.get("failure_probability", 0.0))
                alert = bool(result.get("alert", False))
                model_uri = str(result.get("model_uri", "unknown"))
                used_threshold = float(result.get("threshold_used", threshold))

                st.metric(
                    label="Predicted Failure Probability",
                    value=f"{prob:.2%}",
                    delta=f"Threshold: {used_threshold:.0%}",
                )

                if alert:
                    st.warning(
                        f"**Maintenance Warning:** Failure risk ({prob:.2%}) is at or above the "
                        f"threshold ({used_threshold:.0%}). Inspect motor bearings, cooling, and load."
                    )
                else:
                    st.success(
                        f"**Nominal Status:** Failure risk ({prob:.2%}) is below the "
                        f"threshold ({used_threshold:.0%})."
                    )

                with st.expander("Raw API Response"):
                    st.json(result)
                    st.caption(f"Served from: `{model_uri}`")

            except requests.RequestException as exc:
                st.error(
                    f"Could not reach FastAPI backend at `{api_base_url}`. "
                    f"Ensure `uvicorn src.serving.api:app` is running.\n\nDetails: {exc}"
                )
            except (ValueError, KeyError) as exc:
                st.error(f"Unexpected response format from backend: {exc}")
        else:
            st.info("Set sensor values on the left and press **Predict** to run inference.")


def render_monitoring_tab(report_path: Path) -> None:
    """Render Tab 2: embedded Evidently HTML data drift report."""
    st.subheader("Data Drift Monitoring Report")
    st.caption(f"Report source: `{report_path}`")

    if not report_path.exists():
        st.warning(
            f"Drift report not found at `{report_path}`. "
            "Run `python .\\src\\monitoring\\drift_report.py` first to generate it."
        )
        return

    html_content = report_path.read_text(encoding="utf-8")

    col_meta, col_action = st.columns([3, 1])
    with col_meta:
        st.info(
            "Comparing `data/train.csv` (reference) against `data/test_production.csv` "
            "(shifted temperature and vibration)."
        )
    with col_action:
        st.download_button(
            label="Download HTML Report",
            data=html_content,
            file_name=report_path.name,
            mime="text/html",
            use_container_width=True,
        )

    components.html(html_content, height=900, scrolling=True)


def main() -> None:
    """Main entry point for the maint-ops Streamlit dashboard."""
    st.set_page_config(
        page_title="maint-ops | Predictive Maintenance & Drift Monitor",
        layout="wide",
    )

    st.title("maint-ops — Motor Predictive Maintenance & Drift Dashboard")

    with st.sidebar:
        st.header("Service Configuration")
        api_base_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
        report_path_str = st.text_input("Drift Report Path", value=str(DEFAULT_DRIFT_REPORT_PATH))

        health = check_api_health(api_base_url)
        if health and health.get("model_loaded"):
            st.success(f"API Online • Model Loaded (`{health.get('model_uri')}`)")
        elif health:
            st.warning("API Reachable • Model Not Loaded")
        else:
            st.error("API Offline")

    tab_inference, tab_monitoring = st.tabs(["Inference", "Monitoring"])

    with tab_inference:
        render_inference_tab(api_base_url=api_base_url)

    with tab_monitoring:
        render_monitoring_tab(report_path=Path(report_path_str))


if __name__ == "__main__":
    main()