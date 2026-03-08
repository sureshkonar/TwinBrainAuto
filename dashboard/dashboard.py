"""Streamlit dashboard for TwinBrainAuto."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="TwinBrainAuto Dashboard", layout="wide")

API_URL = st.sidebar.text_input("API URL", value="http://127.0.0.1:8000")
WINDOW = st.sidebar.slider("Telemetry window", min_value=30, max_value=600, value=150, step=30)
REFRESH_SECONDS = st.sidebar.slider("Refresh interval (seconds)", min_value=1, max_value=10, value=2)
AUTO_REFRESH = st.sidebar.checkbox("Auto refresh", value=True)

st.title("TwinBrainAuto - Unified Digital Twin UI")
st.caption("Connected pipeline: Sensor Simulator -> AI Models -> Vehicle Twin -> Scenario Engine -> Dashboard")


@st.cache_data(ttl=1)
def get_telemetry(api_url: str, limit: int) -> Dict[str, Any]:
    response = requests.get(f"{api_url}/telemetry", params={"limit": limit, "generate": True}, timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=2)
def get_twin_state(api_url: str) -> Dict[str, Any]:
    response = requests.get(f"{api_url}/twin/state", timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=2)
def get_maintenance(api_url: str) -> Dict[str, Any]:
    response = requests.get(f"{api_url}/predict/maintenance", timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=2)
def get_fuel(api_url: str) -> Dict[str, Any]:
    response = requests.get(f"{api_url}/predict/fuel", timeout=10)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=2)
def get_anomalies(api_url: str) -> Dict[str, Any]:
    response = requests.get(f"{api_url}/anomalies", params={"limit": 20}, timeout=10)
    response.raise_for_status()
    return response.json()


def simulate_drive(api_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    response = requests.post(f"{api_url}/simulate", json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


def ingest_frame(api_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    response = requests.post(f"{api_url}/telemetry", json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


try:
    telemetry_payload = get_telemetry(API_URL, WINDOW)
    twin = get_twin_state(API_URL)
    maintenance = get_maintenance(API_URL)
    fuel = get_fuel(API_URL)
    anomalies = get_anomalies(API_URL)
except Exception as exc:
    st.error(f"Cannot reach API at {API_URL}: {exc}")
    st.stop()

items = telemetry_payload.get("items", [])
if not items:
    st.warning("No telemetry data available yet.")
    st.stop()

df = pd.DataFrame(items)
df["timestamp"] = pd.to_datetime(df["timestamp"])
for col, default in [
    ("failure_probability", 0.0),
    ("fuel_efficiency_predicted", 0.0),
    ("driving_behavior_predicted", "normal"),
    ("health_index_torch", 0.0),
    ("throttle_position", 0.0),
    ("brake_pressure", 0.0),
]:
    if col not in df.columns:
        df[col] = default
latest = df.iloc[-1]
latest_gps = latest.get("gps_coordinates", [37.7749, -122.4194])
if not isinstance(latest_gps, (list, tuple)) or len(latest_gps) != 2:
    latest_gps = [37.7749, -122.4194]

metric_cols = st.columns(6)
metric_cols[0].metric("Engine Health", f"{twin['engine_health']:.1f}%")
metric_cols[1].metric("Battery Health", f"{twin['battery_health']:.1f}%")
metric_cols[2].metric("Failure Risk", f"{maintenance['failure_probability']:.2%}")
metric_cols[3].metric("Fuel Prediction", f"{fuel['predicted_kmpl']:.2f} km/l")
metric_cols[4].metric("Behavior", str(twin["driving_behavior"]).title())
metric_cols[5].metric("Torch Health Index", f"{float(latest.get('health_index_torch', 0.0)):.3f}")

tabs = st.tabs(["Twin Overview", "Telemetry + AI", "Scenario Simulation", "Ingest External Data", "Anomalies"])

with tabs[0]:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Vehicle Health and Efficiency")
        health_df = pd.DataFrame(
            [
                {"metric": "engine_health", "value": twin["engine_health"]},
                {"metric": "battery_health", "value": twin["battery_health"]},
                {"metric": "fuel_efficiency", "value": twin["fuel_efficiency"]},
            ]
        )
        fig = px.bar(health_df, x="metric", y="value", color="metric", title="Digital Twin Metrics")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Component Status")
        st.json(twin.get("component_status", {}))
        st.subheader("Latest Frame")
        st.json(
            {
                "timestamp": str(latest["timestamp"]),
                "speed": float(latest["speed"]),
                "engine_rpm": float(latest["engine_rpm"]),
                "engine_temperature": float(latest["engine_temperature"]),
                "battery_voltage": float(latest["battery_voltage"]),
                "fuel_level": float(latest["fuel_level"]),
            }
        )

with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.line(df, x="timestamp", y="speed", title="Speed vs Time"), use_container_width=True)
        st.plotly_chart(
            px.line(df, x="timestamp", y="engine_temperature", title="Engine Temperature vs Time"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            px.line(df, x="timestamp", y="battery_voltage", title="Battery Voltage vs Time"),
            use_container_width=True,
        )
        st.plotly_chart(
            px.line(df, x="timestamp", y="failure_probability", title="Predicted Failure Probability"),
            use_container_width=True,
        )
    st.dataframe(
        df[
            [
                "timestamp",
                "speed",
                "engine_rpm",
                "engine_temperature",
                "battery_voltage",
                "fuel_efficiency_predicted",
                "driving_behavior_predicted",
                "health_index_torch",
            ]
        ].tail(25),
        use_container_width=True,
    )

with tabs[2]:
    st.subheader("What-if Drive Simulation")
    with st.form("scenario_form"):
        c1, c2, c3 = st.columns(3)
        speed = c1.slider("Speed (km/h)", 0, 180, 90)
        duration_hours = c2.slider("Duration (hours)", 0.5, 8.0, 2.0, 0.5)
        throttle = c3.slider("Throttle (%)", 0, 100, 50)
        brake_pressure = c1.slider("Brake pressure (%)", 0, 100, 10)
        rpm = c2.slider("RPM (optional override)", 700, 7000, 2800)
        temp = c3.slider("Engine temperature (C)", 60, 140, int(float(latest["engine_temperature"])))
        submitted = st.form_submit_button("Run Simulation")

    if submitted:
        try:
            result = simulate_drive(
                API_URL,
                {
                    "speed": speed,
                    "duration_hours": duration_hours,
                    "throttle": throttle,
                    "brake_pressure": brake_pressure,
                    "rpm": rpm,
                    "engine_temperature": temp,
                },
            )
            st.success("Simulation complete")
            st.json(result)
        except Exception as exc:
            st.error(f"Simulation failed: {exc}")

with tabs[3]:
    st.subheader("External Telemetry Ingestion")
    st.caption("Push custom telemetry into the backend and update all connected components.")
    with st.form("ingest_form"):
        c1, c2, c3 = st.columns(3)
        in_speed = c1.number_input("Speed", min_value=0.0, max_value=250.0, value=float(latest["speed"]))
        in_rpm = c2.number_input("RPM", min_value=500.0, max_value=9000.0, value=float(latest["engine_rpm"]))
        in_temp = c3.number_input(
            "Engine temperature",
            min_value=50.0,
            max_value=200.0,
            value=float(latest["engine_temperature"]),
        )
        in_voltage = c1.number_input(
            "Battery voltage",
            min_value=8.0,
            max_value=16.0,
            value=float(latest["battery_voltage"]),
        )
        in_fuel = c2.number_input("Fuel level", min_value=0.0, max_value=100.0, value=float(latest["fuel_level"]))
        in_throttle = c3.number_input("Throttle", min_value=0.0, max_value=100.0, value=float(latest["throttle_position"]))
        in_brake = c1.number_input("Brake pressure", min_value=0.0, max_value=100.0, value=float(latest["brake_pressure"]))
        in_lat = c2.number_input("Latitude", value=float(latest_gps[0]), format="%.6f")
        in_lon = c3.number_input("Longitude", value=float(latest_gps[1]), format="%.6f")
        ingest_submitted = st.form_submit_button("Ingest Telemetry")

    if ingest_submitted:
        try:
            payload = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "speed": in_speed,
                "engine_rpm": in_rpm,
                "engine_temperature": in_temp,
                "battery_voltage": in_voltage,
                "fuel_level": in_fuel,
                "throttle_position": in_throttle,
                "brake_pressure": in_brake,
                "gps_coordinates": [in_lat, in_lon],
            }
            result = ingest_frame(API_URL, payload)
            st.success("Telemetry ingested and twin updated.")
            st.json(result)
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

with tabs[4]:
    st.subheader("Anomaly Monitor")
    st.write(f"Detected events in buffer: {anomalies['count']}")
    if anomalies["count"] == 0:
        st.success("No anomalies detected")
    else:
        anomalies_df = pd.DataFrame(anomalies["items"])
        st.dataframe(anomalies_df, use_container_width=True)
        if "type" in anomalies_df.columns:
            st.plotly_chart(
                px.histogram(anomalies_df, x="type", color="severity", title="Anomaly Type Distribution"),
                use_container_width=True,
            )

if st.sidebar.button("Refresh now"):
    st.cache_data.clear()
    st.rerun()

if AUTO_REFRESH:
    time.sleep(REFRESH_SECONDS)
    st.cache_data.clear()
    st.rerun()
