"""Automotive cockpit Streamlit dashboard for TwinBrainAuto."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="TwinBrainAuto Cockpit", layout="wide")

API_URL = st.sidebar.text_input("API URL", value="http://127.0.0.1:8000")
WINDOW = st.sidebar.slider("Telemetry window", min_value=30, max_value=600, value=180, step=30)
REFRESH_SECONDS = st.sidebar.slider("Refresh interval (seconds)", min_value=1, max_value=10, value=2)
AUTO_REFRESH = st.sidebar.checkbox("Auto refresh", value=True)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Rajdhani:wght@400;600;700&display=swap');

        .stApp {
            background: radial-gradient(circle at top right, #e8f1f7 0%, #f6f8fa 45%, #ffffff 100%);
            font-family: 'Rajdhani', sans-serif;
            color: #102a43;
        }
        .cockpit-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 2.1rem;
            letter-spacing: 0.07em;
            color: #102a43;
            margin-bottom: 0.1rem;
        }
        .cockpit-subtitle {
            color: #486581;
            font-size: 1.05rem;
            margin-bottom: 1rem;
        }
        .glass-card {
            background: linear-gradient(155deg, rgba(255,255,255,0.95), rgba(238,245,250,0.94));
            border: 1px solid rgba(16,42,67,0.12);
            border-radius: 14px;
            padding: 14px 16px;
            box-shadow: 0 8px 20px rgba(16,42,67,0.08);
            margin-bottom: 12px;
        }
        .status-chip {
            display: inline-block;
            padding: 4px 9px;
            border-radius: 999px;
            font-size: 0.9rem;
            font-weight: 700;
            margin-right: 6px;
            margin-bottom: 6px;
        }
        .ok { background: rgba(22, 163, 74, 0.12); color: #166534; }
        .warn { background: rgba(245, 158, 11, 0.16); color: #92400e; }
        .bad { background: rgba(220, 38, 38, 0.12); color: #991b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="cockpit-title">TwinBrainAuto Vehicle Cockpit</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="cockpit-subtitle">Digital Twin + Predictive AI + Scenario Simulation for Automotive Operations</div>',
    unsafe_allow_html=True,
)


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
    response = requests.get(f"{api_url}/anomalies", params={"limit": 30}, timeout=10)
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


def gauge(title: str, value: float, min_v: float, max_v: float, color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title},
            number={"font": {"size": 28}},
            gauge={
                "axis": {"range": [min_v, max_v]},
                "bar": {"color": color, "thickness": 0.35},
                "bgcolor": "#eef5fa",
                "borderwidth": 0,
            },
        )
    )
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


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

kpi = st.columns(6)
kpi[0].metric("Speed", f"{float(latest['speed']):.1f} km/h")
kpi[1].metric("RPM", f"{float(latest['engine_rpm']):.0f}")
kpi[2].metric("Fuel", f"{float(latest['fuel_level']):.1f}%")
kpi[3].metric("Engine Health", f"{float(twin['engine_health']):.1f}%")
kpi[4].metric("Battery Health", f"{float(twin['battery_health']):.1f}%")
kpi[5].metric("Failure Risk", f"{float(maintenance['failure_probability']):.1%}")

c1, c2, c3, c4 = st.columns(4)
c1.plotly_chart(gauge("Speed", float(latest["speed"]), 0, 180, "#0f766e"), use_container_width=True)
c2.plotly_chart(gauge("Engine RPM", float(latest["engine_rpm"]), 0, 7000, "#1d4ed8"), use_container_width=True)
c3.plotly_chart(
    gauge("Engine Temp (C)", float(latest["engine_temperature"]), 60, 140, "#b45309"),
    use_container_width=True,
)
c4.plotly_chart(gauge("Battery (V)", float(latest["battery_voltage"]), 10, 15, "#166534"), use_container_width=True)

left, right = st.columns([2, 1])
with left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Drive Dynamics")
    fig_speed = px.line(df, x="timestamp", y=["speed", "engine_rpm"], title="Speed & RPM Timeline")
    fig_speed.update_layout(legend_title_text="", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_speed, use_container_width=True)

    fig_eff = px.line(
        df,
        x="timestamp",
        y=["fuel_efficiency_predicted", "failure_probability"],
        title="Fuel Efficiency vs Failure Risk",
    )
    fig_eff.update_layout(legend_title_text="", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_eff, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Vehicle Status")
    behavior = str(twin.get("driving_behavior", "normal")).lower()
    behavior_class = "ok" if behavior == "eco" else "warn" if behavior == "normal" else "bad"
    st.markdown(
        f'<span class="status-chip {behavior_class}">Drive Mode: {behavior.title()}</span>',
        unsafe_allow_html=True,
    )

    recommendation = maintenance.get("maintenance_recommendation", "no_immediate_action")
    rec_class = "bad" if recommendation == "inspect_engine" else "ok"
    st.markdown(
        f'<span class="status-chip {rec_class}">Maintenance: {recommendation.replace("_", " ").title()}</span>',
        unsafe_allow_html=True,
    )
    st.write(" ")
    st.json(twin.get("component_status", {}))
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Trip Intelligence")
    avg_speed = float(df["speed"].tail(60).mean())
    harsh_events = int((df["brake_pressure"].tail(60) > 70).sum())
    eco_score = max(0.0, 100 - (float(df["throttle_position"].tail(60).mean()) * 0.8 + harsh_events * 6))
    st.write(
        {
            "avg_speed_last_60s": round(avg_speed, 2),
            "predicted_fuel_km_l": float(fuel["predicted_kmpl"]),
            "eco_score": round(eco_score, 1),
            "harsh_brake_events": harsh_events,
            "gps": [round(float(latest_gps[0]), 6), round(float(latest_gps[1]), 6)],
        }
    )
    st.markdown("</div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Scenario Lab", "Telemetry Ingestion", "Safety & Anomalies"])

with tab1:
    st.subheader("Scenario Lab")
    with st.form("scenario_form"):
        s1, s2, s3 = st.columns(3)
        speed = s1.slider("Speed (km/h)", 0, 180, 90)
        duration_hours = s2.slider("Duration (hours)", 0.5, 8.0, 2.0, 0.5)
        throttle = s3.slider("Throttle (%)", 0, 100, 50)
        brake_pressure = s1.slider("Brake pressure (%)", 0, 100, 10)
        rpm = s2.slider("RPM", 700, 7000, 2800)
        temp = s3.slider("Engine temperature (C)", 60, 140, int(float(latest["engine_temperature"])))
        submitted = st.form_submit_button("Simulate Drive")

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
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Distance", f"{result['distance_km']} km")
            r2.metric("Fuel Use", f"{result['fuel_consumption_liters']} L")
            r3.metric("Engine Stress", f"{result['engine_stress_index']}")
            r4.metric("Battery Drain", f"{result['battery_drain_pct']}%")
            st.json(result)
        except Exception as exc:
            st.error(f"Simulation failed: {exc}")

with tab2:
    st.subheader("External Telemetry Ingestion")
    with st.form("ingest_form"):
        i1, i2, i3 = st.columns(3)
        in_speed = i1.number_input("Speed", min_value=0.0, max_value=250.0, value=float(latest["speed"]))
        in_rpm = i2.number_input("RPM", min_value=500.0, max_value=9000.0, value=float(latest["engine_rpm"]))
        in_temp = i3.number_input("Engine temperature", min_value=50.0, max_value=200.0, value=float(latest["engine_temperature"]))
        in_voltage = i1.number_input("Battery voltage", min_value=8.0, max_value=16.0, value=float(latest["battery_voltage"]))
        in_fuel = i2.number_input("Fuel level", min_value=0.0, max_value=100.0, value=float(latest["fuel_level"]))
        in_throttle = i3.number_input("Throttle", min_value=0.0, max_value=100.0, value=float(latest["throttle_position"]))
        in_brake = i1.number_input("Brake pressure", min_value=0.0, max_value=100.0, value=float(latest["brake_pressure"]))
        in_lat = i2.number_input("Latitude", value=float(latest_gps[0]), format="%.6f")
        in_lon = i3.number_input("Longitude", value=float(latest_gps[1]), format="%.6f")
        ingest_submitted = st.form_submit_button("Push Frame to Twin")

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
            st.success("Frame ingested, AI predictions and digital twin updated.")
            st.json(result)
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

with tab3:
    st.subheader("Safety & Anomaly Console")
    st.write(f"Events in buffer: {anomalies['count']}")
    if anomalies["count"] == 0:
        st.success("No active anomalies")
    else:
        anomalies_df = pd.DataFrame(anomalies["items"])
        st.dataframe(anomalies_df, use_container_width=True)
        if {"type", "severity"}.issubset(anomalies_df.columns):
            st.plotly_chart(
                px.histogram(anomalies_df, x="type", color="severity", title="Anomaly Distribution"),
                use_container_width=True,
            )

if st.sidebar.button("Refresh now"):
    st.cache_data.clear()
    st.rerun()

if AUTO_REFRESH:
    time.sleep(REFRESH_SECONDS)
    st.cache_data.clear()
    st.rerun()
