"""FastAPI server for TwinBrainAuto."""

from __future__ import annotations

import logging
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Deque, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ai_models.driving_behavior_model import DrivingBehaviorClassifier, DrivingFeatures
from ai_models.fuel_model import FuelEfficiencyPredictor, FuelFeatures
from ai_models.health_net import HealthScoreNet
from ai_models.maintenance_model import MaintenanceFeatures, MaintenancePredictor
from anomaly_detection.anomaly_detector import AnomalyDetector
from digital_twin.vehicle_twin import VehicleTwin
from sensor_simulator.sensor_stream import VehicleSensorSimulator
from simulation.scenario_engine import ScenarioInput, ScenarioSimulationEngine
from storage.json_store import JSONDataStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("twinbrainauto.api")


class TelemetryInput(BaseModel):
    speed: float = Field(ge=0, le=250)
    engine_rpm: float = Field(ge=500, le=9000)
    engine_temperature: float = Field(ge=50, le=200)
    battery_voltage: float = Field(ge=8, le=16)
    fuel_level: float = Field(ge=0, le=100)
    throttle_position: float = Field(ge=0, le=100)
    brake_pressure: float = Field(ge=0, le=100)
    gps_coordinates: tuple[float, float]
    timestamp: Optional[str] = None


class ScenarioRequest(BaseModel):
    speed: float = Field(ge=0, le=200)
    duration_hours: float = Field(gt=0, le=24)
    throttle: float = Field(default=45.0, ge=0, le=100)
    rpm: Optional[float] = Field(default=None, ge=700, le=7000)
    brake_pressure: float = Field(default=10.0, ge=0, le=100)
    engine_temperature: float = Field(default=95.0, ge=60, le=140)


class TwinBrainRuntime:
    """Holds app-wide singleton components."""

    def __init__(self) -> None:
        self.simulator = VehicleSensorSimulator(seed=7)
        self.twin = VehicleTwin(vehicle_id="TBA-001")
        self.maintenance_predictor = MaintenancePredictor()
        self.fuel_predictor = FuelEfficiencyPredictor()
        self.behavior_classifier = DrivingBehaviorClassifier()
        self.health_net = HealthScoreNet()
        self.anomaly_detector = AnomalyDetector(window_size=60)
        self.scenario_engine = ScenarioSimulationEngine(self.maintenance_predictor, self.fuel_predictor)
        self.telemetry_buffer: Deque[Dict[str, Any]] = deque(maxlen=600)
        self.anomaly_events: Deque[Dict[str, Any]] = deque(maxlen=300)
        self.store = JSONDataStore()
        self._restore_from_store()

    def _restore_from_store(self) -> None:
        for item in self.store.load_telemetry():
            self.telemetry_buffer.append(item)
        for item in self.store.load_anomalies():
            self.anomaly_events.append(item)

    def process_telemetry(self, telemetry: Dict[str, Any]) -> Dict[str, Any]:
        """Update twin and derived intelligence outputs."""
        behavior = self.behavior_classifier.predict(
            DrivingFeatures(
                speed=float(telemetry["speed"]),
                throttle=float(telemetry["throttle_position"]),
                brake_pressure=float(telemetry["brake_pressure"]),
                rpm=float(telemetry["engine_rpm"]),
            )
        )

        telemetry["driving_behavior_predicted"] = behavior
        failure_prob = self.maintenance_predictor.predict_failure_probability(
            MaintenanceFeatures(
                engine_temperature=float(telemetry["engine_temperature"]),
                rpm=float(telemetry["engine_rpm"]),
                throttle=float(telemetry["throttle_position"]),
                speed=float(telemetry["speed"]),
            )
        )
        fuel_pred = self.fuel_predictor.predict_kmpl(
            FuelFeatures(
                speed=float(telemetry["speed"]),
                rpm=float(telemetry["engine_rpm"]),
                throttle=float(telemetry["throttle_position"]),
                brake_pressure=float(telemetry["brake_pressure"]),
                engine_temperature=float(telemetry["engine_temperature"]),
            )
        )
        telemetry["failure_probability"] = failure_prob
        telemetry["fuel_efficiency_predicted"] = fuel_pred
        telemetry["health_index_torch"] = round(
            self.health_net.forward_score(
                speed=float(telemetry["speed"]),
                rpm=float(telemetry["engine_rpm"]),
                temp=float(telemetry["engine_temperature"]),
                voltage=float(telemetry["battery_voltage"]),
                throttle=float(telemetry["throttle_position"]),
            ),
            4,
        )

        anomalies = self.anomaly_detector.evaluate(telemetry)
        if anomalies:
            for event in anomalies:
                self.anomaly_events.append({**event, "timestamp": telemetry.get("timestamp")})

        self.twin.update(telemetry)
        self.twin.driving_behavior = behavior
        self.telemetry_buffer.append(telemetry)
        self.store.save_telemetry(list(self.telemetry_buffer))
        self.store.save_anomalies(list(self.anomaly_events))
        return telemetry


runtime = TwinBrainRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("TwinBrainAuto API starting")
    yield
    logger.info("TwinBrainAuto API shutting down")


app = FastAPI(title="TwinBrainAuto API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/telemetry")
def get_telemetry(limit: int = 20, generate: bool = True) -> Dict[str, Any]:
    """Return recent telemetry. Optionally generate a new frame."""
    if generate:
        frame = runtime.simulator.generate_frame().to_dict()
        runtime.process_telemetry(frame)

    if limit < 1 or limit > 600:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 600")

    recent = list(runtime.telemetry_buffer)[-limit:]
    return {"count": len(recent), "items": recent}


@app.post("/telemetry")
def ingest_telemetry(payload: TelemetryInput) -> Dict[str, Any]:
    """Ingest externally provided telemetry frame."""
    data = payload.model_dump()
    processed = runtime.process_telemetry(data)
    return {"status": "ingested", "telemetry": processed}


@app.get("/twin/state")
def twin_state() -> Dict[str, Any]:
    """Return current digital twin state."""
    return runtime.twin.state()


@app.get("/predict/maintenance")
def predict_maintenance() -> Dict[str, Any]:
    """Predict maintenance risk from latest telemetry."""
    if not runtime.telemetry_buffer:
        frame = runtime.simulator.generate_frame().to_dict()
        runtime.process_telemetry(frame)

    latest = runtime.telemetry_buffer[-1]
    probability = latest.get("failure_probability", 0.0)
    return {
        "failure_probability": probability,
        "maintenance_recommendation": "inspect_engine" if probability > 0.65 else "no_immediate_action",
    }


@app.get("/predict/fuel")
def predict_fuel() -> Dict[str, Any]:
    """Predict fuel efficiency from latest telemetry."""
    if not runtime.telemetry_buffer:
        frame = runtime.simulator.generate_frame().to_dict()
        runtime.process_telemetry(frame)

    latest = runtime.telemetry_buffer[-1]
    return {"predicted_kmpl": latest.get("fuel_efficiency_predicted", 0.0)}


@app.post("/simulate")
def simulate(request: ScenarioRequest) -> Dict[str, Any]:
    """Run what-if drive simulation."""
    scenario = ScenarioInput(**request.model_dump())
    return runtime.scenario_engine.simulate_drive(runtime.twin, scenario)


@app.get("/anomalies")
def anomalies(limit: int = 20) -> Dict[str, Any]:
    """Return recent anomaly events."""
    if limit < 1 or limit > 300:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 300")
    items = list(runtime.anomaly_events)[-limit:]
    return {"count": len(items), "items": items}
