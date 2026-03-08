"""Scenario simulation engine for future drive projections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from ai_models.fuel_model import FuelEfficiencyPredictor, FuelFeatures
from ai_models.maintenance_model import MaintenanceFeatures, MaintenancePredictor
from digital_twin.vehicle_twin import VehicleTwin


@dataclass(slots=True)
class ScenarioInput:
    speed: float
    duration_hours: float
    throttle: float = 45.0
    rpm: float | None = None
    brake_pressure: float = 10.0
    engine_temperature: float = 95.0


class ScenarioSimulationEngine:
    """Predict fuel usage, engine stress, and battery drain for what-if scenarios."""

    def __init__(
        self,
        maintenance_predictor: MaintenancePredictor,
        fuel_predictor: FuelEfficiencyPredictor,
    ) -> None:
        self.maintenance_predictor = maintenance_predictor
        self.fuel_predictor = fuel_predictor

    def simulate_drive(self, twin: VehicleTwin, scenario: ScenarioInput) -> Dict[str, float | str]:
        """Simulate a future drive and return projected outcomes."""
        rpm = scenario.rpm if scenario.rpm is not None else 800 + scenario.speed * 35 + scenario.throttle * 8

        predicted_kmpl = self.fuel_predictor.predict_kmpl(
            FuelFeatures(
                speed=scenario.speed,
                rpm=rpm,
                throttle=scenario.throttle,
                brake_pressure=scenario.brake_pressure,
                engine_temperature=scenario.engine_temperature,
            )
        )

        distance_km = scenario.speed * scenario.duration_hours
        fuel_consumption = distance_km / max(predicted_kmpl, 0.1)

        failure_probability = self.maintenance_predictor.predict_failure_probability(
            MaintenanceFeatures(
                engine_temperature=scenario.engine_temperature,
                rpm=rpm,
                throttle=scenario.throttle,
                speed=scenario.speed,
            )
        )

        engine_stress_index = min(
            100.0,
            max(0.0, (scenario.engine_temperature - 75) * 1.2 + (rpm / 7000) * 45 + scenario.throttle * 0.35),
        )

        battery_drain_pct = min(
            100.0,
            max(0.5, scenario.duration_hours * (scenario.throttle / 12 + scenario.speed / 80 + 1.5)),
        )

        projected_engine_health = max(0.0, twin.engine_health - (engine_stress_index / 300) * scenario.duration_hours)
        projected_battery_health = max(0.0, twin.battery_health - battery_drain_pct / 100)

        return {
            "distance_km": round(distance_km, 2),
            "predicted_kmpl": predicted_kmpl,
            "fuel_consumption_liters": round(fuel_consumption, 2),
            "engine_stress_index": round(engine_stress_index, 2),
            "battery_drain_pct": round(battery_drain_pct, 2),
            "failure_probability": round(failure_probability, 4),
            "projected_engine_health": round(projected_engine_health, 2),
            "projected_battery_health": round(projected_battery_health, 2),
            "status": "high_risk" if failure_probability > 0.7 else "stable",
        }
