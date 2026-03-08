"""Digital twin state management for a vehicle."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VehicleTwin:
    """Digital representation of a vehicle's health and behavior."""

    vehicle_id: str
    engine_health: float = 100.0
    battery_health: float = 100.0
    fuel_efficiency: float = 15.0
    driving_behavior: str = "normal"
    component_status: Dict[str, str] = field(
        default_factory=lambda: {
            "engine": "nominal",
            "battery": "nominal",
            "brakes": "nominal",
            "cooling_system": "nominal",
            "fuel_system": "nominal",
        }
    )
    last_updated: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    telemetry_history: List[Dict[str, Any]] = field(default_factory=list)

    def update(self, telemetry: Dict[str, Any]) -> None:
        """Update twin state from incoming telemetry."""
        self.telemetry_history.append(telemetry)
        self.telemetry_history = self.telemetry_history[-2000:]

        temp = float(telemetry["engine_temperature"])
        rpm = float(telemetry["engine_rpm"])
        speed = float(telemetry["speed"])
        throttle = float(telemetry["throttle_position"])
        brake = float(telemetry["brake_pressure"])
        voltage = float(telemetry["battery_voltage"])

        self.engine_health = max(0.0, min(100.0, self.engine_health - self._engine_wear(temp, rpm, throttle)))
        self.battery_health = max(0.0, min(100.0, self.battery_health - self._battery_wear(voltage, temp)))
        self.fuel_efficiency = max(4.0, min(30.0, self._estimate_efficiency(speed, throttle, brake, rpm)))

        if throttle > 75 and brake > 30:
            self.driving_behavior = "aggressive"
        elif throttle < 30 and brake < 10 and speed < 85:
            self.driving_behavior = "eco"
        else:
            self.driving_behavior = "normal"

        self.component_status["engine"] = "warning" if temp > 110 or self.engine_health < 60 else "nominal"
        self.component_status["battery"] = "warning" if voltage < 11.8 or self.battery_health < 65 else "nominal"
        self.component_status["brakes"] = "warning" if brake > 75 else "nominal"
        self.component_status["cooling_system"] = "warning" if temp > 112 else "nominal"
        self.component_status["fuel_system"] = "warning" if telemetry.get("fuel_level", 100) < 12 else "nominal"

        self.last_updated = datetime.now(timezone.utc).isoformat()
        logger.debug("Twin updated: vehicle_id=%s engine=%s battery=%s", self.vehicle_id, self.engine_health, self.battery_health)

    @staticmethod
    def _engine_wear(temp: float, rpm: float, throttle: float) -> float:
        heat_penalty = max(0.0, (temp - 95) * 0.003)
        rpm_penalty = max(0.0, (rpm - 3500) / 45000)
        load_penalty = max(0.0, (throttle - 70) / 8000)
        return heat_penalty + rpm_penalty + load_penalty + 0.0015

    @staticmethod
    def _battery_wear(voltage: float, temp: float) -> float:
        voltage_penalty = max(0.0, (12.2 - voltage) * 0.025)
        heat_penalty = max(0.0, (temp - 100) * 0.002)
        return voltage_penalty + heat_penalty + 0.0008

    @staticmethod
    def _estimate_efficiency(speed: float, throttle: float, brake: float, rpm: float) -> float:
        cruise_bonus = max(0.0, 1.5 - abs(speed - 65) * 0.03)
        load_penalty = throttle * 0.05 + brake * 0.02 + max(0.0, rpm - 2800) * 0.002
        return 17.5 + cruise_bonus - load_penalty / 4.0

    def state(self) -> Dict[str, Any]:
        """Return full digital twin state."""
        return {
            "vehicle_id": self.vehicle_id,
            "engine_health": round(self.engine_health, 2),
            "battery_health": round(self.battery_health, 2),
            "fuel_efficiency": round(self.fuel_efficiency, 2),
            "component_status": self.component_status,
            "driving_behavior": self.driving_behavior,
            "last_updated": self.last_updated,
        }
