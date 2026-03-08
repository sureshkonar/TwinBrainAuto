"""Vehicle telemetry sensor simulation module."""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Dict, Generator, Tuple

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TelemetryRecord:
    """Represents one vehicle telemetry frame."""

    timestamp: str
    speed: float
    engine_rpm: float
    engine_temperature: float
    battery_voltage: float
    fuel_level: float
    throttle_position: float
    brake_pressure: float
    gps_coordinates: Tuple[float, float]

    def to_dict(self) -> Dict[str, float | str | Tuple[float, float]]:
        """Serialize telemetry record to dictionary."""
        return asdict(self)


class VehicleSensorSimulator:
    """Simulates realistic vehicle telemetry at 1Hz."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._tick = 0
        self.speed = 0.0
        self.engine_rpm = 900.0
        self.engine_temperature = 70.0
        self.battery_voltage = 12.6
        self.fuel_level = 100.0
        self.throttle_position = 0.0
        self.brake_pressure = 0.0
        self.latitude = 37.7749
        self.longitude = -122.4194

    def _advance_speed(self) -> None:
        """Evolve speed with realistic acceleration/deceleration patterns."""
        traffic_wave = 8.0 * math.sin(self._tick / 18)
        acceleration = self._rng.uniform(-4.5, 5.5) + traffic_wave * 0.08
        if self.brake_pressure > 40:
            acceleration -= self._rng.uniform(1.0, 3.5)

        self.speed = max(0.0, min(150.0, self.speed + acceleration * 0.6))

    def _advance_controls(self) -> None:
        """Update throttle and brake based on speed trend."""
        if self._rng.random() < 0.08:
            self.brake_pressure = max(0.0, min(100.0, self._rng.gauss(35, 20)))
        else:
            self.brake_pressure = max(0.0, self.brake_pressure * 0.65)

        target_speed = 70 + 10 * math.sin(self._tick / 30)
        speed_error = target_speed - self.speed
        throttle = 35 + speed_error * 1.4 + self._rng.gauss(0, 7)
        if self.brake_pressure > 35:
            throttle *= 0.35
        self.throttle_position = max(0.0, min(100.0, throttle))

    def _advance_powertrain(self) -> None:
        """Update RPM, engine temperature, battery and fuel usage."""
        base_rpm = 750 + self.speed * 34
        load_rpm = self.throttle_position * 12
        self.engine_rpm = max(700.0, min(6500.0, base_rpm + load_rpm + self._rng.gauss(0, 80)))

        thermal_rise = (self.engine_rpm / 6500) * 2.4 + (self.throttle_position / 100) * 1.2
        thermal_cool = 1.4 if self.speed > 35 else 0.6
        self.engine_temperature = max(
            65.0,
            min(125.0, self.engine_temperature + thermal_rise - thermal_cool + self._rng.uniform(-0.2, 0.3)),
        )

        battery_load = 0.002 + (self.throttle_position / 1000)
        recharge = 0.003 if self.speed > 30 else 0.0007
        self.battery_voltage = max(
            11.2,
            min(14.4, self.battery_voltage - battery_load + recharge + self._rng.uniform(-0.03, 0.03)),
        )

        fuel_burn = 0.006 + (self.engine_rpm / 120000) + (self.throttle_position / 20000)
        self.fuel_level = max(0.0, self.fuel_level - fuel_burn)

    def _advance_gps(self) -> None:
        """Move GPS location according to simulated speed and heading."""
        heading = math.radians((self._tick * 3) % 360)
        km_per_sec = self.speed / 3600
        lat_delta = (km_per_sec / 111.0) * math.cos(heading)
        lon_delta = (km_per_sec / (111.0 * math.cos(math.radians(self.latitude)))) * math.sin(heading)
        self.latitude += lat_delta
        self.longitude += lon_delta

    def generate_frame(self) -> TelemetryRecord:
        """Generate one telemetry frame."""
        self._tick += 1
        self._advance_controls()
        self._advance_speed()
        self._advance_powertrain()
        self._advance_gps()

        record = TelemetryRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            speed=round(self.speed, 2),
            engine_rpm=round(self.engine_rpm, 2),
            engine_temperature=round(self.engine_temperature, 2),
            battery_voltage=round(self.battery_voltage, 2),
            fuel_level=round(self.fuel_level, 2),
            throttle_position=round(self.throttle_position, 2),
            brake_pressure=round(self.brake_pressure, 2),
            gps_coordinates=(round(self.latitude, 6), round(self.longitude, 6)),
        )
        logger.debug("Generated telemetry frame: %s", record)
        return record

    def stream(self) -> Generator[TelemetryRecord, None, None]:
        """Infinite telemetry stream generator."""
        while True:
            yield self.generate_frame()
