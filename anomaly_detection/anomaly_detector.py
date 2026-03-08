"""Anomaly detection for vehicle telemetry patterns."""

from __future__ import annotations

import logging
from collections import deque
from statistics import mean, pstdev
from typing import Any, Deque, Dict, List

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """Rule + statistical anomaly detector for streaming telemetry."""

    def __init__(self, window_size: int = 60) -> None:
        self.window_size = window_size
        self._speed_window: Deque[float] = deque(maxlen=window_size)
        self._temp_window: Deque[float] = deque(maxlen=window_size)
        self._voltage_window: Deque[float] = deque(maxlen=window_size)

    def evaluate(self, telemetry: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return anomaly events found in the current telemetry frame."""
        speed = float(telemetry["speed"])
        temp = float(telemetry["engine_temperature"])
        voltage = float(telemetry["battery_voltage"])
        brake = float(telemetry["brake_pressure"])

        self._speed_window.append(speed)
        self._temp_window.append(temp)
        self._voltage_window.append(voltage)

        anomalies: List[Dict[str, Any]] = []

        if temp >= 112:
            anomalies.append({"type": "engine_overheating", "severity": "high", "value": temp})
        if voltage <= 11.7:
            anomalies.append({"type": "battery_voltage_drop", "severity": "high", "value": voltage})
        if brake >= 75 and speed >= 50:
            anomalies.append({"type": "sudden_braking", "severity": "medium", "value": brake})

        if self._is_outlier(temp, list(self._temp_window), z=2.8):
            anomalies.append({"type": "temperature_spike", "severity": "medium", "value": temp})
        if self._is_outlier(voltage, list(self._voltage_window), z=2.8):
            anomalies.append({"type": "voltage_instability", "severity": "medium", "value": voltage})
        if self._is_outlier(speed, list(self._speed_window), z=3.0):
            anomalies.append({"type": "speed_outlier", "severity": "low", "value": speed})

        if anomalies:
            logger.warning("Anomalies detected: %s", anomalies)
        return anomalies

    @staticmethod
    def _is_outlier(value: float, window: List[float], z: float) -> bool:
        if len(window) < 20:
            return False
        sigma = pstdev(window)
        if sigma < 1e-6:
            return False
        return abs((value - mean(window)) / sigma) > z
