"""Predictive maintenance model for failure probability."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class MaintenanceFeatures:
    engine_temperature: float
    rpm: float
    throttle: float
    speed: float


class MaintenancePredictor:
    """Binary risk estimator returning failure probability."""

    def __init__(self, random_state: int = 42) -> None:
        self.model = LogisticRegression(random_state=random_state, max_iter=500)
        self.scaler = StandardScaler()
        self._trained = False
        self.train()

    def _synthetic_dataset(self, n: int = 2500, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        temp = rng.normal(96, 8, n).clip(70, 130)
        rpm = rng.normal(2900, 900, n).clip(700, 7000)
        throttle = rng.normal(45, 20, n).clip(0, 100)
        speed = rng.normal(62, 25, n).clip(0, 180)

        raw_score = (
            (temp - 95) * 0.06
            + (rpm - 3200) / 1000
            + (throttle - 55) * 0.04
            + np.maximum(speed - 100, 0) * 0.03
            + rng.normal(0, 0.7, n)
        )
        failure = (raw_score > 2.4).astype(int)
        x = np.column_stack([temp, rpm, throttle, speed])
        return x, failure

    def train(self) -> None:
        """Train model on synthetic historical telemetry."""
        x, y = self._synthetic_dataset()
        x_scaled = self.scaler.fit_transform(x)
        self.model.fit(x_scaled, y)
        self._trained = True
        logger.info("MaintenancePredictor trained with %d samples", len(y))

    def predict_failure_probability(self, features: MaintenanceFeatures) -> float:
        """Return probability of near-term failure in [0,1]."""
        if not self._trained:
            raise RuntimeError("Maintenance model is not trained")

        x = np.array(
            [[features.engine_temperature, features.rpm, features.throttle, features.speed]],
            dtype=float,
        )
        x_scaled = self.scaler.transform(x)
        probability = float(self.model.predict_proba(x_scaled)[0, 1])
        return round(probability, 4)
