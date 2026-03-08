"""Driving behavior classification model."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DrivingFeatures:
    speed: float
    throttle: float
    brake_pressure: float
    rpm: float


class DrivingBehaviorClassifier:
    """Classify driving style into eco/aggressive/normal."""

    labels = {0: "eco", 1: "normal", 2: "aggressive"}

    def __init__(self, random_state: int = 42) -> None:
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        self._trained = False
        self.train()

    def _synthetic_dataset(self, n: int = 3000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        speed = rng.normal(60, 24, n).clip(0, 170)
        throttle = rng.normal(45, 24, n).clip(0, 100)
        brake = rng.normal(20, 20, n).clip(0, 100)
        rpm = rng.normal(2700, 1000, n).clip(700, 7000)

        y = np.ones(n, dtype=int)
        eco_idx = (throttle < 35) & (brake < 15) & (rpm < 3000) & (speed < 90)
        aggressive_idx = (throttle > 70) | ((brake > 40) & (speed > 50)) | (rpm > 4200)
        y[eco_idx] = 0
        y[aggressive_idx] = 2

        x = np.column_stack([speed, throttle, brake, rpm])
        return x, y

    def train(self) -> None:
        """Train behavior classifier."""
        x, y = self._synthetic_dataset()
        self.model.fit(x, y)
        self._trained = True
        logger.info("DrivingBehaviorClassifier trained with %d samples", len(y))

    def predict(self, features: DrivingFeatures) -> str:
        """Classify a telemetry frame as eco, normal, or aggressive."""
        if not self._trained:
            raise RuntimeError("Behavior model is not trained")

        x = np.array([[features.speed, features.throttle, features.brake_pressure, features.rpm]], dtype=float)
        pred = int(self.model.predict(x)[0])
        return self.labels[pred]
