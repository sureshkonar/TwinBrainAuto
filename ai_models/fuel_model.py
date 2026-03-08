"""Fuel efficiency prediction model."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FuelFeatures:
    speed: float
    rpm: float
    throttle: float
    brake_pressure: float
    engine_temperature: float


class FuelEfficiencyPredictor:
    """Regression model for km/l estimation."""

    def __init__(self, random_state: int = 42) -> None:
        self.model = RandomForestRegressor(
            n_estimators=160,
            max_depth=10,
            random_state=random_state,
            n_jobs=-1,
        )
        self._trained = False
        self.train()

    def _synthetic_dataset(self, n: int = 3000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        speed = rng.normal(65, 28, n).clip(0, 170)
        rpm = rng.normal(2800, 950, n).clip(700, 6800)
        throttle = rng.normal(45, 22, n).clip(0, 100)
        brake = rng.normal(20, 18, n).clip(0, 100)
        temp = rng.normal(95, 11, n).clip(70, 130)

        y = (
            22
            - np.abs(speed - 65) * 0.07
            - np.maximum(rpm - 2600, 0) * 0.0013
            - throttle * 0.045
            - brake * 0.03
            - np.maximum(temp - 102, 0) * 0.09
            + rng.normal(0, 0.8, n)
        ).clip(4, 28)

        x = np.column_stack([speed, rpm, throttle, brake, temp])
        return x, y

    def train(self) -> None:
        """Train fuel efficiency model using synthetic data."""
        x, y = self._synthetic_dataset()
        self.model.fit(x, y)
        self._trained = True
        logger.info("FuelEfficiencyPredictor trained with %d samples", len(y))

    def predict_kmpl(self, features: FuelFeatures) -> float:
        """Predict km/l for current driving conditions."""
        if not self._trained:
            raise RuntimeError("Fuel model is not trained")

        x = np.array(
            [[features.speed, features.rpm, features.throttle, features.brake_pressure, features.engine_temperature]],
            dtype=float,
        )
        prediction = float(self.model.predict(x)[0])
        return round(max(3.5, prediction), 2)
