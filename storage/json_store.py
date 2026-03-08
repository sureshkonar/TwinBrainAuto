"""Simple JSON-based persistence for telemetry and anomalies."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class JSONDataStore:
    """Persist recent data snapshots to local JSON files."""

    def __init__(self, telemetry_path: str = "data/telemetry_latest.json", anomalies_path: str = "data/anomalies_latest.json") -> None:
        self.telemetry_file = Path(telemetry_path)
        self.anomalies_file = Path(anomalies_path)
        self.telemetry_file.parent.mkdir(parents=True, exist_ok=True)
        self.anomalies_file.parent.mkdir(parents=True, exist_ok=True)

    def save_telemetry(self, payload: List[Dict[str, Any]]) -> None:
        self.telemetry_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def save_anomalies(self, payload: List[Dict[str, Any]]) -> None:
        self.anomalies_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_telemetry(self) -> List[Dict[str, Any]]:
        if not self.telemetry_file.exists():
            return []
        try:
            return json.loads(self.telemetry_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.exception("Failed to decode telemetry JSON; returning empty list")
            return []

    def load_anomalies(self) -> List[Dict[str, Any]]:
        if not self.anomalies_file.exists():
            return []
        try:
            return json.loads(self.anomalies_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.exception("Failed to decode anomalies JSON; returning empty list")
            return []
