# TwinBrainAuto

TwinBrainAuto is an AI-powered Vehicle Digital Twin platform that creates and continuously updates a virtual replica of a vehicle from simulated or real telemetry.

It combines telemetry simulation, digital twin state modeling, machine learning predictions, anomaly detection, and scenario simulation through a FastAPI backend and Streamlit dashboard.

## Architecture

![TwinBrainAuto Architecture](docs/architecture.png)

Source diagram (editable): [`docs/architecture.md`](docs/architecture.md)

Core flow:

`Physical Vehicle -> Sensor Data -> AI Models -> Digital Twin -> Simulation -> Dashboard`

## Features

- 1Hz vehicle telemetry simulation (speed, rpm, temperature, voltage, fuel, throttle, brake, GPS)
- Real-time digital twin state updates (`VehicleTwin`)
- AI-powered:
  - Predictive maintenance (failure probability)
  - Driving behavior classification (`eco`, `normal`, `aggressive`)
  - Fuel efficiency prediction (km/l)
- Scenario simulation (`simulate_drive`) for projected fuel/engine/battery outcomes
- Streaming anomaly detection:
  - engine overheating
  - battery voltage drop
  - sudden braking
  - statistical outliers
- FastAPI endpoints for telemetry, twin state, predictions, and simulation
- Streamlit dashboard with health KPIs, live charts, predictions, anomalies, and what-if simulation
- JSON-based persistence for recent telemetry and anomalies

## Project Structure

```text
TwinBrainAuto/
  sensor_simulator/
    sensor_stream.py
  digital_twin/
    vehicle_twin.py
  ai_models/
    maintenance_model.py
    fuel_model.py
    driving_behavior_model.py
  simulation/
    scenario_engine.py
  anomaly_detection/
    anomaly_detector.py
  storage/
    json_store.py
  api/
    server.py
  dashboard/
    dashboard.py
  data/
    sample_vehicle_data.csv
  docs/
    architecture.png
    architecture.md
    demo_dashboard.png
  requirements.txt
  README.md
```

## Installation

1. Clone and enter project:

```bash
git clone <your-repo-url>
cd TwinBrainAuto
```

2. Create and activate virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the System

1. Start API server:

```bash
uvicorn api.server:app --reload --port 8000
```

2. Start dashboard in another terminal:

```bash
streamlit run dashboard/dashboard.py
```

3. Open dashboard:

- [http://localhost:8501](http://localhost:8501)

## API Endpoints

- `GET /telemetry` - fetch recent telemetry and optionally generate a new frame
- `POST /telemetry` - ingest external telemetry payload
- `GET /twin/state` - current digital twin state
- `GET /predict/maintenance` - latest maintenance risk
- `GET /predict/fuel` - latest fuel efficiency prediction
- `POST /simulate` - scenario simulation
- `GET /anomalies` - recent anomaly events
- `GET /health` - health check

### Example Requests

Generate/fetch telemetry:

```bash
curl "http://127.0.0.1:8000/telemetry?limit=5&generate=true"
```

Predict maintenance:

```bash
curl "http://127.0.0.1:8000/predict/maintenance"
```

Scenario simulation:

```bash
curl -X POST "http://127.0.0.1:8000/simulate" \
  -H "Content-Type: application/json" \
  -d '{
    "speed": 100,
    "duration_hours": 2,
    "throttle": 60,
    "brake_pressure": 8,
    "engine_temperature": 98
  }'
```

## Data

- Sample dataset: [`data/sample_vehicle_data.csv`](data/sample_vehicle_data.csv)
- Runtime snapshots:
  - `data/telemetry_latest.json`
  - `data/anomalies_latest.json`

## Dashboard Screenshot

![Dashboard Screenshot](docs/demo_dashboard.png)

## Code Quality Notes

- Type hints and docstrings across modules
- Modular architecture with isolated responsibilities
- Structured logging in API and models
- Input validation via Pydantic models
- Defensive error handling in API and persistence layer

## Future Improvements

- Multi-vehicle fleet simulation and independent twins
- Real-time ingestion adapters for CAN bus/OBD-II hardware
- Model retraining pipeline on real telemetry history
- SQLite + Redis caching for higher throughput
- Docker Compose deployment (API + dashboard + Redis)
- Kafka streaming for scalable event pipelines
- Timeline replay and subsystem graph visualization
