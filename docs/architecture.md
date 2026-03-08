# TwinBrainAuto Architecture

```mermaid
flowchart LR
    A[Physical Vehicle] --> B[Sensor Simulator / Telemetry Input]
    B --> C[Digital Twin Engine]
    C --> D[AI Prediction Engine]
    D --> E[Anomaly Detection]
    D --> F[Scenario Simulation]
    C --> G[FastAPI Service]
    E --> G
    F --> G
    G --> H[Streamlit Dashboard]
```
