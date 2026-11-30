# maint-ops: End-to-End Predictive Maintenance & Data Drift MLOps Pipeline

`maint-ops` is an end-to-end local Machine Learning Operations (MLOps) project for industrial motor failure prediction and data drift monitoring. It covers synthetic telemetry generation, multi-model experiment tracking and model registry management with MLflow, column-level drift analysis with Evidently AI, real-time inference via FastAPI, and an operator dashboard built with Streamlit.

---

## Architecture Overview

```text
[scripts/generate_data.py]
       │
       ├──► data/train.csv ──────────► [src/train/train.py] ──► MLflow (mlflow.db)
       │                                  (LogReg, RF, XGB)          │
       │                                                             ▼
       │                                                Registered: MotorFailurePredictor
       │                                                             │
       │                                                             ▼
       │                                                   [src/serving/api.py]
       │                                                (FastAPI: /predict, /health)
       │                                                             ▲
       │                                                             │ (HTTP POST)
       └──► data/test_production.csv ──► [src/monitoring/drift_report.py] ──► [dashboard/app.py]
                                            └──► data/drift_report.html ────► (Streamlit UI)

Project  Structure:
maint-ops/
├── dashboard/
│   └── app.py                  # Streamlit UI (Inference + Embedded Drift Report)
├── data/
│   ├── train.csv               # Baseline motor sensor training data
│   ├── test_production.csv     # Shifted production sensor data
│   └── drift_report.html       # Generated Evidently data drift HTML report
├── scripts/
│   └── generate_data.py        # Synthetic motor sensor time-series generator
├── src/
│   ├── monitoring/
│   │   └── drift_report.py     # Wasserstein, PSI, and Evidently HTML report builder
│   ├── serving/
│   │   └── api.py              # FastAPI inference server loading from MLflow Registry
│   └── train/
│       └── train.py            # Model training, MLflow tracking, and model registration
├── .gitignore
├── mlflow.db                   # Local MLflow SQLite backend store
├── requirements.txt
└── README.md

Engineering Takeaways
Local SQLite Backend for MLflow: Modern MLflow versions restrict legacy file-store tracking by default; using a local SQLite database (sqlite:///.../mlflow.db) provides full experiment tracking and Model Registry versioning locally without external infrastructure.

Artifact Serialization & Trust: Logging tree-based scikit-learn models (RandomForestClassifier) with skops_trusted_types=["sklearn.tree._tree.Tree"] handles skops deserialization checks cleanly while keeping model signatures and input examples intact.

Drift Detection Without Labels: Comparing test_production.csv against train.csv with Wasserstein distance and PSI surfaces distribution shift in temperature_c and vibration_mm_s before ground-truth failure labels are available.

Ensemble Probability Behavior on Out-of-Distribution Inputs: Tree ensembles with depth caps and class-rebalancing weights can return near-zero probabilities on sparse or extreme feature combinations, highlighting the need for probability calibration and threshold tuning in production.