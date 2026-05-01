# Fraud Detection API

Real-time credit card fraud detection system built with an ensemble ML model served via a production-grade FastAPI service.

Built as a portfolio project targeting financial services engineering roles.

---

## Architecture

```
creditcard.csv → Ensemble Model → FastAPI → MySQL → Streamlit Dashboard
```

---

## ML Model

| Component | Details |
|---|---|
| Dataset | Kaggle Credit Card Fraud (284,807 transactions) |
| Class Imbalance | 577:1 (legitimate:fraud) |
| Model 1 | Isolation Forest (unsupervised anomaly detection) |
| Model 2 | XGBoost (supervised, scale_pos_weight=577) |
| Ensemble | Stacking via Logistic Regression meta-learner |

### Results (held-out test set)

| Metric | Score |
|---|---|
| PR-AUC | 0.83 |
| ROC-AUC | 0.97 |
| Fraud Recall | 0.83 |
| Fraud F1 | 0.86 |
| Fraud Precision | 0.89 |

> Accuracy is not reported — it is a misleading metric for imbalanced fraud datasets.

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML | scikit-learn, XGBoost |
| API | FastAPI, Pydantic v2, uvicorn |
| Database | MySQL 8, SQLAlchemy async, aiomysql |
| Infrastructure | Docker, Docker Compose |
| Dashboard | Streamlit |
| Language | Python 3.11 |

---

## Features

- `POST /api/v1/predict` — returns fraud probability in real time
- **Transaction velocity tracking** — 60-second sliding window detects rapid transactions
- **Hour of day feature** — flags unusual transaction timing
- **Async DB writes** — non-blocking MySQL logging via FastAPI BackgroundTasks
- **Stacking ensemble** — combines anomaly detection + supervised classification

---

## Quick Start

### Prerequisites
- Docker Desktop installed and running

### Run

```bash
git clone https://github.com/SagnikPratihar/fraud-detection.git
cd fraud-detection
docker compose up
```

API is live at `http://localhost:8000`
Swagger docs at `http://localhost:8000/docs`
Dashboard at `http://localhost:8501` (run separately — see below)

### Run Dashboard

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

### Run Simulation (populate dashboard with real data)

```bash
cd scripts
python simulate.py
```

---

## API Example

**Request:**
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"time": 406.0, "amount": 2.69, "v1": -2.31, "v2": 1.95, "v3": -1.60, "v4": 3.99, "v5": -0.52, "v6": -1.42, "v7": -2.53, "v8": 1.39, "v9": -2.77, "v10": -2.77, "v11": 3.20, "v12": -2.89, "v13": -0.59, "v14": -4.28, "v15": 0.38, "v16": -1.14, "v17": -2.83, "v18": -0.01, "v19": 0.41, "v20": 0.12, "v21": 0.51, "v22": -0.03, "v23": -0.46, "v24": 0.32, "v25": 0.04, "v26": 0.17, "v27": 0.26, "v28": -0.14}'
```

**Response:**
```json
{
  "is_fraud": true,
  "fraud_probability": 0.9846,
  "iso_score": 0.1714,
  "xgb_probability": 0.9999,
  "velocity_score": 0,
  "hour_of_day": 0
}
```

---

## Project Structure

```
fraud-detection/
├── app/
│   ├── api/          # FastAPI route handlers
│   ├── db/           # SQLAlchemy models and session
│   ├── models/       # ML predictor and artifacts
│   └── schemas/      # Pydantic v2 validation schemas
├── dashboard/        # Streamlit monitoring dashboard
├── notebooks/        # Model training notebook
├── scripts/          # Simulation and utility scripts
└── docker-compose.yml
```

---

## Key Design Decisions

**Why stacking ensemble?**
Isolation Forest detects novel anomalies unsupervised. XGBoost learns labeled fraud patterns. Stacking combines both signals — the meta-learner learns how much to trust each model.

**Why PR-AUC over accuracy?**
With 577:1 imbalance, a model predicting all transactions as legitimate achieves 99.8% accuracy but catches zero fraud. PR-AUC measures performance specifically on the minority fraud class.

**Why async DB writes?**
Logging to MySQL should not add latency to fraud predictions. BackgroundTasks ensures the API responds immediately while persistence happens in parallel.