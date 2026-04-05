# 📈 Multi-Store Sales Forecasting System

An end-to-end ML forecasting platform that ingests multi-store retail sales data, trains XGBoost / Prophet / ARIMA / Ensemble models, and serves interactive predictions through a FastAPI backend and Streamlit dashboard.

---

## 🏗️ Architecture

```
sales-forecast/
├── backend/                          ← FastAPI + ML pipeline
│   ├── app/
│   │   ├── main.py                   ← FastAPI app + CORS + lifespan
│   │   ├── config.py                 ← Pydantic settings
│   │   ├── database.py               ← SQLAlchemy + SQLite/PostgreSQL
│   │   ├── models/
│   │   │   └── sales_data.py         ← Dataset + ForecastJob ORM models
│   │   ├── schemas/
│   │   │   ├── dataset.py            ← Dataset request/response schemas
│   │   │   └── forecast.py           ← ForecastJob schemas
│   │   ├── routers/
│   │   │   ├── datasets.py           ← File upload + auto-detection
│   │   │   ├── forecasts.py          ← Job creation + background training
│   │   │   └── analytics.py          ← Overview KPIs
│   │   └── services/
│   │       ├── data_service.py       ← Load, detect columns, feature engineering
│   │       └── forecast_service.py   ← XGBoost, Prophet, ARIMA, SARIMA, Ensemble
│   ├── requirements.txt
│   └── Dockerfile
│
├── streamlit/                        ← Interactive dashboard
│   ├── app.py                        ← Main 5-page Streamlit app
│   ├── utils/
│   │   ├── api.py                    ← HTTP client for FastAPI
│   │   └── charts.py                 ← Plotly chart helpers
│   ├── requirements.txt
│   └── Dockerfile
│
├── docker-compose.yml                ← Backend + Streamlit
└── multi_store_sales_data.csv        ← Sample dataset (27,360 rows)
```

---

## ⚡ Quick Start — Local

### Step 1 — Backend
```bash
cd sales-forecast/backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
# API Docs → http://localhost:8000/api/docs
```

### Step 2 — Streamlit Dashboard
```bash
cd sales-forecast/streamlit
pip install -r requirements.txt
streamlit run app.py --server.port 8501
# Dashboard → http://localhost:8501
```

---

## 🐳 Docker (one command)
```bash
cd sales-forecast
docker-compose up --build
```

| Service | URL |
|---------|-----|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| API Docs | http://localhost:8000/api/docs |

---

## 🤖 ML Algorithms

### ⚡ XGBoost
- Gradient-boosted trees with rich calendar + lag features
- Features: day-of-week, month, quarter, year, is_weekend, is_monthend
- Lags: 1,2,3,7,14,21,28 days
- Rolling stats: mean/std/max/min over 7,14,21,28 windows
- EWM (exponential weighted mean) at span=7,28
- Recursive multi-step forecasting
- Feature importance via `feature_importances_`

### 🔮 Prophet (Meta)
- Additive decomposition: trend + weekly + yearly seasonality
- Multiplicative or additive seasonality mode
- 95% confidence intervals
- Decomposes trend, weekly, and yearly components

### 📉 ARIMA / 🌀 SARIMA
- Classical autoregressive model
- SARIMA supports seasonal period (7=weekly, 12=monthly, 52=annual)
- AIC/BIC reported for model quality
- Confidence intervals from statsmodels

### 🏆 Ensemble
- Weighted average of XGBoost + Prophet + ARIMA
- Auto-weights by inverse MAPE (better model → higher weight)
- Per-model breakdown visible in dashboard

---

## 📡 API Reference

### Datasets
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/datasets` | Upload CSV/Excel (multipart) |
| GET | `/api/datasets` | List all datasets |
| GET | `/api/datasets/{id}` | Dataset + stats + column map |
| DELETE | `/api/datasets/{id}` | Delete dataset |

### Forecasts
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/forecasts` | Launch forecast job (async) |
| GET | `/api/forecasts` | List all jobs |
| GET | `/api/forecasts/{id}` | Full results + metrics |
| GET | `/api/forecasts/{id}/status` | Poll training status |
| DELETE | `/api/forecasts/{id}` | Delete job |

### Analytics
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/analytics/overview` | KPIs + recent jobs |

---

## 📊 Sample Dataset

`multi_store_sales_data.csv` (included):
- **27,360 rows** (5 stores × 6 products × 912 days)
- **Date range:** 2022-01-01 → 2024-06-30
- **Features:** date, store_id, product, sales, units_sold, transactions, region
- **Built-in patterns:** weekly seasonality, holiday spikes (Nov/Dec), 12% annual growth trend

---

## 📈 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | KPI cards, recent jobs, workflow guide |
| 📁 Data Upload | Dropzone upload + dataset management + stats |
| 🤖 Train Forecast | Algorithm config, hyperparameters, training + polling |
| 📊 Forecast Results | Forecast chart, backtest, feature importance, multi-store, comparison |
| 📈 Analytics | Historical trend, decomposition, monthly/daily seasonality |

---

## 🔧 Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| MAE | Mean Absolute Error | Average prediction error magnitude |
| RMSE | Root Mean Square Error | Penalises large errors more |
| MAPE | Mean Absolute % Error | % accuracy (lower = better) |
| SMAPE | Symmetric MAPE | Symmetric version of MAPE |
| R² | Coefficient of determination | 1.0 = perfect fit |
