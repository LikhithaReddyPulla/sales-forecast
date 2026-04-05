"""
Multi-Store Sales Forecasting API
FastAPI + XGBoost + Prophet + ARIMA + Ensemble
"""
from contextlib import asynccontextmanager
import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.config   import get_settings
from app.database import create_tables
from app.models   import Dataset, ForecastJob          # register models
from app.routers  import datasets, forecasts, analytics

settings = get_settings()
log      = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("startup", env=settings.app_env)
    create_tables()
    log.info("tables_ready")
    yield
    log.info("shutdown")


app = FastAPI(
    title       = "Sales Forecast API",
    description = "Multi-Store Sales Forecasting — XGBoost, Prophet, ARIMA, Ensemble",
    version     = "1.0.0",
    docs_url    = "/api/docs",
    redoc_url   = "/api/redoc",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = settings.allowed_origins + ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

app.include_router(datasets.router)
app.include_router(forecasts.router)
app.include_router(analytics.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "1.0.0", "app": "Sales Forecast API"}


@app.get("/")
def root():
    return {"message": "Sales Forecast API", "docs": "/api/docs"}
