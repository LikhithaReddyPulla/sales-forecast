from sqlalchemy import Column, Integer, String, Float, DateTime, Date, JSON, Text, Boolean, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base


class Dataset(Base):
    __tablename__ = "datasets"
    id           = Column(Integer, primary_key=True, index=True)
    name         = Column(String(255), nullable=False)
    filename     = Column(String(500), nullable=False)
    filepath     = Column(String(1000), nullable=False)
    file_size_kb = Column(Float, default=0)
    total_rows   = Column(Integer, default=0)
    stores       = Column(JSON)        # list of store IDs
    products     = Column(JSON)        # list of product IDs
    date_range   = Column(JSON)        # {start, end}
    column_map   = Column(JSON)        # {date, store, product, sales, ...}
    stats        = Column(JSON)
    status       = Column(String(30), default="uploaded")
    error_msg    = Column(Text)
    created_at   = Column(DateTime, server_default=func.now())
    forecasts    = relationship("ForecastJob", back_populates="dataset", cascade="all, delete-orphan")


class ForecastJob(Base):
    __tablename__ = "forecast_jobs"
    id              = Column(Integer, primary_key=True, index=True)
    dataset_id      = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    name            = Column(String(255), nullable=False)
    algorithm       = Column(String(60), nullable=False)
    # xgboost | prophet | arima | sarima | ensemble
    store_ids       = Column(JSON)      # [] = all stores
    product_ids     = Column(JSON)      # [] = all products
    horizon_days    = Column(Integer, default=30)
    freq            = Column(String(10), default="D")   # D/W/M
    hyperparams     = Column(JSON)
    status          = Column(String(30), default="pending")
    # pending → training → completed → failed
    results         = Column(JSON)      # per-store per-product forecasts
    metrics         = Column(JSON)      # MAE, RMSE, MAPE per store
    feature_importance = Column(JSON)
    training_time_s = Column(Float)
    error_msg       = Column(Text)
    created_at      = Column(DateTime, server_default=func.now())
    dataset         = relationship("Dataset", back_populates="forecasts")
