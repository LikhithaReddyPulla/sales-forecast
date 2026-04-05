from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime


class ForecastRequest(BaseModel):
    dataset_id: int
    name: Optional[str] = None
    algorithm: str = "xgboost"
    store_ids: Optional[List[str]] = None
    product_ids: Optional[List[str]] = None
    horizon_days: int = 30
    freq: str = "D"
    hyperparams: Optional[Dict[str, Any]] = None


class ForecastJobOut(BaseModel):
    id: int
    dataset_id: int
    name: str
    algorithm: str
    store_ids: Optional[List[str]] = None
    product_ids: Optional[List[str]] = None
    horizon_days: int
    freq: str
    status: str
    metrics: Optional[Dict[str, Any]] = None
    results: Optional[Dict[str, Any]] = None
    feature_importance: Optional[List[Dict]] = None
    training_time_s: Optional[float] = None
    error_msg: Optional[str] = None
    created_at: datetime
    model_config = {"from_attributes": True, "protected_namespaces": ()}


class ForecastJobList(BaseModel):
    id: int
    name: str
    algorithm: str
    status: str
    horizon_days: int
    training_time_s: Optional[float] = None
    created_at: datetime
    model_config = {"from_attributes": True, "protected_namespaces": ()}
