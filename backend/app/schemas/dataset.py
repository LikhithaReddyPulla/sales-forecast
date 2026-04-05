from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime


class DatasetOut(BaseModel):
    id: int
    name: str
    filename: str
    file_size_kb: float
    total_rows: int
    stores: Optional[List[str]] = None
    products: Optional[List[str]] = None
    date_range: Optional[Dict] = None
    column_map: Optional[Dict] = None
    stats: Optional[Dict[str, Any]] = None
    status: str
    created_at: datetime
    model_config = {"from_attributes": True}


class DatasetListItem(BaseModel):
    id: int
    name: str
    total_rows: int
    status: str
    created_at: datetime
    model_config = {"from_attributes": True}
