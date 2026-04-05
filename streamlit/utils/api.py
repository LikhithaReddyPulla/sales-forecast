"""API client for the FastAPI backend."""
import os
import requests
from typing import Optional, Dict, Any, List

API_BASE = os.getenv("API_URL", "http://localhost:8000")


def _get(path: str, **kwargs) -> Any:
    r = requests.get(f"{API_BASE}{path}", **kwargs, timeout=120)
    r.raise_for_status()
    return r.json()


def _post(path: str, **kwargs) -> Any:
    r = requests.post(f"{API_BASE}{path}", **kwargs, timeout=300)
    r.raise_for_status()
    return r.json()


def _delete(path: str) -> None:
    requests.delete(f"{API_BASE}{path}", timeout=30)


# ── Datasets ──────────────────────────────────────────────────────────────
def upload_dataset(file_bytes: bytes, filename: str, name: str = "") -> Dict:
    return _post("/api/datasets", files={"file": (filename, file_bytes)}, data={"name": name})


def list_datasets() -> List[Dict]:
    return _get("/api/datasets")


def get_dataset(did: int) -> Dict:
    return _get(f"/api/datasets/{did}")


def delete_dataset(did: int) -> None:
    _delete(f"/api/datasets/{did}")


# ── Forecasts ─────────────────────────────────────────────────────────────
def create_forecast(payload: Dict) -> Dict:
    return _post("/api/forecasts", json=payload)


def list_forecasts() -> List[Dict]:
    return _get("/api/forecasts")


def get_forecast(fid: int) -> Dict:
    return _get(f"/api/forecasts/{fid}")


def get_forecast_status(fid: int) -> Dict:
    return _get(f"/api/forecasts/{fid}/status")


def delete_forecast(fid: int) -> None:
    _delete(f"/api/forecasts/{fid}")


# ── Analytics ─────────────────────────────────────────────────────────────
def get_overview() -> Dict:
    return _get("/api/analytics/overview")


def health_check() -> bool:
    try:
        _get("/api/health")
        return True
    except Exception:
        return False
