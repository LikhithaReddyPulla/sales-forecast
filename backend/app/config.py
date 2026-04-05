from pydantic_settings import BaseSettings
from pathlib import Path
from functools import lru_cache


class Settings(BaseSettings):
    app_env: str = "development"
    debug: bool = True
    database_url: str = "sqlite:///./sales_forecast.db"
    upload_dir: str = "./data"
    model_dir: str = "./saved_models"
    max_upload_mb: int = 100
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    model_config = {
        "env_file": ".env",
        "protected_namespaces": (),
    }

    @property
    def allowed_origins(self):
        return [o.strip() for o in self.cors_origins.split(",")]

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def model_path(self) -> Path:
        p = Path(self.model_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
