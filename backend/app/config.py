"""Application settings, loaded from the project-root .env file."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]  # D:\Capstone Project


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    app_name: str = "SOLARGUARD"
    api_prefix: str = "/api/v1"

    database_url: str
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    storage_dir: Path = ROOT_DIR / "backend" / "storage"
    weights_dir: Path = ROOT_DIR / "ml" / "weights"
    ml_config_dir: Path = ROOT_DIR / "ml" / "configs"
    max_upload_mb: int = 25

    cors_origins: list[str] = ["http://localhost:5173"]


settings = Settings()
