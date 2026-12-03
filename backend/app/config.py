"""Application settings, loaded from environment variables / backend/.env."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    secret_key: str = "dev-secret-change-me"
    access_token_minutes: int = 720
    database_url: str = "sqlite:///./data/surveillance.db"
    data_dir: Path = Path("./data")
    models_dir: Path = Path("./models")

    admin_username: str = "admin"
    admin_password: str = "admin123"

    ml_enabled: bool = True
    pose_model: str = "yolo11n-pose.pt"
    process_fps: float = 5.0
    face_match_threshold: float = 0.363  # SFace cosine similarity threshold

    # Event-clip recording
    clip_pre_seconds: float = 5.0
    clip_post_seconds: float = 10.0

    cors_origins: str = "https://localhost:5173,http://localhost:5173"

    @property
    def recordings_dir(self) -> Path:
        return self.data_dir / "recordings"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def faces_dir(self) -> Path:
        return self.data_dir / "faces"


settings = Settings()
for d in (settings.data_dir, settings.recordings_dir, settings.snapshots_dir, settings.faces_dir, settings.models_dir):
    d.mkdir(parents=True, exist_ok=True)
