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

    # Hardware for ONNX models: auto | cpu | dml (DirectML: AMD/Intel/NVIDIA on Windows) | rocm | cuda
    ml_device: str = "auto"

    # Wearable + GPS (see docs/SENSORS.md)
    gps_max_accuracy_m: float = 75.0
    gps_loiter_radius_m: float = 25.0
    gps_loiter_seconds: float = 300.0
    gps_speed_limit_mps: float = 0.0  # 0 disables speeding alerts
    gps_lost_seconds: float = 60.0
    fall_check_seconds: int = 30  # wearer can cancel a fall alarm ("I'm OK") within this time
    fusion_max_camera_distance_m: float = 80.0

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

    @property
    def imu_dataset_dir(self) -> Path:
        return self.data_dir / "imu_dataset"


settings = Settings()
for d in (settings.data_dir, settings.recordings_dir, settings.snapshots_dir, settings.faces_dir, settings.models_dir,
          settings.imu_dataset_dir):
    d.mkdir(parents=True, exist_ok=True)
