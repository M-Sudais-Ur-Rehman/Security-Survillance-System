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
    pose_model: str = "yolo11n-pose.pt"  # or an exported dir, e.g. yolo11n-pose_openvino_model (scripts/export_pose.py)
    pose_imgsz: int = 640  # inference size; must match the export size for OpenVINO/ONNX models
    pose_device: str = "auto"  # auto (CUDA GPU if present, else CPU) | cpu | cuda:0 | mps
    pose_half: bool = True  # FP16 on CUDA (ignored on CPU)
    pose_conf: float = 0.4  # person confidence; 0.3 with m/l/x models helps keep people lying on the floor
    process_fps: float = 5.0
    face_match_threshold: float = 0.363  # SFace cosine similarity threshold

    # Learned action classifier + human-in-the-loop retraining (app/ml/learning/)
    action_labels: str = "standing,walking,running,sitting,lying,falling,hands_up,punching,kicking"
    interaction_labels: str = "no_interaction,talking,handshake,hug,pushing,fighting"
    action_model_archs: str = "gbm,stgcn"  # candidates trained on every retrain; the best on the holdout set wins
    action_device: str = "auto"  # where ST-GCN trains / runs: auto | cpu | cuda:0
    stgcn_epochs: int = 80
    action_hold_frames: int = 2  # a new action label must win this many frames in a row before it is shown
    action_event_min_conf: float = 0.5  # learned-model action events below this probability are not raised
    action_auto_retrain_after: int = 25  # retrain after this many new human-labelled samples (0 = off)
    action_retrain_hours: float = 0.0  # also retrain on a timer if there is new data (0 = off)
    action_min_improvement: float = 0.01  # holdout macro-F1 gain a new model needs to be promoted
    action_pseudo_label_conf: float = 0.0  # >0 (e.g. 0.95) saves very confident live predictions as low-weight samples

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
    def action_dataset_dir(self) -> Path:
        return self.data_dir / "action_dataset"

    @property
    def action_windows_dir(self) -> Path:
        return self.data_dir / "action_windows"

    @property
    def action_models_dir(self) -> Path:
        return self.models_dir / "actions"

    def labels_for(self, task: str) -> list[str]:
        raw = self.action_labels if task == "action" else self.interaction_labels
        return [a.strip() for a in raw.split(",") if a.strip()]


settings = Settings()
for d in (settings.data_dir, settings.recordings_dir, settings.snapshots_dir, settings.faces_dir, settings.models_dir,
          settings.action_dataset_dir, settings.action_windows_dir, settings.action_models_dir):
    d.mkdir(parents=True, exist_ok=True)
