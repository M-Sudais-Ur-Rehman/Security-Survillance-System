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
    inference_device: str = "auto"  # auto | cpu | cuda | cuda:0 | mps | dml (ONNX Runtime DirectML, AMD/Intel GPUs)
    process_fps: float = 10.0       # max analysed frames/s per camera (the model runs as fast as it can up to this)
    inference_slots: int = 1        # cameras analysed concurrently; 1 on CPU avoids thread thrashing, 2-4 on a GPU

    # Person detection + pose + tracking (YOLO11-pose). Exported weights also work:
    # yolo11s-pose.onnx, yolo11n-pose_openvino_model/ (fastest on Intel CPUs)  -> scripts/export_models.py
    pose_model: str = "yolo11n-pose.pt"
    pose_runtime: str = "auto"  # auto | torch | openvino | onnx  (auto = OpenVINO on CPU if installed)
    pose_imgsz: int = 640
    pose_conf: float = 0.25
    pose_half: bool = False  # FP16 on CUDA
    tracker: str = "botsort"  # botsort (camera-motion compensation + re-ID) | bytetrack (fastest)

    # Face recognition (see app/ml/face.py)
    face_backend: str = "auto"   # auto | arcface | sface
    face_pack: str = "auto"      # auto | buffalo_l | buffalo_s
    face_det_size: int = 640
    face_match_threshold: float = 0.0  # cosine similarity; 0 = backend default (ArcFace 0.38-0.40, SFace 0.363)
    face_min_px: int = 36          # smallest face side (pixels) allowed for matching
    face_min_sharpness: float = 35.0
    face_max_yaw: float = 45.0     # degrees
    face_min_score: float = 0.6
    face_every_n: int = 1          # run the face detector every N analysed frames

    # Cross-camera re-identification (app/ml/reid.py)
    reid_enabled: bool = True
    reid_face_threshold: float = 0.45   # track-averaged ArcFace similarity to link two sightings
    reid_body_threshold: float = 0.70   # only used if models/reid.onnx (person re-ID network) exists
    reid_window_minutes: float = 30.0

    # Camera ingest
    tamper_detection: bool = True      # covered / defocused / moved camera alerts
    low_light_enhance: bool = True
    auto_torch: bool = True            # ask phones to switch their flashlight on in the dark
    low_light_threshold: float = 70.0  # mean luma below which detector input is enhanced
    live_fps: float = 15.0             # max frames/s pushed to dashboards per camera
    phone_max_fps: float = 15.0
    phone_max_width: int = 960
    stream_grace_seconds: float = 30.0  # keep a camera's tracker/recording alive this long after a disconnect
    capture_max_width: int = 1280       # USB/RTSP frames are downscaled to this width
    public_host: str = ""               # host[:port] phones should use; empty = auto-detect LAN IP
    server_port: int = 8000
    server_scheme: str = "https"

    # Event-clip recording
    record_fps: float = 10.0  # constant output frame rate of MP4 clips (variable input is retimed)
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
