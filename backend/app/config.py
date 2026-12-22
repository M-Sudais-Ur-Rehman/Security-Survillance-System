"""Application settings, loaded from environment variables / backend/.env."""
import os
from pathlib import Path

# Ultralytics would pip-install the CPU "onnxruntime" wheel on export/inference, which shadows
# onnxruntime-directml / onnxruntime-gpu and silently moves pose inference to the CPU.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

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
    pose_runtime: str = "auto"  # auto | torch | openvino | onnx | dml | onnx-native  (auto = OpenVINO on CPU if installed)
    pose_device: str = ""       # overrides INFERENCE_DEVICE for the pose model: auto | cpu | cuda | rocm | directml | mps
    pose_imgsz: int = 640
    pose_conf: float = 0.25  # low-score boxes feed the tracker's second matching stage; action events have their own gate
    pose_half: bool = True   # FP16 on CUDA/ROCm (ignored elsewhere)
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
    keypoint_filter: bool = True      # One Euro smoothing + short gap filling of pose keypoints per track
    blur_gate: bool = True            # ignore a person's motion-blurred frames for action decisions
    blur_ratio: float = 0.35          # blurred = crop sharpness below this share of the track's usual sharpness
    auth_disabled: bool = False       # true = no login page (closed test network only: everyone is admin)
    debug_dump_dir: str = ""          # diagnostics: dump per-frame detections + some JPEGs here (empty = off)
    debug_dump_seconds: float = 180.0
    reid_enabled: bool = True
    reid_face_threshold: float = 0.45   # track-averaged ArcFace similarity to link two sightings
    reid_body_threshold: float = 0.70   # body re-ID similarity to link two sightings (body model installed)
    reid_body_recent_threshold: float = 0.45  # weaker body match accepted for people who left this camera recently
    reid_recent_seconds: float = 60.0
    reid_assign_delay_s: float = 3.0   # an unnamed new track gathers face/body evidence this long before a NEW number
    reid_face_reject: float = 0.10      # a body match is refused when the faces are this dissimilar
    upper_body_sitting: bool = True     # "sitting" from the upper body when the legs are hidden by a sofa or desk
    reid_window_minutes: float = 30.0   # live tracks bind to an identity seen within this window first
    # Persistent identities + duplicate detection (app/ml/reid.py, app/api/identities.py)
    identity_retention_days: float = 30.0        # identities are re-matched (by face) for this long
    identity_automerge_threshold: float = 0.60   # two ids whose face signatures agree this well are merged
    identity_duplicate_threshold: float = 0.45   # ... this well: flagged for review (LFW: 0.42 gave 3/6 wrong flags)
    identity_enroll_duplicate_threshold: float = 0.45  # enrolment refused (unless forced) above this similarity
    identity_overlap_m: float = 40.0             # cameras closer than this may see the same person at once
    identity_max_speed_mps: float = 8.0          # faster "travel" between two cameras = impossible_travel
    identity_flag_unknown_positions: bool = True # simultaneous sightings on cameras with no GPS position: low-severity event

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

    # Learned action classifier + human-in-the-loop retraining (app/ml/learning/)
    # Labels operators can record / pick when correcting events. Default: every class in
    # app/ml/learning/taxonomy.py. A comma list here restricts it (the old 9 + 6 labels still work).
    action_labels: str = ""
    interaction_labels: str = ""
    action_model_archs: str = "gbm,stgcn"  # candidates trained on every retrain; the best on the holdout set wins
    action_device: str = "auto"  # where ST-GCN trains / runs: auto | cpu | cuda:0
    stgcn_epochs: int = 80
    action_hold_frames: int = 2  # a new action label must win this many frames in a row before it is shown
    action_event_min_conf: float = 0.5  # learned-model action events below this probability are not raised
    # per-label overrides: classes the model over-predicts from everyday movement need more confidence
    action_event_min_conf_by_label: str = "medical_distress=0.75,hands_up=0.75"

    def event_min_conf(self, label: str) -> float:
        for item in self.action_event_min_conf_by_label.split(","):
            k, _, v = item.partition("=")
            if k.strip() == label and v.strip():
                return float(v)
        return self.action_event_min_conf
    action_auto_retrain_after: int = 25  # retrain after this many new human-labelled samples (0 = off)
    action_retrain_hours: float = 0.0  # also retrain on a timer if there is new data (0 = off)
    action_min_improvement: float = 0.01  # holdout macro-F1 gain a new model needs to be promoted
    action_min_accuracy: float = 0.90  # ...and its holdout accuracy must reach this (0 = no floor)
    action_pseudo_label_conf: float = 0.0  # >0 (e.g. 0.95) saves very confident live predictions as low-weight samples

    # Hardware for the wearable HAR ONNX model: auto (= CPU, it is tiny) | cpu | dml | rocm | cuda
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
        if not raw.strip():
            from .ml.learning.taxonomy import labels

            return labels(task)
        return [a.strip() for a in raw.split(",") if a.strip()]

    @property
    def imu_dataset_dir(self) -> Path:
        return self.data_dir / "imu_dataset"


settings = Settings()
for d in (settings.data_dir, settings.recordings_dir, settings.snapshots_dir, settings.faces_dir, settings.models_dir,
          settings.action_dataset_dir, settings.action_windows_dir, settings.action_models_dir,
          settings.imu_dataset_dir):
    d.mkdir(parents=True, exist_ok=True)
