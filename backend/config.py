"""Application settings for the AI-Based Employee PPE Compliance Monitoring System.

All runtime options can be overridden with environment variables using the
``PPE_`` prefix (for example ``PPE_VIDEOCHAT3_BACKEND=http``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = BACKEND_DIR / "models"
DEFAULT_EMPLOYEE_MODEL = "yolo11n-pose.pt"
DEFAULT_PPE_MODEL = "ppe_yolov8n.pt"
DEFAULT_VIDEOCHAT_DIR = "videochat3-4b-openvino"
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    return int(raw) if raw is not None else default


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name)
    return float(raw) if raw is not None else default


@dataclass
class Settings:
    # ---------------------------------------------------------------- storage
    data_dir: Path = field(default_factory=lambda: Path(_env_str("PPE_DATA_DIR", str(BACKEND_DIR / "data"))))
    models_dir: Path = field(default_factory=lambda: Path(_env_str("PPE_MODELS_DIR", str(DEFAULT_MODELS_DIR))))
    db_path: Path | None = None
    jobs_dir: Path | None = None

    # ------------------------------------------------- employee / pose detector
    employee_model: str | None = None
    employee_confidence: float = 0.35
    employee_iou: float = 0.50
    employee_imgsz: int = 640
    device: str | None = None  # None -> Ultralytics auto-select, e.g. "cpu" or "cuda:0"

    # ---------------------------------------------------------- PPE detector
    ppe_model: str | None = None
    ppe_confidence: float = 0.35
    ppe_iou: float = 0.45
    ppe_imgsz: int = 640

    # ----------------------------------------------------------- ByteTrack
    tracker_lost_buffer: int = 30
    tracker_activation_threshold: float = 0.5
    tracker_min_consecutive_frames: int = 2
    tracker_high_conf_threshold: float = 0.5
    tracker_iou_threshold: float = 0.1

    # ------------------------------------------------------------ processing
    frame_stride: int = 1
    max_upload_mb: int = 500

    # --------------------------------------- PPE assessment / quality gates
    # These conservative thresholds prevent claiming an item is missing when
    # the employee is too small, too dark/bright, clipped by the frame edge or
    # occluded (uncertain pose keypoints).
    min_frame_dimension: int = 360
    min_person_height_px: int = 80
    min_person_width_px: int = 24
    min_head_height_px: int = 18
    keypoint_confidence: float = 0.35
    dark_luma: float = 35.0
    bright_luma: float = 230.0
    min_contrast_std: float = 8.0
    glove_hand_tolerance_ratio: float = 0.16
    edge_margin_px: float = 2.0

    # ------------------------------------------ incident / compliance logic
    violation_confirm_frames: int = 3
    candidate_gap_sec: float = 0.8
    resolution_grace_sec: float = 1.5
    compliant_min_detected_ratio: float = 0.5

    # ------------------------------------------------------- VideoChat3-4B
    videochat_backend: str = "disabled"  # disabled | http | local | mock
    videochat_model_id: str = "MCG-NJU/VideoChat3-4B"
    videochat_endpoint: str | None = None
    videochat_api_key: str | None = None
    videochat_timeout_sec: float = 900.0
    videochat_max_new_tokens: int = 200
    videochat_device_map: str = "auto"
    videochat_torch_dtype: str = "auto"
    videochat_max_clip_sec: float = 6.0
    videochat_clip_lead_sec: float = 0.75
    videochat_clip_tail_sec: float = 0.75
    videochat_model_dir: Path | None = None  # converted OpenVINO build (scripts/convert_videochat3.py)
    videochat_device: str = "AUTO"  # AUTO (Intel GPU, else CPU) | CPU | GPU

    # ------------------------------------------------------ SOP video analysis
    sop_sample_fps: float = 1.6
    sop_segment_frames: int = 16
    sop_tokens_per_clip: int = 260  # image detail per 4-frame clip

    # ---------------------------------------------------------------- server
    cors_origins: list[str] = field(default_factory=list)
    frontend_dir: Path | None = None

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        self.models_dir = Path(self.models_dir).expanduser().resolve()
        if self.db_path is None:
            self.db_path = self.data_dir / "ppe_ai.db"
        else:
            self.db_path = Path(self.db_path).expanduser().resolve()
        if self.jobs_dir is None:
            self.jobs_dir = self.data_dir / "jobs"
        else:
            self.jobs_dir = Path(self.jobs_dir).expanduser().resolve()

        if not self.employee_model:
            self.employee_model = str(self.models_dir / DEFAULT_EMPLOYEE_MODEL)
        self.employee_model = str(Path(self.employee_model).expanduser())
        if not self.ppe_model:
            self.ppe_model = str(self.models_dir / DEFAULT_PPE_MODEL)
        self.ppe_model = str(Path(self.ppe_model).expanduser())

        if not self.cors_origins:
            self.cors_origins = ["*"]
        if self.frontend_dir is None:
            self.frontend_dir = Path(
                _env_str("PPE_FRONTEND_DIR", str(BACKEND_DIR.parent / "frontend" / "dist"))
            )
        self.frontend_dir = Path(self.frontend_dir).expanduser().resolve()

        self.videochat_model_dir = Path(self.videochat_model_dir or self.models_dir / DEFAULT_VIDEOCHAT_DIR).expanduser().resolve()
        self.videochat_backend = (self.videochat_backend or "disabled").strip().lower()
        if self.videochat_backend == "auto":
            self.videochat_backend = "local" if self.videochat_installed else "disabled"
        if self.videochat_backend not in {"disabled", "http", "local", "mock"}:
            raise ValueError("PPE_VIDEOCHAT3_BACKEND must be one of: auto, disabled, http, local, mock")
        self.frame_stride = max(1, int(self.frame_stride))
        self.videochat_max_clip_sec = max(1.0, float(self.videochat_max_clip_sec))
        self.violation_confirm_frames = max(1, int(self.violation_confirm_frames))
        self.keypoint_confidence = float(min(max(self.keypoint_confidence, 0.0), 1.0))

    # ---------------------------------------------------------------- helpers
    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    @property
    def sqlalchemy_url(self) -> str:
        return f"sqlite:///{self.db_path.as_posix()}"

    @property
    def videochat_installed(self) -> bool:
        """True when the converted VideoChat3 model is complete on disk."""
        from services.videochat3_openvino import model_files_missing

        return not model_files_missing(self.videochat_model_dir)

    @property
    def videochat_enabled(self) -> bool:
        return self.videochat_backend in {"local", "http", "mock"}

    @property
    def videochat_real_inference(self) -> bool:
        return self.videochat_backend in {"local", "http"}

    def weights_available(self) -> dict[str, bool]:
        return {
            "employee": Path(self.employee_model).is_file(),
            "ppe": Path(self.ppe_model).is_file(),
        }

    def public_meta(self) -> dict:
        weights = self.weights_available()
        return {
            "app_name": "AI-Based Employee PPE Compliance Monitoring System",
            "videochat": {
                "backend": self.videochat_backend,
                "model_id": self.videochat_model_id,
                "enabled": self.videochat_enabled,
                "real_inference": self.videochat_real_inference,
                "mock": self.videochat_backend == "mock",
                "sop_analysis_ready": self.videochat_installed,
                "http_configured": bool(self.videochat_endpoint) if self.videochat_backend == "http" else None,
            },
            "models": {
                "employee": {
                    "path": str(self.employee_model),
                    "available": bool(weights["employee"]),
                },
                "ppe": {
                    "path": str(self.ppe_model),
                    "available": bool(weights["ppe"]),
                },
            },
            "max_upload_mb": self.max_upload_mb,
            "frame_stride": self.frame_stride,
            "supported_video_extensions": list(SUPPORTED_VIDEO_EXTENSIONS),
            "ppe_items": ["mask", "gloves", "helmet", "goggles"],
            "violation_confirm_frames": self.violation_confirm_frames,
        }

    @classmethod
    def from_env(cls) -> "Settings":
        models_dir = Path(_env_str("PPE_MODELS_DIR", str(DEFAULT_MODELS_DIR)))
        data_dir = Path(_env_str("PPE_DATA_DIR", str(BACKEND_DIR / "data")))
        employee_model = _env_str("PPE_EMPLOYEE_MODEL", str(models_dir / DEFAULT_EMPLOYEE_MODEL))
        ppe_model = _env_str("PPE_PPE_MODEL", str(models_dir / DEFAULT_PPE_MODEL))
        device_raw = _env_str("PPE_DEVICE")
        origins_raw = _env_str("PPE_CORS_ORIGINS", "*") or "*"
        return cls(
            data_dir=data_dir,
            models_dir=models_dir,
            db_path=Path(_env_str("PPE_DB_PATH")) if _env_str("PPE_DB_PATH") else None,
            jobs_dir=Path(_env_str("PPE_JOBS_DIR")) if _env_str("PPE_JOBS_DIR") else None,
            employee_model=employee_model,
            employee_confidence=_env_float("PPE_EMPLOYEE_CONFIDENCE", 0.35),
            employee_iou=_env_float("PPE_EMPLOYEE_IOU", 0.50),
            employee_imgsz=_env_int("PPE_EMPLOYEE_IMGSZ", 640),
            device=None if device_raw in (None, "", "auto") else device_raw,
            ppe_model=ppe_model,
            ppe_confidence=_env_float("PPE_PPE_CONFIDENCE", 0.35),
            ppe_iou=_env_float("PPE_PPE_IOU", 0.45),
            ppe_imgsz=_env_int("PPE_PPE_IMGSZ", 640),
            tracker_lost_buffer=_env_int("PPE_TRACKER_LOST_BUFFER", 30),
            tracker_activation_threshold=_env_float("PPE_TRACKER_ACTIVATION_THRESHOLD", 0.5),
            tracker_min_consecutive_frames=_env_int("PPE_TRACKER_MIN_CONSECUTIVE_FRAMES", 2),
            tracker_high_conf_threshold=_env_float("PPE_TRACKER_HIGH_CONF", 0.5),
            tracker_iou_threshold=_env_float("PPE_TRACKER_IOU_THRESHOLD", 0.1),
            frame_stride=_env_int("PPE_FRAME_STRIDE", 1),
            max_upload_mb=_env_int("PPE_MAX_UPLOAD_MB", 500),
            min_frame_dimension=_env_int("PPE_MIN_FRAME_DIMENSION", 360),
            min_person_height_px=_env_int("PPE_MIN_PERSON_HEIGHT_PX", 80),
            min_person_width_px=_env_int("PPE_MIN_PERSON_WIDTH_PX", 24),
            min_head_height_px=_env_int("PPE_MIN_HEAD_HEIGHT_PX", 18),
            keypoint_confidence=_env_float("PPE_KEYPOINT_CONFIDENCE", 0.35),
            dark_luma=_env_float("PPE_DARK_LUMA", 35.0),
            bright_luma=_env_float("PPE_BRIGHT_LUMA", 230.0),
            min_contrast_std=_env_float("PPE_MIN_CONTRAST_STD", 8.0),
            glove_hand_tolerance_ratio=_env_float("PPE_GLOVE_HAND_TOLERANCE_RATIO", 0.16),
            edge_margin_px=_env_float("PPE_EDGE_MARGIN_PX", 2.0),
            violation_confirm_frames=_env_int("PPE_VIOLATION_CONFIRM_FRAMES", 3),
            candidate_gap_sec=_env_float("PPE_CANDIDATE_GAP_SEC", 0.8),
            resolution_grace_sec=_env_float("PPE_RESOLUTION_GRACE_SEC", 1.5),
            compliant_min_detected_ratio=_env_float("PPE_COMPLIANT_MIN_DETECTED_RATIO", 0.5),
            videochat_backend=_env_str("PPE_VIDEOCHAT3_BACKEND", "auto"),
            videochat_model_id=_env_str("PPE_VIDEOCHAT3_MODEL", "MCG-NJU/VideoChat3-4B"),
            videochat_endpoint=_env_str("PPE_VIDEOCHAT3_ENDPOINT"),
            videochat_api_key=_env_str("PPE_VIDEOCHAT3_API_KEY"),
            videochat_timeout_sec=_env_float("PPE_VIDEOCHAT3_TIMEOUT", 900.0),
            videochat_max_new_tokens=_env_int("PPE_VIDEOCHAT3_MAX_NEW_TOKENS", 200),
            videochat_device_map=_env_str("PPE_VIDEOCHAT3_DEVICE_MAP", "auto"),
            videochat_torch_dtype=_env_str("PPE_VIDEOCHAT3_DTYPE", "auto"),
            videochat_max_clip_sec=_env_float("PPE_VIDEOCHAT3_MAX_CLIP_SEC", 6.0),
            videochat_clip_lead_sec=_env_float("PPE_VIDEOCHAT3_CLIP_LEAD_SEC", 0.75),
            videochat_clip_tail_sec=_env_float("PPE_VIDEOCHAT3_CLIP_TAIL_SEC", 0.75),
            videochat_model_dir=Path(_env_str("PPE_VIDEOCHAT3_MODEL_DIR", str(models_dir / DEFAULT_VIDEOCHAT_DIR))),
            videochat_device=_env_str("PPE_VIDEOCHAT3_DEVICE", "AUTO"),
            sop_sample_fps=_env_float("PPE_SOP_SAMPLE_FPS", 1.6),
            sop_segment_frames=_env_int("PPE_SOP_SEGMENT_FRAMES", 16),
            sop_tokens_per_clip=_env_int("PPE_SOP_TOKENS_PER_CLIP", 260),
            cors_origins=[o.strip() for o in origins_raw.split(",") if o.strip()],
            frontend_dir=Path(_env_str("PPE_FRONTEND_DIR", str(BACKEND_DIR.parent / "frontend" / "dist"))),
        )
