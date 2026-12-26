"""VideoChat3-4B contextual analyzer for PPE violation incidents.

Role in the system
------------------
VideoChat3-4B (``MCG-NJU/VideoChat3-4B``) is used ONLY to add supplementary visual
context to an incident already confirmed by the dedicated employee tracker, PPE
detector and SOP engine. Its output never creates, removes, upgrades or
downgrades an alert and never changes the detector's confidence.

Backends
--------
``disabled`` (default)
    No inference is attempted. Status is ``unavailable`` with a clear explanation.
``http``
    Sends the incident clip to a remote GPU inference service (multipart form
    with ``file``, ``prompt``, ``model`` and ``context``). Non-2xx responses,
    timeouts and transport errors are reported as ``error``. A JSON payload with
    ``"status": "unavailable"`` is reported as ``unavailable`` (weights/service
    not ready). Response text may be in ``text``, ``analysis``, ``result``,
    ``output``, ``response``, ``choices[0].message.content`` or ``content``.
``local``
    Runs the pretrained model on this machine: the converted OpenVINO build when
    it is installed (``scripts/convert_videochat3.py``), otherwise the original
    checkpoint through ``transformers`` (needs CUDA or ~10 GB of free RAM).
    Missing dependencies / weights are reported as ``unavailable``; runtime
    inference failures are reported as ``error``.
``mock``
    Explicit test/demo placeholder that is clearly labelled ``mock``. It is
    never presented as real VideoChat3-4B inference.

Real inference statuses are therefore distinguishable at every layer:
``available`` (real output), ``unavailable`` (disabled / no endpoint / weights
or dependencies missing), ``error`` (inference failed) and ``mock`` (explicit
placeholder, not real inference).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from services.videochat3_openvino import fit_size, model_files_missing
from utils import utc_iso, utcnow

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "MCG-NJU/VideoChat3-4B"
MAX_ANALYSIS_CHARS = 1500
LOCAL_RUNNER = Callable[[str, str, int], str]

MOCK_ANALYSIS_TEXT = (
    "MOCK MODE - placeholder context only. This is NOT output from VideoChat3-4B "
    "and no model inference was performed."
)


class _BackendUnavailableError(RuntimeError):
    """Weights, dependencies, endpoint or service are not available."""


class _InferenceFailureError(RuntimeError):
    """The backend was available but inference failed."""


@dataclass
class VideoChatAnalysis:
    status: str  # available | unavailable | error | mock
    backend: str  # disabled | http | local | mock
    model_id: str
    verdict: str = "unavailable"  # supports | contradicts | unclear | unavailable | mock
    supports_incident: bool | None = None
    analysis: str | None = None
    raw_response: str | None = None
    error: str | None = None
    latency_ms: int | None = None
    analyzed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "backend": self.backend,
            "model_id": self.model_id,
            "verdict": self.verdict,
            "supports_incident": self.supports_incident,
            "analysis": self.analysis,
            "raw_response": self.raw_response,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "analyzed_at": self.analyzed_at,
        }


def _employee_label(context: dict[str, Any]) -> str:
    tracking_id = context.get("tracking_id", "unknown")
    if isinstance(tracking_id, int) or (isinstance(tracking_id, str) and tracking_id.isdigit()):
        return f"TRK-{int(tracking_id):04d} (tracking ID {tracking_id})"
    return str(context.get("employee_tracking_id") or f"tracking ID {tracking_id}")


# --------------------------------------------------------------------- prompt
def build_ppe_compliance_prompt(context: dict[str, Any]) -> str:
    """Build the strictly scoped supplementary PPE-compliance context prompt."""
    employee = _employee_label(context)
    item = context.get("missing_ppe_item") or "ppe"
    item_label = context.get("missing_ppe_item_label") or str(item).replace("_", " ")
    ppe_status = str(context.get("ppe_status") or "missing").lower()
    if ppe_status == "incorrectly_worn":
        issue = f"was flagged for wearing the {item_label} incorrectly"
    else:
        issue = f"was flagged because the {item_label} was not detected (missing PPE)"
    rule = context.get("sop_rule_violated") or context.get("sop_rule_code") or "the applicable PPE SOP rule"
    timestamp = context.get("timestamp_label") or "an unknown video time"
    zone = context.get("zone_name")
    zone_text = f" in zone '{zone}'" if zone and zone != "All employees" else ""
    confidence = context.get("detection_confidence")
    confidence_text = f" (detector confidence {float(confidence):.2f})" if confidence is not None else ""
    return (
        "You are assisting a workplace PPE compliance monitoring system. A dedicated employee tracker, "
        f"PPE detector and SOP rule engine have already confirmed an incident: employee {employee} "
        f"{issue}{zone_text} around video time {timestamp}{confidence_text}. "
        f"SOP rule: {rule}. The dedicated detector and SOP engine decision is authoritative; your role "
        "is ONLY to add supplementary visual context from the attached short incident clip.\n\n"
        "Watch the clip and reply in exactly this two-line format:\n"
        "Verdict: SUPPORTS | CONTRADICTS | UNCLEAR\n"
        f"Observation: <at most two sentences describing only what is visibly happening with this employee's {item_label}>\n\n"
        "Rules: use SUPPORTS if the clip visibly shows the PPE issue, CONTRADICTS if the clip clearly "
        "shows the employee wearing the item correctly, and UNCLEAR if the clip does not show enough "
        "to tell. Do not identify any person by face, name or biometric attribute, and do not invent "
        "details that are not visible."
    )


# --------------------------------------------------------------------- parsing
_VERDICT_RE = re.compile(r"verdict\s*[:\-]\s*(supports?|contradicts?|unclear)\b", re.IGNORECASE)
_OBSERVATION_RE = re.compile(r"observation\s*[:\-]\s*(.*)", re.IGNORECASE | re.DOTALL)
_TRAILING_VERDICT_RE = re.compile(r"\n\s*verdict\s*[:\-]", re.IGNORECASE)


def parse_videochat_response(text: str | None) -> tuple[str, bool | None, str | None]:
    """Parse ``(verdict, supports_incident, observation)`` from model text.

    Unknown or missing verdicts become ``"unclear"`` / ``None`` - the analyzer
    never claims support the model did not state.
    """
    if not text or not str(text).strip():
        return "unclear", None, None
    cleaned = str(text).replace("**", "").replace("__", "").strip()

    # Structured JSON replies are also accepted.
    if cleaned.startswith("{"):
        try:
            payload = json.loads(cleaned)
            if isinstance(payload, dict):
                raw_verdict = str(payload.get("verdict", "")).lower()
                verdict = (
                    "supports" if raw_verdict.startswith("support")
                    else "contradicts" if raw_verdict.startswith("contradict")
                    else "unclear"
                )
                supports = True if verdict == "supports" else False if verdict == "contradicts" else None
                observation = payload.get("observation") or payload.get("analysis")
                observation = str(observation).strip()[:MAX_ANALYSIS_CHARS] if observation else None
                return verdict, supports, observation
        except (ValueError, TypeError):
            pass

    verdict = "unclear"
    match = _VERDICT_RE.search(cleaned)
    if match:
        token = match.group(1).lower()
        if token.startswith("support"):
            verdict = "supports"
        elif token.startswith("contradict"):
            verdict = "contradicts"
        else:
            verdict = "unclear"
    supports = True if verdict == "supports" else False if verdict == "contradicts" else None

    observation_match = _OBSERVATION_RE.search(cleaned)
    if observation_match:
        observation = _TRAILING_VERDICT_RE.split(observation_match.group(1), maxsplit=1)[0].strip()
    else:
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        lines = [line for line in lines if not _VERDICT_RE.match(line)]
        observation = " ".join(lines).strip()
    if not observation:
        return verdict, supports, None
    return verdict, supports, observation[:MAX_ANALYSIS_CHARS]


def extract_text_from_http_response(payload: Any) -> str | None:
    """Extract generated text from common JSON response shapes."""
    if payload is None:
        return None
    if isinstance(payload, str):
        return payload.strip() or None
    if not isinstance(payload, dict):
        return None
    for key in ("text", "analysis", "result", "output", "response", "content"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
                if isinstance(content, list):
                    parts = [
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict) and part.get("type") in (None, "text")
                    ]
                    joined = "".join(parts).strip()
                    if joined:
                        return joined
            text_value = first.get("text")
            if isinstance(text_value, str) and text_value.strip():
                return text_value.strip()
    return None


def _short_error(exc: BaseException, limit: int = 500) -> str:
    message = f"{type(exc).__name__}: {exc}".strip()
    return message[:limit]


_UNAVAILABLE_MARKERS = (
    "no module named",
    "not installed",
    "localentrynotfound",
    "repository not found",
    "weights not found",
    "not found at",
    "does not exist",
    "gated",
    "401 client error",
    "403 client error",
    "429 client error",
    "offline",
    "connection error",
    "couldn't connect",
    "could not connect",
    "unable to load weights",
    "weights not available",
    "cuda is not available",
    "cuda unavailable",
    "torch not compiled with cuda",
    "no kernel image is available",
    "not compiled with cuda",
)


class VideoChat3Analyzer:
    """Contextual VideoChat3-4B analyzer that never raises to the caller."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        backend: str = "disabled",
        endpoint: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 900.0,
        max_new_tokens: int = 200,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        local_runner: LOCAL_RUNNER | None = None,
        model_dir: str | Path | None = None,
        device: str = "AUTO",
    ) -> None:
        backend = (backend or "disabled").strip().lower()
        if backend not in {"disabled", "http", "local", "mock"}:
            raise ValueError("VideoChat3 backend must be one of: disabled, http, local, mock")
        self.model_id = (model_id or DEFAULT_MODEL_ID).strip()
        self.backend = backend
        self.endpoint = endpoint.strip() if isinstance(endpoint, str) and endpoint.strip() else None
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.timeout_sec = float(timeout_sec)
        self.max_new_tokens = int(max_new_tokens)
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self._local_runner = local_runner
        self.model_dir = Path(model_dir) if model_dir else None
        self.device = device
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Any) -> "VideoChat3Analyzer":
        return cls(
            model_id=settings.videochat_model_id,
            backend=settings.videochat_backend,
            endpoint=settings.videochat_endpoint,
            api_key=settings.videochat_api_key,
            timeout_sec=settings.videochat_timeout_sec,
            max_new_tokens=settings.videochat_max_new_tokens,
            device_map=settings.videochat_device_map,
            torch_dtype=settings.videochat_torch_dtype,
            model_dir=settings.videochat_model_dir,
            device=settings.videochat_device,
        )

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    def backend_info(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model_id": self.model_id,
            "real_inference": self.backend in {"http", "local"},
            "mock": self.backend == "mock",
            "endpoint_configured": bool(self.endpoint) if self.backend == "http" else None,
            "local_model_loaded": self.is_model_loaded if self.backend == "local" else None,
            "local_runner_injected": self._local_runner is not None,
        }

    # ------------------------------------------------------------------ public
    def analyze_incident(self, clip_path: str | Path | None, context: dict[str, Any]) -> VideoChatAnalysis:
        """Analyze an incident clip and return supplementary context.

        Never raises: missing backend, missing clip, transport failures and model
        errors are mapped to ``unavailable``, ``error`` or ``mock``.
        """
        started = time.perf_counter()
        prompt = build_ppe_compliance_prompt(context)

        def _finish(result: VideoChatAnalysis) -> VideoChatAnalysis:
            if result.latency_ms is None:
                result.latency_ms = int((time.perf_counter() - started) * 1000)
            if result.analyzed_at is None:
                result.analyzed_at = utc_iso(utcnow())
            return result

        def _unavailable(message: str) -> VideoChatAnalysis:
            return _finish(
                VideoChatAnalysis(
                    status="unavailable", backend=self.backend, model_id=self.model_id,
                    verdict="unavailable", error=message,
                )
            )

        def _error(message: str) -> VideoChatAnalysis:
            return _finish(
                VideoChatAnalysis(
                    status="error", backend=self.backend, model_id=self.model_id,
                    verdict="unclear", error=message,
                )
            )

        if self.backend == "disabled":
            return _unavailable(
                "VideoChat3-4B analysis is disabled. Set PPE_VIDEOCHAT3_BACKEND=http "
                "(remote GPU service) or local to enable supplementary clip analysis."
            )

        if self.backend == "http" and not self.endpoint:
            return _unavailable(
                "VideoChat3-4B HTTP endpoint is not configured. Set PPE_VIDEOCHAT3_ENDPOINT "
                "to your remote GPU inference service URL."
            )

        if self.backend == "mock":
            return _finish(
                VideoChatAnalysis(
                    status="mock",
                    backend="mock",
                    model_id=self.model_id,
                    verdict="mock",
                    supports_incident=None,
                    analysis=MOCK_ANALYSIS_TEXT,
                    raw_response=None,
                )
            )

        if not clip_path or not Path(clip_path).exists() or Path(clip_path).stat().st_size == 0:
            return _error("Incident clip is not available for VideoChat3 analysis.")

        try:
            if self.backend == "local":
                raw_text = self._analyze_local(Path(clip_path), prompt)
            else:
                raw_text = self._analyze_http(Path(clip_path), prompt, context)
        except _BackendUnavailableError as exc:
            return _unavailable(str(exc)[:700])
        except _InferenceFailureError as exc:
            return _error(str(exc)[:700])
        except Exception as exc:  # defensive: analyzer must never raise to the pipeline
            logger.exception("Unexpected VideoChat3 analysis error")
            return _error(f"VideoChat3 analysis failed: {_short_error(exc)}")

        text = (raw_text or "").strip()
        if not text:
            return _error("VideoChat3 returned an empty response.")
        verdict, supports, observation = parse_videochat_response(text)
        return _finish(
            VideoChatAnalysis(
                status="available",
                backend=self.backend,
                model_id=self.model_id,
                verdict=verdict,
                supports_incident=supports,
                analysis=observation or text[:MAX_ANALYSIS_CHARS],
                raw_response=text[:4000],
            )
        )

    # ------------------------------------------------------------------- http
    def _analyze_http(self, clip_path: Path, prompt: str, context: dict[str, Any]) -> str:
        try:
            import httpx
        except Exception as exc:  # pragma: no cover - dependency missing
            raise _BackendUnavailableError(f"httpx is not installed: {exc}") from exc
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            with httpx.Client(timeout=self.timeout_sec, headers=headers) as client:
                with clip_path.open("rb") as clip_file:
                    files = {"file": (clip_path.name, clip_file, "video/mp4")}
                    data = {
                        "prompt": prompt,
                        "model": self.model_id,
                        "context": json.dumps(context, default=str)[:4000],
                    }
                    response = client.post(self.endpoint, files=files, data=data)  # type: ignore[arg-type]
        except Exception as exc:
            logger.warning("VideoChat3 remote GPU request failed: %s", exc)
            raise _InferenceFailureError(
                f"Remote GPU VideoChat3 inference request failed: {_short_error(exc)}"
            ) from exc

        payload: Any = None
        try:
            payload = response.json()
        except Exception:
            payload = None

        if response.status_code >= 400:
            marker = str(payload.get("status", "")).lower() if isinstance(payload, dict) else ""
            detail = ""
            if isinstance(payload, dict):
                detail = str(payload.get("error") or payload.get("detail") or payload.get("message") or "")
            detail = detail or (response.text or "")[:400]
            message = f"VideoChat3 remote service returned HTTP {response.status_code}: {detail}".strip()
            if marker in {"unavailable", "weights_unavailable", "not_ready"}:
                raise _BackendUnavailableError(message)
            raise _InferenceFailureError(message)

        if payload is None:
            raise _InferenceFailureError("VideoChat3 HTTP response was not valid JSON.")

        if isinstance(payload, dict):
            marker = str(payload.get("status", "")).lower()
            if marker in {"unavailable", "weights_unavailable", "not_ready"}:
                message = str(payload.get("error") or payload.get("message") or "Remote service reports model unavailable.")
                raise _BackendUnavailableError(message)
            if marker in {"error", "failed"} and not extract_text_from_http_response(payload):
                message = str(payload.get("error") or payload.get("message") or "Remote inference failed.")
                raise _InferenceFailureError(message)

        text = extract_text_from_http_response(payload)
        if not text:
            raise _InferenceFailureError("VideoChat3 HTTP response did not contain analysis text.")
        return text

    # ------------------------------------------------------------------ local
    def _analyze_local(self, clip_path: Path, prompt: str) -> str:
        if self._local_runner is not None:
            try:
                raw = self._local_runner(str(clip_path), prompt, self.max_new_tokens)
            except Exception as exc:
                raise self._map_local_error(exc) from exc
            if not isinstance(raw, str) or not raw.strip():
                raise _InferenceFailureError("VideoChat3 local runner returned an empty response.")
            return raw
        try:
            if self.model_dir is not None and not model_files_missing(self.model_dir):
                return self._run_openvino(clip_path, prompt)
            return self._run_local_model(clip_path, prompt)
        except Exception as exc:
            raise self._map_local_error(exc) from exc

    @staticmethod
    def _map_local_error(exc: BaseException) -> Exception:
        if isinstance(exc, (_BackendUnavailableError, _InferenceFailureError)):
            return exc
        if isinstance(exc, (ImportError, ModuleNotFoundError, FileNotFoundError)):
            return _BackendUnavailableError(f"VideoChat3-4B local backend unavailable: {_short_error(exc)}")
        message = str(exc)
        lowered = message.lower()
        if any(marker in lowered for marker in _UNAVAILABLE_MARKERS):
            return _BackendUnavailableError(f"VideoChat3-4B local weights/dependencies unavailable: {_short_error(exc)}")
        return _InferenceFailureError(f"VideoChat3-4B local inference failed: {_short_error(exc)}")

    def _run_openvino(self, clip_path: Path, prompt: str) -> str:
        """Clip analysis with the process-wide OpenVINO model shared with SOP analysis."""
        import cv2
        import numpy as np

        from services.hdr_video import sample_frames
        from services.sop_analysis import get_runtime

        frames = list(sample_frames(clip_path, fps=2.0))[:16]
        if not frames:
            raise _InferenceFailureError("No decodable frames in the incident clip.")
        runtime = get_runtime(self.model_dir, self.device)
        height, width = frames[0].image.shape[:2]
        size = fit_size(width, height, 260)
        images = np.stack([cv2.resize(f.image, size, interpolation=cv2.INTER_AREA) for f in frames])
        with runtime.session(images, [f.timestamp_sec for f in frames]) as video:
            return video.generate(prompt, max_new_tokens=self.max_new_tokens)

    def _load_local_model(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
            from transformers.utils.import_utils import is_flash_attn_2_available
        except Exception as exc:
            raise _BackendUnavailableError(f"transformers is required for the local backend: {exc}") from exc
        logger.info("Loading VideoChat3-4B model %s (this can take a while)", self.model_id)
        for stream in (sys.stdout, sys.stderr):
            # The model code prints emoji on import, which crashes cp1252 consoles.
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="replace")
        config = AutoConfig.from_pretrained(self.model_id, trust_remote_code=True)
        if not is_flash_attn_2_available():
            # The checkpoint hard-codes flash attention for its vision tower.
            config.vision_config.attn_impl = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            config=config,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        )
        model.eval()
        processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self._model = model
        self._processor = processor

    def _run_local_model(self, clip_path: Path, prompt: str) -> str:
        """Lazy local inference flow for VideoChat3-4B (Qwen-VL style processor)."""
        with self._lock:
            self._load_local_model()
            try:
                from qwen_vl_utils import process_vision_info
            except Exception as exc:
                raise _BackendUnavailableError(
                    "qwen-vl-utils is required for the local backend (pip install qwen-vl-utils): "
                    f"{exc}"
                ) from exc

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": str(clip_path)},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            model, processor = self._model, self._processor
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, videos, video_kwargs = process_vision_info(
                messages,
                image_patch_size=14,
                return_video_kwargs=True,
                return_video_metadata=True,
            )
            inputs = processor(
                text=text,
                images=images,
                videos=videos,
                do_resize=False,
                return_tensors="pt",
                **(video_kwargs or {}),
            )
            inputs = inputs.to(model.device)
            if hasattr(model, "dtype"):
                inputs = inputs.to(model.dtype)
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
            input_ids = inputs.input_ids
            generated_ids = [output[len(inp):] for inp, output in zip(input_ids, generated_ids)]
            tokenizer = getattr(processor, "tokenizer", processor)
            decoded = tokenizer.batch_decode(
                generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return decoded[0] if decoded else ""

    def unload(self) -> None:
        """Release a locally loaded model (useful for tests / low-memory hosts)."""
        with self._lock:
            self._model = None
            self._processor = None
