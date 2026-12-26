"""Local VideoChat3-4B inference on Intel CPU / integrated GPU via OpenVINO.

Runs the official pretrained weights converted by ``scripts/convert_videochat3.py``.
Preprocessing, prompt layout and timestamps follow the model's own processor
(``processing_videochat3.py`` / ``video_processing_videochat3.py``).

A :class:`VideoSession` reads one video segment once and can then

* ``generate`` free text about it, and
* ``choose``: score many independent multiple-choice questions, each isolated
  from the others by the attention mask. The returned probabilities are the
  model's own next-token probabilities over the option letters.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

VIDEO_PAD, VISION_START, VISION_END = "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"
USER_PREFIX = "<|im_start|>user\n"
TURN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
MERGE_FRAMES = 4  # vision_config.temporal_merge_size
PATCH = 14
CELL = PATCH * 2  # patch_size * merge_size
MASKED = -65504.0
REQUIRED_FILES = ("vision.xml", "vision.bin", "language.xml", "language.bin", "embed_tokens.npy", "vision_pos.npz", "tokenizer.json", "config.json")


def model_files_missing(model_dir: str | Path) -> list[str]:
    root = Path(model_dir)
    return [name for name in REQUIRED_FILES if not (root / name).is_file()]


@dataclass
class Choice:
    probabilities: list[float]


def fit_size(width: int, height: int, tokens_per_clip: int) -> tuple[int, int]:
    """Largest (width, height) in whole 28 px cells within the token budget."""
    scale = math.sqrt(tokens_per_clip * CELL * CELL / float(width * height))
    cols = max(1, int(width * scale / CELL + 0.5))
    rows = max(1, int(height * scale / CELL + 0.5))
    while cols * rows > tokens_per_clip and max(cols, rows) > 1:
        if cols >= rows:
            cols -= 1
        else:
            rows -= 1
    return cols * CELL, rows * CELL


def frames_to_patches(frames: np.ndarray) -> np.ndarray:
    """(T, H, W, 3) RGB uint8 -> (T*h*w, 588) in the official patch order."""
    t, height, width, channels = frames.shape
    h, w = height // PATCH, width // PATCH
    x = (frames.astype(np.float32) / 255.0 - 0.5) / 0.5
    x = x.transpose(0, 3, 1, 2).reshape(t, channels, h // 2, 2, PATCH, w // 2, 2, PATCH)
    x = x.transpose(0, 2, 5, 3, 6, 1, 4, 7)
    return x.reshape(t * h * w, channels * PATCH * PATCH)


def merge_order(frames: int, h: int, w: int) -> np.ndarray:
    """Index order matching the official ``patch_merger`` reshape/permute."""
    index = np.arange(frames * h * w, dtype=np.int64)
    return index.reshape(frames, h // 2, 2, w // 2, 2).transpose(0, 1, 3, 2, 4).reshape(-1)


def vision_rope(frames: int, h: int, w: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    freqs = 1.0 / (10000.0 ** (np.arange(0, head_dim, 4, dtype=np.float32) / head_dim))
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    angle_x, angle_y = np.outer(xs.reshape(-1), freqs), np.outer(ys.reshape(-1), freqs)
    angle = np.stack([angle_x, angle_y], axis=-1).reshape(h * w, -1)
    angle = np.tile(angle, (frames, 1)).astype(np.float32)[None, None, :, :, None]
    return np.cos(angle), np.sin(angle)


class VideoChat3OpenVINO:
    """Thread-safe holder of the compiled model (one request at a time)."""

    def __init__(self, model_dir: str | Path, device: str = "AUTO", cache_dir: str | Path | None = None) -> None:
        import openvino as ov
        from tokenizers import Tokenizer

        root = Path(model_dir)
        missing = model_files_missing(root)
        if missing:
            raise FileNotFoundError(f"VideoChat3 OpenVINO model is incomplete in {root}: missing {', '.join(missing)}")
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.text, self.vision = config["text_config"], config["vision_config"]
        self.lock = threading.RLock()
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.embeddings = np.load(root / "embed_tokens.npy", mmap_mode="r")
        pos = np.load(root / "vision_pos.npz")
        self._pos_weight, self._pos_time = pos["weight"], pos["time_weight"]
        self._grids: dict[tuple[int, int, int], dict[str, np.ndarray]] = {}
        self.stop_ids = {self.token_id("<|im_end|>"), self.token_id("<|endoftext|>")}

        core = ov.Core()
        if device.upper() == "AUTO":
            device = "GPU" if any(d.startswith("GPU") for d in core.available_devices) else "CPU"
        options: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            options["CACHE_DIR"] = str(cache_dir)
        # An uncompressed cache is required to rewind to the video prefix (trim_cache).
        language_options = {**options, "KV_CACHE_PRECISION": "f16"}
        started = time.perf_counter()
        self.device = device
        self._vision = core.compile_model(str(root / "vision.xml"), device, options).create_infer_request()
        self._language = core.compile_model(str(root / "language.xml"), device, language_options).create_infer_request()
        logger.info("VideoChat3-4B loaded on %s in %.1fs", device, time.perf_counter() - started)
        head = self.text["head_dim"]
        self._inv_freq = 1.0 / (float(self.text["rope_theta"]) ** (np.arange(0, head, 2, dtype=np.float64) / head))

    # ---------------------------------------------------------------- tokens
    def token_id(self, token: str) -> int:
        value = self.tokenizer.token_to_id(token)
        if value is None:
            raise ValueError(f"Token {token!r} is not in the VideoChat3 vocabulary")
        return int(value)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    def embed(self, ids: Sequence[int]) -> np.ndarray:
        return np.asarray(self.embeddings[np.asarray(ids, dtype=np.int64)], dtype=np.float32)

    # ---------------------------------------------------------------- vision
    def _grid(self, frames: int, h: int, w: int) -> dict[str, np.ndarray]:
        key = (frames, h, w)
        if key not in self._grids:
            import torch
            import torch.nn.functional as F

            weight = torch.from_numpy(self._pos_weight)
            if (h, w) != tuple(weight.shape[:2]):
                weight = F.interpolate(weight.permute(2, 0, 1)[None], size=(h, w), mode="bicubic")[0].permute(1, 2, 0)
            pos = weight.reshape(1, h * w, -1).numpy()
            if frames > 1:
                pos = pos + self._pos_time[:frames]
            cos, sin = vision_rope(frames, h, w, self.vision["hidden_size"] // self.vision["num_attention_heads"])
            self._grids[key] = {
                "pos_emb": np.broadcast_to(pos, (frames, h * w, pos.shape[-1])).reshape(1, frames * h * w, -1).astype(np.float32),
                "rope_cos": cos,
                "rope_sin": sin,
                "merge_index": merge_order(frames, h, w),
                "frames": np.array([frames], dtype=np.int64),
            }
        return self._grids[key]

    def encode_clip(self, frames: np.ndarray) -> np.ndarray:
        """Encode up to four RGB frames into (tokens, hidden) embeddings."""
        t, height, width, _ = frames.shape
        if height % CELL or width % CELL or not 1 <= t <= MERGE_FRAMES:
            raise ValueError(f"Invalid clip shape {frames.shape}")
        with self.lock:
            inputs = {"patches": frames_to_patches(frames)[None], **self._grid(t, height // PATCH, width // PATCH)}
            return self._vision.infer(inputs)["embeds"][0].copy()

    # -------------------------------------------------------------- language
    def rope(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angle = np.outer(positions, self._inv_freq)
        angle = np.concatenate([angle, angle], axis=-1).astype(np.float32)[None, None]
        return np.cos(angle), np.sin(angle)

    def forward(self, embeds: np.ndarray, positions: np.ndarray, mask: np.ndarray, output_index: np.ndarray) -> np.ndarray:
        cos, sin = self.rope(positions)
        result = self._language.infer({
            "inputs_embeds": embeds[None], "rope_cos": cos, "rope_sin": sin,
            "attention_mask": mask[None, None].astype(np.float32),
            "beam_idx": np.zeros(1, dtype=np.int32), "output_index": np.asarray(output_index, dtype=np.int64),
        })
        return result["logits"][0].copy()

    def reset(self) -> None:
        self._language.reset_state()

    def trim_cache(self, length: int) -> None:
        import openvino as ov

        for state in self._language.query_state():
            data = state.state.data
            if data.shape[2] > length:
                state.state = ov.Tensor(np.ascontiguousarray(data[:, :, :length]))

    def session(self, frames: np.ndarray, timestamps: Sequence[float]) -> "VideoSession":
        return VideoSession(self, frames, timestamps)


class VideoSession:
    """One video segment held in the language model cache. Use as a context manager."""

    PREFILL_CHUNK = 1024

    def __init__(self, model: VideoChat3OpenVINO, frames: np.ndarray, timestamps: Sequence[float]) -> None:
        if len(frames) != len(timestamps) or len(frames) == 0:
            raise ValueError("frames and timestamps must have the same non-zero length")
        self.model = model
        self.frames = frames
        self.timestamps = [float(t) for t in timestamps]
        self.length = 0

    def __enter__(self) -> "VideoSession":
        self.model.lock.acquire()
        try:
            self._prefill()
        except BaseException:
            self.model.lock.release()
            raise
        return self

    def __exit__(self, *_exc: Any) -> None:
        try:
            self.model.reset()
        finally:
            self.model.lock.release()

    def _prefill(self) -> None:
        model = self.model
        parts = [model.embed(model.encode(USER_PREFIX))]
        for start in range(0, len(self.frames), MERGE_FRAMES):
            stamps = self.timestamps[start : start + MERGE_FRAMES]
            label = f"<{(stamps[0] + stamps[-1]) / 2:.1f} seconds>{VISION_START}"
            parts.append(model.embed(model.encode(label)))
            parts.append(model.encode_clip(self.frames[start : start + MERGE_FRAMES]))
            parts.append(model.embed(model.encode(VISION_END)))
        embeds = np.concatenate(parts, axis=0)
        model.reset()
        for start in range(0, len(embeds), self.PREFILL_CHUNK):
            self._append(embeds[start : start + self.PREFILL_CHUNK])
        self.prefix = self.length

    def _append(self, embeds: np.ndarray) -> np.ndarray:
        count, past = len(embeds), self.length
        mask = np.triu(np.full((count, past + count), MASKED, dtype=np.float32), k=past + 1)
        logits = self.model.forward(embeds, np.arange(past, past + count), mask, np.array([count - 1]))
        self.length += count
        return logits[0]

    def _rewind(self) -> None:
        if self.length != self.prefix:
            self.model.trim_cache(self.prefix)
            self.length = self.prefix

    def generate(self, question: str, max_new_tokens: int = 96) -> str:
        """Greedy decoding of an answer about the segment."""
        self._rewind()
        model = self.model
        logits = self._append(model.embed(model.encode(question + TURN_SUFFIX)))
        out: list[int] = []
        while len(out) < max_new_tokens:
            token = int(np.argmax(logits))
            if token in model.stop_ids:
                break
            out.append(token)
            logits = self._append(model.embed([token]))
        return model.decode(out).strip()

    def choose(self, questions: Sequence[tuple[str, int]], batch_tokens: int = 768) -> list[Choice]:
        """Score ``(question, option_count)`` items; options are lettered A, B, C..."""
        model = self.model
        letters = [model.encode(chr(ord("A") + i))[0] for i in range(12)]
        encoded = [model.encode(text + TURN_SUFFIX) for text, _count in questions]
        results: list[Choice] = []
        start = 0
        while start < len(encoded):
            end, total = start, 0
            while end < len(encoded) and (end == start or total + len(encoded[end]) <= batch_tokens):
                total += len(encoded[end])
                end += 1
            self._rewind()
            past = self.prefix
            mask = np.full((total, past + total), MASKED, dtype=np.float32)
            mask[:, :past] = 0.0
            positions, last, offset = [], [], 0
            for ids in encoded[start:end]:
                n = len(ids)
                block = np.triu(np.full((n, n), MASKED, dtype=np.float32), k=1)
                mask[offset : offset + n, past + offset : past + offset + n] = block
                positions.append(np.arange(past, past + n))
                offset += n
                last.append(offset - 1)
            ids = [token for group in encoded[start:end] for token in group]
            logits = model.forward(model.embed(ids), np.concatenate(positions), mask, np.array(last))
            self.length = past + total
            for row, (_text, count) in zip(logits, questions[start:end]):
                values = row[letters[:count]].astype(np.float64)
                values = np.exp(values - values.max())
                results.append(Choice([float(v) for v in values / values.sum()]))
            start = end
        return results
