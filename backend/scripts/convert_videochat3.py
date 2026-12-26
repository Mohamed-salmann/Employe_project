"""Convert the official VideoChat3-4B checkpoint into a compact OpenVINO build.

The official BF16 weights need ~9 GB of RAM (or a CUDA GPU). This script streams
the *same* pretrained weights tensor by tensor from the safetensors shards and
writes a weight-compressed graph (language model INT4 or INT8, vision tower
INT8) that runs on an ordinary Intel CPU / integrated GPU with ~3-4 GB of RAM.

No weight is trained, replaced or taken from any other model.

Usage (from the ``backend`` directory)::

    python scripts/convert_videochat3.py                 # INT4 language model
    python scripts/convert_videochat3.py --bits 8        # larger, more precise
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import openvino as ov  # noqa: E402
import openvino.opset13 as ops  # noqa: E402
from openvino.op.util import Variable, VariableInfo  # noqa: E402

MODEL_ID = "MCG-NJU/VideoChat3-4B"
MODEL_REVISION = "9f6107bdfee9686dfe493444022f5cf79a1a6acf"
GROUP_SIZE = 64
TOKENIZER_FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja",
)
logger = logging.getLogger("convert_videochat3")
_BUFFERS: list[np.ndarray] = []


class Weights:
    """Lazy reader over the sharded safetensors checkpoint."""

    def __init__(self, snapshot: Path) -> None:
        from safetensors import safe_open

        index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        self._index = index
        self._files = {name: safe_open(str(snapshot / name), framework="pt") for name in set(index.values())}

    def get(self, name: str) -> np.ndarray:
        import torch

        return self._files[self._index[name]].get_tensor(name).to(torch.float32).numpy()


# ------------------------------------------------------------------ graph helpers
def _f32(value: Any) -> Any:
    return ops.constant(np.asarray(value, dtype=np.float32))


def _i64(value: Any) -> Any:
    return ops.constant(np.asarray(value, dtype=np.int64))


def _const_f16(value: np.ndarray) -> Any:
    return ops.convert(ops.constant(value.astype(np.float16)), "f32")


def quantize_int4(weight: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-wise asymmetric UINT4 quantization -> (q, zero_point, scale)."""
    out, inp = weight.shape
    w = weight.reshape(out, inp // group, group)
    low = np.minimum(w.min(-1, keepdims=True), 0.0)
    high = np.maximum(w.max(-1, keepdims=True), 0.0)
    scale = np.maximum((high - low) / 15.0, 1e-7)
    zero = np.clip(np.rint(-low / scale), 0, 15)
    q = np.clip(np.rint(w / scale) + zero, 0, 15)
    return q.astype(np.uint8), zero.astype(np.uint8), scale.astype(np.float16)


def quantize_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row asymmetric UINT8 quantization -> (q, zero_point, scale)."""
    low = np.minimum(weight.min(-1, keepdims=True), 0.0)
    high = np.maximum(weight.max(-1, keepdims=True), 0.0)
    scale = np.maximum((high - low) / 255.0, 1e-7)
    zero = np.clip(np.rint(-low / scale), 0, 255)
    q = np.clip(np.rint(weight / scale) + zero, 0, 255)
    return q.astype(np.uint8), zero.astype(np.uint8), scale.astype(np.float16)


def _pack_u4(values: np.ndarray) -> np.ndarray:
    flat = values.reshape(-1)
    if flat.size % 2:
        flat = np.append(flat, 0).astype(np.uint8)
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)


def _constant_u4(values: np.ndarray) -> Any:
    packed = _pack_u4(values)
    # ov.Tensor only borrows the buffer: it must outlive the graph.
    _BUFFERS.append(packed)
    return ops.constant(ov.Tensor(packed, ov.Shape(values.shape), ov.Type.u4))


def _compressed(weight: np.ndarray, bits: int) -> Any:
    if bits == 4 and weight.shape[1] % GROUP_SIZE == 0:
        q, zero, scale = quantize_int4(weight, GROUP_SIZE)
        q_node, z_node = _constant_u4(q), _constant_u4(zero)
    else:
        q, zero, scale = quantize_int8(weight)
        q_node, z_node = ops.constant(q), ops.constant(zero)
    node = ops.multiply(
        ops.subtract(ops.convert(q_node, "f16"), ops.convert(z_node, "f16")), ops.constant(scale)
    )
    if len(q.shape) == 3:
        node = ops.reshape(node, _i64(weight.shape), False)
    return ops.convert(node, "f32")


def _linear(x: Any, weight: np.ndarray, bits: int, bias: np.ndarray | None = None) -> Any:
    out = ops.matmul(x, _compressed(weight, bits), False, True)
    return out if bias is None else ops.add(out, _const_f16(bias))


def _layer_norm(x: Any, weight: np.ndarray, bias: np.ndarray, eps: float) -> Any:
    norm = ops.mvn(x, _i64([-1]), True, eps, "inside_sqrt")
    return ops.add(ops.multiply(norm, _const_f16(weight)), _const_f16(bias))


def _rms_norm(x: Any, weight: np.ndarray, eps: float) -> Any:
    mean = ops.reduce_mean(ops.power(x, _f32(2.0)), _i64([-1]), True)
    inv = ops.divide(_f32(1.0), ops.sqrt(ops.add(mean, _f32(eps))))
    return ops.multiply(ops.multiply(x, inv), _const_f16(weight))


# ------------------------------------------------------------------ vision tower
def build_vision(weights: Weights, cfg: dict[str, Any], layers: int | None = None) -> ov.Model:
    """One temporal-merge clip: patches -> projected language-model embeddings."""
    hidden, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    head_dim = hidden // heads
    patch_dim = 3 * cfg["patch_size"] ** 2
    merge = cfg["merge_kernel_size"][0] * cfg["merge_kernel_size"][1]

    patches = ops.parameter([1, -1, patch_dim], np.float32, name="patches")
    pos_emb = ops.parameter([1, -1, hidden], np.float32, name="pos_emb")
    rope_cos = ops.parameter([1, 1, -1, head_dim // 2, 1], np.float32, name="rope_cos")
    rope_sin = ops.parameter([1, 1, -1, head_dim // 2, 1], np.float32, name="rope_sin")
    merge_index = ops.parameter([-1], np.int64, name="merge_index")
    frames = ops.parameter([1], np.int64, name="frames")

    p = "model.vision_tower."
    kernel = weights.get(p + "patch_embed.proj.weight").reshape(hidden, patch_dim)
    x = ops.add(ops.matmul(patches, _const_f16(kernel), False, True), _const_f16(weights.get(p + "patch_embed.proj.bias")))
    x = ops.add(x, pos_emb)

    def rotate(t: Any) -> Any:
        pairs = ops.reshape(t, _i64([1, heads, -1, head_dim // 2, 2]), False)
        parts = ops.split(pairs, _i64(-1), 2)
        re, im = parts.output(0), parts.output(1)
        real = ops.subtract(ops.multiply(re, rope_cos), ops.multiply(im, rope_sin))
        imag = ops.add(ops.multiply(re, rope_sin), ops.multiply(im, rope_cos))
        return ops.reshape(ops.concat([real, imag], -1), _i64([1, heads, -1, head_dim]), False)

    for i in range(layers if layers is not None else cfg["num_hidden_layers"]):
        b = f"{p}encoder.blocks.{i}."
        get = lambda name, _b=b: weights.get(_b + name)  # noqa: E731
        h = _layer_norm(x, get("norm0.weight"), get("norm0.bias"), 1e-5)
        qkv = _linear(h, get("wqkv.weight"), 8, get("wqkv.bias"))
        qkv = ops.reshape(qkv, _i64([1, -1, 3, heads, head_dim]), False)
        qkv = ops.split(ops.transpose(qkv, _i64([2, 0, 3, 1, 4])), _i64(0), 3)
        q, k, v = (ops.squeeze(qkv.output(j), _i64([0])) for j in range(3))
        attn = ops.scaled_dot_product_attention(rotate(q), rotate(k), v, causal=False)
        attn = ops.reshape(ops.transpose(attn, _i64([0, 2, 1, 3])), _i64([1, -1, hidden]), False)
        x = ops.add(x, _linear(attn, get("wo.weight"), 8, get("wo.bias")))
        h = _layer_norm(x, get("norm1.weight"), get("norm1.bias"), 1e-5)
        h = ops.gelu(_linear(h, get("mlp.fc0.weight"), 8, get("mlp.fc0.bias")), "tanh")
        x = ops.add(x, _linear(h, get("mlp.fc1.weight"), 8, get("mlp.fc1.bias")))

    x = _layer_norm(x, weights.get(p + "encoder.final_layernorm.weight"), weights.get(p + "encoder.final_layernorm.bias"), 1e-5)
    # Temporal mean pooling + 2x2 spatial merge.
    x = ops.gather(x, merge_index, _i64(1))
    x = ops.reshape(x, ops.concat([frames, _i64([-1, merge, hidden])], 0), False)
    x = ops.reduce_mean(x, _i64([0]), True)
    j = "model.multi_modal_projector."
    x = _layer_norm(x, weights.get(j + "pre_norm.weight"), weights.get(j + "pre_norm.bias"), 1e-5)
    x = ops.reshape(x, _i64([1, -1, merge * hidden]), False)
    x = ops.gelu(_linear(x, weights.get(j + "linear_1.weight"), 8, weights.get(j + "linear_1.bias")), "erf")
    x = _linear(x, weights.get(j + "linear_2.weight"), 8, weights.get(j + "linear_2.bias"))
    return ov.Model([ops.result(x, name="embeds")], [patches, pos_emb, rope_cos, rope_sin, merge_index, frames], "videochat3_vision")


# ---------------------------------------------------------------- language model
def build_language(weights: Weights, cfg: dict[str, Any], bits: int, layers: int | None = None) -> ov.Model:
    """Stateful Qwen3 decoder with an explicit 4D attention mask.

    The explicit mask lets the runtime score many independent SOP questions
    against one shared video prefix in a single forward pass.
    """
    hidden, heads, kv_heads = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    head_dim, eps = cfg["head_dim"], cfg["rms_norm_eps"]
    count = layers if layers is not None else cfg["num_hidden_layers"]

    embeds = ops.parameter([1, -1, hidden], np.float32, name="inputs_embeds")
    cos = ops.parameter([1, 1, -1, head_dim], np.float32, name="rope_cos")
    sin = ops.parameter([1, 1, -1, head_dim], np.float32, name="rope_sin")
    mask = ops.parameter([1, 1, -1, -1], np.float32, name="attention_mask")
    beam_idx = ops.parameter([-1], np.int32, name="beam_idx")
    out_idx = ops.parameter([-1], np.int64, name="output_index")
    sinks: list[Any] = []

    def rotate(t: Any) -> Any:
        halves = ops.split(t, _i64(-1), 2)
        turned = ops.concat([ops.negative(halves.output(1)), halves.output(0)], -1)
        return ops.add(ops.multiply(t, cos), ops.multiply(turned, sin))

    def cached(t: Any, name: str) -> Any:
        info = VariableInfo()
        info.data_shape = ov.PartialShape([-1, kv_heads, -1, head_dim])
        info.data_type = ov.Type.f32
        info.variable_id = name
        variable = Variable(info)
        init = ops.broadcast(_f32(0.0), _i64([1, kv_heads, 0, head_dim]))
        past = ops.gather(ops.read_value(init, variable), beam_idx, _i64(0))
        full = ops.concat([past, t], 2)
        sinks.append(ops.assign(full, variable))
        return full

    def repeat_kv(t: Any) -> Any:
        rep = heads // kv_heads
        t = ops.unsqueeze(t, _i64([2]))
        t = ops.broadcast(t, _i64([1, 1, rep, 1, 1]), broadcast_spec="BIDIRECTIONAL")
        return ops.reshape(t, _i64([0, heads, -1, head_dim]), True)

    x = embeds
    for i in range(count):
        b = f"model.language_model.layers.{i}."
        get = lambda name, _b=b: weights.get(_b + name)  # noqa: E731
        h = _rms_norm(x, get("input_layernorm.weight"), eps)

        def project(name: str, n: int) -> Any:
            return ops.reshape(_linear(h, get(f"self_attn.{name}.weight"), bits), _i64([1, -1, n, head_dim]), False)

        order = _i64([0, 2, 1, 3])
        q = ops.transpose(_rms_norm(project("q_proj", heads), get("self_attn.q_norm.weight"), eps), order)
        k = ops.transpose(_rms_norm(project("k_proj", kv_heads), get("self_attn.k_norm.weight"), eps), order)
        v = ops.transpose(project("v_proj", kv_heads), order)
        k, v = cached(rotate(k), f"past.{i}.key"), cached(v, f"past.{i}.value")
        attn = ops.scaled_dot_product_attention(rotate(q), repeat_kv(k), repeat_kv(v), mask, causal=False)
        attn = ops.reshape(ops.transpose(attn, order), _i64([1, -1, heads * head_dim]), False)
        x = ops.add(x, _linear(attn, get("self_attn.o_proj.weight"), bits))

        h = _rms_norm(x, get("post_attention_layernorm.weight"), eps)
        gate = ops.swish(_linear(h, get("mlp.gate_proj.weight"), bits))
        x = ops.add(x, _linear(ops.multiply(gate, _linear(h, get("mlp.up_proj.weight"), bits)), get("mlp.down_proj.weight"), bits))
        logger.info("language layer %d/%d", i + 1, count)

    x = ops.gather(x, out_idx, _i64(1))
    x = _rms_norm(x, weights.get("model.language_model.norm.weight"), eps)
    logits = _linear(x, weights.get("model.language_model.embed_tokens.weight"), 8)  # tied head
    return ov.Model([ops.result(logits, name="logits")], sinks, [embeds, cos, sin, mask, beam_idx, out_idx], "videochat3_language")


# ------------------------------------------------------------------------- main
def convert(snapshot: Path, output: Path, bits: int) -> Path:
    config = json.loads((snapshot / "config.json").read_text())
    tmp = output.with_name(output.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    weights = Weights(snapshot)

    logger.info("Converting vision tower")
    ov.save_model(build_vision(weights, config["vision_config"]), str(tmp / "vision.xml"), compress_to_fp16=True)
    p = "model.vision_tower.patch_embed.pos_emb."
    np.savez(tmp / "vision_pos.npz", weight=weights.get(p + "weight"), time_weight=weights.get(p + "time_weight"))

    logger.info("Converting language model (INT%d)", bits)
    ov.save_model(build_language(weights, config["text_config"], bits), str(tmp / "language.xml"), compress_to_fp16=True)
    _BUFFERS.clear()
    np.save(tmp / "embed_tokens.npy", weights.get("model.language_model.embed_tokens.weight").astype(np.float16))

    for name in TOKENIZER_FILES:
        if (snapshot / name).is_file():
            shutil.copyfile(snapshot / name, tmp / name)
    (tmp / "conversion.json").write_text(
        json.dumps({"source_model": MODEL_ID, "source_revision": snapshot.name, "language_bits": bits, "vision_bits": 8}, indent=2)
    )
    if output.exists():
        shutil.rmtree(output)
    tmp.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, help="Existing local checkpoint directory (default: download official one)")
    parser.add_argument("--output", type=Path, default=BACKEND_DIR / "models" / "videochat3-4b-openvino")
    parser.add_argument("--bits", type=int, choices=(4, 8), default=4, help="Language model weight precision")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    snapshot = args.snapshot
    if snapshot is None:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION))
    logger.info("Saved %s", convert(snapshot, args.output, args.bits))


if __name__ == "__main__":
    main()
