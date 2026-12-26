"""Weight compression used for the VideoChat3 OpenVINO build."""

from __future__ import annotations

import gc

import numpy as np
import pytest

ov = pytest.importorskip("openvino")
import openvino.opset13 as ops  # noqa: E402

from scripts.convert_videochat3 import _compressed  # noqa: E402


@pytest.mark.parametrize("bits,limit", [(4, 0.99), (8, 0.9999)])
def test_compressed_matmul_matches_original_weights(bits, limit):
    """Also guards the INT4 buffers: they must survive garbage collection."""
    rng = np.random.default_rng(0)
    weight = rng.normal(0, 0.02, (256, 512)).astype(np.float32)
    x = rng.normal(size=(1, 8, 512)).astype(np.float32)
    parameter = ops.parameter([1, -1, 512], np.float32)
    model = ov.Model([ops.result(ops.matmul(parameter, _compressed(weight, bits), False, True))], [parameter])
    gc.collect()
    _noise = [np.full((256, 256), 255, np.uint8) for _ in range(50)]
    out = ov.Core().compile_model(model, "CPU")([x])[0]
    assert np.corrcoef(out.ravel(), (x @ weight.T).ravel())[0, 1] > limit
