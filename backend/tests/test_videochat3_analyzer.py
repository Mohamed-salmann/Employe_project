"""VideoChat3-4B analyzer tests: disabled / http / local / mock, failure honesty."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from services.videochat3_analyzer import (
    MOCK_ANALYSIS_TEXT,
    VideoChat3Analyzer,
    build_ppe_compliance_prompt,
    extract_text_from_http_response,
    parse_videochat_response,
)
from tests.conftest import make_settings


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "incident_clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42fake-video-bytes")
    return path


CONTEXT = {
    "incident_id": "INC-00001",
    "tracking_id": 4,
    "employee_tracking_id": "TRK-0004",
    "missing_ppe_item": "mask",
    "missing_ppe_item_label": "Face Mask",
    "ppe_status": "missing",
    "sop_rule_code": "SOP-MASK-ALL",
    "sop_rule_violated": "SOP-MASK-ALL: Every employee must wear a face mask",
    "zone_name": "All employees",
    "timestamp_label": "00:00:02.500",
    "detection_confidence": 0.82,
}


# ------------------------------------------------------------------------ prompt
def test_prompt_contains_incident_context_and_authority_statement():
    prompt = build_ppe_compliance_prompt(CONTEXT)
    assert "TRK-0004" in prompt and "tracking ID 4" in prompt
    assert "Face Mask" in prompt
    assert "SOP-MASK-ALL: Every employee must wear a face mask" in prompt
    assert "00:00:02.500" in prompt
    assert "0.82" in prompt
    assert "authoritative" in prompt
    assert "Verdict: SUPPORTS | CONTRADICTS | UNCLEAR" in prompt
    assert "Do not identify any person" in prompt


def test_prompt_for_incorrectly_worn_and_zone():
    prompt = build_ppe_compliance_prompt(
        {**CONTEXT, "ppe_status": "incorrectly_worn", "zone_name": "Designated Work Area", "missing_ppe_item": "helmet", "missing_ppe_item_label": "Safety Helmet"}
    )
    assert "wearing the Safety Helmet incorrectly" in prompt
    assert "zone 'Designated Work Area'" in prompt


# ----------------------------------------------------------------------- parsing
def test_parse_standard_supports_response():
    verdict, supports, obs = parse_videochat_response(
        "Verdict: SUPPORTS\nObservation: The employee is handling equipment with an uncovered face."
    )
    assert verdict == "supports" and supports is True
    assert obs == "The employee is handling equipment with an uncovered face."


def test_parse_contradicts_unclear_and_markdown():
    assert parse_videochat_response("**Verdict:** CONTRADICTS\n**Observation:** The mask is worn on the face.")[0:2] == (
        "contradicts", False,
    )
    verdict, supports, _ = parse_videochat_response("Verdict: Unclear\nObservation: The employee turns away.")
    assert verdict == "unclear" and supports is None


def test_parse_json_and_unstructured_responses():
    verdict, supports, obs = parse_videochat_response(
        json.dumps({"verdict": "contradicts", "observation": "Employee wears a mask."})
    )
    assert (verdict, supports, obs) == ("contradicts", False, "Employee wears a mask.")
    verdict, supports, obs = parse_videochat_response("I cannot determine from this clip.")
    assert verdict == "unclear" and supports is None and obs == "I cannot determine from this clip."
    assert parse_videochat_response("") == ("unclear", None, None)
    assert parse_videochat_response(None) == ("unclear", None, None)


def test_extract_text_from_common_http_shapes():
    assert extract_text_from_http_response({"text": "a"}) == "a"
    assert extract_text_from_http_response({"analysis": " b "}) == "b"
    assert extract_text_from_http_response({"result": "c"}) == "c"
    assert extract_text_from_http_response({"output": "d"}) == "d"
    assert extract_text_from_http_response({"response": "e"}) == "e"
    assert extract_text_from_http_response({"choices": [{"message": {"content": "f"}}]}) == "f"
    assert extract_text_from_http_response({"choices": [{"message": {"content": [{"type": "text", "text": "g"}]}}]}) == "g"
    assert extract_text_from_http_response({"choices": [{"text": "h"}]}) == "h"
    assert extract_text_from_http_response({"analysis": "   "}) is None
    assert extract_text_from_http_response({"unrelated": 1}) is None
    assert extract_text_from_http_response(None) is None


# ----------------------------------------------------------- disabled / missing config
def test_disabled_backend_reports_unavailable_without_inference(clip):
    analyzer = VideoChat3Analyzer(backend="disabled")
    result = analyzer.analyze_incident(clip, CONTEXT)
    assert result.status == "unavailable"
    assert result.backend == "disabled"
    assert result.verdict == "unavailable"
    assert result.supports_incident is None
    assert result.analysis is None
    assert "disabled" in result.error.lower()
    assert result.analyzed_at is not None
    assert isinstance(result.latency_ms, int)
    info = analyzer.backend_info()
    assert info["real_inference"] is False and info["mock"] is False


def test_http_backend_without_endpoint_is_unavailable(clip):
    result = VideoChat3Analyzer(backend="http", endpoint=None).analyze_incident(clip, CONTEXT)
    assert result.status == "unavailable"
    assert result.verdict == "unavailable"
    assert "endpoint is not configured" in result.error


def test_invalid_backend_raises_value_error():
    with pytest.raises(ValueError, match="backend"):
        VideoChat3Analyzer(backend="gpu-magic")


def test_from_settings_maps_configuration(tmp_path):
    settings = make_settings(
        tmp_path,
        videochat_backend="http",
        videochat_endpoint="https://gpu.example.com/analyze",
        videochat_api_key="secret",
        videochat_timeout_sec=12.5,
        videochat_max_new_tokens=64,
    )
    analyzer = VideoChat3Analyzer.from_settings(settings)
    assert analyzer.backend == "http"
    assert analyzer.endpoint == "https://gpu.example.com/analyze"
    assert analyzer.api_key == "secret"
    assert analyzer.timeout_sec == 12.5
    assert analyzer.max_new_tokens == 64
    assert analyzer.model_id == settings.videochat_model_id


def test_real_backend_without_clip_reports_error_not_unavailable(tmp_path):
    analyzer = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze")
    result = analyzer.analyze_incident(tmp_path / "missing.mp4", CONTEXT)
    assert result.status == "error"
    assert "clip is not available" in result.error.lower()


# --------------------------------------------------------------------- HTTP backend
class _FakeResponse:
    def __init__(self, status_code=200, payload=None, *, json_error=False, text=""):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._json_error:
            raise ValueError("invalid json")
        return self._payload


class _FakeClient:
    created: list["_FakeClient"] = []
    response: _FakeResponse | None = None
    raise_exc: BaseException | None = None
    requests: list[dict] = []

    def __init__(self, timeout=None, headers=None, **kwargs):
        self.timeout = timeout
        self.headers = headers or {}
        _FakeClient.created.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, files=None, data=None, **kwargs):
        file_info = None
        if files and "file" in files:
            name, handle, mime = files["file"]
            file_info = {"name": name, "bytes": handle.read(), "mime": mime}
        _FakeClient.requests.append(
            {"url": url, "files": files, "file_info": file_info, "data": data, "headers": self.headers}
        )
        if _FakeClient.raise_exc is not None:
            raise _FakeClient.raise_exc
        assert _FakeClient.response is not None
        return _FakeClient.response


@pytest.fixture
def fake_http(monkeypatch):
    _FakeClient.created = []
    _FakeClient.requests = []
    _FakeClient.response = None
    _FakeClient.raise_exc = None

    def set_response(response):
        _FakeClient.response = response

    def install():
        monkeypatch.setattr(httpx, "Client", _FakeClient)

    return {"install": install, "client": _FakeClient, "set_response": set_response}


def test_http_success_sends_multipart_and_parses_available_analysis(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](
        _FakeResponse(200, {"text": "Verdict: SUPPORTS\nObservation: The worker's face is uncovered in the clip."})
    )
    analyzer = VideoChat3Analyzer(
        backend="http", endpoint="https://gpu.example.com/analyze", api_key="tok-123", timeout_sec=30.0
    )
    result = analyzer.analyze_incident(clip, CONTEXT)
    assert result.status == "available"
    assert result.backend == "http"
    assert result.verdict == "supports"
    assert result.supports_incident is True
    assert result.analysis == "The worker's face is uncovered in the clip."
    assert result.error is None
    assert result.raw_response.startswith("Verdict: SUPPORTS")
    assert isinstance(result.latency_ms, int) and result.analyzed_at is not None
    assert analyzer.backend_info()["real_inference"] is True

    assert len(fake_http["client"].requests) == 1
    req = fake_http["client"].requests[0]
    assert req["url"] == "https://gpu.example.com/analyze"
    assert req["headers"]["Authorization"] == "Bearer tok-123"
    assert req["file_info"]["name"] == "incident_clip.mp4"
    assert req["file_info"]["mime"] == "video/mp4"
    assert req["file_info"]["bytes"] == clip.read_bytes()
    assert "TRK-0004" in req["data"]["prompt"]
    assert req["data"]["model"] == "MCG-NJU/VideoChat3-4B"
    parsed_context = json.loads(req["data"]["context"])
    assert parsed_context["incident_id"] == "INC-00001"
    assert fake_http["client"].created[0].timeout == 30.0


def test_http_accepts_openai_style_choice_payload(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](
        _FakeResponse(200, {"choices": [{"message": {"content": "Verdict: CONTRADICTS\nObservation: The mask is worn."}}]})
    )
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "available" and result.verdict == "contradicts" and result.supports_incident is False


def test_http_500_is_reported_as_error_not_unavailable(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](_FakeResponse(500, {"error": "CUDA out of memory"}))
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "error"
    assert result.backend == "http"
    assert result.verdict == "unclear"
    assert result.supports_incident is None
    assert "HTTP 500" in result.error and "CUDA out of memory" in result.error
    assert result.analysis is None


def test_http_503_with_unavailable_marker_is_unavailable(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](_FakeResponse(503, {"status": "unavailable", "error": "model weights are still loading"}))
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "unavailable"
    assert result.verdict == "unavailable"
    assert "model weights are still loading" in result.error


def test_http_200_unavailable_marker_is_unavailable(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](_FakeResponse(200, {"status": "weights_unavailable", "message": "no GPU on host"}))
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "unavailable"
    assert "no GPU on host" in result.error


def test_http_200_error_marker_is_error(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](_FakeResponse(200, {"status": "error", "error": "generation crashed"}))
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "error"
    assert "generation crashed" in result.error


def test_http_invalid_json_and_missing_text_are_errors(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](_FakeResponse(200, None, json_error=True, text="<html>oops</html>"))
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "error" and "not valid JSON" in result.error

    fake_http["set_response"](_FakeResponse(200, {"status": "ok", "unrelated": 1}))
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "error" and "did not contain analysis text" in result.error


def test_http_transport_failure_is_error(clip, fake_http):
    fake_http["install"]()
    fake_http["client"].raise_exc = httpx.ConnectError("connection refused")
    result = VideoChat3Analyzer(backend="http", endpoint="http://127.0.0.1:9/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "error"
    assert "request failed" in result.error.lower()
    assert "ConnectError" in result.error


def test_http_empty_response_text_is_error(clip, fake_http):
    fake_http["install"]()
    fake_http["set_response"](_FakeResponse(200, {"text": "   "}))
    result = VideoChat3Analyzer(backend="http", endpoint="https://gpu.example.com/analyze").analyze_incident(clip, CONTEXT)
    assert result.status == "error" and "did not contain analysis text" in result.error


# -------------------------------------------------------------------- local backend
def test_local_backend_uses_runner_and_returns_available(clip):
    calls = {}

    def runner(clip_path, prompt, max_new_tokens):
        calls.update(clip=clip_path, prompt=prompt, max_new_tokens=max_new_tokens)
        return "Verdict: SUPPORTS\nObservation: No mask is visible on the worker's face."

    analyzer = VideoChat3Analyzer(backend="local", local_runner=runner, max_new_tokens=123)
    result = analyzer.analyze_incident(clip, CONTEXT)
    assert result.status == "available"
    assert result.backend == "local"
    assert result.verdict == "supports" and result.supports_incident is True
    assert calls["clip"] == str(clip) and calls["max_new_tokens"] == 123
    assert "TRK-0004" in calls["prompt"]
    assert analyzer.backend_info()["local_runner_injected"] is True


def test_local_runner_gpu_failure_is_error(clip):
    def runner(*_args):
        raise RuntimeError("CUDA out of memory while generating tokens")

    result = VideoChat3Analyzer(backend="local", local_runner=runner).analyze_incident(clip, CONTEXT)
    assert result.status == "error"
    assert result.verdict == "unclear"
    assert "CUDA out of memory" in result.error
    assert "local inference failed" in result.error


def test_local_runner_missing_dependency_is_unavailable(clip):
    def runner(*_args):
        raise ModuleNotFoundError("No module named 'qwen_vl_utils'")

    result = VideoChat3Analyzer(backend="local", local_runner=runner).analyze_incident(clip, CONTEXT)
    assert result.status == "unavailable"
    assert result.verdict == "unavailable"
    assert "qwen_vl_utils" in result.error


def test_local_runner_cuda_unavailable_marker_is_unavailable(clip):
    def runner(*_args):
        raise RuntimeError("Torch not compiled with CUDA enabled")

    result = VideoChat3Analyzer(backend="local", local_runner=runner).analyze_incident(clip, CONTEXT)
    assert result.status == "unavailable"
    assert "CUDA" in result.error


def test_local_runner_empty_output_is_error(clip):
    result = VideoChat3Analyzer(backend="local", local_runner=lambda *_: "   ").analyze_incident(clip, CONTEXT)
    assert result.status == "error"
    assert "empty response" in result.error.lower()


def test_local_backend_without_deps_reports_unavailable(clip, monkeypatch):
    analyzer = VideoChat3Analyzer(backend="local")

    def fail_load():
        raise ImportError("No module named 'transformers'")

    monkeypatch.setattr(analyzer, "_load_local_model", fail_load)
    result = analyzer.analyze_incident(clip, CONTEXT)
    assert result.status == "unavailable"
    assert "transformers" in result.error


def test_analyzer_never_raises_on_unexpected_runner_exception(clip):
    def runner(*_args):
        raise ZeroDivisionError("weird bug")

    result = VideoChat3Analyzer(backend="local", local_runner=runner).analyze_incident(clip, CONTEXT)
    assert result.status == "error"
    assert "ZeroDivisionError" in result.error


# ----------------------------------------------------------------------- mock mode
def test_mock_backend_is_explicitly_labelled_and_never_real_inference(tmp_path):
    analyzer = VideoChat3Analyzer(backend="mock")
    assert analyzer.backend_info()["real_inference"] is False
    assert analyzer.backend_info()["mock"] is True
    result = analyzer.analyze_incident(tmp_path / "does-not-need-to-exist.mp4", CONTEXT)
    assert result.status == "mock"
    assert result.backend == "mock"
    assert result.verdict == "mock"
    assert result.supports_incident is None
    assert result.analysis == MOCK_ANALYSIS_TEXT
    assert "NOT output from VideoChat3-4B" in result.analysis
    assert "no model inference was performed" in result.analysis
    payload = result.to_dict()
    assert payload["status"] == "mock" and payload["verdict"] == "mock"
