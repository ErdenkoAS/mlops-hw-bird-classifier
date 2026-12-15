"""Инференс: корректные запросы и всё, что может прислать фаззер."""
import json

import numpy as np
import pytest

from app import config
from tests.conftest import SHAPE, make_request


def test_infer_flat(client, infer_url, image):
    response = client.post(infer_url, json={**make_request(image), "id": "req-1"})
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == config.MODEL_NAME
    assert body["model_version"] == config.MODEL_VERSION
    assert body["id"] == "req-1"
    (output,) = body["outputs"]
    assert output["name"] == "logits"
    assert output["datatype"] == "FP32"
    assert output["shape"] == [1, 525]
    assert len(output["data"]) == 525


def test_infer_matches_onnxruntime(client, infer_url, image):
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(str(config.MODEL_PATH), providers=["CPUExecutionProvider"])
    expected = session.run(None, {"pixel_values": image})[0]
    data = client.post(infer_url, json=make_request(image)).json()["outputs"][0]["data"]
    np.testing.assert_allclose(np.array(data).reshape(1, 525), expected, atol=1e-3)


def test_infer_nested_equals_flat(client, infer_url, image):
    flat = client.post(infer_url, json=make_request(image)).json()["outputs"][0]["data"]
    nested = client.post(infer_url, json=make_request(image, nested=True)).json()["outputs"][0]["data"]
    assert flat == nested


def test_infer_batch_and_versioned_url(client, image, monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH_SIZE", 4)
    batch = np.concatenate([image, image * 0.5])
    url = f"/v2/models/{config.MODEL_NAME}/versions/{config.MODEL_VERSION}/infer"
    response = client.post(url, json=make_request(batch))
    assert response.status_code == 200
    assert response.json()["outputs"][0]["shape"] == [2, 525]
    assert "id" not in response.json()


def test_infer_requested_output_and_integer_data(client, infer_url):
    request = make_request(np.zeros([1, *SHAPE], dtype=np.int64))
    request["outputs"] = [{"name": "logits"}]
    assert client.post(infer_url, json=request).status_code == 200


def _tensor(**overrides) -> dict:
    tensor = {"name": "pixel_values", "shape": [1, *SHAPE], "datatype": "FP32", "data": [0.0] * (3 * 260 * 260)}
    tensor.update(overrides)
    return tensor


N = 3 * 260 * 260
BAD_REQUESTS = {
    "empty object": {},
    "inputs is not a list": {"inputs": "x"},
    "empty inputs": {"inputs": []},
    "input without fields": {"inputs": [{}]},
    "unknown input name": {"inputs": [_tensor(name="image")]},
    "two inputs": {"inputs": [_tensor(), _tensor()]},
    "wrong datatype": {"inputs": [_tensor(datatype="INT64")]},
    "datatype not from protocol": {"inputs": [_tensor(datatype="FLOAT")]},
    "wrong rank": {"inputs": [_tensor(shape=[3, 260, 260])]},
    "wrong image size": {"inputs": [_tensor(shape=[1, 3, 224, 224], data=[0.0] * (3 * 224 * 224))]},
    "zero batch": {"inputs": [_tensor(shape=[0, *SHAPE], data=[])]},
    "negative batch": {"inputs": [_tensor(shape=[-1, *SHAPE])]},
    "batch over limit": {"inputs": [_tensor(shape=[config.MAX_BATCH_SIZE + 1, *SHAPE])]},
    "huge batch": {"inputs": [_tensor(shape=[10**30, *SHAPE])]},
    "float in shape": {"inputs": [_tensor(shape=[1.0, 3, 260, 260])]},
    "string in shape": {"inputs": [_tensor(shape=["1", 3, 260, 260])]},
    "bool in shape": {"inputs": [_tensor(shape=[True, 3, 260, 260])]},
    "data too short": {"inputs": [_tensor(data=[0.0] * (N - 1))]},
    "data too long": {"inputs": [_tensor(data=[0.0] * (N + 1))]},
    "empty data": {"inputs": [_tensor(data=[])]},
    "data is not a list": {"inputs": [_tensor(data="abc")]},
    "data is null": {"inputs": [_tensor(data=None)]},
    "strings in data": {"inputs": [_tensor(data=["0.5"] * N)]},
    "null in data": {"inputs": [_tensor(data=[None] * N)]},
    "object in data": {"inputs": [_tensor(data=[{}] * N)]},
    "mixed number and string": {"inputs": [_tensor(data=[0.0] * (N - 1) + ["x"])]},
    "ragged nested data": {"inputs": [_tensor(data=[[0.0, 1.0], [2.0]])]},
    "nested with wrong shape": {"inputs": [_tensor(data=[[0.0] * 260] * 780)]},
    "out of FP32 range": {"inputs": [_tensor(data=[1e39] + [0.0] * (N - 1))]},
    "integer too large": {"inputs": [_tensor(data=[10**400] + [0] * (N - 1))]},
    "unknown output": {"inputs": [_tensor()], "outputs": [{"name": "probabilities"}]},
    "id is not a string": {"inputs": [_tensor()], "id": 5},
}


@pytest.mark.parametrize("request_body", BAD_REQUESTS.values(), ids=BAD_REQUESTS.keys())
def test_bad_request_returns_400(client, infer_url, request_body):
    response = client.post(infer_url, json=request_body)
    assert response.status_code == 400, response.text
    assert isinstance(response.json()["error"], str)


RAW_BODIES = {
    "empty body": b"",
    "not json": b"hello",
    "truncated json": b'{"inputs": [',
    "json array": b"[1, 2, 3]",
    "json null": b"null",
    "invalid utf-8": b"\xff\xfe\xfd",
    "deeply nested": b"[" * 200_000,
    "NaN literal": json.dumps({"inputs": [_tensor(data=[float("nan")] + [0.0] * (N - 1))]}).encode(),
    "Infinity literal": json.dumps({"inputs": [_tensor(data=[float("inf")] + [0.0] * (N - 1))]}).encode(),
}


@pytest.mark.parametrize("raw", RAW_BODIES.values(), ids=RAW_BODIES.keys())
def test_malformed_body_returns_400(client, infer_url, raw):
    response = client.post(infer_url, content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 400, response.text
    assert isinstance(response.json()["error"], str)


def test_wrong_content_type_returns_400(client, infer_url):
    response = client.post(infer_url, content=b"a=1", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert response.status_code == 400
    assert "error" in response.json()


@pytest.mark.parametrize("value", [3.4028234e38, -3.4028234e38, 1e-45, 1e30])
def test_any_finite_fp32_value_is_accepted(client, infer_url, value):
    response = client.post(infer_url, json={"inputs": [_tensor(data=[value] * N)]})
    assert response.status_code == 200, response.text
    assert np.isfinite(response.json()["outputs"][0]["data"]).all()


def test_body_over_limit_returns_413(client, infer_url):
    headers = {"Content-Type": "application/json", "Content-Length": str(config.MAX_BODY_BYTES + 1)}
    response = client.post(infer_url, content=b"{}", headers=headers)
    assert response.status_code == 413
    assert "error" in response.json()


def test_unknown_model_returns_404(client):
    response = client.post("/v2/models/nope/infer", json={"inputs": [_tensor()]})
    assert response.status_code == 404
    assert "error" in response.json()
