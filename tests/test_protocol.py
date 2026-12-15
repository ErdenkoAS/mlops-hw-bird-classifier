"""Эндпоинты здоровья и метаданных Open Inference Protocol."""
from app import config

MODEL = f"/v2/models/{config.MODEL_NAME}"
VERSIONED = f"{MODEL}/versions/{config.MODEL_VERSION}"


def test_server_live(client):
    response = client.get("/v2/health/live")
    assert response.status_code == 200
    assert response.json() == {"live": True}


def test_server_ready(client):
    response = client.get("/v2/health/ready")
    assert response.status_code == 200
    assert response.json() == {"ready": True}


def test_server_metadata(client):
    body = client.get("/v2").json()
    assert body["name"] == config.SERVER_NAME
    assert body["version"] == config.SERVER_VERSION
    assert body["extensions"] == []


def test_model_list(client):
    assert client.get("/v2/models").json() == {"models": [config.MODEL_NAME]}


def test_model_ready(client):
    for url in (f"{MODEL}/ready", f"{VERSIONED}/ready"):
        response = client.get(url)
        assert response.status_code == 200
        assert response.json() == {"name": config.MODEL_NAME, "ready": True}


def test_model_metadata(client):
    for url in (MODEL, VERSIONED):
        response = client.get(url)
        assert response.status_code == 200
        assert response.json() == {
            "name": config.MODEL_NAME,
            "versions": [config.MODEL_VERSION],
            "platform": "onnx_onnxv1",
            "inputs": [{"name": "pixel_values", "datatype": "FP32", "shape": [1, 3, 260, 260]}],
            "outputs": [{"name": "logits", "datatype": "FP32", "shape": [1, 525]}],
        }


def test_unknown_model_and_version(client):
    for url in ("/v2/models/nope", "/v2/models/nope/ready", f"{MODEL}/versions/999", f"{MODEL}/versions/999/ready"):
        response = client.get(url)
        assert response.status_code == 404
        assert isinstance(response.json()["error"], str)


def test_unknown_path_and_method_use_protocol_error_format(client):
    assert client.get("/nope").status_code == 404
    assert "error" in client.get("/nope").json()
    response = client.get(f"{MODEL}/infer")
    assert response.status_code == 405
    assert "error" in response.json()


def test_metadata_with_variable_batch(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH_SIZE", 4)
    body = client.get(MODEL).json()
    assert body["inputs"][0]["shape"] == [-1, 3, 260, 260]
    assert body["outputs"][0]["shape"] == [-1, 525]


def test_openapi_matches_model_signature(client):
    schema = client.get("/openapi.json").json()
    for path_item in schema["paths"].values():
        for operation in path_item.values():
            assert "422" not in operation["responses"]
    tensor = schema["components"]["schemas"]["RequestInput"]["properties"]
    assert tensor["name"]["enum"] == ["pixel_values"]
    assert tensor["datatype"]["enum"] == ["FP32"]
    assert tensor["shape"]["enum"] == [[1, 3, 260, 260]]
    assert tensor["data"]["minItems"] == tensor["data"]["maxItems"] == 3 * 260 * 260
