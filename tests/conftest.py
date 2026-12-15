import os

# В тестах достаточно одного процесса с моделью: так они стартуют быстрее.
os.environ.setdefault("INFERENCE_WORKERS", "1")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app

SHAPE = [3, 260, 260]


@pytest.fixture(scope="session")
def client():
    # with нужен, чтобы отработал lifespan и модель загрузилась
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def infer_url():
    return f"/v2/models/{config.MODEL_NAME}/infer"


@pytest.fixture(scope="session")
def image():
    """Один случайный вход 1x3x260x260."""
    return np.random.default_rng(0).standard_normal([1, *SHAPE]).astype(np.float32)


def make_request(array: np.ndarray, *, nested: bool = False, **overrides) -> dict:
    tensor = {
        "name": "pixel_values",
        "shape": list(array.shape),
        "datatype": "FP32",
        "data": array.tolist() if nested else array.ravel().tolist(),
    }
    tensor.update(overrides)
    return {"inputs": [tensor]}
