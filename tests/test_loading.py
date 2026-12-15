"""Запуск без файла модели и загрузка модели на том (сценарий Kubernetes)."""
import shutil
import threading
import time
from types import SimpleNamespace

import onnx
import pytest

from app import config, download
from app.main import load_model_when_available

SOURCE = config.ROOT / "model" / "onnx" / "model.onnx"
needs_source = pytest.mark.skipif(not SOURCE.is_file(), reason="нет исходного model/onnx/model.onnx")


def test_service_waits_for_model_file(tmp_path, monkeypatch):
    target = tmp_path / "models" / "model.onnx"
    monkeypatch.setattr(config, "MODEL_PATH", target)
    monkeypatch.setattr(config, "MODEL_POLL_SECONDS", 0.1)
    state, stop = SimpleNamespace(model=None), threading.Event()
    loader = threading.Thread(target=load_model_when_available, args=(state, stop), daemon=True)
    loader.start()
    try:
        time.sleep(0.5)
        assert state.model is None and loader.is_alive()  # файла нет: ждём, не падаем

        target.parent.mkdir(parents=True)
        temporary = target.with_name("model.onnx.tmp")
        shutil.copyfile(config.ROOT / "model" / "model_fixed.onnx", temporary)
        temporary.rename(target)

        loader.join(timeout=60)
        assert state.model is not None
        assert state.model.input.name == "pixel_values"
    finally:
        stop.set()
        if state.model is not None:
            state.model.close()


@needs_source
def test_download_fixes_graph_and_is_idempotent(tmp_path):
    target = tmp_path / "bird" / "model.onnx"
    args = dict(url=SOURCE.as_uri(), sha256=download.SOURCE_SHA256, bundled=tmp_path / "none", attempts=1)

    assert download.ensure_model(target, **args) == "downloaded"
    assert "AveragePool" not in {node.op_type for node in onnx.load(str(target)).graph.node}
    assert not list(target.parent.glob("*.tmp")) and not list(target.parent.glob("*.download"))

    modified = target.stat().st_mtime_ns
    assert download.ensure_model(target, **args) == "present"
    assert target.stat().st_mtime_ns == modified  # повторной загрузки не было


def test_download_falls_back_to_bundled_copy(tmp_path):
    target = tmp_path / "model.onnx"
    result = download.ensure_model(target, url=(tmp_path / "missing.onnx").as_uri(), sha256="0" * 64,
                                   bundled=config.ROOT / "model" / "model_fixed.onnx", attempts=1)
    assert result == "bundled"
    assert target.stat().st_size == (config.ROOT / "model" / "model_fixed.onnx").stat().st_size


def test_download_rejects_wrong_checksum(tmp_path):
    target = tmp_path / "model.onnx"
    source = config.ROOT / "model" / "model_fixed.onnx"
    with pytest.raises(RuntimeError):
        download.ensure_model(target, url=source.as_uri(), sha256="0" * 64, bundled=tmp_path / "none", attempts=1)
    assert not target.exists()
