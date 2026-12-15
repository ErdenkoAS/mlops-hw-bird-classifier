"""Загрузка модели на том. Запускается в Kubernetes Job: python -m app.download

Скачивает исходный ONNX-файл с Hugging Face (зафиксированная ревизия), сверяет
SHA-256, исправляет граф (app/prepare.py) и кладёт результат в MODEL_PATH.

- Повторный запуск ничего не скачивает, если нужный файл уже лежит на месте.
- Файл появляется под своим именем только целиком: запись идёт во временный файл
  рядом, затем он переименовывается. Сервис не может прочитать половину модели.
- Если Hugging Face недоступен, берётся копия модели из образа (BUNDLED_MODEL_PATH),
  и это видно в логе.
"""
import hashlib
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import onnx

from app import config
from app.prepare import fix_graph

SOURCE_URL = os.getenv(
    "MODEL_SOURCE_URL",
    "https://huggingface.co/chriamue/bird-species-classifier/resolve/"
    "c8b211833491b1032250462c2b7e53e02f4de336/onnx/model.onnx",
)
SOURCE_SHA256 = os.getenv("MODEL_SOURCE_SHA256", "09b950b371030de9003824baa66457f2e8fc4f96fe87a34cc4c3b242b2864d8b")
BUNDLED = Path(os.getenv("BUNDLED_MODEL_PATH", config.ROOT / "model" / "model_fixed.onnx"))
ATTEMPTS = int(os.getenv("MODEL_DOWNLOAD_ATTEMPTS", "3"))


def log(message: str) -> None:
    print(f"[model-download] {message}", flush=True)


def _download(url: str, destination: Path) -> str:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as file:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            file.write(chunk)
    return digest.hexdigest()


def _publish(temporary: Path, target: Path, marker: Path, origin: str) -> None:
    os.chmod(temporary, 0o644)
    os.replace(temporary, target)  # атомарно: файл либо старый, либо новый целиком
    marker.write_text(origin + "\n")
    os.chmod(marker, 0o644)


def ensure_model(target: Path, url: str = SOURCE_URL, sha256: str = SOURCE_SHA256,
                 bundled: Path = BUNDLED, attempts: int = ATTEMPTS) -> str:
    """Возвращает, откуда взялась модель: "present", "downloaded" или "bundled"."""
    marker = target.with_name(target.name + ".source")
    if target.is_file() and marker.is_file() and marker.read_text().strip() == f"sha256:{sha256}":
        log(f"{target} уже на месте, загрузка не нужна")
        return "present"

    target.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(target.parent, 0o755)
    raw = target.with_name(target.name + ".download")
    fixed = target.with_name(target.name + ".tmp")

    for attempt in range(1, attempts + 1):
        try:
            log(f"попытка {attempt}/{attempts}: {url}")
            actual = _download(url, raw)
            if actual != sha256:
                raise ValueError(f"контрольная сумма {actual} не совпала с ожидаемой {sha256}")
            model = onnx.load(str(raw))
            replaced = fix_graph(model)
            onnx.save(model, str(fixed))
            raw.unlink()
            _publish(fixed, target, marker, f"sha256:{sha256}")
            log(f"модель скачана, исправлено узлов: {replaced}, сохранено в {target}")
            return "downloaded"
        except Exception as error:  # сеть, диск, испорченный файл
            log(f"не получилось: {error}")
            if attempt < attempts:
                time.sleep(5 * attempt)

    if bundled.is_file() and bundled.resolve() != target.resolve():
        shutil.copyfile(bundled, fixed)
        _publish(fixed, target, marker, "bundled")
        log(f"источник недоступен, взята копия из образа: {bundled} -> {target}")
        return "bundled"
    raise RuntimeError("модель не удалось ни скачать, ни взять из образа")


def main() -> None:
    try:
        ensure_model(config.MODEL_PATH)
    except Exception as error:
        log(f"ошибка: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
