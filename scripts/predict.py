"""Клиент для ручной проверки: отправляет фото в сервис и печатает top-5 видов.

Запуск (сервис должен быть поднят):
    python scripts/predict.py photo.jpg
    python scripts/predict.py photo.jpg http://localhost:8080

Предобработка повторяет EfficientNetImageProcessor из репозитория модели.
В образ этот файл не входит: Pillow нет в списке разрешённых зависимостей.
"""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "bird-species-classifier"
SIZE = 260
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.47853944, 0.4732864, 0.47434163], dtype=np.float32)


def preprocess(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.NEAREST)
    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD / STD  # include_top=true: деление на std дважды
    return x.transpose(2, 0, 1)[None]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    base_url = sys.argv[2].rstrip("/") if len(sys.argv) > 2 else "http://localhost:8080"
    x = preprocess(sys.argv[1])
    payload = {
        "id": Path(sys.argv[1]).name,
        "inputs": [{"name": "pixel_values", "shape": list(x.shape), "datatype": "FP32", "data": x.ravel().tolist()}],
    }
    request = urllib.request.Request(
        f"{base_url}/v2/models/{MODEL_NAME}/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request) as response:
            body = json.load(response)
    except urllib.error.HTTPError as error:
        sys.exit(f"HTTP {error.code}: {error.read().decode()}")
    elapsed = time.perf_counter() - started

    output = body["outputs"][0]
    logits = np.array(output["data"]).reshape(output["shape"])[0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    labels = json.loads((ROOT / "model" / "config.json").read_text())["id2label"]
    print(f"ответ за {elapsed:.2f} с, выход {output['name']} {output['shape']}")
    for index in np.argsort(probabilities)[::-1][:5]:
        print(f"  {probabilities[index]:6.1%}  {labels[str(index)]}")


if __name__ == "__main__":
    main()
