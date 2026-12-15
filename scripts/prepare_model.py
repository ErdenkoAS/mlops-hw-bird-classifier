"""Готовит model/model_fixed.onnx из исходного model/onnx/model.onnx.
Сама правка описана в app/prepare.py.

Запуск: python scripts/prepare_model.py
"""
import sys
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.prepare import fix_graph  # noqa: E402

SRC = ROOT / "model" / "onnx" / "model.onnx"
DST = ROOT / "model" / "model_fixed.onnx"


def main() -> None:
    model = onnx.load(SRC)
    replaced = fix_graph(model)
    assert replaced == 1, f"ожидался один AveragePool, заменено {replaced}"
    onnx.save(model, DST)
    print(f"заменено узлов: {replaced}, сохранено в {DST}")


if __name__ == "__main__":
    main()
