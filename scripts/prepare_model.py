"""Готовит ONNX-файл к исполнению через onnx.reference.

В исходном графе последний пулинг записан как AveragePool с ядром 1408x1408
и паддингом 1400 (так экспортируется nn.AvgPool2d(hidden_dim, ceil_mode=True)).
onnxruntime считает его нормально, а onnx.reference пытается выделить тензор
1x1408x1408x1408 (10 ГБ) и падает. Ядро накрывает всю карту признаков,
count_include_pad=0, поэтому узел эквивалентен GlobalAveragePool. Заменяем.

Запуск: python scripts/prepare_model.py
"""
from pathlib import Path

import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "model" / "onnx" / "model.onnx"
DST = ROOT / "model" / "model_fixed.onnx"


def main() -> None:
    model = onnx.load(SRC)
    replaced = 0
    for i, node in enumerate(model.graph.node):
        if node.op_type != "AveragePool":
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        assert attrs.get("count_include_pad", 0) == 0, "замена некорректна при count_include_pad=1"
        assert min(attrs["kernel_shape"]) >= 1000, f"неожиданное ядро {attrs['kernel_shape']}"
        new = helper.make_node("GlobalAveragePool", list(node.input), list(node.output), name=node.name)
        model.graph.node.remove(node)
        model.graph.node.insert(i, new)
        replaced += 1
    assert replaced == 1, f"ожидался один AveragePool, найдено {replaced}"
    onnx.checker.check_model(model)
    onnx.save(model, DST)
    print(f"заменено узлов: {replaced}, сохранено в {DST}")


if __name__ == "__main__":
    main()
