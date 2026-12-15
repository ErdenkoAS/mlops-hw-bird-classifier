"""Правка ONNX-графа, без которой onnx.reference не может исполнить модель.

В исходном графе последний пулинг записан как AveragePool с ядром 1408x1408
и паддингом 1400 (так экспортируется nn.AvgPool2d(hidden_dim, ceil_mode=True)).
onnxruntime считает его нормально, а onnx.reference пытается выделить тензор
1x1408x1408x1408 (10 ГБ) и падает. Ядро накрывает всю карту признаков,
count_include_pad=0, поэтому узел эквивалентен GlobalAveragePool.
"""
import onnx
from onnx import helper


def fix_graph(model: onnx.ModelProto) -> int:
    """Заменяет такие узлы на GlobalAveragePool. Возвращает число замен;
    на уже исправленной модели возвращает 0."""
    replaced = 0
    for index, node in enumerate(model.graph.node):
        if node.op_type != "AveragePool":
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("count_include_pad", 0) != 0 or min(attrs["kernel_shape"]) < 1000:
            continue
        new = helper.make_node("GlobalAveragePool", list(node.input), list(node.output), name=node.name)
        model.graph.node.remove(node)
        model.graph.node.insert(index, new)
        replaced += 1
    onnx.checker.check_model(model)
    return replaced
