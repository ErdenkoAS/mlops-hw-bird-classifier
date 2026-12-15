"""Обёртка над ONNX-моделью. Инференс идёт через onnx.reference (numpy),
потому что onnxruntime не входит в список разрешённых зависимостей."""
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

# Типы ONNX -> типы Open Inference Protocol
_DATATYPES = {
    onnx.TensorProto.FLOAT: "FP32",
    onnx.TensorProto.DOUBLE: "FP64",
    onnx.TensorProto.INT64: "INT64",
    onnx.TensorProto.INT32: "INT32",
    onnx.TensorProto.UINT8: "UINT8",
    onnx.TensorProto.BOOL: "BOOL",
}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    datatype: str
    shape: List[int]  # -1 означает переменную размерность


def _spec(value_info: onnx.ValueInfoProto) -> TensorSpec:
    tensor_type = value_info.type.tensor_type
    shape = [d.dim_value if d.HasField("dim_value") else -1 for d in tensor_type.shape.dim]
    return TensorSpec(value_info.name, _DATATYPES[tensor_type.elem_type], shape)


class OnnxModel:
    """Сигнатура входа и выхода читается из графа, а не задаётся руками:
    метаданные сервиса не могут разойтись с тем, что модель реально принимает."""

    def __init__(self, path: Path) -> None:
        proto = onnx.load(str(path))
        onnx.checker.check_model(proto)
        initializers = {i.name for i in proto.graph.initializer}
        inputs = [i for i in proto.graph.input if i.name not in initializers]
        if len(inputs) != 1 or len(proto.graph.output) != 1:
            raise ValueError("сервис рассчитан на модель с одним входом и одним выходом")
        self.input = _spec(inputs[0])
        self.output = _spec(proto.graph.output[0])
        if self.input.datatype != "FP32" or self.input.shape[0] != -1 or -1 in self.input.shape[1:]:
            raise ValueError(f"неподдерживаемая сигнатура входа: {self.input}")
        self._evaluator = ReferenceEvaluator(proto)
        # ReferenceEvaluator не объявлен потокобезопасным, вызовы идут по одному.
        self._lock = threading.Lock()
        # Прогрев: падаем на старте, а не на первом запросе, если модель не считается.
        self.predict(np.zeros([1, *self.input.shape[1:]], dtype=np.float32))

    def predict(self, x: np.ndarray) -> np.ndarray:
        # errstate: эталонная реализация Sigmoid считает обе ветки np.where
        # и печатает предупреждение о переполнении exp, результат при этом верный.
        with self._lock, np.errstate(all="ignore"):
            result = self._evaluator.run(None, {self.input.name: x})[0]
        return np.asarray(result, dtype=np.float32)
