"""ONNX-модель и пул процессов, в которых она считается.

Инференс идёт через onnx.reference (numpy): onnxruntime не входит в список
разрешённых зависимостей. Один расчёт занимает около 0,5 с и полностью загружает
одно ядро, поэтому расчёты вынесены в отдельные процессы, по одному на ядро.
"""
import multiprocessing
import os
import signal
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from app.errors import ApiError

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


def read_signature(proto: onnx.ModelProto) -> Tuple[TensorSpec, TensorSpec]:
    """Сигнатура входа и выхода читается из графа, а не задаётся руками:
    метаданные сервиса не могут разойтись с тем, что модель реально принимает."""
    initializers = {i.name for i in proto.graph.initializer}
    inputs = [i for i in proto.graph.input if i.name not in initializers]
    if len(inputs) != 1 or len(proto.graph.output) != 1:
        raise ValueError("сервис рассчитан на модель с одним входом и одним выходом")
    tensor_in, tensor_out = _spec(inputs[0]), _spec(proto.graph.output[0])
    if tensor_in.datatype != "FP32" or tensor_in.shape[0] != -1 or -1 in tensor_in.shape[1:]:
        raise ValueError(f"неподдерживаемая сигнатура входа: {tensor_in}")
    return tensor_in, tensor_out


class OnnxModel:
    """Модель в текущем процессе."""

    def __init__(self, path: Path) -> None:
        proto = onnx.load(str(path))
        onnx.checker.check_model(proto)
        self.input, self.output = read_signature(proto)
        self._evaluator = ReferenceEvaluator(proto)
        # Прогрев: падаем на старте, а не на первом запросе, если модель не считается.
        self.predict(np.zeros([1, *self.input.shape[1:]], dtype=np.float32))

    def predict(self, x: np.ndarray) -> np.ndarray:
        # errstate: эталонная реализация Sigmoid считает обе ветки np.where
        # и печатает предупреждение о переполнении exp, результат при этом верный.
        with np.errstate(all="ignore"):
            result = self._evaluator.run(None, {self.input.name: x})[0]
        return np.asarray(result, dtype=np.float32)


# --- Код, который выполняется в рабочих процессах ----------------------------

_worker_model = None


def _worker_init(path: str) -> None:
    global _worker_model
    # Ctrl+C обрабатывает главный процесс: он сам закрывает пул.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _worker_model = OnnxModel(Path(path))


def _worker_predict(x: np.ndarray) -> np.ndarray:
    return _worker_model.predict(x)


def _worker_ping(delay: float) -> int:
    time.sleep(delay)
    return os.getpid()


# --- Пул ----------------------------------------------------------------------

class ModelPool:
    """Несколько процессов с загруженной моделью и общая очередь заданий.

    Запрос достаётся первому свободному процессу. Раньше вместо пула работали
    несколько процессов uvicorn; нагрузочный тест показал, что соединения
    распределялись между ними неравномерно и часть ядер простаивала.
    """

    def __init__(self, path: Path, workers: int) -> None:
        self._path = Path(path)
        self.workers = workers
        self.input, self.output = read_signature(onnx.load(str(self._path)))
        self._restart_lock = threading.Lock()
        self._pool = self._start()

    def _start(self) -> ProcessPoolExecutor:
        pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(str(self._path),),
        )
        # Поднимаем все процессы сразу и ждём, пока каждый загрузит модель.
        list(pool.map(_worker_ping, [1.0] * self.workers))
        return pool

    def predict(self, x: np.ndarray) -> np.ndarray:
        pool = self._pool
        try:
            return pool.submit(_worker_predict, x).result()
        except BrokenProcessPool:
            # Рабочий процесс умер (например, убит по памяти). Пул поднимается заново,
            # а этот запрос получает 503: клиент может его повторить.
            with self._restart_lock:
                if self._pool is pool:
                    pool.shutdown(wait=False, cancel_futures=True)
                    self._pool = self._start()
            raise ApiError(503, "inference worker restarted, retry the request")

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
