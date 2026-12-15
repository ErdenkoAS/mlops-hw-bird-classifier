"""Проверка входного тензора и перевод его в numpy.

Все отклонения от сигнатуры модели превращаются в ApiError(400):
сервис не должен отвечать 500 на некорректный ввод."""
from math import prod

import numpy as np

from app.errors import ApiError
from app.model import TensorSpec
from app.schemas import RequestInput


def parse_input(tensor: RequestInput, spec: TensorSpec, max_batch: int, abs_limit: float) -> np.ndarray:
    if tensor.datatype != spec.datatype:
        raise ApiError(400, f"input '{spec.name}': datatype must be {spec.datatype}, got {tensor.datatype}")

    shape = tensor.shape
    expected = [1 if max_batch == 1 else -1, *spec.shape[1:]]
    if len(shape) != len(spec.shape) or shape[1:] != spec.shape[1:]:
        raise ApiError(400, f"input '{spec.name}': shape must be {expected}, got {shape}")
    if not 1 <= shape[0] <= max_batch:
        raise ApiError(400, f"input '{spec.name}': batch size must be between 1 and {max_batch}, got {shape[0]}")

    try:
        array = np.asarray(tensor.data)
    except Exception:  # рваные списки, слишком глубокая вложенность и т. п.
        raise ApiError(400, f"input '{spec.name}': data must be a flat or a regularly nested array of numbers")
    if array.dtype.kind not in "iufb":
        raise ApiError(400, f"input '{spec.name}': data must contain only numbers")

    if array.ndim == 1:
        if array.size != prod(shape):
            raise ApiError(400, f"input '{spec.name}': data has {array.size} elements, shape {shape} requires {prod(shape)}")
    elif list(array.shape) != shape:
        raise ApiError(400, f"input '{spec.name}': nested data has shape {list(array.shape)}, declared shape is {shape}")

    with np.errstate(all="ignore"):
        x = array.astype(np.float32).reshape(shape)
    if not np.isfinite(x).all():
        raise ApiError(400, f"input '{spec.name}': data must contain only finite FP32 values")
    return np.clip(x, -abs_limit, abs_limit)
