"""База признаков (Redis).

В базе по ключу features:region:<регион> лежит хеш: номер класса -> поправка
к оценке этого класса. Это признаки места съёмки: какие виды птиц там водятся.
Если в запросе указан parameters.region, сервис читает поправки и прибавляет их
к логитам модели, так что ответ зависит от содержимого базы.

Клиент написан на стандартной библиотеке: протокол Redis (RESP) текстовый,
а нужны всего две команды, AUTH и HGETALL. Новых зависимостей в образе нет.
"""
import math
import re
import socket
from typing import Dict, List, Optional, Union

from app import config
from app.errors import ApiError

REGION_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
KEY_PREFIX = "features:region:"

Reply = Union[str, int, None, List["Reply"]]


class RedisError(Exception):
    pass


def _encode(*args: str) -> bytes:
    parts = [f"*{len(args)}\r\n".encode()]
    for arg in args:
        data = arg.encode()
        parts.append(b"$%d\r\n%s\r\n" % (len(data), data))
    return b"".join(parts)


def _read(stream) -> Reply:
    line = stream.readline()
    if not line.endswith(b"\r\n"):
        raise RedisError("соединение с базой оборвалось")
    kind, payload = line[:1], line[1:-2].decode()
    if kind == b"+":
        return payload
    if kind == b"-":
        raise RedisError(payload)
    if kind == b":":
        return int(payload)
    if kind == b"$":
        length = int(payload)
        if length < 0:
            return None
        data = stream.read(length + 2)
        if len(data) != length + 2:
            raise RedisError("соединение с базой оборвалось")
        return data[:-2].decode()
    if kind == b"*":
        return [_read(stream) for _ in range(max(int(payload), 0))]
    raise RedisError(f"неожиданный ответ базы: {line[:20]!r}")


def query(*command: str) -> Reply:
    """Одна команда в отдельном соединении: AUTH, затем сама команда."""
    with socket.create_connection((config.FEATURE_DB_HOST, config.FEATURE_DB_PORT),
                                  timeout=config.FEATURE_DB_TIMEOUT) as connection:
        stream = connection.makefile("rwb")
        if config.FEATURE_DB_PASSWORD:
            auth = [config.FEATURE_DB_USERNAME, config.FEATURE_DB_PASSWORD] if config.FEATURE_DB_USERNAME \
                else [config.FEATURE_DB_PASSWORD]
            stream.write(_encode("AUTH", *auth))
            stream.flush()
            _read(stream)
        stream.write(_encode(*command))
        stream.flush()
        return _read(stream)


def parse_region(parameters: Optional[dict]) -> Optional[str]:
    """Достаёт регион из parameters запроса. None, если он не указан."""
    region = (parameters or {}).get("region")
    if region is None:
        return None
    if not isinstance(region, str) or not REGION_PATTERN.match(region):
        raise ApiError(400, "parameters.region must be a string of 1-64 characters: letters, digits, '_' or '-'")
    if not config.FEATURE_DB_HOST:
        raise ApiError(400, "parameters.region is not supported: feature store is not configured")
    return region


def region_bias(region: str, n_classes: int) -> Dict[int, float]:
    """Поправки к логитам для региона: {номер класса: значение}.
    Для региона, которого нет в базе, возвращает пустой словарь."""
    try:
        reply = query("HGETALL", KEY_PREFIX + region)
    except (OSError, RedisError, ValueError) as error:
        raise ApiError(503, f"feature store is unavailable: {error}")
    if not isinstance(reply, list):
        raise ApiError(503, "feature store returned an unexpected reply")
    bias = {}
    for field, value in zip(reply[0::2], reply[1::2]):
        try:
            index, number = int(field), float(value)
        except (TypeError, ValueError):
            continue  # посторонние поля в хеше не мешают
        if 0 <= index < n_classes and math.isfinite(number):
            bias[index] = number
    return bias
