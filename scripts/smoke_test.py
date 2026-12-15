"""Проверка поднятого контейнера без сторонних пакетов.

Ведёт себя как внешний проверяющий: узнаёт сигнатуру входа из метаданных
и строит запрос только по ней.

Запуск: python scripts/smoke_test.py [http://localhost:8080]
"""
import json
import sys
import time
import urllib.error
import urllib.request
from math import prod

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8080"


def call(path: str, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def wait_ready(timeout: float = 90) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if call("/v2/health/ready") == (200, {"ready": True}):
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit(f"сервис не стал готов за {timeout} с")


def check(condition: bool, message: str) -> None:
    print(("ok   " if condition else "FAIL ") + message)
    if not condition:
        sys.exit(1)


def main() -> None:
    wait_ready()
    check(call("/v2/health/live") == (200, {"live": True}), "GET /v2/health/live")
    status, server = call("/v2")
    check(status == 200 and {"name", "version", "extensions"} <= server.keys(), "GET /v2")

    status, listing = call("/v2/models")
    check(status == 200 and len(listing["models"]) == 1, "GET /v2/models")
    name = listing["models"][0]
    check(call(f"/v2/models/{name}/ready") == (200, {"name": name, "ready": True}), f"GET /v2/models/{name}/ready")

    status, meta = call(f"/v2/models/{name}")
    check(status == 200, f"GET /v2/models/{name}")
    tensor, output = meta["inputs"][0], meta["outputs"][0]
    print(f"     вход: {tensor}, выход: {output}")

    shape = [1 if dim == -1 else dim for dim in tensor["shape"]]
    request = {"id": "smoke", "inputs": [
        {"name": tensor["name"], "shape": shape, "datatype": tensor["datatype"], "data": [0.0] * prod(shape)}
    ]}
    started = time.perf_counter()
    status, body = call(f"/v2/models/{name}/infer", request)
    elapsed = time.perf_counter() - started
    check(status == 200, f"POST /v2/models/{name}/infer -> 200 за {elapsed:.2f} с")
    result = body["outputs"][0]
    expected = [1 if dim == -1 else dim for dim in output["shape"]]
    check(result["name"] == output["name"] and result["shape"] == expected
          and len(result["data"]) == prod(expected), "выход соответствует метаданным")
    check(body.get("id") == "smoke" and body["model_name"] == name, "id и model_name возвращены")

    request["inputs"][0]["data"] = [0.0]
    status, body = call(f"/v2/models/{name}/infer", request)
    check(status == 400 and isinstance(body.get("error"), str), "некорректный запрос -> 400 и поле error")
    status, body = call("/v2/models/unknown-model/infer", request)
    check(status == 404 and isinstance(body.get("error"), str), "неизвестная модель -> 404 и поле error")
    print("все проверки пройдены")


if __name__ == "__main__":
    main()
