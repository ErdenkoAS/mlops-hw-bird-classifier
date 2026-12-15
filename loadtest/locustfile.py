"""Сценарий нагрузки для Locust.

Каждый виртуальный клиент без пауз отправляет запрос на предсказание и ждёт ответа
(закрытая модель нагрузки: новый запрос уходит только после ответа на предыдущий).
Тело запроса одно и то же, собирается один раз: одна «картинка» 3x260x260
со значениями из диапазона, который дают настоящие фото после подготовки.
"""
import json
import random

from locust import FastHttpUser, constant, task

MODEL = "bird-species-classifier"
SHAPE = [1, 3, 260, 260]
N_OUTPUTS = 525


def build_body() -> bytes:
    rng = random.Random(0)
    data = [round(rng.uniform(-2.0, 2.5), 4) for _ in range(3 * 260 * 260)]
    request = {"inputs": [{"name": "pixel_values", "shape": SHAPE, "datatype": "FP32", "data": data}]}
    return json.dumps(request).encode()


BODY = build_body()
HEADERS = {"Content-Type": "application/json"}


class InferenceClient(FastHttpUser):
    wait_time = constant(0)
    network_timeout = 120.0
    connection_timeout = 30.0

    @task
    def infer(self) -> None:
        with self.client.post(f"/v2/models/{MODEL}/infer", data=BODY, headers=HEADERS,
                              name="infer", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            try:
                size = len(response.json()["outputs"][0]["data"])
            except Exception as error:  # ответ не разобрался как JSON нужной формы
                response.failure(f"некорректный ответ: {error}")
                return
            if size != N_OUTPUTS:
                response.failure(f"в ответе {size} чисел вместо {N_OUTPUTS}")
