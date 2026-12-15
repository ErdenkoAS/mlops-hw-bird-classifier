"""База признаков: клиент Redis на стандартной библиотеке и влияние признаков на ответ."""
import socket
import threading

import numpy as np
import pytest

from app import config
from tests.conftest import make_request

PASSWORD = "test-password"


class FakeRedis:
    """Минимальный сервер протокола RESP: AUTH и HGETALL. Хранит хеши в self.data."""

    def __init__(self):
        self.data = {}
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                connection, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(connection,), daemon=True).start()

    def _handle(self, connection):
        with connection, connection.makefile("rwb") as stream:
            authorized = False
            while True:
                header = stream.readline()
                if not header:
                    return
                args = []
                for _ in range(int(header[1:-2])):
                    length = int(stream.readline()[1:-2])
                    args.append(stream.read(length + 2)[:-2].decode())
                if args[0] == "AUTH":
                    authorized = args[-1] == PASSWORD
                    stream.write(b"+OK\r\n" if authorized else b"-WRONGPASS invalid username-password pair\r\n")
                elif not authorized:
                    stream.write(b"-NOAUTH Authentication required.\r\n")
                elif args[0] == "HGETALL":
                    items = [x for pair in self.data.get(args[1], {}).items() for x in pair]
                    stream.write(b"*%d\r\n" % len(items))
                    for item in items:
                        raw = str(item).encode()
                        stream.write(b"$%d\r\n%s\r\n" % (len(raw), raw))
                stream.flush()


@pytest.fixture()
def feature_db(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(config, "FEATURE_DB_HOST", "127.0.0.1")
    monkeypatch.setattr(config, "FEATURE_DB_PORT", fake.port)
    monkeypatch.setattr(config, "FEATURE_DB_USERNAME", "default")
    monkeypatch.setattr(config, "FEATURE_DB_PASSWORD", PASSWORD)
    yield fake
    fake.server.close()


def infer(client, infer_url, image, region=None):
    request = make_request(image)
    if region is not None:
        request["parameters"] = {"region": region}
    return client.post(infer_url, json=request)


def test_features_change_the_answer(client, infer_url, image, feature_db):
    feature_db.data["features:region:antarctica"] = {"211": "4.0", "221": "2.5", "note": "не число", "9999": "1"}
    plain = np.array(infer(client, infer_url, image).json()["outputs"][0]["data"])
    response = infer(client, infer_url, image, "antarctica")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["parameters"] == {"region": "antarctica", "features_applied": 2}
    delta = np.array(body["outputs"][0]["data"]) - plain
    assert delta[211] == pytest.approx(4.0, abs=1e-4)
    assert delta[221] == pytest.approx(2.5, abs=1e-4)
    assert np.abs(np.delete(delta, [211, 221])).max() < 1e-4

    # признак в базе изменился -> изменился ответ
    feature_db.data["features:region:antarctica"]["211"] = "-3.0"
    changed = np.array(infer(client, infer_url, image, "antarctica").json()["outputs"][0]["data"])
    assert (changed - plain)[211] == pytest.approx(-3.0, abs=1e-4)


def test_unknown_region_applies_nothing(client, infer_url, image, feature_db):
    plain = infer(client, infer_url, image).json()["outputs"][0]["data"]
    body = infer(client, infer_url, image, "nowhere").json()
    assert body["parameters"] == {"region": "nowhere", "features_applied": 0}
    assert body["outputs"][0]["data"] == plain


def test_request_without_region_does_not_touch_the_database(client, infer_url, image, monkeypatch):
    monkeypatch.setattr(config, "FEATURE_DB_HOST", "127.0.0.1")
    monkeypatch.setattr(config, "FEATURE_DB_PORT", 1)  # там никто не слушает
    response = infer(client, infer_url, image)
    assert response.status_code == 200
    assert "parameters" not in response.json()


def test_wrong_password_and_unreachable_database_return_503(client, infer_url, image, feature_db, monkeypatch):
    monkeypatch.setattr(config, "FEATURE_DB_PASSWORD", "wrong")
    response = infer(client, infer_url, image, "antarctica")
    assert response.status_code == 503 and "error" in response.json()
    monkeypatch.setattr(config, "FEATURE_DB_PORT", 1)
    response = infer(client, infer_url, image, "antarctica")
    assert response.status_code == 503 and "error" in response.json()


@pytest.mark.parametrize("region", ["", "a b", "x" * 65, "../etc", 5, ["antarctica"], {"a": 1}, True])
def test_invalid_region_returns_400(client, infer_url, image, feature_db, region):
    response = infer(client, infer_url, image, region)
    assert response.status_code == 400, response.text
    assert "error" in response.json()


def test_region_without_configured_database_returns_400(client, infer_url, image):
    response = infer(client, infer_url, image, "antarctica")
    assert response.status_code == 400
    assert "not configured" in response.json()["error"]
