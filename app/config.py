"""Настройки сервиса. Все значения можно переопределить переменными окружения."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SERVER_NAME = "bird-inference-server"
# Версия задаётся при сборке образа (ARG APP_VERSION) и видна в GET /v2.
SERVER_VERSION = os.getenv("APP_VERSION", "dev")

MODEL_NAME = os.getenv("MODEL_NAME", "bird-species-classifier")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model" / "model_fixed.onnx"))
# Как часто сервис проверяет, появился ли файл модели (секунды).
MODEL_POLL_SECONDS = float(os.getenv("MODEL_POLL_SECONDS", "2"))

# Число процессов, в которых считается модель: по одному на ядро.
# В образе задано явно (4 ядра проверяющего сервера): внутри контейнера
# os.cpu_count() показывает ядра хоста, а не лимит контейнера.
INFERENCE_WORKERS = max(1, int(os.getenv("INFERENCE_WORKERS", str(min(4, os.cpu_count() or 1)))))

# По умолчанию батч фиксирован и равен 1: метаданные объявляют вход [1, 3, 260, 260],
# и любой запрос, составленный строго по сигнатуре, сервис обязан принять.
# При MAX_BATCH_SIZE > 1 первая размерность объявляется переменной (-1),
# а запросы с батчем больше лимита получают 400.
MAX_BATCH_SIZE = max(1, int(os.getenv("MAX_BATCH_SIZE", "1")))
# Одна картинка 3x260x260 в JSON занимает до 4 МБ.
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(max(16, 8 * MAX_BATCH_SIZE) * 1024 * 1024)))
# База признаков (Redis). Если FEATURE_DB_HOST не задан, сервис работает без неё.
# Имя пользователя и пароль в Kubernetes приходят из Secret inference-db.
FEATURE_DB_HOST = os.getenv("FEATURE_DB_HOST", "")
FEATURE_DB_PORT = int(os.getenv("FEATURE_DB_PORT", "6379"))
FEATURE_DB_USERNAME = os.getenv("FEATURE_DB_USERNAME", "")
FEATURE_DB_PASSWORD = os.getenv("FEATURE_DB_PASSWORD", "")
FEATURE_DB_TIMEOUT = float(os.getenv("FEATURE_DB_TIMEOUT", "2"))

# Входные значения насыщаются до этого порога. Осмысленный вход после нормализации
# лежит в [-2.2, 2.7]; при |x| около 1e38 активации сети переполняют FP32.
INPUT_ABS_LIMIT = 1e30
