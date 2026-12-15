"""Настройки сервиса. Все значения можно переопределить переменными окружения."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SERVER_NAME = "bird-inference-server"
SERVER_VERSION = "1.0.0"

MODEL_NAME = os.getenv("MODEL_NAME", "bird-species-classifier")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "model" / "model_fixed.onnx"))

# По умолчанию батч фиксирован и равен 1: метаданные объявляют вход [1, 3, 260, 260],
# и любой запрос, составленный строго по сигнатуре, сервис обязан принять.
# При MAX_BATCH_SIZE > 1 первая размерность объявляется переменной (-1),
# а запросы с батчем больше лимита получают 400.
MAX_BATCH_SIZE = max(1, int(os.getenv("MAX_BATCH_SIZE", "1")))
# Одна картинка 3x260x260 в JSON занимает до 4 МБ.
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(max(16, 8 * MAX_BATCH_SIZE) * 1024 * 1024)))
# Входные значения насыщаются до этого порога. Осмысленный вход после нормализации
# лежит в [-2.2, 2.7]; при |x| около 1e38 активации сети переполняют FP32.
INPUT_ABS_LIMIT = 1e30
