# syntax=docker/dockerfile:1

# --- Сборка зависимостей -----------------------------------------------------
FROM python:3.12-slim AS builder
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --prefix=/install -r /tmp/requirements.lock

# --- Итоговый образ ----------------------------------------------------------
FROM python:3.12-slim

# Версия сервиса: попадает в образ при сборке и видна в ответе GET /v2.
ARG APP_VERSION=dev

# Модель считается в INFERENCE_WORKERS отдельных процессах, по одному на ядро
# тестового сервера. Каждому процессу достаточно одного потока BLAS: замер показал,
# что 4 потока не ускоряют запрос (0,50 с против 0,48 с), но тратят вчетверо больше CPU.
ENV PYTHONUNBUFFERED=1 \
    APP_VERSION=${APP_VERSION} \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    INFERENCE_WORKERS=4 \
    MODEL_PATH=/app/model/model_fixed.onnx

# pip в работающем сервисе не нужен; без него в SBOM остаются только зависимости сервиса.
RUN python -m pip uninstall -y pip \
    && useradd --system --uid 10001 --no-create-home app

COPY --from=builder /install /usr/local
WORKDIR /app
COPY app ./app
COPY model/model_fixed.onnx ./model/model_fixed.onnx

USER app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2).status != 200)"]

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
