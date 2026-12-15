"""REST-сервис инференса по Open Inference Protocol (KServe V2).

Спецификация: https://github.com/kserve/open-inference-protocol
"""
import logging
import threading
from math import prod
from contextlib import asynccontextmanager
from typing import Optional

from typing_extensions import Annotated

import numpy as np
from fastapi import FastAPI, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import config, features
from app.errors import ApiError
from app.model import ModelPool
from app.schemas import (
    ErrorResponse,
    InferenceRequest,
    InferenceResponse,
    ModelListResponse,
    ModelMetadataResponse,
    ModelReadyResponse,
    ServerLiveResponse,
    ServerMetadataResponse,
    ServerReadyResponse,
)
from app.tensors import parse_input

logger = logging.getLogger("uvicorn.error")


def load_model_when_available(state, stop: threading.Event) -> None:
    """Ждёт файл модели и загружает его. Работает в фоновом потоке.

    Сервис стартует и отвечает на /v2/health/live сразу, а готовым
    (/v2/health/ready) становится только после загрузки модели. Файла может ещё
    не быть: в Kubernetes его кладёт на том отдельный Job.
    """
    waiting_logged = False
    while not stop.is_set():
        path = config.MODEL_PATH
        if path.is_file():
            try:
                pool = ModelPool(path, config.INFERENCE_WORKERS)
            except Exception:
                logger.exception("failed to load model from %s, will retry", path)
            else:
                if stop.is_set():
                    pool.close()
                    return
                state.model = pool
                logger.info("model %s loaded from %s, inference processes: %d",
                            config.MODEL_NAME, path, pool.workers)
                return
        elif not waiting_logged:
            logger.info("waiting for model file %s", path)
            waiting_logged = True
        stop.wait(config.MODEL_POLL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    stop = threading.Event()
    loader = threading.Thread(target=load_model_when_available, args=(app.state, stop),
                              name="model-loader", daemon=True)
    loader.start()
    yield
    stop.set()
    loader.join(timeout=60)
    pool, app.state.model = app.state.model, None
    if pool is not None:
        pool.close()


app = FastAPI(
    title="Bird species classifier",
    description="Open Inference Protocol (V2) сервер для модели chriamue/bird-species-classifier",
    version=config.SERVER_VERSION,
    lifespan=lifespan,
)


# --- Ограничение размера тела запроса -------------------------------------

class BodyLimitMiddleware:
    """Отклоняет слишком большие тела до чтения, по заголовку Content-Length.
    Chunked-запросы без длины не принимаются: их размер заранее неизвестен."""

    def __init__(self, asgi_app, max_bytes: int) -> None:
        self.app = asgi_app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            length = headers.get(b"content-length")
            error = None
            if length is None:
                if b"transfer-encoding" in headers:
                    error = (411, "Content-Length header is required")
            elif not length.isdigit():
                error = (400, "invalid Content-Length header")
            elif int(length) > self.max_bytes:
                error = (413, f"request body is larger than {self.max_bytes} bytes")
            if error:
                response = JSONResponse({"error": error[1]}, status_code=error[0], headers={"Connection": "close"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


app.add_middleware(BodyLimitMiddleware, max_bytes=config.MAX_BODY_BYTES)


# --- Ошибки: протокол требует тело {"error": "<строка>"} -------------------

@app.exception_handler(ApiError)
async def api_error_handler(request: Request, exc: ApiError):
    return JSONResponse({"error": exc.message}, status_code=exc.status_code)


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # FastAPI по умолчанию отвечает 422 и {"detail": [...]}; приводим к формату протокола.
    parts = []
    for err in exc.errors()[:5]:
        location = ".".join(str(item) for item in err.get("loc", ()))
        parts.append(f"{location}: {err.get('msg', 'invalid value')}")
    return JSONResponse({"error": "invalid request: " + "; ".join(parts)}, status_code=400)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("unexpected error on %s %s", request.method, request.url.path)
    return JSONResponse({"error": "internal server error"}, status_code=500)


# --- Вспомогательные функции ------------------------------------------------

# В OpenAPI допустимые значения перечислены через enum: клиент или фаззер, который
# строит запросы по схеме, сразу знает имя модели. Тип остаётся str, поэтому
# на любое другое имя сервис отвечает 404 в формате протокола, а не ошибкой валидации.
ModelName = Annotated[str, Path(description="Имя модели", json_schema_extra={"enum": [config.MODEL_NAME]})]
ModelVersion = Annotated[str, Path(description="Версия модели", json_schema_extra={"enum": [config.MODEL_VERSION]})]

NOT_FOUND = {404: {"model": ErrorResponse, "description": "Модель или версия не найдена"}}
BAD_REQUEST = {400: {"model": ErrorResponse, "description": "Некорректный запрос"}}


def _get_model(request: Request, model_name: str, model_version: Optional[str]) -> ModelPool:
    if model_name != config.MODEL_NAME:
        raise ApiError(404, f"model '{model_name}' not found")
    if model_version is not None and model_version != config.MODEL_VERSION:
        raise ApiError(404, f"version '{model_version}' of model '{model_name}' not found")
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise ApiError(503, f"model '{model_name}' is not ready")
    return model


def _advertised(spec) -> dict:
    """Сигнатура тензора для метаданных: при фиксированном батче первая размерность равна 1."""
    batch = 1 if config.MAX_BATCH_SIZE == 1 else -1
    return {"name": spec.name, "datatype": spec.datatype, "shape": [batch, *spec.shape[1:]]}


def _metadata(request: Request, model_name: str, model_version: Optional[str]) -> dict:
    model = _get_model(request, model_name, model_version)
    return {
        "name": config.MODEL_NAME,
        "versions": [config.MODEL_VERSION],
        "platform": "onnx_onnxv1",
        "inputs": [_advertised(model.input)],
        "outputs": [_advertised(model.output)],
    }


def _ready(request: Request, model_name: str, model_version: Optional[str]) -> dict:
    _get_model(request, model_name, model_version)
    return {"name": config.MODEL_NAME, "ready": True}


def _infer(request: Request, model_name: str, model_version: Optional[str], body: InferenceRequest) -> dict:
    model = _get_model(request, model_name, model_version)

    names = [tensor.name for tensor in body.inputs]
    if names != [model.input.name]:
        raise ApiError(400, f"model expects exactly one input named '{model.input.name}', got {names}")
    for output in body.outputs or []:
        if output.name != model.output.name:
            raise ApiError(400, f"unknown output '{output.name}', model has only '{model.output.name}'")

    # Признаки региона читаются до расчёта: если база недоступна, полсекунды не тратятся.
    region = features.parse_region(body.parameters)
    bias = features.region_bias(region, model.output.shape[-1]) if region is not None else {}

    x = parse_input(body.inputs[0], model.input, config.MAX_BATCH_SIZE, config.INPUT_ABS_LIMIT)
    # nan_to_num — страховка: JSON не умеет передавать NaN и Infinity,
    # а ответ на корректный по сигнатуре запрос обязан сериализоваться.
    logits = np.nan_to_num(model.predict(x))
    for index, value in bias.items():
        logits[:, index] += value
    logits = np.nan_to_num(logits)

    return {
        "model_name": config.MODEL_NAME,
        "model_version": config.MODEL_VERSION,
        "id": body.id,
        "parameters": {"region": region, "features_applied": len(bias)} if region is not None else None,
        "outputs": [
            {
                "name": model.output.name,
                "shape": list(logits.shape),
                "datatype": model.output.datatype,
                "data": logits.ravel().tolist(),
            }
        ],
    }


# --- Эндпоинты: сервер ------------------------------------------------------

@app.get("/v2/health/live", response_model=ServerLiveResponse, tags=["health"])
async def server_live():
    return {"live": True}


@app.get("/v2/health/ready", response_model=ServerReadyResponse, tags=["health"])
async def server_ready(request: Request):
    ready = getattr(request.app.state, "model", None) is not None
    return JSONResponse({"ready": ready}, status_code=200 if ready else 503)


@app.get("/v2", response_model=ServerMetadataResponse, tags=["metadata"])
async def server_metadata():
    return {"name": config.SERVER_NAME, "version": config.SERVER_VERSION, "extensions": []}


@app.get("/v2/models", response_model=ModelListResponse, tags=["metadata"])
async def model_list():
    """Не входит в базовый протокол; позволяет узнать имя модели без документации."""
    return {"models": [config.MODEL_NAME]}


# --- Эндпоинты: модель (с версией в пути и без неё) -------------------------

@app.get("/v2/models/{model_name}", response_model=ModelMetadataResponse, responses=NOT_FOUND, tags=["metadata"])
async def model_metadata(request: Request, model_name: ModelName):
    return _metadata(request, model_name, None)


@app.get("/v2/models/{model_name}/versions/{model_version}", response_model=ModelMetadataResponse,
         responses=NOT_FOUND, tags=["metadata"])
async def model_version_metadata(request: Request, model_name: ModelName, model_version: ModelVersion):
    return _metadata(request, model_name, model_version)


@app.get("/v2/models/{model_name}/ready", response_model=ModelReadyResponse, responses=NOT_FOUND, tags=["health"])
async def model_ready(request: Request, model_name: ModelName):
    return _ready(request, model_name, None)


@app.get("/v2/models/{model_name}/versions/{model_version}/ready", response_model=ModelReadyResponse,
         responses=NOT_FOUND, tags=["health"])
async def model_version_ready(request: Request, model_name: ModelName, model_version: ModelVersion):
    return _ready(request, model_name, model_version)


# Обработчики инференса объявлены через def, а не async def: FastAPI выполняет их
# в пуле потоков, и ожидание расчёта не блокирует health-эндпоинты.

@app.post("/v2/models/{model_name}/infer", response_model=InferenceResponse, response_model_exclude_none=True,
          responses={**BAD_REQUEST, **NOT_FOUND}, tags=["inference"])
def model_infer(request: Request, model_name: ModelName, body: InferenceRequest):
    return _infer(request, model_name, None, body)


@app.post("/v2/models/{model_name}/versions/{model_version}/infer", response_model=InferenceResponse,
          response_model_exclude_none=True, responses={**BAD_REQUEST, **NOT_FOUND}, tags=["inference"])
def model_version_infer(request: Request, model_name: ModelName, model_version: ModelVersion, body: InferenceRequest):
    return _infer(request, model_name, model_version, body)


# --- OpenAPI ----------------------------------------------------------------
# Схема запроса сужается до сигнатуры загруженной модели: имя входа, тип, shape,
# длина data и диапазон FP32. Запрос, который проходит эту схему, сервис принимает.

FP32_MAX = float(np.finfo(np.float32).max)


def _narrow_to_model(schemas: dict, model: ModelPool) -> None:
    rest = model.input.shape[1:]
    per_item = prod(rest)
    max_batch = config.MAX_BATCH_SIZE
    tensor = schemas["RequestInput"]["properties"]
    tensor["name"] = {"type": "string", "enum": [model.input.name], "title": "Name"}
    tensor["datatype"] = {"type": "string", "enum": [model.input.datatype], "title": "Datatype"}
    if max_batch == 1:
        tensor["shape"] = {"type": "array", "items": {"type": "integer"}, "enum": [[1, *rest]], "title": "Shape"}
    else:
        tensor["shape"] = {
            "type": "array",
            "prefixItems": [{"type": "integer", "minimum": 1, "maximum": max_batch}]
            + [{"type": "integer", "enum": [dim]} for dim in rest],
            "items": False,
            "minItems": len(rest) + 1,
            "maxItems": len(rest) + 1,
            "title": "Shape",
        }
    tensor["data"] = {
        "type": "array",
        "items": {"type": "number", "minimum": -FP32_MAX, "maximum": FP32_MAX},
        "minItems": per_item,
        "maxItems": per_item * max_batch,
        "title": "Data",
        "description": "Плоский массив в row-major порядке, число элементов равно произведению shape. "
                       "Сервис принимает и вложенный массив той же формы.",
    }
    schemas["RequestOutput"]["properties"]["name"] = {"type": "string", "enum": [model.output.name], "title": "Name"}
    schemas["InferenceRequest"]["properties"]["inputs"]["maxItems"] = 1


def custom_openapi() -> dict:
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
    for path_item in schema["paths"].values():
        for operation in path_item.values():
            # 422 сервис никогда не возвращает: ошибки валидации приходят как 400
            operation.get("responses", {}).pop("422", None)
    schemas = schema.get("components", {}).get("schemas", {})
    for name in ("HTTPValidationError", "ValidationError"):
        schemas.pop(name, None)
    model = getattr(app.state, "model", None)
    if model is None:
        return schema  # модель ещё не загружена, схему не кэшируем
    _narrow_to_model(schemas, model)
    app.openapi_schema = schema
    return schema


app.openapi = custom_openapi
