"""Схемы запросов и ответов Open Inference Protocol (REST, v2)."""
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StrictInt

Datatype = Literal[
    "BOOL", "UINT8", "UINT16", "UINT32", "UINT64",
    "INT8", "INT16", "INT32", "INT64",
    "FP16", "FP32", "FP64", "BYTES",
]
Parameters = Optional[Dict[str, Any]]


class ErrorResponse(BaseModel):
    error: str


class ServerLiveResponse(BaseModel):
    live: bool


class ServerReadyResponse(BaseModel):
    ready: bool


class ModelReadyResponse(BaseModel):
    name: str
    ready: bool


class ServerMetadataResponse(BaseModel):
    name: str
    version: str
    extensions: List[str]


class MetadataTensor(BaseModel):
    name: str
    datatype: Datatype
    shape: List[int]


class ModelMetadataResponse(BaseModel):
    name: str
    versions: List[str]
    platform: str
    inputs: List[MetadataTensor]
    outputs: List[MetadataTensor]


class ModelListResponse(BaseModel):
    models: List[str]


class RequestInput(BaseModel):
    name: str
    shape: List[StrictInt]
    datatype: Datatype
    parameters: Parameters = None
    data: List[Any] = Field(description="Тензор в row-major порядке: плоский или вложенный по shape")


class RequestOutput(BaseModel):
    name: str
    parameters: Parameters = None


class InferenceRequest(BaseModel):
    id: Optional[str] = None
    parameters: Parameters = None
    inputs: List[RequestInput] = Field(min_length=1)
    outputs: Optional[List[RequestOutput]] = None


class ResponseOutput(BaseModel):
    name: str
    shape: List[int]
    datatype: Datatype
    parameters: Parameters = None
    data: List[float]


class InferenceResponse(BaseModel):
    model_name: str
    model_version: Optional[str] = None
    id: Optional[str] = None
    parameters: Parameters = None
    outputs: List[ResponseOutput]
