# app/schemas.py
from typing import Optional, List
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


class Prediction(BaseModel):
    label: str
    score: float
    index: int


class PredictResponse(BaseModel):
    success: bool
    top1: Prediction
    topk: Optional[List[Prediction]] = None
    latency_ms: float


class ErrorResponse(BaseModel):
    detail: str