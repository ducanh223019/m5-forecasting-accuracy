"""FastAPI REST serving contract and guarded Gradio interactive demo stub."""

from __future__ import annotations

import datetime
import math
import time
from collections.abc import Callable
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from m5_forecasting import __version__
from m5_forecasting.config import M5_FORECAST_HORIZON


class ForecastRequest(BaseModel):
    """Validated inference payload for single-series horizon forecasting."""

    store_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)
    start_date: str
    horizon: int = Field(default=M5_FORECAST_HORIZON, ge=1, le=M5_FORECAST_HORIZON)
    recent_sales: list[float] = Field(..., min_length=7)
    sell_price: float | None = Field(default=None, gt=0.0)

    @field_validator("store_id", "item_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Identifier must not be blank or whitespace")
        return stripped

    @field_validator("start_date")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        datetime.date.fromisoformat(value)
        return value

    @field_validator("recent_sales")
    @classmethod
    def _validate_recent_sales(cls, values: list[float]) -> list[float]:
        for idx, val in enumerate(values):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"recent_sales[{idx}] must be finite and >= 0.0, got {val!r}"
                )
        return [float(v) for v in values]

    @field_validator("sell_price")
    @classmethod
    def _validate_sell_price(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("sell_price must be finite when provided")
        return value


class ForecastResponse(BaseModel):
    """Validated forecast response payload."""

    store_id: str
    item_id: str
    horizon: int
    predictions: list[float]
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    """API health status payload."""

    status: Literal["ok"]
    model_loaded: bool
    version: str


def _default_seasonal_naive_predictor(request: ForecastRequest) -> list[float]:
    """Deterministic 7-day seasonal-naive non-negative baseline from recent sales."""
    weekly_cycle = request.recent_sales[-7:]
    return [
        max(0.0, float(weekly_cycle[step % len(weekly_cycle)]))
        for step in range(request.horizon)
    ]


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats and exception objects for JSON responses."""
    if isinstance(value, float):
        return str(value) if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, BaseException):
        return str(value)
    return value


def create_app(
    predictor: Callable[[ForecastRequest], list[float]] | None = None,
) -> FastAPI:
    """Create the FastAPI application with ``GET /health`` and ``POST /predict``."""
    model_loaded = predictor is not None
    active_predictor = predictor if predictor is not None else _default_seasonal_naive_predictor
    model_version = f"{__version__}-baseline" if not model_loaded else __version__

    api = FastAPI(
        title="M5 Forecasting API",
        version=__version__,
        description="Benchmark-integrity M5 hierarchical retail demand forecasting service.",
    )

    @api.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        _ = request
        sanitized = _sanitize_json_value(exc.errors())
        encoded = jsonable_encoder(
            sanitized,
            custom_encoder={float: lambda v: str(v) if not math.isfinite(v) else v},
        )
        return JSONResponse(status_code=422, content={"detail": encoded})

    @api.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=model_loaded,
            version=__version__,
        )

    @api.post("/predict", response_model=ForecastResponse)
    def predict(request: ForecastRequest) -> ForecastResponse:
        start_ns = time.perf_counter_ns()
        raw_preds = active_predictor(request)
        try:
            float_preds = [float(v) for v in raw_preds]
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=500,
                detail="Predictor returned non-finite or invalid-length output.",
            ) from exc
        if len(float_preds) != request.horizon or not all(
            math.isfinite(v) for v in float_preds
        ):
            raise HTTPException(
                status_code=500,
                detail="Predictor returned non-finite or invalid-length output.",
            )
        clipped = [max(0.0, v) for v in float_preds]
        latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return ForecastResponse(
            store_id=request.store_id,
            item_id=request.item_id,
            horizon=request.horizon,
            predictions=clipped,
            model_version=model_version,
            latency_ms=round(latency_ms, 4),
        )

    return api


app = create_app()


def launch_demo(
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Guarded Gradio interactive demo stub for Stage 6 live defense."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "gradio is required to launch the interactive demo. Install with `pip install gradio`."
        ) from exc

    def _forecast_ui(store_id: str, item_id: str, start_date: str, horizon: int) -> str:
        req = ForecastRequest(
            store_id=store_id,
            item_id=item_id,
            start_date=start_date,
            horizon=int(horizon),
            recent_sales=[0.0] * 7,
        )
        preds = _default_seasonal_naive_predictor(req)
        return ", ".join(f"{p:.2f}" for p in preds)

    demo = gr.Interface(
        fn=_forecast_ui,
        inputs=[
            gr.Textbox(value="CA_1", label="Store ID"),
            gr.Textbox(value="HOBBIES_1_001", label="Item ID"),
            gr.Textbox(value="2016-04-25", label="Start Date"),
            gr.Slider(minimum=1, maximum=28, step=1, value=28, label="Horizon (days)"),
        ],
        outputs=gr.Textbox(label="Forecast (units/day)"),
        title="M5 Forecasting Demo (Stage 6 Stub)",
    )
    demo.launch(server_name=server_name, server_port=server_port, share=share)
