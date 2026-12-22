"""Hợp đồng suy luận đơn chuỗi và khung demo tương tác `Gradio` / Notebook cho Giai đoạn 6.

Thuộc bước kiểm chứng & trình diễn sau luồng `data -> train -> evaluate` (kế hoạch 8 giai đoạn).
Phụ trách: TV3 (`Evaluation, XAI & Demo Lead`, TV2 hỗ trợ tích hợp checkpoint mô hình).
Ràng buộc chính: xác thực đầu vào chặt bằng `Pydantic`, bảo đảm đầu ra hữu hạn, đúng `horizon`,
không âm (`>= 0.0`), chạy hoàn toàn cục bộ (offline) không cần hạ tầng web server phức tạp.
"""

from __future__ import annotations

import datetime
import math
import time
from collections.abc import Callable

from pydantic import BaseModel, Field, field_validator

from m5_forecasting import __version__
from m5_forecasting.config import M5_FORECAST_HORIZON


class ForecastRequest(BaseModel):
    """Dữ liệu đầu vào đã xác thực cho dự báo một chuỗi theo chân trời `horizon`."""

    store_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)
    start_date: str
    horizon: int = Field(default=M5_FORECAST_HORIZON, ge=1, le=M5_FORECAST_HORIZON)
    recent_sales: list[float] = Field(..., min_length=7)
    sell_price: float | None = Field(default=None, gt=0.0)

    @field_validator("store_id", "item_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Loại bỏ khoảng trắng thừa và từ chối định danh rỗng."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Identifier must not be blank or whitespace")
        return stripped

    @field_validator("start_date")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        """Kiểm tra `start_date` đúng định dạng ngày ISO `YYYY-MM-DD`."""
        datetime.date.fromisoformat(value)
        return value

    @field_validator("recent_sales")
    @classmethod
    def _validate_recent_sales(cls, values: list[float]) -> list[float]:
        """Đảm bảo mọi giá trị doanh số gần đây đều hữu hạn và không âm."""
        for idx, val in enumerate(values):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"recent_sales[{idx}] must be finite and >= 0.0, got {val!r}"
                )
        return [float(v) for v in values]

    @field_validator("sell_price")
    @classmethod
    def _validate_sell_price(cls, value: float | None) -> float | None:
        """Từ chối `sell_price` không hữu hạn (`NaN`/`Inf`) khi được truyền vào."""
        if value is not None and not math.isfinite(value):
            raise ValueError("sell_price must be finite when provided")
        return value


class ForecastResponse(BaseModel):
    """Kết quả dự báo đơn chuỗi đã xác thực kèm phiên bản mô hình và thời gian chạy."""

    store_id: str
    item_id: str
    horizon: int
    predictions: list[float]
    model_version: str
    elapsed_ms: float


def _default_seasonal_naive_predictor(request: ForecastRequest) -> list[float]:
    """Bộ dự báo nền seasonal-naive 7 ngày tất định, không âm từ doanh số gần nhất."""
    # Lặp lại chu kỳ 7 ngày cuối để giữ mùa vụ tuần làm baseline mặc định khi chưa nạp model.
    weekly_cycle = request.recent_sales[-7:]
    return [
        max(0.0, float(weekly_cycle[step % len(weekly_cycle)]))
        for step in range(request.horizon)
    ]


def predict_single_series(
    request: ForecastRequest,
    predictor: Callable[[ForecastRequest], list[float]] | None = None,
) -> ForecastResponse:
    """Thực thi dự báo cho một cặp `(store_id, item_id)` dùng chung cho Notebook và Gradio Demo.

    Tham số:
        request: Đối tượng `ForecastRequest` đã được `Pydantic` xác thực đầu vào.
        predictor: Hàm suy luận tùy chọn nhận `ForecastRequest` và trả `list[float]`.
            Nếu để `None`, dùng `_default_seasonal_naive_predictor` làm baseline mặc định.

    Trả về:
        `ForecastResponse` chứa danh sách dự báo không âm đúng độ dài `request.horizon`.

    Ngoại lệ:
        ValueError: Nếu `predictor` trả về đầu ra sai độ dài, không phải số hoặc chứa `NaN`/`Inf`.
    """
    model_loaded = predictor is not None
    active_predictor = predictor if predictor is not None else _default_seasonal_naive_predictor
    model_version = f"{__version__}-baseline" if not model_loaded else __version__

    # Đo thời gian suy luận bằng đồng hồ đơn điệu độ phân giải nano-giây.
    start_ns = time.perf_counter_ns()
    raw_preds = active_predictor(request)
    try:
        float_preds = [float(v) for v in raw_preds]
    except (TypeError, ValueError) as exc:
        raise ValueError("Predictor returned non-finite or invalid-length output.") from exc

    # Kiểm tra hợp đồng đầu ra để ngăn predictor trả thiếu/thừa ngày hoặc `NaN`/`Inf`.
    if len(float_preds) != request.horizon or not all(math.isfinite(v) for v in float_preds):
        raise ValueError("Predictor returned non-finite or invalid-length output.")

    # Doanh số bán lẻ không thể âm nên kẹp sàn tại `0.0`.
    clipped = [max(0.0, v) for v in float_preds]
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    return ForecastResponse(
        store_id=request.store_id,
        item_id=request.item_id,
        horizon=request.horizon,
        predictions=clipped,
        model_version=model_version,
        elapsed_ms=round(elapsed_ms, 4),
    )


def launch_demo(
    predictor: Callable[[ForecastRequest], list[float]] | None = None,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Khởi chạy giao diện demo tương tác `Gradio` cục bộ (offline) cho buổi bảo vệ Giai đoạn 6.

    Tham số:
        predictor: Hàm suy luận mô hình đã huấn luyện (mặc định dùng baseline seasonal-naive).
        server_name: Địa chỉ host lắng nghe cục bộ.
        server_port: Cổng HTTP của giao diện `Gradio`.
        share: Có tạo đường dẫn chia sẻ công khai hay không (mặc định `False` để chạy offline).

    Ngoại lệ:
        ImportError: Nếu chưa cài đặt gói `gradio`.
    """
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "gradio is required to launch the interactive demo. Install with `pip install gradio`."
        ) from exc

    def _forecast_ui(store_id: str, item_id: str, start_date: str, horizon: int) -> str:
        """Gọi `predict_single_series` để hiển thị chuỗi dự báo trên giao diện `Gradio`."""
        # Khung Giai đoạn 6: tạm truyền 7 ngày toàn 0 để kiểm thử kết nối UI trước khi gắn model.
        req = ForecastRequest(
            store_id=store_id,
            item_id=item_id,
            start_date=start_date,
            horizon=int(horizon),
            recent_sales=[0.0] * 7,
        )
        resp = predict_single_series(req, predictor=predictor)
        return ", ".join(f"{p:.2f}" for p in resp.predictions)

    demo = gr.Interface(
        fn=_forecast_ui,
        inputs=[
            gr.Textbox(value="CA_1", label="Store ID"),
            gr.Textbox(value="HOBBIES_1_001", label="Item ID"),
            gr.Textbox(value="2016-04-25", label="Start Date"),
            gr.Slider(minimum=1, maximum=28, step=1, value=28, label="Horizon (days)"),
        ],
        outputs=gr.Textbox(label="Forecast (units/day)"),
        title="M5 Forecasting Local Demo (Stage 6)",
    )
    demo.launch(server_name=server_name, server_port=server_port, share=share)
