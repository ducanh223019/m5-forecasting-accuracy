"""Hợp đồng suy luận đơn chuỗi và khung demo tương tác `Gradio` / Notebook cho Giai đoạn 6.

Thuộc bước kiểm chứng & trình diễn sau luồng `data -> train -> evaluate` (kế hoạch 8 giai đoạn).
Phụ trách: TV3 (`Evaluation, XAI & Demo Lead`, TV2 hỗ trợ tích hợp checkpoint mô hình).
Ràng buộc chính: xác thực đầu vào chặt bằng `Pydantic`, bảo đảm đầu ra hữu hạn, đúng `horizon`,
không âm (`>= 0.0`), chạy hoàn toàn cục bộ (offline) không cần hạ tầng web server phức tạp.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from m5_forecasting import __version__
from m5_forecasting.config import M5_FORECAST_HORIZON, M5Paths

# Mô hình cuối chỉ có đặc trưng cho đúng một kỳ: 28 ngày của tập Test, ngay sau `d_1913`.
_TRAIN_END = 1913
_FORECAST_START = datetime.date(2016, 4, 25)
_HISTORY_DAYS = 28
_EXAMPLES = (("CA_1", "FOODS_3_064"), ("CA_1", "HOBBIES_1_006"))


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
                raise ValueError(f"recent_sales[{idx}] must be finite and >= 0.0, got {val!r}")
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
        max(0.0, float(weekly_cycle[step % len(weekly_cycle)])) for step in range(request.horizon)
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


class E08Demo:
    """Mô hình `E08` cuối cùng cùng dữ liệu cần để dự báo, so sánh và giải thích từng chuỗi.

    Ưu tiên đọc ma trận đặc trưng đã khóa (`features_test.npy`) bằng ánh xạ bộ nhớ; nếu bản sao
    repo chưa có tệp `.npy` (bị `.gitignore` bỏ qua), tự dựng lại đúng ma trận đặc trưng nhân quả
    từ `d_1..d_1913` trong bộ nhớ mà không đọc nhãn Test hay thay đổi thư mục `reports/final_E08/`.
    """

    def __init__(self, paths: M5Paths | None = None) -> None:
        """Nạp mô hình, đặc trưng, lịch, giá và doanh số quanh mốc dự báo."""
        import pandas as pd
        import xgboost as xgb

        self.paths = paths or M5Paths.from_root()
        final_dir = self.paths.reports_dir / "final_E08"
        raw = self.paths.raw_data_dir
        model_path, feature_path = final_dir / "e08_final.ubj", final_dir / "features_test.npy"
        meta_path = self.paths.models_dir / "e08_xgboost_meta.json"
        required = (
            model_path,
            meta_path,
            raw / "sales_train_validation.csv",
            raw / "calendar.csv",
            raw / "sell_prices.csv",
        )
        missing = [str(f) for f in required if not f.exists()]
        if missing:
            raise FileNotFoundError("Thiếu tệp đầu vào để khởi tạo E08Demo: " + ", ".join(missing))

        self.booster = xgb.Booster()
        self.booster.load_model(model_path)
        self.booster.set_param({"device": "cpu"})
        meta = json.loads(meta_path.read_text("utf-8"))
        self.feature_names: list[str] = list(meta["feature_names"])

        history = [f"d_{d}" for d in range(_TRAIN_END - _HISTORY_DAYS + 1, _TRAIN_END + 1)]
        future = [f"d_{d}" for d in range(_TRAIN_END + 1, _TRAIN_END + M5_FORECAST_HORIZON + 1)]
        keys = ["item_id", "store_id"]

        if feature_path.exists():
            self.features = np.load(feature_path, mmap_mode="r")
            sales = pd.read_csv(raw / "sales_train_validation.csv", usecols=keys + history)
            calendar = pd.read_csv(raw / "calendar.csv", usecols=["d", "wm_yr_wk"])
            prices = pd.read_csv(raw / "sell_prices.csv")
        else:
            # Tái tạo ma trận đặc trưng kỳ Test hoàn toàn nhân quả từ `d_1..d_1913` trong RAM
            # (28 ngày tương lai điền 0 giả như `final_test.load_inputs`), không mở nhãn Test.
            from m5_forecasting.stage5 import E08_SPEC, _ValOnlyFeatureStore
            from m5_forecasting.train import build_price_matrix

            sales_full = pd.read_csv(raw / "sales_train_validation.csv")
            calendar = pd.read_csv(raw / "calendar.csv")
            prices = pd.read_csv(raw / "sell_prices.csv")
            day_cols = [f"d_{d}" for d in range(1, _TRAIN_END + M5_FORECAST_HORIZON + 1)]
            ids = sales_full[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]]
            known_sales = sales_full[day_cols[:_TRAIN_END]].to_numpy(dtype=np.float32)
            padded_sales = np.concatenate(
                [known_sales, np.zeros((len(ids), M5_FORECAST_HORIZON), dtype=np.float32)],
                axis=1,
            )
            price_mat = build_price_matrix(ids, calendar, prices, day_cols)
            store = _ValOnlyFeatureStore(
                ids,
                calendar,
                padded_sales,
                price_mat,
                day_cols,
                rolling_windows=(7, 14, 28, 56),
            )
            store.vocab_train_idx = np.arange(_TRAIN_END)
            try:
                mats = store.build_fold_matrices(
                    np.array([_TRAIN_END - 1]),
                    np.arange(_TRAIN_END, _TRAIN_END + M5_FORECAST_HORIZON),
                    E08_SPEC,
                )
            finally:
                store.vocab_train_idx = None
            if list(mats["feature_names"]) != self.feature_names:
                raise ValueError("Danh sách đặc trưng dựng cho E08Demo không khớp metadata E08.")
            self.features = np.asarray(mats["X_va"], dtype=np.float32)
            sales = sales_full[keys + history]

        self.index = {
            (store, item): row
            for row, (item, store) in enumerate(zip(sales["item_id"], sales["store_id"]))
        }
        self.history = sales[history].to_numpy(dtype=np.float64)
        self.stores = sorted(sales["store_id"].unique())
        self.items = sorted(sales["item_id"].unique())

        # Doanh số thật của kỳ Test chỉ để hiển thị; Test đã được mở và chấm trước đó.
        self.actual: np.ndarray | None = None
        if (raw / "sales_train_evaluation.csv").exists():
            truth = pd.read_csv(raw / "sales_train_evaluation.csv", usecols=keys + future)
            aligned = sales[keys].merge(truth, on=keys, how="left", validate="one_to_one")
            self.actual = aligned[future].to_numpy(dtype=np.float64)

        week_of_day = dict(zip(calendar["d"], calendar["wm_yr_wk"]))
        self.weeks = [int(week_of_day[d]) for d in future]
        prices = prices[prices["wm_yr_wk"].isin(self.weeks)]
        self.prices = {
            (store, item, int(week)): float(price)
            for store, item, week, price in prices.itertuples(index=False)
        }
        self.dates = [
            (_FORECAST_START + datetime.timedelta(days=h)).isoformat()
            for h in range(M5_FORECAST_HORIZON)
        ]

    def series_index(self, store_id: str, item_id: str) -> int:
        """Vị trí của cặp `(store_id, item_id)` trong dữ liệu; lỗi rõ ràng nếu không tồn tại."""
        try:
            return self.index[(store_id, item_id)]
        except KeyError:
            raise ValueError(f"Không có chuỗi ({store_id}, {item_id}) trong dữ liệu.") from None

    def recent_sales(self, store_id: str, item_id: str) -> list[float]:
        """Doanh số 28 ngày cuối trước kỳ dự báo."""
        return self.history[self.series_index(store_id, item_id)].tolist()

    def _rows(self, series: int) -> np.ndarray:
        # Ma trận đặc trưng xếp theo ngày: hàng `h * số_chuỗi + chuỗi`.
        return np.asarray(self.features[series :: len(self.index)], dtype=np.float32)

    def predict(self, request: ForecastRequest) -> list[float]:
        """Dự báo `request.horizon` ngày đầu bằng `E08`, đúng cách xử lý sau như khi chấm Test."""
        import xgboost as xgb

        if datetime.date.fromisoformat(request.start_date) != _FORECAST_START:
            raise ValueError(f"Mô hình cuối chỉ dự báo từ ngày {_FORECAST_START.isoformat()}.")
        series = self.series_index(request.store_id, request.item_id)
        pred = np.clip(self.booster.predict(xgb.DMatrix(self._rows(series))), 0.0, None)
        # Ngày chưa có giá niêm yết nghĩa là mặt hàng chưa mở bán.
        released = [(request.store_id, request.item_id, w) in self.prices for w in self.weeks]
        pred = np.where(released, pred, 0.0)
        return pred[: request.horizon].astype(float).tolist()

    def explain(self, store_id: str, item_id: str, day: int | float) -> Any:
        """SHAP của ngày thứ `day` (1..28), ở thang log: `exp(f(x))` là dự báo trước khi cắt."""
        import shap
        import xgboost as xgb

        if isinstance(day, bool) or day is None:
            raise ValueError(
                f"Ngày giải thích phải nằm trong 1..{M5_FORECAST_HORIZON}, nhận {day!r}."
            )
        if isinstance(day, float):
            if not math.isfinite(day) or not day.is_integer():
                raise ValueError(
                    "Ngày giải thích phải là số nguyên trong "
                    f"1..{M5_FORECAST_HORIZON}, nhận {day!r}."
                )
            day_idx = int(day)
        elif isinstance(day, (int, np.integer)):
            day_idx = int(day)
        else:
            try:
                day_idx = int(day)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Ngày giải thích phải nằm trong 1..{M5_FORECAST_HORIZON}, nhận {day!r}."
                ) from exc
        if not 1 <= day_idx <= M5_FORECAST_HORIZON:
            raise ValueError(
                f"Ngày giải thích phải nằm trong 1..{M5_FORECAST_HORIZON}, nhận {day!r}."
            )
        row = self._rows(self.series_index(store_id, item_id))[day_idx - 1 : day_idx]
        contributions = self.booster.predict(xgb.DMatrix(row), pred_contribs=True)[0]
        return shap.Explanation(
            values=contributions[:-1],
            base_values=float(contributions[-1]),
            data=row[0],
            feature_names=self.feature_names,
        )


def forecast_view(demo: E08Demo, store_id: str, item_id: str, horizon: float) -> tuple:
    """Trả về (tóm tắt Markdown, biểu đồ dự báo, bảng theo ngày) cho một chuỗi."""
    import pandas as pd
    from matplotlib.figure import Figure

    clean_store = store_id.strip() if isinstance(store_id, str) else ""
    clean_item = item_id.strip() if isinstance(item_id, str) else ""
    try:
        recent = demo.recent_sales(clean_store, clean_item) if (clean_store and clean_item) else []
        request = ForecastRequest(
            store_id=clean_store,
            item_id=clean_item,
            start_date=_FORECAST_START.isoformat(),
            horizon=horizon,
            recent_sales=recent,
        )
        response = predict_single_series(request, predictor=demo.predict)
    except ValueError as exc:  # gồm cả `pydantic.ValidationError`
        return f"**Đầu vào bị từ chối:**\n\n```\n{exc}\n```", None, None

    h = request.horizon
    series = demo.series_index(request.store_id, request.item_id)
    model = np.array(response.predictions)
    naive = np.array(_default_seasonal_naive_predictor(request))
    actual = None if demo.actual is None else demo.actual[series, :h]

    figure = Figure(figsize=(11, 4), layout="constrained")
    axis = figure.subplots()
    past = np.arange(-_HISTORY_DAYS + 1, 1)
    days = np.arange(1, h + 1)
    axis.plot(past, demo.history[series], color="0.35", label="Lịch sử 28 ngày")
    if actual is not None:
        axis.plot(days, actual, color="black", linestyle="--", label="Thực tế (đã mở Test)")
    axis.plot(days, naive, color="tab:orange", label="Seasonal Naive")
    axis.plot(days, model, color="tab:blue", linewidth=2.2, label="E08")
    axis.axvline(0.5, color="0.7", linewidth=1)
    axis.set_title(f"{request.item_id} tại {request.store_id}")
    axis.set_xlabel(f"Ngày so với mốc dự báo (ngày 1 = {_FORECAST_START:%d/%m/%Y})")
    axis.set_ylabel("Số lượng bán (cái/ngày)")
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper left", ncols=4, fontsize=8)

    table = pd.DataFrame(
        {"Ngày": demo.dates[:h], "E08": model.round(2), "Seasonal Naive": naive.round(2)}
    )
    lines = [f"**Tổng {h} ngày:** E08 {model.sum():.1f} · Seasonal Naive {naive.sum():.1f}"]
    if actual is not None:
        table["Thực tế"] = actual.astype(int)
        lines[0] += f" · Thực tế {actual.sum():.0f}"
        lines.append(
            f"**Sai số tuyệt đối trung bình mỗi ngày (riêng chuỗi này):** "
            f"E08 {np.abs(model - actual).mean():.2f} · "
            f"Seasonal Naive {np.abs(naive - actual).mean():.2f}"
        )
    lines.append(f"Thời gian dự báo: {response.elapsed_ms:.1f} ms")
    return "\n\n".join(lines), figure, table


def waterfall_view(demo: E08Demo, store_id: str, item_id: str, day: float | None) -> Any:
    """Biểu đồ SHAP waterfall của một ngày trong kỳ dự báo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    clean_store = store_id.strip() if isinstance(store_id, str) else ""
    clean_item = item_id.strip() if isinstance(item_id, str) else ""
    try:
        explanation = demo.explain(clean_store, clean_item, day)  # type: ignore[arg-type]
    except ValueError:
        return None
    day_idx = int(day)  # type: ignore[arg-type]
    plt.close("all")
    shap.plots.waterfall(explanation, max_display=12, show=False)
    figure = plt.gcf()
    figure.set_size_inches(10, 6)
    figure.suptitle(
        f"Ngày {demo.dates[day_idx - 1]}: f(x) ở thang log, dự báo = exp(f(x))", fontsize=10
    )
    figure.tight_layout()
    plt.close(figure)
    return figure


def validate_view(
    horizon: float | None,
    recent_sales: str | None,
    sell_price: float | None,
    start: str | None,
) -> str:
    """Đưa đầu vào tùy ý qua `ForecastRequest` để thấy `Pydantic` chấp nhận hay từ chối."""
    try:
        if not isinstance(recent_sales, str):
            raise ValueError("recent_sales phải là chuỗi số cách nhau bằng dấu phẩy.")
        ForecastRequest(
            store_id="CA_1",
            item_id="FOODS_3_064",
            start_date="" if start is None else start,
            horizon=horizon,  # type: ignore[arg-type]
            recent_sales=[float(v) for v in recent_sales.split(",") if v.strip()],
            sell_price=sell_price,
        )
    except (ValidationError, ValueError) as exc:
        return f"**Bị từ chối:**\n\n```\n{exc}\n```"
    return "**Hợp lệ.**"


def build_demo(demo: E08Demo) -> Any:
    """Dựng giao diện `Gradio` quanh một `E08Demo` đã nạp."""
    import gradio as gr

    with gr.Blocks(title="M5 Forecasting — E08", analytics_enabled=False) as app:
        gr.Markdown(
            "# Dự báo nhu cầu 28 ngày — mô hình E08 (XGBoost Tweedie)\n"
            f"Kỳ dự báo: {demo.dates[0]} đến {demo.dates[-1]}. Chạy hoàn toàn trên máy này."
        )
        with gr.Tab("Dự báo"):
            with gr.Row():
                store = gr.Dropdown(demo.stores, value=_EXAMPLES[0][0], label="Cửa hàng")
                item = gr.Dropdown(demo.items, value=_EXAMPLES[0][1], label="Mặt hàng")
                horizon = gr.Number(value=28, precision=0, label="Số ngày dự báo (1–28)")
            with gr.Row():
                run = gr.Button("Dự báo", variant="primary")
                example_food = gr.Button("Ví dụ: FOODS bán đều")
                example_hobby = gr.Button("Ví dụ: HOBBIES bán thưa")
            summary = gr.Markdown()
            forecast_plot = gr.Plot(label="Lịch sử và dự báo")
            day = gr.Slider(1, M5_FORECAST_HORIZON, value=1, step=1, label="Giải thích ngày thứ")
            shap_plot = gr.Plot(label="SHAP waterfall")
            table = gr.Dataframe(label="Theo ngày", interactive=False)
        with gr.Tab("Kiểm tra đầu vào"):
            gr.Markdown("Thử `horizon = 35`, một doanh số âm, hoặc giá bằng 0.")
            v_horizon = gr.Number(value=35, precision=0, label="horizon")
            v_sales = gr.Textbox(value="1, 0, 2, 3, 0, 1, 4", label="recent_sales (≥ 7 số)")
            v_price = gr.Number(value=2.5, label="sell_price")
            v_start = gr.Textbox(value=_FORECAST_START.isoformat(), label="start_date")
            v_button = gr.Button("Kiểm tra", variant="primary")
            v_result = gr.Markdown()

        def _run(s: str, i: str, h: float, d: float) -> tuple:
            text, figure, frame = forecast_view(demo, s, i, h)
            waterfall = None if figure is None else waterfall_view(demo, s, i, d)
            return text, figure, frame, waterfall

        inputs, outputs = [store, item, horizon, day], [summary, forecast_plot, table, shap_plot]
        run.click(_run, inputs, outputs)
        day.release(lambda s, i, d: waterfall_view(demo, s, i, d), [store, item, day], shap_plot)
        for button, (ex_store, ex_item) in zip((example_food, example_hobby), _EXAMPLES):
            button.click(
                lambda s=ex_store, i=ex_item: (s, i, 28, 1), None, [store, item, horizon, day]
            ).then(_run, inputs, outputs)
        v_button.click(validate_view, [v_horizon, v_sales, v_price, v_start], v_result)
        app.load(_run, inputs, outputs)
    return app


def launch_demo(
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Khởi chạy demo `Gradio` cục bộ (offline) với mô hình `E08` cuối cùng.

    Tham số:
        server_name: Địa chỉ host lắng nghe cục bộ.
        server_port: Cổng HTTP của giao diện `Gradio`.
        share: Có tạo đường dẫn chia sẻ công khai hay không (mặc định `False` để chạy offline).

    Ngoại lệ:
        FileNotFoundError: Nếu thiếu mô hình hoặc đặc trưng trong `reports/final_E08/`.
    """
    # Tắt gửi số liệu về Gradio và chỉ dùng phông chữ có sẵn để chạy được khi mất mạng.
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    theme = gr.themes.Soft(font=["system-ui", "sans-serif"], font_mono=["monospace"])
    build_demo(E08Demo()).launch(
        server_name=server_name, server_port=server_port, share=share, theme=theme
    )


if __name__ == "__main__":
    launch_demo()
