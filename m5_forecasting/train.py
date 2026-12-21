"""Mô hình nền (baseline), nhật ký thí nghiệm và bộ điều phối huấn luyện có khóa bảo vệ.

Đóng vai trò nút `train` trong DAG `data -> train -> evaluate` (GĐ 3–4).
Do TV2 (Modeling, Experimentation & Tuning Lead) phụ trách chính theo phân công nhóm.
Dùng `mergesort` xác định, cắt dự báo `>= 0` và chặn chạy GĐ 3–4 trước khi duyệt Gate 0–2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from m5_forecasting.config import M5Paths


@dataclass(frozen=True)
class ExperimentRecord:
    """Bản ghi có cấu trúc cho từng thí nghiệm đổi đúng một biến (`E00..En`).

    Giữ lại cả các thử nghiệm `"discard"` để đảm bảo tính minh bạch và truy vết khoa học.
    """

    exp_id: str
    hypothesis: str
    model_name: str
    val_wrmsse_mean: float
    val_wrmsse_std: float
    train_time_sec: float
    peak_ram_mb: float
    decision: Literal["keep", "discard", "baseline"]
    notes: str = ""


class SeasonalNaiveBaseline(BaseEstimator, RegressorMixin):
    """Mô hình nền phi-ML Tầng 1 theo quy luật mùa vụ ngây thơ (Seasonal Naive).

    Với mỗi dòng `(nhóm, t)`, tra cứu doanh số tại `t - seasonality` (hoặc quay vòng trên
    `seasonality` quan sát gần nhất của nhóm đó) và cắt ngưỡng dự báo ở `>= 0.0`.
    """

    def __init__(
        self,
        seasonality: int = 7,
        group_cols: tuple[str, ...] = ("id",),
        time_col: str = "d_num",
        target_col: str = "sales",
    ) -> None:
        """Khởi tạo tham số chu kỳ mùa vụ và tên cột nhóm/thời gian/mục tiêu."""
        self.seasonality = seasonality
        self.group_cols = group_cols
        self.time_col = time_col
        self.target_col = target_col

    def _extract_group_keys(self, X: pd.DataFrame) -> list[Any]:
        """Tạo danh sách khóa nhóm (đơn hoặc tuple) từ `group_cols` của `X`.

        Tham số:
            X: Bảng dữ liệu đầu vào cần trích xuất khóa nhóm.

        Trả về:
            Danh sách khóa định danh cho từng dòng trong `X`.

        Ngoại lệ:
            ValueError: Nếu thiếu bất kỳ cột nào trong `group_cols`.
        """
        missing = [col for col in self.group_cols if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required group column(s): {missing}")
        if len(self.group_cols) == 1:
            return X[self.group_cols[0]].tolist()
        return list(zip(*(X[col].tolist() for col in self.group_cols)))

    def fit(
        self,
        X: pd.DataFrame,
        y: Sequence[float] | pd.Series | np.ndarray | None = None,
    ) -> SeasonalNaiveBaseline:
        """Lưu lịch sử doanh số đã sắp xếp xác định theo từng nhóm.

        Tham số:
            X: Bảng dữ liệu huấn luyện chứa cột nhóm, thời gian (và tùy chọn `target_col`).
            y: Chuỗi nhãn doanh số; nếu `None` sẽ đọc từ `X[self.target_col]`.

        Trả về:
            Chính đối tượng đã fit (`self`).

        Ngoại lệ:
            ValueError: Nếu tham số không hợp lệ, thiếu cột, lệch độ dài hoặc dữ liệu rỗng.
        """
        if self.seasonality < 1:
            raise ValueError(f"seasonality must be >= 1, got {self.seasonality}")
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        if y is not None:
            target = np.asarray(y, dtype=np.float64)
            if len(target) != len(X):
                raise ValueError(f"y length ({len(target)}) != X length ({len(X)})")
        elif self.target_col in X.columns:
            target = X[self.target_col].to_numpy(dtype=np.float64)
        else:
            raise ValueError(
                f"Target must be supplied via `y` or column `{self.target_col}` in X"
            )

        if len(X) == 0:
            raise ValueError("Cannot fit SeasonalNaiveBaseline on empty data")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)

        work = pd.DataFrame({"__key__": keys, "__t__": times, "__y__": target})
        # Dùng mergesort để bảo toàn thứ tự ổn định khi có bản ghi trùng khóa thời gian.
        work = work.sort_values(["__key__", "__t__"], kind="mergesort")

        self.group_history_: dict[Any, tuple[int, dict[int, float], np.ndarray]] = {}
        for key, grp in work.groupby("__key__", sort=False):
            t_arr = grp["__t__"].to_numpy(dtype=np.int64)
            # Cắt âm ở >= 0.0 vì doanh số thực tế không thể nhận giá trị âm.
            y_arr = np.clip(grp["__y__"].to_numpy(dtype=np.float64), 0.0, None)
            day_map = {int(t_val): float(y_val) for t_val, y_val in zip(t_arr, y_arr)}
            self.group_history_[key] = (int(t_arr[-1]), day_map, y_arr)

        self.global_fallback_: float = float(np.clip(np.mean(target), 0.0, None))
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Dự báo doanh số không âm bằng phép tra cứu lag mùa vụ cho từng dòng.

        Tham số:
            X: Bảng dữ liệu cần dự báo, bắt buộc có `group_cols` và `time_col`.

        Trả về:
            Mảng NumPy 1D chứa giá trị dự báo đã cắt ngưỡng `>= 0.0`.

        Ngoại lệ:
            NotFittedError: Nếu mô hình chưa được gọi `fit`.
            ValueError: Nếu thiếu cột thời gian hoặc cột nhóm bắt buộc.
        """
        check_is_fitted(self, ["group_history_", "global_fallback_"])
        if self.time_col not in X.columns:
            raise ValueError(f"Missing required time column: {self.time_col}")

        keys = self._extract_group_keys(X)
        times = X[self.time_col].to_numpy(dtype=np.int64)
        preds = np.empty(len(X), dtype=np.float64)

        for idx, (key, t_val) in enumerate(zip(keys, times)):
            t_int = int(t_val)
            # Ưu tiên tra cứu chính xác t - seasonality; nhóm chưa từng thấy dùng trung bình.
            if key not in self.group_history_:
                preds[idx] = self.global_fallback_
                continue

            last_day, day_map, y_arr = self.group_history_[key]
            lag_day = t_int - self.seasonality
            if lag_day in day_map:
                preds[idx] = day_map[lag_day]
            # Khi vượt quá ngày cuối lịch sử, lặp vòng trên cửa sổ `seasonality` ngày gần nhất.
            elif t_int > last_day:
                tail = y_arr[-self.seasonality :]
                pos = (t_int - last_day - 1) % len(tail)
                preds[idx] = float(tail[pos])
            else:
                preds[idx] = float(y_arr[-1])

        return np.clip(preds, 0.0, None)


def log_experiment(
    record: ExperimentRecord,
    log_csv_path: Path,
    use_mlflow: bool = False,
) -> Path:
    """Ghi nối thêm một `ExperimentRecord` vào file CSV và tùy chọn log sang MLflow.

    Tham số:
        record: Bản ghi kết quả thí nghiệm cần lưu.
        log_csv_path: Đường dẫn file nhật ký CSV (ví dụ `reports/experiments.csv`).
        use_mlflow: Nếu `True`, gửi thêm tham số và chỉ số đánh giá lên MLflow.

    Trả về:
        Đường dẫn `Path` tới file CSV đã ghi.

    Ngoại lệ:
        ImportError: Khi `use_mlflow=True` nhưng môi trường chưa cài `mlflow`.
    """
    csv_path = Path(log_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([asdict(record)])
    # Chỉ ghi dòng tiêu đề khi file CSV chưa tồn tại để tránh lặp header khi ghi nối.
    write_header = not csv_path.exists()
    row_df.to_csv(csv_path, mode="a", header=write_header, index=False)

    if use_mlflow:
        try:
            import mlflow
        except ImportError as exc:
            raise ImportError(
                "mlflow is required when use_mlflow=True; install mlflow or pass use_mlflow=False."
            ) from exc

        with mlflow.start_run(run_name=record.exp_id):
            mlflow.log_params(
                {
                    "exp_id": record.exp_id,
                    "model_name": record.model_name,
                    "hypothesis": record.hypothesis,
                    "decision": record.decision,
                }
            )
            mlflow.log_metrics(
                {
                    "val_wrmsse_mean": record.val_wrmsse_mean,
                    "val_wrmsse_std": record.val_wrmsse_std,
                    "train_time_sec": record.train_time_sec,
                    "peak_ram_mb": record.peak_ram_mb,
                }
            )
    return csv_path


def run_training(
    config: dict[str, Any] | None = None,
    paths: M5Paths | None = None,
) -> None:
    """Điểm vào điều phối huấn luyện GĐ 3/4 có khóa an toàn trước Gate 0–2.

    Tham số:
        config: Từ điển cấu hình thí nghiệm tùy chọn.
        paths: Bộ đường dẫn dự án `M5Paths` tùy chọn.

    Ngoại lệ:
        NotImplementedError: Luôn ném lỗi cho đến khi hoàn tất duyệt Gate 0–2.
    """
    _ = config, paths
    raise NotImplementedError(
        "Stage 3/4 training execution is disabled prior to Gate 0–2 approval."
    )


if __name__ == "__main__":
    run_training()
