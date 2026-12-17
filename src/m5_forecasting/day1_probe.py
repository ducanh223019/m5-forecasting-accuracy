"""Các phép kiểm tra xác minh dữ liệu thô Kaggle Ngày 1 (UNV-01, UNV-04, UNV-05, UNV-07)."""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import polars as pl

from m5_forecasting.config import get_memory_stats, get_repo_root, is_colab_env, load_yaml

SALES_FILENAME = "sales_train_evaluation.csv"
CALENDAR_FILENAME = "calendar.csv"
SELL_PRICES_FILENAME = "sell_prices.csv"

SALES_ID_COLUMNS: list[str] = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_COLUMNS: list[str] = [
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "d",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]
SELL_PRICES_COLUMNS: list[str] = ["store_id", "item_id", "wm_yr_wk", "sell_price"]

FULL_M5_SALES_SHAPE: tuple[int, int] = (30490, 1947)
FULL_M5_CALENDAR_SHAPE: tuple[int, int] = (1969, 14)
FULL_M5_PRICES_SHAPE: tuple[int, int] = (6841121, 4)

SNAPSHOT_PACKAGE_SPECS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("polars", "polars"),
    ("pyarrow", "pyarrow"),
    ("lightgbm", "lightgbm"),
    ("pandas", "pandas"),
    ("pyyaml", "PyYAML"),
    ("psutil", "psutil"),
    ("scipy", "scipy"),
    ("shap", "shap"),
)


def build_kaggle_download_command(
    output_dir: Path,
    competition: str = "m5-forecasting-accuracy",
) -> list[str]:
    """Tạo lệnh Kaggle CLI để tải dữ liệu cuộc thi."""
    return [
        "kaggle",
        "competitions",
        "download",
        "-c",
        competition,
        "-p",
        str(Path(output_dir)),
    ]


def download_m5_data(
    output_dir: Path,
    competition: str = "m5-forecasting-accuracy",
    force: bool = False,
    unzip: bool = True,
) -> Path:
    """Tải xuống và tùy chọn giải nén các tệp CSV M5 bằng kaggle CLI."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    required_files = [
        out_dir / SALES_FILENAME,
        out_dir / CALENDAR_FILENAME,
        out_dir / SELL_PRICES_FILENAME,
    ]
    if not force and all(path.is_file() for path in required_files):
        return out_dir

    if shutil.which("kaggle") is None:
        raise FileNotFoundError(
            "Không tìm thấy tệp thực thi CLI 'kaggle' trong PATH. Hãy cài đặt kaggle và cấu hình thông tin xác thực."
        )

    cmd = build_kaggle_download_command(out_dir, competition=competition)
    if force:
        cmd.append("--force")
    subprocess.run(cmd, check=True)

    if unzip:
        for zip_path in sorted(out_dir.glob("*.zip")):
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(out_dir)

    return out_dir


def _read_csv_header(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"Tệp CSV rỗng: {csv_path}") from exc


def _load_canonical_stores() -> list[str]:
    try:
        repo_root = get_repo_root()
        cfg = load_yaml(repo_root / "configs" / "project.yaml")
        stores = cfg.get("stores", [])
        if isinstance(stores, list) and stores:
            return [str(s) for s in stores]
    except OSError:
        pass
    return ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]


def check_raw_files(data_raw_dir: Path, strict_full_m5: bool = True) -> dict[str, Any]:
    """UNV-01: Kiểm tra lược đồ, kích thước, tính duy nhất của id và độ phủ cửa hàng cho các tệp CSV thô M5."""
    raw_dir = Path(data_raw_dir)
    sales_path = raw_dir / SALES_FILENAME
    calendar_path = raw_dir / CALENDAR_FILENAME
    prices_path = raw_dir / SELL_PRICES_FILENAME

    for path in (sales_path, calendar_path, prices_path):
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu tệp dữ liệu thô M5 bắt buộc: {path}")

    sales_header = _read_csv_header(sales_path)
    if sales_header[:6] != SALES_ID_COLUMNS:
        raise ValueError(
            f"Các cột tiền tố của {SALES_FILENAME} không khớp: kỳ vọng {SALES_ID_COLUMNS}, nhận được {sales_header[:6]}"
        )
    d_cols = sales_header[6:]
    if not d_cols:
        raise ValueError(f"{SALES_FILENAME} không có cột ngày 'd_*' nào")
    expected_d_cols = [f"d_{i}" for i in range(1, len(d_cols) + 1)]
    if d_cols != expected_d_cols:
        raise ValueError(
            f"Các cột ngày trong {SALES_FILENAME} phải liên tục từ d_1..d_{len(d_cols)}"
        )

    calendar_header = _read_csv_header(calendar_path)
    if calendar_header != CALENDAR_COLUMNS:
        raise ValueError(
            f"Các cột của {CALENDAR_FILENAME} không khớp: kỳ vọng {CALENDAR_COLUMNS}, nhận được {calendar_header}"
        )

    prices_header = _read_csv_header(prices_path)
    if prices_header != SELL_PRICES_COLUMNS:
        raise ValueError(
            f"Các cột của {SELL_PRICES_FILENAME} không khớp: kỳ vọng {SELL_PRICES_COLUMNS}, nhận được {prices_header}"
        )

    sales_meta_df = pl.scan_csv(sales_path).select(["id", "store_id"]).collect()
    sales_rows = int(sales_meta_df.height)
    sales_cols = len(sales_header)
    unique_ids = int(sales_meta_df.get_column("id").n_unique())
    duplicate_ids = sales_rows - unique_ids
    if duplicate_ids != 0:
        raise ValueError(f"{SALES_FILENAME} chứa {duplicate_ids} giá trị id trùng lặp")

    stores_found = sorted(str(s) for s in sales_meta_df.get_column("store_id").unique().to_list())
    calendar_rows = int(pl.scan_csv(calendar_path).select(pl.len()).collect().item())
    prices_rows = int(pl.scan_csv(prices_path).select(pl.len()).collect().item())

    if strict_full_m5:
        if (sales_rows, sales_cols) != FULL_M5_SALES_SHAPE:
            raise ValueError(
                f"Kích thước {SALES_FILENAME} không khớp: kỳ vọng {FULL_M5_SALES_SHAPE}, nhận được {(sales_rows, sales_cols)}"
            )
        if (calendar_rows, len(calendar_header)) != FULL_M5_CALENDAR_SHAPE:
            raise ValueError(
                f"Kích thước {CALENDAR_FILENAME} không khớp: kỳ vọng {FULL_M5_CALENDAR_SHAPE}, "
                f"nhận được {(calendar_rows, len(calendar_header))}"
            )
        if (prices_rows, len(prices_header)) != FULL_M5_PRICES_SHAPE:
            raise ValueError(
                f"Kích thước {SELL_PRICES_FILENAME} không khớp: kỳ vọng {FULL_M5_PRICES_SHAPE}, "
                f"nhận được {(prices_rows, len(prices_header))}"
            )
        canonical_stores = sorted(_load_canonical_stores())
        if stores_found != canonical_stores:
            raise ValueError(
                f"Tập cửa hàng trong {SALES_FILENAME} không khớp: kỳ vọng {canonical_stores}, nhận được {stores_found}"
            )
    else:
        if sales_rows <= 0 or calendar_rows <= 0 or prices_rows <= 0:
            raise ValueError("Tất cả các tệp CSV M5 phải có ít nhất 1 dòng")

    return {
        "check": "UNV-01",
        "strict_full_m5": strict_full_m5,
        "passed": True,
        "duplicate_ids": duplicate_ids,
        "max_d": len(d_cols),
        "stores": stores_found,
        "files": {
            SALES_FILENAME: {
                "path": str(sales_path),
                "shape": [sales_rows, sales_cols],
            },
            CALENDAR_FILENAME: {
                "path": str(calendar_path),
                "shape": [calendar_rows, len(calendar_header)],
            },
            SELL_PRICES_FILENAME: {
                "path": str(prices_path),
                "shape": [prices_rows, len(prices_header)],
            },
        },
    }


def check_calendar(calendar_path: Path) -> dict[str, Any]:
    """UNV-04: Kiểm tra khoảng thời gian lịch, số ngày/ngày trong tháng áp dụng SNAP và các ngày mốc quan trọng."""
    cal_path = Path(calendar_path)
    if not cal_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp CSV lịch: {cal_path}")

    df = pl.read_csv(cal_path, null_values=["NA", ""])
    if df.height == 0:
        raise ValueError(f"Tệp CSV lịch rỗng: {cal_path}")

    df = df.with_columns(pl.col("date").str.to_date("%Y-%m-%d").alias("_date_parsed"))
    date_min = str(df.get_column("_date_parsed").min())
    date_max = str(df.get_column("_date_parsed").max())

    snap_counts: dict[str, int] = {}
    snap_days_of_month: dict[str, list[int]] = {}
    for col in ("snap_CA", "snap_TX", "snap_WI"):
        active = df.filter(pl.col(col) == 1)
        snap_counts[col] = int(active.height)
        days = sorted(int(x) for x in active.get_column("_date_parsed").dt.day().unique().to_list())
        snap_days_of_month[col] = days

    def _find_anchor(expr: pl.Expr) -> list[dict[str, str | None]]:
        matched = df.filter(expr).select(["d", "date", "event_name_1", "event_name_2"])
        return [
            {
                "d": row["d"],
                "date": row["date"],
                "event_name_1": row["event_name_1"],
                "event_name_2": row["event_name_2"],
            }
            for row in matched.to_dicts()
        ]

    anchors = {
        "leap_day_2016_02_29": _find_anchor(pl.col("date") == "2016-02-29"),
        "easter_d_1885": _find_anchor(
            (pl.col("d") == "d_1885")
            | (pl.col("event_name_1") == "Easter")
            | (pl.col("event_name_2") == "Easter")
        ),
        "memorial_day_d_1578": _find_anchor(
            (pl.col("d") == "d_1578")
            | (pl.col("event_name_1") == "MemorialDay")
            | (pl.col("event_name_2") == "MemorialDay")
        ),
        "orthodox_easter_d_1920": _find_anchor(
            (pl.col("d") == "d_1920")
            | (pl.col("event_name_1") == "OrthodoxEaster")
            | (pl.col("event_name_2") == "OrthodoxEaster")
        ),
        "christmas": _find_anchor(
            (pl.col("event_name_1") == "Christmas") | (pl.col("event_name_2") == "Christmas")
        ),
    }

    return {
        "check": "UNV-04",
        "row_count": int(df.height),
        "date_min": date_min,
        "date_max": date_max,
        "snap_counts": snap_counts,
        "snap_days_of_month": snap_days_of_month,
        "anchors": anchors,
    }


def check_prices(sell_prices_path: Path) -> dict[str, Any]:
    """UNV-07: Kiểm tra tính hữu hạn, không âm và thống kê tóm tắt của sell_price."""
    prices_path = Path(sell_prices_path)
    if not prices_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp CSV giá bán: {prices_path}")

    stats_df = (
        pl.scan_csv(prices_path)
        .select(
            [
                pl.len().alias("row_count"),
                pl.col("sell_price").null_count().alias("null_count"),
                pl.col("sell_price").min().alias("min_price"),
                pl.col("sell_price").median().alias("median_price"),
                pl.col("sell_price").max().alias("max_price"),
                (
                    (pl.col("sell_price").is_nan() | pl.col("sell_price").is_infinite())
                    .fill_null(False)
                    .sum()
                    .alias("non_finite_count")
                ),
                ((pl.col("sell_price") < 0.0).fill_null(False).sum().alias("negative_count")),
            ]
        )
        .collect()
    )
    row = stats_df.to_dicts()[0]
    non_finite_count = int(row["non_finite_count"])
    negative_count = int(row["negative_count"])
    if non_finite_count > 0:
        raise ValueError(
            f"Phát hiện {non_finite_count} giá trị sell_price không hữu hạn (non-finite)"
        )
    if negative_count > 0:
        raise ValueError(f"Phát hiện {negative_count} giá trị sell_price âm (negative)")

    return {
        "check": "UNV-07",
        "row_count": int(row["row_count"]),
        "null_count": int(row["null_count"]),
        "min_price": float(row["min_price"]) if row["min_price"] is not None else None,
        "median_price": float(row["median_price"]) if row["median_price"] is not None else None,
        "max_price": float(row["max_price"]) if row["max_price"] is not None else None,
        "non_finite_count": non_finite_count,
        "negative_count": negative_count,
        "passed": True,
    }


def _detect_gpu() -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return {"available": False, "name": None}
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if lines:
                return {"available": True, "name": lines[0]}
    except (OSError, subprocess.SubprocessError):
        pass
    return {"available": False, "name": None}


def collect_env_snapshot(
    output_path: Path | None = None,
    timings_sec: dict[str, float] | None = None,
) -> dict[str, Any]:
    """UNV-05: Thu thập ảnh chụp thông tin phần cứng, bộ nhớ và phiên bản gói thư viện khi chạy."""
    mem_stats = get_memory_stats()
    total_ram_gb = 0.0
    available_ram_gb = 0.0
    try:
        import psutil  # import trễ

        vm = psutil.virtual_memory()
        total_ram_gb = float(vm.total) / (1024.0 * 1024.0 * 1024.0)
        available_ram_gb = float(vm.available) / (1024.0 * 1024.0 * 1024.0)
    except ImportError:
        pass

    packages: dict[str, str] = {}
    for key, dist_name in SNAPSHOT_PACKAGE_SPECS:
        try:
            packages[key] = importlib_metadata.version(dist_name)
        except importlib_metadata.PackageNotFoundError:
            packages[key] = "not_installed"

    snapshot: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "is_colab": is_colab_env(),
        },
        "python_version": platform.python_version(),
        "cpu_count": int(os.cpu_count() or 1),
        "gpu": _detect_gpu(),
        "memory": {
            "total_ram_gb": total_ram_gb,
            "available_ram_gb": available_ram_gb,
            "rss_mb": float(mem_stats["rss_mb"] or 0.0),
            "vm_hwm_mb": mem_stats["vm_hwm_mb"],
            "peak_rss_gb": float(mem_stats["peak_rss_gb"] or 0.0),
        },
        "packages": packages,
        "timings_sec": {str(k): float(v) for k, v in (timings_sec or {}).items()},
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    return snapshot


def run_day1_probe(
    data_raw_dir: Path,
    output_dir: Path,
    strict_full_m5: bool = True,
    timings_sec: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Chạy các phép kiểm tra UNV-01, UNV-04, UNV-07, UNV-05 và ghi báo cáo JSON."""
    raw_dir = Path(data_raw_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unv_01 = check_raw_files(raw_dir, strict_full_m5=strict_full_m5)
    unv_04 = check_calendar(raw_dir / CALENDAR_FILENAME)
    unv_07 = check_prices(raw_dir / SELL_PRICES_FILENAME)

    snapshot_path = out_dir / "colab_env_snapshot.json"
    env_snapshot = collect_env_snapshot(output_path=snapshot_path, timings_sec=timings_sec)

    report = {
        "unv_01": unv_01,
        "unv_04": unv_04,
        "unv_07": unv_07,
        "unv_05_path": str(snapshot_path),
        "env_snapshot": env_snapshot,
    }
    report_path = out_dir / "unv_probe_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
