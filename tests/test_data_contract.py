"""Kiểm thử hộp đen về hợp đồng dữ liệu, chống rò rỉ, chia tập, mô hình cơ sở và smoke."""

from __future__ import annotations

import ast
import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

import m5_forecasting

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG_DIR = REPO_ROOT / "src" / "m5_forecasting"

FORBIDDEN_PACKAGES = {"catboost", "fastparquet", "statsforecast", "numba", "optuna"}


def _snapshot_tree(root: Path) -> set[tuple[str, int]]:
    if not root.exists():
        return set()
    return {
        (p.relative_to(root).as_posix(), p.stat().st_size) for p in root.rglob("*") if p.is_file()
    }


def _write_synthetic_raw_csvs(
    raw_dir: Path,
    *,
    stores: tuple[str, ...] = ("CA_1", "TX_1"),
    n_days: int = 420,
    late_release_second_item: bool = False,
) -> None:
    """Tạo các tệp CSV thô tối giản đúng lược đồ M5 trong raw_dir (luôn nằm dưới tmp_path)."""
    np = pytest.importorskip("numpy")
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    start_date = dt.date(2011, 1, 29)
    cal_rows = []
    d_to_wk: dict[int, int] = {}
    for d_idx in range(1, n_days + 1):
        cur_date = start_date + dt.timedelta(days=d_idx - 1)
        wk_num = 11101 + (d_idx - 1) // 7
        d_to_wk[d_idx] = wk_num
        wday = ((d_idx - 1) % 7) + 1
        weekday = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"][
            wday - 1
        ]
        ev1_name = "SuperBowl" if d_idx == 10 else ""
        ev1_type = "Sporting" if d_idx == 10 else ""
        cal_rows.append(
            [
                cur_date.isoformat(),
                wk_num,
                weekday,
                wday,
                cur_date.month,
                cur_date.year,
                f"d_{d_idx}",
                ev1_name,
                ev1_type,
                "",
                "",
                1 if d_idx % 10 == 1 else 0,
                1 if d_idx % 10 == 2 else 0,
                1 if d_idx % 10 == 3 else 0,
            ]
        )

    with (raw_dir / "calendar.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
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
        )
        writer.writerows(cal_rows)

    item_specs = [
        ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES"),
        ("FOODS_1_001", "FOODS_1", "FOODS"),
        ("HOUSEHOLD_1_001", "HOUSEHOLD_1", "HOUSEHOLD"),
    ]
    d_cols = [f"d_{i}" for i in range(1, n_days + 1)]

    with (raw_dir / "sales_train_evaluation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", *d_cols])
        for store_id in stores:
            state_id = store_id.split("_")[0]
            for item_id, dept_id, cat_id in item_specs:
                sales = rng.integers(0, 8, size=n_days).tolist()
                if late_release_second_item and item_id == "FOODS_1_001":
                    for i in range(7):
                        sales[i] = 0
                row_id = f"{item_id}_{store_id}_evaluation"
                writer.writerow([row_id, item_id, dept_id, cat_id, store_id, state_id, *sales])

    unique_weeks = sorted(set(d_to_wk.values()))
    with (raw_dir / "sell_prices.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["store_id", "item_id", "wm_yr_wk", "sell_price"])
        for store_id in stores:
            for item_id, _, _ in item_specs:
                for wk_idx, wk in enumerate(unique_weeks):
                    if late_release_second_item and item_id == "FOODS_1_001" and wk_idx == 0:
                        continue
                    price = round(1.5 + 0.1 * (wk_idx % 5), 2)
                    writer.writerow([store_id, item_id, wk, price])


def test_source_uses_unpivot_and_forbids_melt_and_forbidden_pkgs() -> None:
    """Hợp đồng AST/mã nguồn: có .unpivot() trong prep/features, không có .melt() trong src/."""
    py_files = sorted(SRC_PKG_DIR.glob("*.py"))
    assert py_files, "Cần có các mô-đun gói trong src/m5_forecasting/"

    melt_hits: list[str] = []
    forbidden_hits: list[str] = []
    unpivot_counts: dict[str, int] = {}

    for path in py_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        unpivot_counts[path.name] = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr == "melt":
                    melt_hits.append(f"{path.name}:{node.lineno}")
                elif node.attr == "unpivot":
                    unpivot_counts[path.name] += 1
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    if root_pkg in FORBIDDEN_PACKAGES:
                        forbidden_hits.append(f"{path.name}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_pkg = node.module.split(".")[0]
                if root_pkg in FORBIDDEN_PACKAGES:
                    forbidden_hits.append(f"{path.name}:{node.module}")

    assert not melt_hits, f"Phát hiện lời gọi .melt() bị cấm: {melt_hits}"
    assert not forbidden_hits, f"Phát hiện import gói bị cấm: {forbidden_hits}"
    assert unpivot_counts.get("prep.py", 0) >= 1, "prep.py bắt buộc phải dùng Polars .unpivot()"


def test_package_lazy_exports_zero_dep_import() -> None:
    """Xác minh tầng gốc m5_forecasting giữ nguyên siêu dữ liệu Ngày 0 và lộ biểu tượng qua dir()."""
    assert m5_forecasting.__version__ == "0.1.0-dev"
    assert m5_forecasting.PACKAGE_STAGE == "day0-blueprint"
    exported = dir(m5_forecasting)
    for symbol in ("load_configs", "resolve_work_paths", "get_memory_stats", "run_smoke"):
        assert symbol in exported


def test_config_load_paths_sync_and_memory(tmp_path: Path) -> None:
    """Xác minh nạp config.py, WorkPaths cục bộ dự phòng, hàm đồng bộ và MemoryMonitor."""
    from m5_forecasting.config import (
        MemoryMonitor,
        WorkPaths,
        get_memory_stats,
        get_repo_root,
        load_configs,
        resolve_work_paths,
        sync_cache_to_drive,
        sync_drive_to_cache,
    )

    assert get_repo_root() == REPO_ROOT
    cfgs = load_configs(REPO_ROOT)
    assert set(cfgs.keys()) == {"project", "features", "lgbm_params", "eval_inventory"}

    wp = resolve_work_paths(
        project_cfg=cfgs["project"],
        repo_root=REPO_ROOT,
        use_work_cache=False,
        work_dir=tmp_path,
    )
    assert isinstance(wp, WorkPaths)
    assert wp.is_colab is False
    assert wp.data_raw_dir == tmp_path / "data_raw"
    assert wp.data_processed_dir == tmp_path / "data_processed"
    assert wp.base_by_store_dir == tmp_path / "data_processed" / "base_by_store"
    assert wp.outputs_dir == tmp_path / "outputs"

    src_dir = tmp_path / "src_sync"
    cache_dir = tmp_path / "cache_sync"
    drive_dir = tmp_path / "drive_sync"
    src_dir.mkdir()
    (src_dir / "sample.txt").write_text("v1", encoding="utf-8")

    copied = sync_drive_to_cache(src_dir, cache_dir, filenames=["sample.txt"])
    assert len(copied) == 1 and (cache_dir / "sample.txt").read_text(encoding="utf-8") == "v1"
    with pytest.raises(FileNotFoundError):
        sync_drive_to_cache(src_dir, cache_dir, filenames=["missing.txt"], strict=True)

    synced_back = sync_cache_to_drive(cache_dir, drive_dir, filenames=["sample.txt"])
    assert len(synced_back) == 1 and (drive_dir / "sample.txt").read_text(encoding="utf-8") == "v1"

    stats = get_memory_stats()
    assert {"rss_mb", "rss_gb", "vm_hwm_mb", "vm_hwm_gb", "peak_rss_gb"} <= set(stats.keys())
    assert stats["peak_rss_gb"] is not None and stats["peak_rss_gb"] >= 0.0

    mon = MemoryMonitor().start()
    snap = mon.snapshot("after_start")
    assert snap["label"] == "after_start"
    assert mon.peak_rss_gb >= 0.0
    assert len(mon.records) == 2
    assert [r["label"] for r in mon.records] == ["start", "after_start"]


def test_day1_probe_synthetic_and_env_snapshot(tmp_path: Path) -> None:
    """Xác minh kiểm tra tệp thô, lịch/giá của day1_probe và lược đồ colab_env_snapshot.json."""
    pytest.importorskip("polars")
    from m5_forecasting.day1_probe import (
        build_kaggle_download_command,
        check_calendar,
        check_prices,
        check_raw_files,
        collect_env_snapshot,
        run_day1_probe,
    )

    cmd = build_kaggle_download_command(tmp_path)
    assert "m5-forecasting-accuracy" in cmd

    raw_dir = tmp_path / "data_raw"
    out_dir = tmp_path / "outputs"
    _write_synthetic_raw_csvs(raw_dir, stores=("CA_1",), n_days=45)

    raw_info = check_raw_files(raw_dir, strict_full_m5=False)
    assert raw_info["files"]["sales_train_evaluation.csv"]["shape"][0] == 3
    with pytest.raises((AssertionError, ValueError)):
        check_raw_files(raw_dir, strict_full_m5=True)

    cal_info = check_calendar(raw_dir / "calendar.csv")
    assert cal_info["row_count"] == 45

    price_info = check_prices(raw_dir / "sell_prices.csv")
    assert price_info["null_count"] == 0
    assert price_info["min_price"] >= 0.0

    snap_path = out_dir / "colab_env_snapshot.json"
    snap = collect_env_snapshot(output_path=snap_path, timings_sec={"probe": 0.1})
    assert snap_path.exists()
    expected_keys = {
        "timestamp_utc",
        "platform",
        "python_version",
        "cpu_count",
        "gpu",
        "memory",
        "packages",
        "timings_sec",
    }
    assert expected_keys <= set(snap.keys())
    assert {"system", "release", "machine", "is_colab"} <= set(snap["platform"].keys())
    assert {"available", "name"} <= set(snap["gpu"].keys())
    assert {"total_ram_gb", "available_ram_gb", "rss_mb", "vm_hwm_mb", "peak_rss_gb"} <= set(
        snap["memory"].keys()
    )

    report = run_day1_probe(raw_dir, out_dir, strict_full_m5=False)
    assert (out_dir / "unv_probe_report.json").exists()
    assert "env_snapshot" in report or "raw_files" in report


def test_prep_base_by_store_dtypes_prerelease_and_global_maps(tmp_path: Path) -> None:
    """Xác minh kiểu dữ liệu prep.py, cắt giai đoạn trước phát hành và tính nhất quán category_maps toàn cục."""
    pl = pytest.importorskip("polars")
    from m5_forecasting.prep import (
        get_store_parquet_path,
        load_category_maps,
        prepare_base_by_store,
        save_category_maps,
    )

    raw_dir = tmp_path / "raw"
    _write_synthetic_raw_csvs(
        raw_dir,
        stores=("CA_1", "TX_1"),
        n_days=35,
        late_release_second_item=True,
    )

    proc_all = tmp_path / "proc_all"
    res_all = prepare_base_by_store(raw_dir, proc_all, audit=True)
    assert set(res_all["stores_written"]) == {"CA_1", "TX_1"}
    assert res_all["pre_release_rows_dropped"] > 0

    proc_ca1 = tmp_path / "proc_ca1"
    res_ca1 = prepare_base_by_store(raw_dir, proc_ca1, stores=["CA_1"], audit=True)
    assert res_ca1["stores_written"] == ["CA_1"]

    maps_all = load_category_maps(Path(res_all["category_maps_path"]))
    maps_ca1 = load_category_maps(Path(res_ca1["category_maps_path"]))
    for key in ("item_id", "dept_id", "cat_id", "store_id", "state_id"):
        assert maps_all[key] == maps_ca1[key], f"Sai lệch bảng ánh xạ toàn cục tại {key}"

    roundtrip_path = tmp_path / "maps_copy.json"
    save_category_maps(maps_all, roundtrip_path)
    assert load_category_maps(roundtrip_path) == maps_all

    ca1_pq = get_store_parquet_path(proc_ca1 / "base_by_store", "CA_1")
    assert ca1_pq.exists()
    df_ca1 = pl.read_parquet(ca1_pq)

    # Không được tồn tại pl.Categorical và pl.Float16 ở bất kỳ đâu trong đầu ra Parquet.
    for col, dtype in df_ca1.schema.items():
        assert dtype != pl.Categorical, f"Cấm cột kiểu Categorical: {col}"
        assert dtype != pl.Float16, f"Cấm cột kiểu Float16: {col}"

    assert df_ca1.schema["item_id_code"] == pl.Int16
    for col in ("dept_id_code", "cat_id_code", "store_id_code", "state_id_code", "snap_active"):
        assert df_ca1.schema[col] == pl.Int8
    for col in ("sales", "sell_price"):
        assert df_ca1.schema[col] == pl.Float32

    assert (df_ca1["wm_yr_wk"] >= df_ca1["release_wm_yr_wk"]).all()
    assert (df_ca1["snap_active"] == df_ca1["snap_CA"]).all()
    sorted_df = df_ca1.sort(["item_id_code", "d"])
    assert df_ca1.equals(sorted_df)


def test_features_contract_edge_cases_and_future_sentinel_invariance() -> None:
    """Xác minh kiểu dữ liệu FeatureContract v1, có lag_364/không lag_365 và bất biến chốt tương lai."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    from m5_forecasting.features import build_store_features

    n_days = 420
    cutoff_d = 392
    rows: list[dict[str, Any]] = []
    item_defs = [(0, 0, 0, 1), (1, 1, 1, 1), (2, 0, 0, cutoff_d)]
    for item_code, dept_code, cat_code, release_d in item_defs:
        release_wk = 11101 + (release_d - 1) // 7
        for d in range(release_d, n_days + 1):
            wk = 11101 + (d - 1) // 7
            # Đặt sell_price bị null giữa vòng đời cho mặt hàng 0 để kiểm thử điền xuôi nhân quả và không có NaN/Inf.
            price = None if (item_code == 0 and 100 <= d <= 106) else float(2.0 + (d % 5) * 0.25)
            rows.append(
                {
                    "id": f"ITEM_{item_code}_CA_1_evaluation",
                    "item_id_code": item_code,
                    "dept_id_code": dept_code,
                    "cat_id_code": cat_code,
                    "store_id_code": 0,
                    "state_id_code": 0,
                    "d": d,
                    "wm_yr_wk": wk,
                    "release_wm_yr_wk": release_wk,
                    "wday": ((d - 1) % 7) + 1,
                    "month": ((d - 1) // 30) % 12 + 1,
                    "year": 2011 + (d - 1) // 365,
                    "event_name_1_code": 1 if d == 15 else 0,
                    "event_type_1_code": 1 if d == 15 else 0,
                    "event_name_2_code": 0,
                    "event_type_2_code": 0,
                    "snap_CA": 1 if d % 7 == 0 else 0,
                    "snap_TX": 0,
                    "snap_WI": 0,
                    "snap_active": 1 if d % 7 == 0 else 0,
                    "sales": float((d + item_code) % 9),
                    "sell_price": price,
                }
            )

    base_df = pl.DataFrame(rows).with_columns(
        pl.col("item_id_code").cast(pl.Int16),
        pl.col("dept_id_code").cast(pl.Int8),
        pl.col("cat_id_code").cast(pl.Int8),
        pl.col("store_id_code").cast(pl.Int8),
        pl.col("state_id_code").cast(pl.Int8),
        pl.col("d").cast(pl.Int16),
        pl.col("wm_yr_wk").cast(pl.Int16),
        pl.col("release_wm_yr_wk").cast(pl.Int16),
        pl.col("wday").cast(pl.Int8),
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("event_name_1_code").cast(pl.Int8),
        pl.col("event_type_1_code").cast(pl.Int8),
        pl.col("event_name_2_code").cast(pl.Int8),
        pl.col("event_type_2_code").cast(pl.Int8),
        pl.col("snap_CA").cast(pl.Int8),
        pl.col("snap_TX").cast(pl.Int8),
        pl.col("snap_WI").cast(pl.Int8),
        pl.col("snap_active").cast(pl.Int8),
        pl.col("sales").cast(pl.Float32),
        pl.col("sell_price").cast(pl.Float32),
    )

    df_feat, feature_cols, cat_cols = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=28, feature_set="full"
    )

    assert "lag_364" in feature_cols
    assert "lag_365" not in feature_cols
    assert set(cat_cols) <= set(feature_cols)
    assert df_feat["d"].max() <= cutoff_d + 28

    allowed_num = {pl.Int8, pl.Int16, pl.Int32, pl.Float32}
    for col in feature_cols:
        dtype = df_feat.schema[col]
        assert dtype in allowed_num, f"Kiểu dữ liệu không hợp lệ {dtype} trên đặc trưng {col}"
        assert dtype != pl.Categorical
        assert dtype != pl.Float16
    for col in cat_cols:
        assert df_feat.schema[col] in {pl.Int8, pl.Int16}

    price_cols = [
        "sell_price",
        "price_expanding_max",
        "price_expanding_min",
        "price_expanding_mean",
        "price_norm_expanding",
        "price_momentum_4w",
        "price_momentum_52w",
        "price_change_1w",
    ]
    for col in price_cols:
        assert col in feature_cols
        arr = df_feat[col].to_numpy()
        assert np.all(np.isfinite(arr)), (
            f"Có giá trị không hữu hạn trong đặc trưng giá nhân quả {col}"
        )

    group5_cols = (
        "enc_item_mean",
        "enc_item_std",
        "enc_dept_mean",
        "zero_rate_28",
        "weeks_since_release",
    )
    for col in group5_cols:
        assert col in feature_cols
        assert df_feat[col].null_count() == 0

    # Chống rò rỉ chốt tương lai: làm nhiễu sales > cutoff_d và giá > wk(cutoff_d+28).
    wk_horizon_end = 11101 + (cutoff_d + 28 - 1) // 7
    corrupted_df = base_df.with_columns(
        pl.when(pl.col("d") > cutoff_d)
        .then(pl.lit(999999.0, dtype=pl.Float32))
        .otherwise(pl.col("sales"))
        .alias("sales"),
        pl.when(pl.col("wm_yr_wk") > wk_horizon_end)
        .then(pl.lit(999999.0, dtype=pl.Float32))
        .otherwise(pl.col("sell_price"))
        .alias("sell_price"),
    )
    df_corrupted, fcols_corrupted, _ = build_store_features(
        corrupted_df, cutoff_d=cutoff_d, horizon_shift=28, feature_set="full"
    )
    assert fcols_corrupted == feature_cols
    for col in feature_cols:
        a = df_feat[col].to_numpy()
        b = df_corrupted[col].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), f"Phát hiện rò rỉ tương lai ở cột {col}"

    # Tập đặc trưng tối giản bỏ qua Nhóm 4, Nhóm 5 và các cột sự kiện lịch/SNAP.
    _, min_cols, min_cats = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=28, feature_set="minimal"
    )
    for omitted in (
        "sell_price",
        "price_expanding_max",
        "enc_item_mean",
        "zero_rate_28",
        "event_name_1_code",
        "event_type_1_code",
        "snap_active",
        "has_event",
    ):
        assert omitted not in min_cols
    assert "snap_active" not in min_cats

    with pytest.raises(ValueError):
        build_store_features(base_df, cutoff_d=cutoff_d, horizon_shift=0)
    with pytest.raises(ValueError):
        build_store_features(base_df, cutoff_d=cutoff_d, feature_set="unknown")


def test_features_leap_day_d1858_and_horizon_shift_7_anti_leakage() -> None:
    """Kiểm thử hồi quy: Ngày nhuận d_1858 (2016-02-29) với day_of_month/lag_364 và horizon_shift=7."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    from m5_forecasting.features import build_store_features

    # Bao phủ d_1490..d_1885 (từ d_1494 = d_1858 - 364 đến hết cửa sổ đánh giá fold_1).
    cutoff_d = 1857
    start_d = 1490
    end_d = cutoff_d + 28
    d_vals = list(range(start_d, end_d + 1))
    n_rows = len(d_vals)
    base_date = dt.date(2011, 1, 29)
    dates = [base_date + dt.timedelta(days=d - 1) for d in d_vals]

    base_df = pl.DataFrame(
        {
            "id": ["ITEM_0_CA_1_evaluation"] * n_rows,
            "item_id_code": pl.Series([0] * n_rows, dtype=pl.Int16),
            "dept_id_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "cat_id_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "store_id_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "state_id_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "d": pl.Series(d_vals, dtype=pl.Int16),
            "wm_yr_wk": pl.Series([11101 + (d - 1) // 7 for d in d_vals], dtype=pl.Int16),
            "release_wm_yr_wk": pl.Series([11101] * n_rows, dtype=pl.Int16),
            "wday": pl.Series([((d - 1) % 7) + 1 for d in d_vals], dtype=pl.Int8),
            "month": pl.Series([x.month for x in dates], dtype=pl.Int8),
            "year": pl.Series([x.year for x in dates], dtype=pl.Int16),
            "event_name_1_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "event_type_1_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "event_name_2_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "event_type_2_code": pl.Series([0] * n_rows, dtype=pl.Int8),
            "snap_CA": pl.Series([0] * n_rows, dtype=pl.Int8),
            "snap_TX": pl.Series([0] * n_rows, dtype=pl.Int8),
            "snap_WI": pl.Series([0] * n_rows, dtype=pl.Int8),
            "snap_active": pl.Series([0] * n_rows, dtype=pl.Int8),
            "sales": pl.Series(
                [1000.0 + float(d) if d == 1494 else float(d % 17) for d in d_vals],
                dtype=pl.Float32,
            ),
            "sell_price": pl.Series([2.5] * n_rows, dtype=pl.Float32),
        }
    )

    df_28, fcols_28, _ = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=28, feature_set="full"
    )
    row_1858 = df_28.filter(pl.col("d") == 1858)
    assert row_1858.height == 1
    assert int(row_1858["month"][0]) == 2
    assert int(row_1858["day_of_month"][0]) == 29
    # lag_364 tại d_1858 (2016-02-29) khớp đúng về d_1494 (1858 - 364), không bao giờ dùng lag_365.
    assert np.isclose(float(row_1858["lag_364"][0]), 1000.0 + 1494.0, atol=1e-5)
    assert "lag_365" not in fcols_28

    # Chống rò rỉ khi horizon_shift=7: lag >= 7, thống kê trượt chỉ dùng sales <= cutoff_d.
    df_7, fcols_7, _ = build_store_features(
        base_df, cutoff_d=cutoff_d, horizon_shift=7, feature_set="full"
    )
    lag_names_7 = [c for c in fcols_7 if c.startswith("lag_")]
    assert lag_names_7 == ["lag_7", "lag_8", "lag_9", "lag_14", "lag_21", "lag_35", "lag_364"]
    assert "lag_365" not in fcols_7

    wk_horizon_end = 11101 + (cutoff_d + 28 - 1) // 7
    corrupted_df = base_df.with_columns(
        pl.when(pl.col("d") > cutoff_d)
        .then(pl.lit(999999.0, dtype=pl.Float32))
        .otherwise(pl.col("sales"))
        .alias("sales"),
        pl.when(pl.col("wm_yr_wk") > wk_horizon_end)
        .then(pl.lit(999999.0, dtype=pl.Float32))
        .otherwise(pl.col("sell_price"))
        .alias("sell_price"),
    )
    df_7_corrupted, fcols_7_corrupted, _ = build_store_features(
        corrupted_df, cutoff_d=cutoff_d, horizon_shift=7, feature_set="full"
    )
    assert fcols_7_corrupted == fcols_7
    for col in fcols_7:
        assert np.array_equal(
            df_7[col].to_numpy(),
            df_7_corrupted[col].to_numpy(),
            equal_nan=True,
        ), f"Phát hiện rò rỉ tương lai với horizon_shift=7 ở cột {col}"

    # Các ngày sau cutoff_d + 7 không được nhìn thấy d > cutoff_d qua lag_7 hoặc đặc trưng trượt.
    assert df_7.filter(pl.col("d") == cutoff_d + 7)["lag_7"][0] is not None
    assert df_7.filter(pl.col("d") == cutoff_d + 8)["lag_7"][0] is None


def test_splits_canonical_custom_and_leakage_guard() -> None:
    """Xác minh ranh giới splits.py khớp configs/project.yaml và chặn rò rỉ thời gian."""
    np = pytest.importorskip("numpy")
    from m5_forecasting.splits import (
        assert_temporal_boundaries,
        get_cv_splits,
        get_split,
        load_splits,
        make_custom_split,
    )

    splits = load_splits()
    assert set(splits.keys()) >= {"fold_1", "fold_2", "fold_3_yoy", "locked_test"}

    f1 = get_split("fold_1")
    assert (f1.train_end_d, f1.weight_start_d, f1.weight_end_d, f1.eval_start_d, f1.eval_end_d) == (
        1857,
        1830,
        1857,
        1858,
        1885,
    )
    assert f1.is_locked_test is False

    f2 = get_split("fold_2")
    assert (f2.train_end_d, f2.weight_start_d, f2.weight_end_d, f2.eval_start_d, f2.eval_end_d) == (
        1885,
        1858,
        1885,
        1886,
        1913,
    )

    f3 = get_split("fold_3_yoy")
    assert (f3.train_end_d, f3.weight_start_d, f3.weight_end_d, f3.eval_start_d, f3.eval_end_d) == (
        1549,
        1522,
        1549,
        1550,
        1577,
    )

    lt = get_split("locked_test")
    assert (lt.train_end_d, lt.weight_start_d, lt.weight_end_d, lt.eval_start_d, lt.eval_end_d) == (
        1913,
        1886,
        1913,
        1914,
        1941,
    )
    assert lt.is_locked_test is True

    assert [s.name for s in get_cv_splits()] == ["fold_1", "fold_2", "fold_3_yoy"]

    custom = make_custom_split("smoke_fold", train_end_d=392)
    assert (custom.weight_start_d, custom.weight_end_d, custom.eval_start_d, custom.eval_end_d) == (
        365,
        392,
        393,
        420,
    )

    assert_temporal_boundaries(custom, np.arange(1, 393), np.arange(393, 421))
    with pytest.raises((ValueError, AssertionError)):
        assert_temporal_boundaries(custom, np.arange(1, 394), np.arange(393, 421))
    with pytest.raises((ValueError, AssertionError)):
        assert_temporal_boundaries(custom, np.arange(1, 393), np.arange(392, 421))
    with pytest.raises((ValueError, AssertionError)):
        assert_temporal_boundaries(custom, np.arange(1, 393), np.arange(393, 422))


def test_baselines_snaive_ma28_croston_and_horizontal_df() -> None:
    """Xác minh kiểu dữ liệu baselines.py, snaive khi T<7, hệ số 0.95 của Croston SBA và an toàn chuỗi 0."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    from m5_forecasting.baselines import (
        predict_croston_sba,
        predict_from_horizontal_df,
        predict_ma28,
        predict_snaive,
        run_baseline,
    )
    from m5_forecasting.splits import make_custom_split

    # Trường hợp biên T < 7 cho snaive và T < 28 cho ma28.
    short_y = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    p_snaive_short = predict_snaive(short_y, horizon=28, season_length=7)
    assert p_snaive_short.shape == (2, 28)
    assert p_snaive_short.dtype == np.float32
    expected_snaive = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0], dtype=np.float32)
    assert np.allclose(p_snaive_short[0, :6], expected_snaive)
    assert np.all(p_snaive_short[1] == 0.0)

    p_ma_short = predict_ma28(short_y, horizon=28, window=28)
    assert p_ma_short.shape == (2, 28) and p_ma_short.dtype == np.float32
    assert np.allclose(p_ma_short[0], 2.0, atol=1e-6)

    # Hệ số chính xác 0.95 của Croston SBA tại alpha=0.1 và an toàn trên chuỗi toàn 0.
    y_croston = np.array(
        [
            [5.0, 0.0, 5.0, 0.0, 5.0, 0.0],  # nhu cầu cố định 5.0, chu kỳ 2.0 -> z/p = 2.5
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # toàn 0 -> chính xác 0.0
        ],
        dtype=np.float64,
    )
    # t=0 khởi tạo p=1.0, q=1; t=2 cập nhật p=0.1*2+0.9*1=1.1; t=4 cập nhật p=0.1*2+0.9*1.1=1.19.
    expected_p = 0.1 * 2.0 + 0.9 * (0.1 * 2.0 + 0.9 * 1.0)
    expected_classic = 5.0 / expected_p
    expected_sba = 0.95 * expected_classic

    p_sba = predict_croston_sba(y_croston, horizon=28, alpha=0.1, variant="sba")
    p_cls = predict_croston_sba(y_croston, horizon=28, alpha=0.1, variant="classic")
    assert p_sba.shape == (2, 28) and p_sba.dtype == np.float32
    assert np.all(np.isfinite(p_sba)) and np.all(p_sba >= 0.0)
    assert np.allclose(p_sba[0], expected_sba, rtol=1e-6)
    assert np.allclose(p_cls[0], expected_classic, rtol=1e-6)
    assert np.isclose(float(p_sba[0, 0] / p_cls[0, 0]), 0.95, atol=1e-6)
    assert np.all(p_sba[1] == 0.0)

    with pytest.raises(ValueError):
        predict_croston_sba(y_croston, alpha=0.0)
    with pytest.raises(ValueError):
        predict_croston_sba(y_croston, variant="bad")

    for alias in ("snaive", "m0a", "ma28", "m0b", "croston_sba", "m1a"):
        out = run_baseline(alias, y_croston)
        assert out.shape == (2, 28) and out.dtype == np.float32 and np.all(out >= 0.0)

    # Hợp đồng đầu ra của predict_from_horizontal_df.
    d_cols = {f"d_{i}": [float(i % 5), 0.0] for i in range(1, 61)}
    sales_df = pl.DataFrame({"id": ["A_CA_1_evaluation", "B_CA_1_evaluation"], **d_cols})
    split = make_custom_split("test_horiz", train_end_d=32)
    pred_df = predict_from_horizontal_df(sales_df, split, "snaive")
    assert pred_df.columns == ["id", *[f"F{h}" for h in range(1, 29)]]
    assert pred_df["id"].to_list() == ["A_CA_1_evaluation", "B_CA_1_evaluation"]
    for h in range(1, 29):
        col = f"F{h}"
        assert pred_df.schema[col] == pl.Float32
        assert (pred_df[col] >= 0.0).all()


def test_cli_smoke_synthetic_determinism_and_isolation(tmp_path: Path) -> None:
    """Xác minh tính tất định (<=1e-5) của lệnh CLI smoke tổng hợp mà không chạm thư mục dữ liệu kho mã."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy.sparse")
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    from m5_forecasting.cli import run_smoke

    raw_before = _snapshot_tree(REPO_ROOT / "data_raw")
    proc_before = _snapshot_tree(REPO_ROOT / "data_processed")

    work1 = tmp_path / "run1"
    work2 = tmp_path / "run2"
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    res1 = run_smoke(
        stores=["CA_1"],
        synthetic=True,
        work_dir=work1,
        output_dir=out1,
        seed=42,
        num_boost_round=10,
    )
    res2 = run_smoke(
        stores=["CA_1"],
        synthetic=True,
        work_dir=work2,
        output_dir=out2,
        seed=42,
        num_boost_round=10,
    )

    assert _snapshot_tree(REPO_ROOT / "data_raw") == raw_before
    assert _snapshot_tree(REPO_ROOT / "data_processed") == proc_before

    assert (out1 / "smoke_report.json").exists()
    assert (out1 / "colab_env_snapshot.json").exists()
    report1 = json.loads((out1 / "smoke_report.json").read_text(encoding="utf-8"))
    assert report1["seed"] == 42

    assert res1["parquet_sha256"] == res2["parquet_sha256"]
    wrmsse_1 = res1["lgbm_val_wrmsse"]
    wrmsse_2 = res2["lgbm_val_wrmsse"]
    if isinstance(wrmsse_1, dict):
        assert set(wrmsse_1.keys()) == set(wrmsse_2.keys())
        for k in wrmsse_1:
            assert abs(float(wrmsse_1[k]) - float(wrmsse_2[k])) <= 1e-5
    else:
        assert abs(float(wrmsse_1) - float(wrmsse_2)) <= 1e-5
