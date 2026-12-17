"""Unified CLI entrypoint and end-to-end Phase 1 smoke pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from m5_forecasting.baselines import predict_from_horizontal_df
from m5_forecasting.config import (
    MemoryMonitor,
    get_memory_stats,
    get_repo_root,
    load_configs,
    resolve_work_paths,
)
from m5_forecasting.day1_probe import (
    check_calendar,
    check_prices,
    check_raw_files,
    collect_env_snapshot,
)
from m5_forecasting.features import build_store_features
from m5_forecasting.metrics import WRMSSEEvaluator, make_store_wrmsse_feval
from m5_forecasting.prep import (
    get_store_parquet_path,
    load_category_maps,
    prepare_base_by_store,
)
from m5_forecasting.splits import (
    assert_temporal_boundaries,
    get_split,
    make_custom_split,
)

_REQUIRED_RAW_FILES = (
    "sales_train_evaluation.csv",
    "calendar.csv",
    "sell_prices.csv",
)


def _normalize_stores(stores: Sequence[str] | None) -> list[str]:
    if not stores:
        return ["CA_1"]
    normalized: list[str] = []
    seen: set[str] = set()
    for token in stores:
        for part in str(token).split(","):
            store = part.strip()
            if store and store not in seen:
                seen.add(store)
                normalized.append(store)
    return normalized or ["CA_1"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _generate_synthetic_m5_data(
    output_dir: Path,
    stores: Sequence[str],
    seed: int = 42,
    n_days: int = 420,
) -> dict[str, Any]:
    """Generate deterministic M5-schema CSVs in an isolated directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    start_dt = date(2011, 1, 29)
    weekday_names = [
        "Saturday",
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
    ]

    cal_rows: list[list[Any]] = []
    d_to_wk: dict[int, int] = {}
    for d_idx in range(1, n_days + 1):
        cur_dt = start_dt + timedelta(days=d_idx - 1)
        wk_offset = (d_idx - 1) // 7
        wm_yr_wk = 11101 + wk_offset
        d_to_wk[d_idx] = wm_yr_wk
        wday = ((d_idx - 1) % 7) + 1
        weekday = weekday_names[wday - 1]
        ev1_name = ""
        ev1_type = ""
        if cur_dt.month == 12 and cur_dt.day == 25:
            ev1_name = "Christmas"
            ev1_type = "National"
        elif d_idx == 9:
            ev1_name = "SuperBowl"
            ev1_type = "Sporting"
        snap_ca = 1 if cur_dt.day in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10) else 0
        snap_tx = 1 if cur_dt.day in (1, 3, 5, 7, 9, 11, 12, 13, 14, 15) else 0
        snap_wi = 1 if cur_dt.day in (2, 3, 5, 6, 8, 9, 11, 12, 14, 15) else 0
        cal_rows.append(
            [
                cur_dt.isoformat(),
                wm_yr_wk,
                weekday,
                wday,
                cur_dt.month,
                cur_dt.year,
                f"d_{d_idx}",
                ev1_name,
                ev1_type,
                "",
                "",
                snap_ca,
                snap_tx,
                snap_wi,
            ]
        )

    with (output_dir / "calendar.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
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

    # Order categories non-lexicographically (HOBBIES -> HOUSEHOLD -> FOODS) like real M5
    catalog = [
        ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES"),
        ("HOBBIES_1_002", "HOBBIES_1", "HOBBIES"),
        ("HOBBIES_2_001", "HOBBIES_2", "HOBBIES"),
        ("HOBBIES_2_002", "HOBBIES_2", "HOBBIES"),
        ("HOUSEHOLD_1_001", "HOUSEHOLD_1", "HOUSEHOLD"),
        ("HOUSEHOLD_1_002", "HOUSEHOLD_1", "HOUSEHOLD"),
        ("HOUSEHOLD_2_001", "HOUSEHOLD_2", "HOUSEHOLD"),
        ("HOUSEHOLD_2_002", "HOUSEHOLD_2", "HOUSEHOLD"),
        ("FOODS_1_001", "FOODS_1", "FOODS"),
        ("FOODS_1_002", "FOODS_1", "FOODS"),
        ("FOODS_2_001", "FOODS_2", "FOODS"),
        ("FOODS_2_002", "FOODS_2", "FOODS"),
    ]

    unique_wks = sorted(set(d_to_wk.values()))
    day_headers = [f"d_{i}" for i in range(1, n_days + 1)]
    sales_rows: list[list[Any]] = []
    price_rows: list[list[Any]] = []

    for store_id in stores:
        state_id = store_id.split("_")[0]
        for idx, (item_id, dept_id, cat_id) in enumerate(catalog):
            # Give the last item a slightly later release week to exercise pre-release trimming
            release_wk = unique_wks[2] if idx == len(catalog) - 1 else unique_wks[0]
            base_rate = 1.5 + 0.4 * (idx % 5)
            weekly_pattern = 1.0 + 0.25 * np.sin(2.0 * np.pi * np.arange(n_days) / 7.0)
            lam = base_rate * weekly_pattern
            series = rng.poisson(lam=lam).astype(np.int64)
            for d_idx in range(1, n_days + 1):
                if d_to_wk[d_idx] < release_wk:
                    series[d_idx - 1] = 0

            row_id = f"{item_id}_{store_id}_evaluation"
            sales_rows.append(
                [row_id, item_id, dept_id, cat_id, store_id, state_id, *series.tolist()]
            )

            base_price = round(float(rng.uniform(1.5, 12.0)), 2)
            for wk_idx, wk in enumerate(unique_wks):
                if wk < release_wk:
                    continue
                price_val = round(base_price * (1.0 + 0.05 * ((wk_idx % 4) == 0)), 2)
                price_rows.append([store_id, item_id, wk, price_val])

    with (output_dir / "sales_train_evaluation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", *day_headers]
        )
        writer.writerows(sales_rows)

    with (output_dir / "sell_prices.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["store_id", "item_id", "wm_yr_wk", "sell_price"])
        writer.writerows(price_rows)

    return {
        "n_days": n_days,
        "n_series": len(sales_rows),
        "n_prices": len(price_rows),
        "data_raw_dir": str(output_dir),
    }


def _build_prices_weight_window(
    meta_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    sell_prices_df: pl.DataFrame,
    weight_start_d: int,
    weight_end_d: int,
) -> np.ndarray:
    """Build (N_bottom, 28) sell_price matrix aligned to meta_df row order."""
    n_items = meta_df.height
    horizon = weight_end_d - weight_start_d + 1
    cal_w = (
        calendar_df.with_columns(
            pl.col("d").str.strip_prefix("d_").cast(pl.Int32).alias("d_int"),
            pl.col("wm_yr_wk").cast(pl.Int32),
        )
        .filter((pl.col("d_int") >= weight_start_d) & (pl.col("d_int") <= weight_end_d))
        .select(["d_int", "wm_yr_wk"])
        .sort("d_int")
    )
    items_idx = meta_df.with_row_index("_row_idx").select(["_row_idx", "store_id", "item_id"])
    joined = (
        items_idx.join(cal_w, how="cross")
        .join(
            sell_prices_df.with_columns(
                pl.col("wm_yr_wk").cast(pl.Int32),
                pl.col("sell_price").cast(pl.Float64),
            ),
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left",
        )
        .with_columns(pl.col("sell_price").fill_null(0.0))
        .sort(["_row_idx", "d_int"])
    )
    return joined["sell_price"].to_numpy().reshape(n_items, horizon)


def run_smoke(
    stores: Sequence[str] = ("CA_1",),
    synthetic: bool = False,
    data_raw_dir: Path | None = None,
    work_dir: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
    num_boost_round: int = 20,
) -> dict[str, Any]:
    """Execute end-to-end Phase 1 smoke verification across ETL, FE, CV, baselines, and LGBM."""
    t_start = time.perf_counter()
    timings_sec: dict[str, float] = {}

    store_list = _normalize_stores(stores)
    repo_root = get_repo_root()
    configs = load_configs(repo_root=repo_root)
    project_cfg = configs["project"]
    lgbm_cfg = configs["lgbm_params"]

    base_work_paths = resolve_work_paths(
        project_cfg=project_cfg,
        repo_root=repo_root,
        work_dir=work_dir,
    )
    candidate_raw_dir = (
        Path(data_raw_dir) if data_raw_dir is not None else base_work_paths.data_raw_dir
    )
    raw_present = all((candidate_raw_dir / fname).is_file() for fname in _REQUIRED_RAW_FILES)
    use_synthetic = bool(synthetic) or (not raw_present)

    if use_synthetic:
        isolated_root = (
            Path(work_dir) if work_dir is not None else (repo_root / "outputs" / "smoke_synthetic")
        )
        effective_data_raw = (
            Path(data_raw_dir) if data_raw_dir is not None else (isolated_root / "data_raw")
        )
        effective_data_processed = isolated_root / "data_processed"
        effective_base_by_store = effective_data_processed / "base_by_store"
        effective_output_dir = (
            Path(output_dir) if output_dir is not None else (isolated_root / "outputs")
        )
        if effective_data_raw.resolve() == (repo_root / "data_raw").resolve():
            raise RuntimeError(
                "Refusing to write synthetic data into repository data_raw directory"
            )
        if effective_data_processed.resolve() == (repo_root / "data_processed").resolve():
            raise RuntimeError(
                "Refusing to write synthetic processed data into repository data_processed directory"
            )
    else:
        effective_data_raw = candidate_raw_dir
        effective_data_processed = base_work_paths.data_processed_dir
        effective_base_by_store = base_work_paths.base_by_store_dir
        effective_output_dir = (
            Path(output_dir) if output_dir is not None else base_work_paths.outputs_dir
        )

    effective_output_dir.mkdir(parents=True, exist_ok=True)
    monitor = MemoryMonitor().start()

    if use_synthetic:
        t0 = time.perf_counter()
        _generate_synthetic_m5_data(
            output_dir=effective_data_raw,
            stores=store_list,
            seed=seed,
            n_days=420,
        )
        timings_sec["synthetic_gen"] = round(time.perf_counter() - t0, 4)

    # 1. Day 1 probe checks
    t0 = time.perf_counter()
    check_raw_files(effective_data_raw, strict_full_m5=not use_synthetic)
    check_calendar(effective_data_raw / "calendar.csv")
    check_prices(effective_data_raw / "sell_prices.csv")
    timings_sec["day1_probe"] = round(time.perf_counter() - t0, 4)
    monitor.snapshot("after_day1_probe")

    # 2. Polars .unpivot() ETL -> base_by_store/*.parquet
    t0 = time.perf_counter()
    prep_summary = prepare_base_by_store(
        data_raw_dir=effective_data_raw,
        data_processed_dir=effective_data_processed,
        stores=store_list,
        audit=True,
    )
    timings_sec["prep"] = round(time.perf_counter() - t0, 4)
    monitor.snapshot("after_prep")

    parquet_sha256 = {
        store_id: _sha256_file(get_store_parquet_path(effective_base_by_store, store_id))
        for store_id in store_list
    }
    category_maps = load_category_maps(Path(prep_summary["category_maps_path"]))
    item_to_code: dict[str, int] = {str(k): int(v) for k, v in category_maps["item_id"].items()}

    # 3. Determine temporal split
    sales_store_df = (
        pl.scan_csv(effective_data_raw / "sales_train_evaluation.csv")
        .filter(pl.col("store_id").is_in(store_list))
        .collect()
    )
    calendar_df = pl.read_csv(effective_data_raw / "calendar.csv")
    sell_prices_df = (
        pl.scan_csv(effective_data_raw / "sell_prices.csv")
        .filter(pl.col("store_id").is_in(store_list))
        .collect()
    )

    d_cols = [c for c in sales_store_df.columns if c.startswith("d_")]
    max_d = max(int(c.split("_")[1]) for c in d_cols)
    if (not use_synthetic) and max_d >= 1941:
        split = get_split("fold_2", project_cfg=project_cfg)
    else:
        split = make_custom_split(
            name="smoke_fold",
            train_end_d=max_d - 28,
            horizon=28,
            label="Smoke-Custom",
        )

    # 4. Build horizontal evaluation matrices & run baselines
    t0 = time.perf_counter()
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    meta_df = sales_store_df.select(meta_cols)
    train_d_cols = [f"d_{d}" for d in range(split.train_start_d, split.train_end_d + 1)]
    eval_d_cols = [f"d_{d}" for d in range(split.eval_start_d, split.eval_end_d + 1)]

    y_train = sales_store_df.select(train_d_cols).to_numpy().astype(np.float64)
    y_eval_true = sales_store_df.select(eval_d_cols).to_numpy().astype(np.float64)
    prices_weight_window = _build_prices_weight_window(
        meta_df=meta_df,
        calendar_df=calendar_df,
        sell_prices_df=sell_prices_df,
        weight_start_d=split.weight_start_d,
        weight_end_d=split.weight_end_d,
    )

    evaluator = WRMSSEEvaluator.from_raw(
        meta_df=meta_df,
        y_train=y_train,
        prices_weight_window=prices_weight_window,
    )
    baseline_wrmsse: dict[str, float] = {}
    pred_cols = [f"F{i}" for i in range(1, 29)]
    for model_name in ("snaive", "ma28", "croston_sba"):
        pred_df = predict_from_horizontal_df(sales_store_df, split=split, model_name=model_name)
        pred_arr = pred_df.select(pred_cols).to_numpy().astype(np.float64)
        baseline_wrmsse[model_name] = float(evaluator.evaluate(y_eval_true, pred_arr))
    timings_sec["baselines"] = round(time.perf_counter() - t0, 4)
    monitor.snapshot("after_baselines")

    # 5. Per-store FE + LightGBM 4.x PA 3 smoke training with 4-level feval
    t0 = time.perf_counter()
    lgbm_params = dict(lgbm_cfg["shared_invariants"])
    lgbm_params["learning_rate"] = float(lgbm_cfg["cv_sweep_tier"]["learning_rate"])
    lgbm_params["seed"] = int(seed)
    lgbm_params["deterministic"] = True
    lgbm_params["metric"] = "None"
    lgbm_params["verbose"] = -1

    store_wrmsse: dict[str, float] = {}
    y_pred_all = np.zeros_like(y_eval_true, dtype=np.float64)
    meta_store_ids = meta_df["store_id"].to_numpy()

    for store_id in store_list:
        base_df = pl.read_parquet(get_store_parquet_path(effective_base_by_store, store_id))
        feat_df, feature_cols, cat_cols = build_store_features(
            base_df=base_df,
            cutoff_d=split.train_end_d,
            horizon_shift=28,
            feature_set="full",
        )
        if "lag_365" in feature_cols:
            raise AssertionError("Forbidden feature lag_365 found in feature_cols")

        train_df = feat_df.filter(pl.col("d") <= split.train_end_d)
        val_df = feat_df.filter(
            (pl.col("d") >= split.eval_start_d) & (pl.col("d") <= split.eval_end_d)
        )
        assert_temporal_boundaries(
            split=split,
            train_d=train_df["d"].to_numpy(),
            eval_d=val_df["d"].to_numpy(),
        )

        store_indices = np.flatnonzero(meta_store_ids == store_id)
        store_meta_df = meta_df.filter(pl.col("store_id") == store_id)
        y_train_store = y_train[store_indices]
        prices_w_store = prices_weight_window[store_indices]
        store_item_codes = np.array(
            [item_to_code[str(it)] for it in store_meta_df["item_id"].to_list()],
            dtype=np.int16,
        )

        val_item_codes = val_df["item_id_code"].to_numpy()
        val_days = val_df["d"].to_numpy()
        feval = make_store_wrmsse_feval(
            store_meta_df=store_meta_df,
            y_train_store=y_train_store,
            prices_weight_window=prices_w_store,
            y_val_true=None,
            horizon=28,
            val_days=val_days,
            eval_start_d=split.eval_start_d,
            store_item_codes=store_item_codes,
            val_item_codes=val_item_codes,
        )

        X_train = train_df.select(feature_cols).to_arrow()
        y_tr = train_df["sales"].to_numpy()
        X_val = val_df.select(feature_cols).to_arrow()
        y_va = val_df["sales"].to_numpy()

        dtrain = lgb.Dataset(
            X_train,
            label=y_tr,
            categorical_feature=cat_cols,
            free_raw_data=False,
        )
        dval = lgb.Dataset(
            X_val,
            label=y_va,
            reference=dtrain,
            categorical_feature=cat_cols,
            free_raw_data=False,
        )

        booster = lgb.train(
            lgbm_params,
            dtrain,
            num_boost_round=int(num_boost_round),
            valid_sets=[dval],
            valid_names=["val"],
            feval=feval,
            callbacks=[lgb.early_stopping(10, verbose=False)],
        )
        best_iter = (
            int(booster.best_iteration)
            if booster.best_iteration and booster.best_iteration > 0
            else int(num_boost_round)
        )
        val_preds = np.asarray(
            booster.predict(X_val, num_iteration=best_iter),
            dtype=np.float64,
        )
        _, store_score, _ = feval(val_preds, dval)
        store_wrmsse[store_id] = float(store_score)

        # Scatter predictions into global bottom matrix aligned with meta_df
        code_to_global_idx = {
            int(code): int(global_idx)
            for code, global_idx in zip(store_item_codes, store_indices, strict=True)
        }
        row_global_idx = np.array(
            [code_to_global_idx[int(c)] for c in val_item_codes],
            dtype=np.int64,
        )
        day_offsets = val_days.astype(np.int64) - int(split.eval_start_d)
        valid_off = (day_offsets >= 0) & (day_offsets < 28)
        y_pred_all[row_global_idx[valid_off], day_offsets[valid_off]] = val_preds[valid_off]

    timings_sec["lgbm_smoke"] = round(time.perf_counter() - t0, 4)
    lgbm_val_wrmsse = float(evaluator.evaluate(y_eval_true, y_pred_all))

    timings_sec["total"] = round(time.perf_counter() - t_start, 4)
    monitor.snapshot("smoke_end")
    mem_stats = get_memory_stats()
    peak_rss_gb = max(
        float(mem_stats.get("peak_rss_gb") or 0.0),
        float(monitor.peak_rss_gb),
    )

    collect_env_snapshot(
        output_path=effective_output_dir / "colab_env_snapshot.json",
        timings_sec=timings_sec,
    )

    report: dict[str, Any] = {
        "stores": store_list,
        "synthetic": use_synthetic,
        "split": split.name,
        "seed": int(seed),
        "num_boost_round": int(num_boost_round),
        "store_wrmsse": store_wrmsse,
        "baseline_wrmsse": baseline_wrmsse,
        "lgbm_val_wrmsse": lgbm_val_wrmsse,
        "parquet_sha256": parquet_sha256,
        "peak_rss_gb": peak_rss_gb,
        "timings_sec": timings_sec,
        "output_dir": str(effective_output_dir),
    }

    report_path = effective_output_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _add_smoke_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--stores",
        nargs="+",
        default=["CA_1"],
        help="Store IDs (space or comma-separated), e.g. --stores CA_1",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate isolated synthetic M5 data in outputs/smoke_synthetic (or --work-dir).",
    )
    parser.add_argument("--data-raw-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-boost-round", type=int, default=20)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m5_forecasting",
        description="M5 Forecasting (PA 3 Store-Partitioned Pipeline) CLI",
    )
    parser.add_argument(
        "--stage",
        choices=["smoke"],
        default=None,
        help="Optional stage alias (e.g. --stage smoke)",
    )
    _add_smoke_arguments(parser)

    subparsers = parser.add_subparsers(dest="command")
    smoke_parser = subparsers.add_parser(
        "smoke",
        help="Run Phase 1 end-to-end smoke check.",
    )
    _add_smoke_arguments(smoke_parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "smoke" or args.stage == "smoke":
        report = run_smoke(
            stores=args.stores,
            synthetic=args.synthetic,
            data_raw_dir=args.data_raw_dir,
            work_dir=args.work_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            num_boost_round=args.num_boost_round,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    parser.print_help()
    return 1
