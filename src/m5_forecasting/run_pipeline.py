"""Bộ điều phối CLI thống nhất cho pipeline M5 đa giai đoạn (probe|prep|eda|smoke|baselines|dryrun|cv|test|m4|eval)."""

from __future__ import annotations

import argparse
import inspect
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from m5_forecasting.config import get_repo_root, load_configs, resolve_work_paths

STAGE_CHOICES: tuple[str, ...] = (
    "probe",
    "prep",
    "eda",
    "smoke",
    "baselines",
    "dryrun",
    "cv",
    "test",
    "m4",
    "eval",
)

_REQUIRED_RAW_FILES: tuple[str, ...] = (
    "sales_train_evaluation.csv",
    "calendar.csv",
    "sell_prices.csv",
)


def parse_stores_arg(
    stores: Sequence[str] | str | None,
    default_stores: Sequence[str],
) -> list[str]:
    """Chuẩn hóa danh sách mã cửa hàng cách nhau bằng dấu cách hoặc dấu phẩy, mặc định dùng default_stores."""
    if stores is None:
        return [str(s) for s in default_stores]
    raw_tokens = [stores] if isinstance(stores, str) else list(stores)
    normalized: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        for part in str(token).split(","):
            clean = part.strip()
            if clean and clean not in seen:
                seen.add(clean)
                normalized.append(clean)
    return normalized or [str(s) for s in default_stores]


def _call_compatible(func: Callable[..., Any], **kwargs: Any) -> Any:
    """Gọi hàm thực thi giai đoạn và chỉ truyền các tham số từ khóa mà chữ ký hàm chấp nhận."""
    sig = inspect.signature(func)
    accepts_var_kw = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )
    if accepts_var_kw:
        return func(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return func(**filtered)


def _resolve_execution_dirs(
    *,
    repo_root: Path,
    project_cfg: dict[str, Any],
    stores: Sequence[str],
    synthetic: bool,
    data_raw_dir: Path | None,
    work_dir: Path | None,
    output_dir: Path | None,
    seed: int,
    generate_if_synthetic: bool = True,
) -> tuple[Path, Path, Path, bool]:
    base_wp = resolve_work_paths(
        project_cfg=project_cfg,
        repo_root=repo_root,
        work_dir=work_dir,
    )
    candidate_raw = Path(data_raw_dir) if data_raw_dir is not None else base_wp.data_raw_dir
    raw_present = all((candidate_raw / fname).is_file() for fname in _REQUIRED_RAW_FILES)
    use_synthetic = bool(synthetic)

    if use_synthetic:
        isolated_root = (
            Path(work_dir)
            if work_dir is not None
            else (
                Path(output_dir) / "_synthetic_work"
                if output_dir is not None
                else (repo_root / "outputs" / "pipeline_synthetic")
            )
        )
        eff_raw = Path(data_raw_dir) if data_raw_dir is not None else (isolated_root / "data_raw")
        eff_proc = isolated_root / "data_processed"
        eff_out = Path(output_dir) if output_dir is not None else (isolated_root / "outputs")

        if eff_raw.resolve() == (repo_root / "data_raw").resolve():
            raise RuntimeError(
                "Từ chối ghi dữ liệu thô tổng hợp vào thư mục data_raw/ của kho mã nguồn"
            )
        if eff_proc.resolve() == (repo_root / "data_processed").resolve():
            raise RuntimeError(
                "Từ chối ghi dữ liệu tổng hợp đã xử lý vào thư mục data_processed/ của kho mã nguồn"
            )

        if generate_if_synthetic and not all(
            (eff_raw / fname).is_file() for fname in _REQUIRED_RAW_FILES
        ):
            from m5_forecasting.cli import _generate_synthetic_m5_data

            _generate_synthetic_m5_data(
                output_dir=eff_raw,
                stores=stores,
                seed=seed,
                n_days=420,
            )
    else:
        if not raw_present and not generate_if_synthetic:
            pass
        eff_raw = candidate_raw
        eff_proc = base_wp.data_processed_dir
        eff_out = Path(output_dir) if output_dir is not None else base_wp.outputs_dir

    eff_out.mkdir(parents=True, exist_ok=True)
    return eff_raw, eff_proc, eff_out, use_synthetic


def _maybe_prepare_synthetic_stores(
    *,
    repo_root: Path,
    eff_raw: Path,
    eff_proc: Path,
    target_stores: Sequence[str],
    use_synthetic: bool,
    max_d: int,
) -> Path:
    """Đảm bảo các phân vùng Parquet theo cửa hàng đã tồn tại trong thư mục xử lý cô lập cho lần chạy tổng hợp/max_d nhỏ."""
    from m5_forecasting.prep import get_store_parquet_path, prepare_base_by_store

    base_store_dir = eff_proc / "base_by_store"
    can_auto_prep = use_synthetic or (
        max_d < 1913 and eff_proc.resolve() != (repo_root / "data_processed").resolve()
    )
    ready = (eff_proc / "category_maps.json").is_file() and all(
        get_store_parquet_path(base_store_dir, s).is_file() for s in target_stores
    )
    if can_auto_prep and not ready:
        prepare_base_by_store(
            data_raw_dir=eff_raw,
            data_processed_dir=eff_proc,
            stores=target_stores,
            audit=False,
        )
    return base_store_dir


def _resolve_lgbm_split(
    fold_name: str,
    max_d: int,
    *,
    is_locked_test: bool = False,
) -> Any:
    """Trả về SplitSpec tùy chỉnh khi max_d không đáp ứng được các mốc cố định d_1913/d_1941."""
    from m5_forecasting.metrics import _resolve_splits_for_max_d
    from m5_forecasting.splits import HORIZON_DAYS, make_custom_split

    if is_locked_test or fold_name == "locked_test":
        if max_d < 1941:
            return make_custom_split(
                name=fold_name,
                train_end_d=max_d - HORIZON_DAYS,
                horizon=HORIZON_DAYS,
                is_locked_test=True,
                label="Synthetic-Locked-Test",
            )
        return None

    if max_d < 1913:
        cv_splits, _ = _resolve_splits_for_max_d(max_d, None, None)
        cv_by_name = {sp.name: sp for sp in cv_splits}
        if fold_name in cv_by_name:
            return cv_by_name[fold_name]
        train_end = (
            (max_d - 2 * HORIZON_DAYS) if max_d >= 3 * HORIZON_DAYS else (max_d - HORIZON_DAYS)
        )
        return make_custom_split(
            name=fold_name,
            train_end_d=train_end,
            horizon=HORIZON_DAYS,
            label=f"Custom-{fold_name}",
        )

    if fold_name not in {"fold_1", "fold_2", "fold_3_yoy", "locked_test"}:
        return make_custom_split(
            name=fold_name,
            train_end_d=min(max_d, 1913) - HORIZON_DAYS,
            horizon=HORIZON_DAYS,
            label=f"Custom-{fold_name}",
        )
    return None


def run_pipeline(
    stage: str = "smoke",
    *,
    stores: Sequence[str] | str | None = None,
    isolate_stores: bool = False,
    synthetic: bool = False,
    data_raw_dir: Path | None = None,
    output_dir: Path | None = None,
    work_dir: Path | None = None,
    seed: int = 42,
    num_boost_round: int | None = None,
    split_name: str | None = None,
    exp_id: str | None = None,
    objective: str = "tweedie",
) -> dict[str, Any]:
    """Thực thi một giai đoạn pipeline theo tên với cơ chế cô lập nhất quán giữa Colab/cục bộ và dữ liệu tổng hợp."""
    stage_key = str(stage).strip().lower()
    if stage_key not in STAGE_CHOICES:
        raise ValueError(f"Giai đoạn pipeline không hợp lệ {stage!r}; phải thuộc {STAGE_CHOICES}")

    t_start = time.perf_counter()
    repo_root = get_repo_root()
    configs = load_configs(repo_root=repo_root)
    project_cfg = configs["project"]
    lgbm_cfg = configs["lgbm_params"]
    eval_inv_cfg = configs.get("eval_inventory", {})
    canonical_stores: list[str] = [str(s) for s in project_cfg.get("stores", ["CA_1"])]

    eff_work = (
        Path(work_dir)
        if work_dir is not None
        else (
            Path(output_dir) / "_synthetic_work" if (synthetic and output_dir is not None) else None
        )
    )

    if stage_key == "smoke":
        from m5_forecasting.cli import run_smoke

        smoke_stores = parse_stores_arg(stores, default_stores=("CA_1",))
        smoke_rounds = int(num_boost_round) if num_boost_round is not None else 20
        smoke_res = run_smoke(
            stores=smoke_stores,
            synthetic=synthetic,
            data_raw_dir=data_raw_dir,
            work_dir=eff_work,
            output_dir=output_dir,
            seed=seed,
            num_boost_round=smoke_rounds,
        )
        return {"stage": "smoke", "isolate_stores": bool(isolate_stores), **smoke_res}

    default_for_stage = ("CA_1",) if synthetic and stores is None else canonical_stores
    target_stores = parse_stores_arg(stores, default_stores=default_for_stage)
    eff_raw, eff_proc, eff_out, use_synthetic = _resolve_execution_dirs(
        repo_root=repo_root,
        project_cfg=project_cfg,
        stores=target_stores,
        synthetic=synthetic,
        data_raw_dir=data_raw_dir,
        work_dir=eff_work,
        output_dir=output_dir,
        seed=seed,
    )

    if stage_key == "probe":
        from m5_forecasting.day1_probe import run_day1_probe

        probe_res = run_day1_probe(
            data_raw_dir=eff_raw,
            output_dir=eff_out,
            strict_full_m5=not use_synthetic,
        )
        return {
            "stage": "probe",
            "synthetic": use_synthetic,
            "output_dir": str(eff_out),
            "runtime_sec": round(time.perf_counter() - t_start, 4),
            "probe": probe_res,
        }

    if stage_key == "prep":
        from m5_forecasting.prep import prepare_base_by_store

        reuse_maps = (not use_synthetic) and (eff_proc / "category_maps.json").is_file()
        prep_res = prepare_base_by_store(
            data_raw_dir=eff_raw,
            data_processed_dir=eff_proc,
            stores=target_stores,
            reuse_category_maps=reuse_maps,
            audit=True,
        )
        return {
            "stage": "prep",
            "synthetic": use_synthetic,
            "stores": target_stores,
            "output_dir": str(eff_out),
            "runtime_sec": round(time.perf_counter() - t_start, 4),
            **prep_res,
        }

    if stage_key == "eda":
        from m5_forecasting import eda_plots

        figures_dir = eff_out / "figures"
        metrics_dir = eff_out / "metrics"
        figures_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        eda_fn = getattr(eda_plots, "run_eda_plots", None)
        if eda_fn is None:
            raise AttributeError("m5_forecasting.eda_plots phải định nghĩa hàm run_eda_plots")

        eda_res = _call_compatible(
            eda_fn,
            data_raw_dir=eff_raw,
            output_dir=eff_out,
            outputs_dir=eff_out,
            figures_dir=figures_dir,
            sbc_audit=True,
            sbc_audit_path=metrics_dir / "sbc_audit.json",
            synthetic=use_synthetic,
            work_dir=eff_work,
            seed=seed,
        )
        return {
            "stage": "eda",
            "synthetic": use_synthetic,
            "output_dir": str(eff_out),
            "runtime_sec": round(time.perf_counter() - t_start, 4),
            "result": eda_res,
        }

    if stage_key == "baselines":
        import polars as pl

        from m5_forecasting.baselines import predict_from_horizontal_df
        from m5_forecasting.metrics import _resolve_splits_for_max_d

        sales_df = (
            pl.scan_csv(eff_raw / "sales_train_evaluation.csv")
            .filter(pl.col("store_id").is_in(target_stores))
            .collect()
        )
        d_nums = [int(c[2:]) for c in sales_df.columns if c.startswith("d_") and c[2:].isdigit()]
        max_d = max(d_nums)
        cv_splits, _ = _resolve_splits_for_max_d(max_d, None, None)

        preds_dir = eff_out / "predictions"
        preds_dir.mkdir(parents=True, exist_ok=True)
        written_files: list[str] = []

        for model_id, b_key in (
            ("m0a_snaive", "snaive"),
            ("m0b_ma28", "ma28"),
            ("m1a_croston_sba", "croston_sba"),
        ):
            for sp in cv_splits:
                pred_df = predict_from_horizontal_df(sales_df, split=sp, model_name=b_key)
                out_pq = preds_dir / f"{model_id}_{sp.name}.parquet"
                pred_df.write_parquet(out_pq)
                written_files.append(str(out_pq))

        ridge_result: Any = None
        from m5_forecasting import baselines as baselines_mod
        from m5_forecasting.prep import get_store_parquet_path

        ridge_fn = getattr(baselines_mod, "run_ridge_direct28_cv", None)
        base_store_dir = _maybe_prepare_synthetic_stores(
            repo_root=repo_root,
            eff_raw=eff_raw,
            eff_proc=eff_proc,
            target_stores=target_stores,
            use_synthetic=use_synthetic,
            max_d=max_d,
        )
        if ridge_fn is not None and all(
            get_store_parquet_path(base_store_dir, s).is_file() for s in target_stores
        ):
            ridge_result = _call_compatible(
                ridge_fn,
                data_raw_dir=eff_raw,
                data_processed_dir=eff_proc,
                base_by_store_dir=base_store_dir,
                outputs_dir=eff_out,
                output_dir=eff_out,
                predictions_dir=preds_dir,
                stores=target_stores,
                folds=[sp.name for sp in cv_splits],
                cv_splits=cv_splits,
            )
            if isinstance(ridge_result, dict):
                for sp in cv_splits:
                    ridge_pq = preds_dir / f"m1b_ridge_{sp.name}.parquet"
                    if ridge_pq.is_file() and str(ridge_pq) not in written_files:
                        written_files.append(str(ridge_pq))

        return {
            "stage": "baselines",
            "synthetic": use_synthetic,
            "stores": target_stores,
            "predictions_written": written_files,
            "ridge_cv": ridge_result,
            "output_dir": str(eff_out),
            "runtime_sec": round(time.perf_counter() - t_start, 4),
        }

    if stage_key in {"dryrun", "cv", "test"}:
        import polars as pl

        from m5_forecasting import train_lgbm
        from m5_forecasting.metrics import _resolve_splits_for_max_d

        sales_header = pl.read_csv(eff_raw / "sales_train_evaluation.csv", n_rows=0).columns
        d_nums = [int(c[2:]) for c in sales_header if c.startswith("d_") and c[2:].isdigit()]
        max_d = max(d_nums, default=0)

        base_store_dir = _maybe_prepare_synthetic_stores(
            repo_root=repo_root,
            eff_raw=eff_raw,
            eff_proc=eff_proc,
            target_stores=target_stores,
            use_synthetic=use_synthetic,
            max_d=max_d,
        )

        pa3_fn = getattr(train_lgbm, "run_pa3_lgbm", None)
        if pa3_fn is None:
            raise AttributeError("m5_forecasting.train_lgbm phải định nghĩa hàm run_pa3_lgbm")

        if stage_key == "dryrun":
            eff_split = split_name or ("fold_2" if max_d >= 1913 else "smoke_fold")
            custom_sp = _resolve_lgbm_split(eff_split, max_d)
            eff_isolate = bool(isolate_stores) and (custom_sp is None)
            eff_rounds = int(num_boost_round) if num_boost_round is not None else 20
            eff_exp = exp_id or "dryrun_m3_tweedie"
            res = _call_compatible(
                pa3_fn,
                stores=target_stores,
                split_name=eff_split,
                fold=eff_split,
                split=custom_sp,
                exp_id=eff_exp,
                objective=objective,
                num_boost_round=eff_rounds,
                isolate_stores=eff_isolate,
                data_raw_dir=eff_raw,
                data_processed_dir=eff_proc,
                base_by_store_dir=base_store_dir,
                work_dir=eff_work,
                outputs_dir=eff_out,
                output_dir=eff_out,
                seed=seed,
                synthetic=use_synthetic,
                report_path=eff_out / "metrics" / "dryrun_10stores_report.json",
            )
            return {
                "stage": "dryrun",
                "isolate_stores": bool(isolate_stores),
                "synthetic": use_synthetic,
                "output_dir": str(eff_out),
                "runtime_sec": round(time.perf_counter() - t_start, 4),
                "result": res,
            }

        if stage_key == "cv":
            cv_splits_for_d, _ = _resolve_splits_for_max_d(max_d, None, None)
            folds_to_run = (
                [split_name] if split_name is not None else [sp.name for sp in cv_splits_for_d]
            )
            eff_rounds = (
                int(num_boost_round)
                if num_boost_round is not None
                else int(lgbm_cfg["cv_sweep_tier"]["num_boost_round"])
            )
            eff_exp = exp_id or ("m3_tweedie" if objective == "tweedie" else "m2_l2")
            cv_results: dict[str, Any] = {}
            for fold_id in folds_to_run:
                custom_sp = _resolve_lgbm_split(fold_id, max_d)
                fold_isolate = bool(isolate_stores) and (custom_sp is None)
                cv_results[fold_id] = _call_compatible(
                    pa3_fn,
                    stores=target_stores,
                    split_name=fold_id,
                    fold=fold_id,
                    split=custom_sp,
                    exp_id=eff_exp,
                    objective=objective,
                    num_boost_round=eff_rounds,
                    isolate_stores=fold_isolate,
                    data_raw_dir=eff_raw,
                    data_processed_dir=eff_proc,
                    base_by_store_dir=base_store_dir,
                    work_dir=eff_work,
                    outputs_dir=eff_out,
                    output_dir=eff_out,
                    seed=seed,
                    synthetic=use_synthetic,
                )
            return {
                "stage": "cv",
                "exp_id": eff_exp,
                "folds": cv_results,
                "isolate_stores": bool(isolate_stores),
                "synthetic": use_synthetic,
                "output_dir": str(eff_out),
                "runtime_sec": round(time.perf_counter() - t_start, 4),
            }

        # stage_key == "test": Chốt bảo vệ Locked Test bắt buộc valid_sets=None và số vòng lặp đã đóng băng (frozen_iterations)
        frozen_rel = lgbm_cfg.get("locked_test_policy", {}).get(
            "frozen_iterations_path",
            "outputs/metrics/frozen_test_iterations.json",
        )
        frozen_path = (
            eff_out / Path(frozen_rel).relative_to("outputs")
            if str(frozen_rel).startswith("outputs")
            else (repo_root / str(frozen_rel))
        )
        frozen_iters: dict[str, int] | None = None
        if frozen_path.is_file():
            loaded_frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            if isinstance(loaded_frozen, dict):
                raw_store_iters = (
                    loaded_frozen["stores"]
                    if "stores" in loaded_frozen and isinstance(loaded_frozen["stores"], dict)
                    else loaded_frozen
                )
                frozen_iters = {
                    str(k): int(v)
                    for k, v in raw_store_iters.items()
                    if isinstance(v, (int, float))
                }
        if frozen_iters is None and num_boost_round is None:
            raise FileNotFoundError(
                f"Giai đoạn Locked Test yêu cầu tệp frozen_iterations tại {frozen_path} "
                "hoặc tham số tường minh --num-boost-round (cấm early stopping trên locked_test)."
            )

        custom_test_sp = _resolve_lgbm_split("locked_test", max_d, is_locked_test=True)
        test_isolate = bool(isolate_stores) and (custom_test_sp is None)
        eff_exp = exp_id or "m3_tweedie_locked_test"
        test_res = _call_compatible(
            pa3_fn,
            stores=target_stores,
            split_name="locked_test",
            fold="locked_test",
            split=custom_test_sp,
            exp_id=eff_exp,
            objective=objective,
            num_boost_round=num_boost_round,
            frozen_iterations=frozen_iters,
            use_early_stopping=False,
            valid_sets=None,
            isolate_stores=test_isolate,
            data_raw_dir=eff_raw,
            data_processed_dir=eff_proc,
            base_by_store_dir=base_store_dir,
            work_dir=eff_work,
            outputs_dir=eff_out,
            output_dir=eff_out,
            seed=seed,
            synthetic=use_synthetic,
        )
        return {
            "stage": "test",
            "exp_id": eff_exp,
            "valid_sets": None,
            "isolate_stores": bool(isolate_stores),
            "synthetic": use_synthetic,
            "output_dir": str(eff_out),
            "runtime_sec": round(time.perf_counter() - t_start, 4),
            "result": test_res,
        }

    if stage_key == "m4":
        from importlib import import_module

        m4_mod: Any = None
        try:
            m4_mod = import_module("m5_forecasting.train_m4_upgrade")
        except ModuleNotFoundError as exc:
            if not use_synthetic:
                raise NotImplementedError(
                    "Giai đoạn 'm4' (train_m4_upgrade) chỉ được mở sau quyết định GO ở Giai đoạn 3 / Gate 2."
                ) from exc

        if m4_mod is not None:
            m4_fn = getattr(m4_mod, "run_m4_upgrade", None)
            if m4_fn is not None:
                import polars as pl

                from m5_forecasting.metrics import _resolve_splits_for_max_d

                sales_header = pl.read_csv(eff_raw / "sales_train_evaluation.csv", n_rows=0).columns
                d_nums = [
                    int(c[2:]) for c in sales_header if c.startswith("d_") and c[2:].isdigit()
                ]
                max_d = max(d_nums, default=0)
                base_store_dir = _maybe_prepare_synthetic_stores(
                    repo_root=repo_root,
                    eff_raw=eff_raw,
                    eff_proc=eff_proc,
                    target_stores=target_stores,
                    use_synthetic=use_synthetic,
                    max_d=max_d,
                )
                m4_cv_splits, m4_lt_split = _resolve_splits_for_max_d(max_d, None, None)
                m4_split = (
                    _resolve_lgbm_split(split_name, max_d) if split_name is not None else None
                )
                m4_res = _call_compatible(
                    m4_fn,
                    stores=target_stores,
                    isolate_stores=bool(isolate_stores) and (max_d >= 1913),
                    data_raw_dir=eff_raw,
                    data_processed_dir=eff_proc,
                    base_by_store_dir=base_store_dir,
                    work_dir=eff_work,
                    outputs_dir=eff_out,
                    output_dir=eff_out,
                    cv_splits=m4_cv_splits if max_d < 1913 else None,
                    locked_test_split=m4_lt_split if max_d < 1941 else None,
                    split=m4_split,
                    split_name=split_name,
                    fold=split_name,
                    exp_id=exp_id,
                    objective=objective,
                    num_boost_round=num_boost_round,
                    seed=seed,
                    synthetic=use_synthetic,
                )
                return {
                    "stage": "m4",
                    "synthetic": use_synthetic,
                    "output_dir": str(eff_out),
                    "runtime_sec": round(time.perf_counter() - t_start, 4),
                    "result": m4_res,
                }

        # Kiểm tra độ sẵn sàng đặc trưng Direct-4-Week trên dữ liệu tổng hợp với horizon_shift thuộc {7, 14, 21, 28}
        import polars as pl

        from m5_forecasting.features import build_store_features
        from m5_forecasting.prep import get_store_parquet_path, prepare_base_by_store

        base_store_dir = eff_proc / "base_by_store"
        if not get_store_parquet_path(base_store_dir, target_stores[0]).is_file():
            prepare_base_by_store(
                data_raw_dir=eff_raw,
                data_processed_dir=eff_proc,
                stores=[target_stores[0]],
                audit=False,
            )
        base_df = pl.read_parquet(get_store_parquet_path(base_store_dir, target_stores[0]))
        max_d = int(base_df["d"].max())
        cutoff_d = (max_d - 56) if max_d >= 84 else (max_d - 28)
        horizon_cols: dict[str, int] = {}
        for h_shift in (7, 14, 21, 28):
            _, fcols, _ = build_store_features(
                base_df=base_df,
                cutoff_d=cutoff_d,
                horizon_shift=h_shift,
                feature_set="full",
            )
            horizon_cols[f"W_h{h_shift}"] = len(fcols)
        return {
            "stage": "m4",
            "synthetic": True,
            "direct4w_feature_counts": horizon_cols,
            "output_dir": str(eff_out),
            "runtime_sec": round(time.perf_counter() - t_start, 4),
        }

    # stage_key == "eval": Đánh giá tổng hợp các baseline CV và kiểm thử tồn kho
    import numpy as np
    import polars as pl

    from m5_forecasting.baselines import predict_from_horizontal_df
    from m5_forecasting.inventory_sim import classify_sbc_series, run_inventory_simulation
    from m5_forecasting.metrics import (
        _resolve_splits_for_max_d,
        build_prices_weight_window,
        evaluate_baseline_cv_suite,
    )

    metrics_dir = eff_out / "metrics"
    preds_dir = eff_out / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    sales_header = pl.read_csv(eff_raw / "sales_train_evaluation.csv", n_rows=0).columns
    d_nums = [int(c[2:]) for c in sales_header if c.startswith("d_") and c[2:].isdigit()]
    max_d = max(d_nums)
    cv_splits, lt_split = _resolve_splits_for_max_d(max_d, None, None)

    max_allowed_d = max(int(sp.eval_end_d) for sp in cv_splits)
    if lt_split is not None:
        max_allowed_d = max(max_allowed_d, int(lt_split.train_end_d))
    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    bounded_cols = [*meta_cols, *(f"d_{d}" for d in range(1, max_allowed_d + 1))]

    sales_full = (
        pl.scan_csv(eff_raw / "sales_train_evaluation.csv")
        .filter(pl.col("store_id").is_in(target_stores))
        .select(bounded_cols)
        .collect()
    )
    calendar_df = pl.read_csv(eff_raw / "calendar.csv", null_values=["NA", ""])
    prices_df = (
        pl.scan_csv(eff_raw / "sell_prices.csv")
        .filter(pl.col("store_id").is_in(target_stores))
        .collect()
    )

    eval_models = ["m0a_snaive", "m0b_ma28", "m1a_croston_sba"]
    if all((preds_dir / f"m1b_ridge_{sp.name}.parquet").is_file() for sp in cv_splits):
        eval_models.append("m1b_ridge")
    if (
        exp_id is not None
        and exp_id not in eval_models
        and all((preds_dir / f"{exp_id}_{sp.name}.parquet").is_file() for sp in cv_splits)
    ):
        eval_models.append(exp_id)

    cv_summary = evaluate_baseline_cv_suite(
        data_raw_dir=eff_raw,
        sales_df=sales_full,
        calendar_df=calendar_df,
        sell_prices_df=prices_df,
        predictions_dir=preds_dir,
        output_path=metrics_dir / "summary_cv_baselines.json",
        experiments_csv_path=metrics_dir / "experiments.csv",
        model_ids=eval_models,
        cv_splits=cv_splits,
        locked_test_split=lt_split,
        compute_missing_stat_baselines=True,
        seed=seed,
    )

    # Kiểm thử smoke tồn kho trên M0a sNaive (Fold 2 dùng OOF sigma từ Fold 1 + Fold 3)
    split_by_name = {sp.name: sp for sp in cv_splits}
    f2_sp = split_by_name["fold_2"]
    oof_sps = [sp for name, sp in split_by_name.items() if name != "fold_2"]

    y_true_oof: list[np.ndarray] = []
    y_pred_oof: list[np.ndarray] = []
    for sp in oof_sps:
        ev_cols = [f"d_{d}" for d in range(sp.eval_start_d, sp.eval_end_d + 1)]
        y_true_oof.append(sales_full.select(ev_cols).to_numpy().astype(np.float64))
        p_df = predict_from_horizontal_df(sales_full, split=sp, model_name="snaive")
        f_cols = [f"F{h}" for h in range(1, 29)]
        y_pred_oof.append(p_df.select(f_cols).to_numpy().astype(np.float64))

    f2_eval_cols = [f"d_{d}" for d in range(f2_sp.eval_start_d, f2_sp.eval_end_d + 1)]
    f2_train_cols = [f"d_{d}" for d in range(f2_sp.train_start_d, f2_sp.train_end_d + 1)]
    y_f2_true = sales_full.select(f2_eval_cols).to_numpy().astype(np.float64)
    y_f2_train = sales_full.select(f2_train_cols).to_numpy().astype(np.float64)
    p_f2_df = predict_from_horizontal_df(sales_full, split=f2_sp, model_name="snaive")
    y_f2_pred = p_f2_df.select([f"F{h}" for h in range(1, 29)]).to_numpy().astype(np.float64)

    meta_df = sales_full.select(meta_cols)
    prices_f2 = build_prices_weight_window(
        meta_df=meta_df,
        calendar_df=calendar_df,
        sell_prices_df=prices_df,
        weight_start_d=f2_sp.eval_start_d,
        weight_end_d=f2_sp.eval_end_d,
    )
    sbc_cfg = eval_inv_cfg.get("sbc_thresholds", {})
    inv_cfg = eval_inv_cfg.get("inventory_simulation", {})
    sbc_labels = classify_sbc_series(
        y_f2_train,
        adi_threshold=float(sbc_cfg.get("adi", 1.32)),
        cv2_threshold=float(sbc_cfg.get("cv2", 0.49)),
    )
    inv_report = run_inventory_simulation(
        y_true=y_f2_true,
        y_pred=y_f2_pred,
        prices=prices_f2,
        y_true_folds=y_true_oof,
        y_pred_folds=y_pred_oof,
        sbc_classes=sbc_labels,
        lead_times=[int(v) for v in inv_cfg.get("lead_times_days", [3, 7])],
        cost_ratios=[float(v) for v in inv_cfg.get("cost_ratios_r", [3, 4, 5])],
        gross_margin=float(inv_cfg.get("gross_margin_m", 0.25)),
        rounding_mode=str(inv_cfg.get("rounding_mode", "ceil")),
        model_name="m0a_snaive",
        fold_name=f2_sp.name,
        output_path=metrics_dir / "inventory_snaive_smoke.json",
    )

    return {
        "stage": "eval",
        "synthetic": use_synthetic,
        "stores": target_stores,
        "cv_ranking": cv_summary["ranking_by_cv_mean_wrmsse"],
        "n_edge_summary": cv_summary["unv_06_audit"]["n_edge_summary"],
        "inventory_l_cost_monotonicity_passed": inv_report["l_cost_monotonicity_passed"],
        "output_dir": str(eff_out),
        "runtime_sec": round(time.perf_counter() - t_start, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    """Xây dựng bộ phân tích tham số CLI đa giai đoạn cho m5_forecasting.run_pipeline."""
    parser = argparse.ArgumentParser(
        prog="m5_forecasting.run_pipeline",
        description="CLI Pipeline Dự báo M5 PA 3 thống nhất",
    )
    parser.add_argument(
        "--stage",
        choices=list(STAGE_CHOICES),
        default="smoke",
        help="Giai đoạn pipeline cần thực thi.",
    )
    parser.add_argument(
        "--stores",
        nargs="+",
        default=None,
        help="Danh sách mã cửa hàng mục tiêu (cách nhau bằng dấu cách hoặc dấu phẩy), ví dụ: --stores CA_1 TX_1",
    )
    parser.add_argument(
        "--isolate-stores",
        action="store_true",
        help="Khởi chạy tiến trình con cô lập cho từng cửa hàng trong các lần chạy LightGBM PA 3.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Chạy trên dữ liệu M5 tổng hợp tất định trong một thư mục làm việc cô lập.",
    )
    parser.add_argument("--data-raw-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-boost-round", type=int, default=None)
    parser.add_argument("--split", dest="split_name", type=str, default=None)
    parser.add_argument("--exp-id", type=str, default=None)
    parser.add_argument(
        "--objective",
        choices=["regression", "tweedie"],
        default="tweedie",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_pipeline(
        stage=args.stage,
        stores=args.stores,
        isolate_stores=args.isolate_stores,
        synthetic=args.synthetic,
        data_raw_dir=args.data_raw_dir,
        output_dir=args.output_dir,
        work_dir=args.work_dir,
        seed=args.seed,
        num_boost_round=args.num_boost_round,
        split_name=args.split_name,
        exp_id=args.exp_id,
        objective=args.objective,
    )
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
