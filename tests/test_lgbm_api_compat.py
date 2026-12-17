"""Kiểm thử tương thích API Arrow/Categorical giữa LightGBM 4.x và Polars >= 1.0 (ADR-002)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG_DIR = REPO_ROOT / "src" / "m5_forecasting"


def _parse_version_tuple(version_str: str) -> tuple[int, int]:
    parts = version_str.split(".")
    major = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else 0
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return major, minor


def test_polars_unpivot_no_melt_ast_and_runtime() -> None:
    """Xác minh src/ dùng .unpivot() (không dùng .melt()) và .unpivot() của Polars >= 1.0 chạy đúng."""
    py_files = sorted(SRC_PKG_DIR.glob("*.py"))
    assert py_files, "Cần có các mô-đun Python trong src/m5_forecasting/"

    melt_hits: list[str] = []
    unpivot_hits = 0
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr == "melt":
                    melt_hits.append(f"{path.name}:{node.lineno}")
                elif node.attr == "unpivot":
                    unpivot_hits += 1

    assert not melt_hits, f"Phát hiện lời gọi Polars .melt() đã lỗi thời trong src/: {melt_hits}"
    assert unpivot_hits >= 1, "Cần ít nhất một lời gọi Polars .unpivot() trong src/"

    pl = pytest.importorskip("polars")
    assert _parse_version_tuple(pl.__version__) >= (1, 0), (
        f"Yêu cầu Polars >= 1.0, hiện đang là {pl.__version__}"
    )

    wide = pl.DataFrame(
        {
            "item_id_code": pl.Series([0, 1], dtype=pl.Int16),
            "d_1": pl.Series([1.0, 0.0], dtype=pl.Float32),
            "d_2": pl.Series([2.0, 3.0], dtype=pl.Float32),
            "d_3": pl.Series([0.0, 4.0], dtype=pl.Float32),
        }
    )
    long_df = wide.unpivot(
        index=["item_id_code"],
        on=["d_1", "d_2", "d_3"],
        variable_name="d",
        value_name="sales",
    )
    assert long_df.shape == (6, 3)
    assert long_df.schema["item_id_code"] == pl.Int16
    assert long_df.schema["sales"] == pl.Float32


def test_int16_int8_categorical_ingest_to_lgb_dataset() -> None:
    """Xác minh cột Int16/Int8 của Polars nạp sạch vào lgb.Dataset qua Arrow (ADR-002)."""
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    lgb = pytest.importorskip("lightgbm")
    from m5_forecasting.train_lgbm import make_lgbm_dataset

    rng = np.random.default_rng(42)
    n_rows = 320
    item_codes = rng.integers(0, 12, size=n_rows, dtype=np.int16)
    dept_codes = (item_codes % 4).astype(np.int8)
    cat_codes = (item_codes % 3).astype(np.int8)
    wday = ((np.arange(n_rows) % 7) + 1).astype(np.int8)
    lag_28 = rng.uniform(0.0, 10.0, size=n_rows).astype(np.float32)
    y = (
        0.5 * lag_28
        + 0.4 * (item_codes % 5).astype(np.float32)
        + 0.3 * (wday <= 2).astype(np.float32)
        + rng.poisson(1.5, size=n_rows).astype(np.float32)
    ).astype(np.float32)

    df = pl.DataFrame(
        {
            "item_id_code": pl.Series(item_codes, dtype=pl.Int16),
            "dept_id_code": pl.Series(dept_codes, dtype=pl.Int8),
            "cat_id_code": pl.Series(cat_codes, dtype=pl.Int8),
            "wday": pl.Series(wday, dtype=pl.Int8),
            "lag_28": pl.Series(lag_28, dtype=pl.Float32),
            "sales": pl.Series(y, dtype=pl.Float32),
        }
    )
    feature_cols = ["item_id_code", "dept_id_code", "cat_id_code", "wday", "lag_28"]
    cat_cols = ["item_id_code", "dept_id_code", "cat_id_code", "wday"]

    # Xác nhận không có pl.Categorical và pl.Float16 trước khi chuyển giao sang Arrow.
    for col, dtype in df.schema.items():
        assert dtype != pl.Categorical, f"Cấm cột kiểu Categorical: {col}"
        assert dtype != pl.Float16, f"Cấm cột kiểu Float16: {col}"
    for col in cat_cols:
        assert df.schema[col] in (pl.Int8, pl.Int16)

    ds = make_lgbm_dataset(df, feature_cols, cat_cols, label_col="sales", free_raw_data=False)
    ds.construct()
    assert ds.num_data() == n_rows
    assert ds.num_feature() == len(feature_cols)

    booster = lgb.train(
        params={
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "boost_from_average": True,
            "num_threads": -1,
            "seed": 42,
            "deterministic": True,
            "verbose": -1,
        },
        train_set=ds,
        num_boost_round=12,
    )
    preds = np.asarray(booster.predict(df.select(feature_cols).to_arrow()), dtype=np.float32)
    assert preds.shape == (n_rows,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)


def test_polars_categorical_guard_rejects_before_cpp_crash() -> None:
    """Xác minh pl.Categorical / pl.Enum / Float16 bị từ chối an toàn trước khi nạp Arrow vào C++ LightGBM."""
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    from m5_forecasting.features import validate_feature_frame
    from m5_forecasting.train_lgbm import make_lgbm_dataset, validate_lgbm_feature_dtypes

    bad_cat_df = pl.DataFrame(
        {
            "item_id_code": pl.Series(["A", "B", "A", "C"]).cast(pl.Categorical),
            "lag_28": pl.Series([1.0, 2.0, 3.0, 4.0], dtype=pl.Float32),
            "sales": pl.Series([1.0, 2.0, 0.0, 3.0], dtype=pl.Float32),
        }
    )
    # Xác nhận Polars Categorical xuất ra kiểu Arrow dictionary (đúng kiểu mà LightGBM C++ từ chối).
    arrow_cat_type = bad_cat_df.to_arrow().schema.field("item_id_code").type
    assert pa.types.is_dictionary(arrow_cat_type)

    bad_f16_df = pl.DataFrame(
        {
            "item_id_code": pl.Series([0, 1, 0, 2], dtype=pl.Int16),
            "lag_28": pl.Series([1.0, 2.0, 3.0, 4.0], dtype=pl.Float16),
            "sales": pl.Series([1.0, 2.0, 0.0, 3.0], dtype=pl.Float32),
        }
    )
    good_df = pl.DataFrame(
        {
            "item_id_code": pl.Series([0, 1, 0, 2], dtype=pl.Int16),
            "lag_28": pl.Series([1.0, 2.0, 3.0, 4.0], dtype=pl.Float32),
            "sales": pl.Series([1.0, 2.0, 0.0, 3.0], dtype=pl.Float32),
        }
    )

    for guard_fn in (validate_feature_frame, validate_lgbm_feature_dtypes):
        with pytest.raises(TypeError):
            guard_fn(bad_cat_df, ["item_id_code", "lag_28"], ["item_id_code"])
        with pytest.raises(TypeError):
            guard_fn(bad_f16_df, ["item_id_code", "lag_28"], ["item_id_code"])
        guard_fn(good_df, ["item_id_code", "lag_28"], ["item_id_code"])

    # make_lgbm_dataset phải ném TypeError sạch ở tầng Python TRƯỚC khi chạm vào LightGBM C++.
    with pytest.raises(TypeError, match="Categorical"):
        make_lgbm_dataset(bad_cat_df, ["item_id_code", "lag_28"], ["item_id_code"])
    with pytest.raises(TypeError, match="Float16"):
        make_lgbm_dataset(bad_f16_df, ["item_id_code", "lag_28"], ["item_id_code"])


def test_lgbm_4x_callbacks_boost_from_average_and_determinism() -> None:
    """Xác minh callback LightGBM 4.x, boost_from_average=True, num_threads=-1 và tính tất định seed=42."""
    np = pytest.importorskip("numpy")
    lgb = pytest.importorskip("lightgbm")
    from m5_forecasting.train_lgbm import build_lgbm_params

    assert _parse_version_tuple(lgb.__version__) >= (4, 0), (
        f"Yêu cầu LightGBM >= 4.0, hiện đang là {lgb.__version__}"
    )

    lgbm_cfg = yaml.safe_load(
        (REPO_ROOT / "configs" / "lgbm_params.yaml").read_text(encoding="utf-8")
    )
    shared = lgbm_cfg["shared_invariants"]
    assert shared["boost_from_average"] is True
    assert shared["num_threads"] == -1
    assert shared["seed"] == 42
    assert shared["deterministic"] is True

    # Xác minh build_lgbm_params loại bỏ các khóa ngoài LGBM và chuyển đổi M2/M3 gọn gàng.
    p_m3 = build_lgbm_params(objective="tweedie", tweedie_variance_power=1.2, seed=42)
    assert "tweedie_p_sweep" not in p_m3
    assert p_m3["objective"] == "tweedie"
    assert p_m3["tweedie_variance_power"] == 1.2
    assert p_m3["boost_from_average"] is True
    assert p_m3["num_threads"] == -1
    assert p_m3["seed"] == 42
    assert p_m3["deterministic"] is True
    assert p_m3["metric"] == "None"

    p_m2 = build_lgbm_params(objective="regression", seed=42)
    assert p_m2["objective"] == "regression"
    assert "tweedie_variance_power" not in p_m2
    assert "tweedie_p_sweep" not in p_m2

    rng = np.random.default_rng(42)
    n_train, n_val, n_feat = 300, 100, 6
    x_train = rng.normal(size=(n_train, n_feat)).astype(np.float32)
    x_val = rng.normal(size=(n_val, n_feat)).astype(np.float32)
    rate_train = np.exp(0.3 * x_train[:, 0] - 0.2 * x_train[:, 1] - 0.5)
    rate_val = np.exp(0.3 * x_val[:, 0] - 0.2 * x_val[:, 1] - 0.5)
    y_train = rng.poisson(rate_train).astype(np.float32)
    y_val = rng.poisson(rate_val).astype(np.float32)

    def _fit_once(boost_from_average: bool) -> tuple[np.ndarray, dict[str, Any], int]:
        dtrain = lgb.Dataset(x_train, label=y_train, free_raw_data=False)
        dval = lgb.Dataset(x_val, label=y_val, reference=dtrain, free_raw_data=False)
        evals_result: dict[str, dict[str, list[float]]] = {}
        params = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "metric": "tweedie",
            "learning_rate": 0.08,
            "num_leaves": 15,
            "min_data_in_leaf": 15,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "boost_from_average": boost_from_average,
            "num_threads": -1,
            "seed": 42,
            "deterministic": True,
            "force_col_wise": True,
            "verbose": -1,
        }
        booster = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=40,
            valid_sets=[dval],
            valid_names=["val"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=10, verbose=False),
                lgb.log_evaluation(period=0),
                lgb.record_evaluation(evals_result),
            ],
        )
        best_iter = booster.best_iteration if booster.best_iteration > 0 else 40
        preds = np.asarray(booster.predict(x_val, num_iteration=best_iter), dtype=np.float64)
        return preds, evals_result, best_iter

    preds_1, evals_1, best_1 = _fit_once(boost_from_average=True)
    preds_2, evals_2, best_2 = _fit_once(boost_from_average=True)

    assert "val" in evals_1 and "tweedie" in evals_1["val"]
    assert len(evals_1["val"]["tweedie"]) >= 1
    assert all(np.isfinite(v) for v in evals_1["val"]["tweedie"])

    assert best_1 == best_2
    assert evals_1 == evals_2
    assert np.allclose(preds_1, preds_2, atol=1e-10, rtol=0.0)
    assert np.all(np.isfinite(preds_1)) and np.all(preds_1 >= 0.0)

    _, evals_no_bfa, _ = _fit_once(boost_from_average=False)
    assert evals_1["val"]["tweedie"][0] <= evals_no_bfa["val"]["tweedie"][0] + 1e-6
