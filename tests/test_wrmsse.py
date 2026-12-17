"""Black-box analytical and integration tests for 12-level and 4-level WRMSSE."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")
pl = pytest.importorskip("polars")

from m5_forecasting.metrics import (  # noqa: E402
    WRMSSEEvaluator,
    build_hierarchy_matrix,
    compute_scales_and_weights,
    load_wrmsse_assets,
    make_store_wrmsse_feval,
    save_wrmsse_assets,
)


def _single_item_meta() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ["FOODS_1_001_CA_1_evaluation"],
            "item_id": ["FOODS_1_001"],
            "dept_id": ["FOODS_1"],
            "cat_id": ["FOODS"],
            "store_id": ["CA_1"],
            "state_id": ["CA"],
        }
    )


def _multi_store_meta() -> pl.DataFrame:
    rows = [
        ("FOODS_1_001_CA_1_evaluation", "FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA"),
        ("FOODS_1_002_CA_1_evaluation", "FOODS_1_002", "FOODS_1", "FOODS", "CA_1", "CA"),
        ("FOODS_2_001_CA_1_evaluation", "FOODS_2_001", "FOODS_2", "FOODS", "CA_1", "CA"),
        ("HOBBIES_1_001_CA_1_evaluation", "HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "CA_1", "CA"),
        ("FOODS_1_001_TX_1_evaluation", "FOODS_1_001", "FOODS_1", "FOODS", "TX_1", "TX"),
        ("HOBBIES_1_001_TX_1_evaluation", "HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "TX_1", "TX"),
    ]
    return pl.DataFrame(
        rows,
        schema=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
        orient="row",
    )


def test_wrmsse_perfect_forecast_is_zero() -> None:
    """Test 1: Perfect forecast (y_pred == y_true) must yield WRMSSE == 0.0."""
    meta = _multi_store_meta()
    rng = np.random.default_rng(42)
    y_train = rng.integers(0, 10, size=(meta.height, 120)).astype(np.float64)
    y_train[:, 0] = 2.0
    prices = np.full((meta.height, 28), 2.5, dtype=np.float64)
    y_true = rng.integers(0, 8, size=(meta.height, 28)).astype(np.float64)

    evaluator = WRMSSEEvaluator.from_raw(meta, y_train, prices)
    score = evaluator.evaluate(y_true, y_true.copy())
    assert np.isclose(score, 0.0, atol=1e-12)

    detailed = evaluator.evaluate_detailed(y_true, y_true.copy())
    assert np.isclose(detailed["wrmsse"], 0.0, atol=1e-12)
    assert np.isclose(detailed["rmse"], 0.0, atol=1e-12)
    assert np.isclose(detailed["wape"], 0.0, atol=1e-12)
    assert np.isclose(detailed["bias_pct"], 0.0, atol=1e-12)
    assert detailed["n_edge"] == 0
    assert len(detailed["level_wrmsse"]) == 12


def test_wrmsse_linear_ramp_analytical() -> None:
    """Test 2: Linear ramp 1..100 matches exact analytical RMSSE/WRMSSE values."""
    meta = _single_item_meta()
    y_train = np.arange(1, 101, dtype=np.float64).reshape(1, -1)
    prices = np.ones((1, 28), dtype=np.float64)
    evaluator = WRMSSEEvaluator.from_raw(meta, y_train, prices)

    # Error 1..28 yields MSE = mean((1..28)^2) = 275.5 and scale = 1.0 -> sqrt(275.5).
    y_true_ramp = np.arange(101, 129, dtype=np.float64).reshape(1, -1)
    y_pred_const_last = np.full((1, 28), 100.0, dtype=np.float64)
    assert np.isclose(
        evaluator.evaluate(y_true_ramp, y_pred_const_last),
        np.sqrt(275.5),
        atol=1e-10,
    )

    y_true_1_28 = np.arange(1, 29, dtype=np.float64).reshape(1, -1)
    y_pred_zero = np.zeros((1, 28), dtype=np.float64)
    assert np.isclose(
        evaluator.evaluate(y_true_1_28, y_pred_zero),
        np.sqrt(275.5),
        atol=1e-10,
    )

    # Forecast 0 against 101..128 gives MSE = mean((101..128)^2) = 13175.5 and scale = 1.0.
    assert np.isclose(
        evaluator.evaluate(y_true_ramp, y_pred_zero),
        np.sqrt(13175.5),
        atol=1e-10,
    )


def test_wrmsse_12_level_hierarchy_and_assets_roundtrip(tmp_path: Path) -> None:
    """Test 3: 12-level hierarchy CSR matrix, 1/12 level weights, and .npz persistence."""
    meta = _multi_store_meta()
    s_csr, level_ids, series_ids = build_hierarchy_matrix(meta)

    assert sp.issparse(s_csr)
    assert s_csr.shape[1] == meta.height
    assert s_csr.shape[0] == level_ids.shape[0] == len(series_ids)
    assert level_ids.dtype == np.int8
    assert set(level_ids.tolist()) == set(range(1, 13))

    # Every bottom-level series contributes exactly 1.0 to each of the 12 levels.
    for lvl in range(1, 13):
        lvl_col_sums = np.asarray(s_csr[level_ids == lvl].sum(axis=0)).ravel()
        assert np.allclose(lvl_col_sums, 1.0, atol=1e-12)
    assert int(np.sum(level_ids == 1)) == 1
    assert int(np.sum(level_ids == 12)) == meta.height

    rng = np.random.default_rng(7)
    y_train = rng.integers(1, 15, size=(meta.height, 90)).astype(np.float64)
    prices = rng.uniform(1.0, 5.0, size=(meta.height, 28))

    scales, weights, n_edge = compute_scales_and_weights(s_csr, level_ids, y_train, prices)
    assert n_edge == 0
    assert np.all(scales > 0.0)
    assert np.isclose(float(np.sum(weights)), 1.0, atol=1e-12)
    for lvl in range(1, 13):
        assert np.isclose(float(np.sum(weights[level_ids == lvl])), 1.0 / 12.0, atol=1e-12)

    y_true = rng.uniform(0.0, 10.0, size=(meta.height, 28))
    y_pred = rng.uniform(0.0, 10.0, size=(meta.height, 28))

    ev1 = WRMSSEEvaluator.from_raw(meta, y_train, prices)
    assets_path = tmp_path / "wrmsse_assets.npz"
    ev1.save_assets(assets_path)
    ev2 = WRMSSEEvaluator.from_assets(assets_path)
    assert np.isclose(ev1.evaluate(y_true, y_pred), ev2.evaluate(y_true, y_pred), atol=1e-12)

    assets_path_2 = tmp_path / "wrmsse_assets_fn.npz"
    save_wrmsse_assets(assets_path_2, s_csr, level_ids, scales, weights, n_edge, series_ids)
    loaded = load_wrmsse_assets(assets_path_2)
    assert np.allclose(loaded["scales"], scales, atol=1e-12)
    assert np.allclose(loaded["weights"], weights, atol=1e-12)
    assert int(loaded["n_edge"]) == n_edge


def test_wrmsse_post_aggregation_leading_zero_trim() -> None:
    """Test 4: Scale leading-zero trim t0_i is computed AFTER S @ Y_train aggregation."""
    meta = pl.DataFrame(
        [
            ("FOODS_1_001_CA_1_evaluation", "FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA"),
            ("FOODS_1_002_CA_1_evaluation", "FOODS_1_002", "FOODS_1", "FOODS", "CA_1", "CA"),
        ],
        schema=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
        orient="row",
    )
    t_len = 100
    y_train = np.zeros((2, t_len), dtype=np.float64)
    # Item 0 starts at t=0 with a burst, then quiet until t=60.
    y_train[0, 0] = 4.0
    y_train[0, 60:] = 2.0
    # Item 1 starts late at t=60 (first 60 days are leading zeros).
    y_train[1, 60:] = np.tile([1.0, 3.0], 20)

    prices = np.ones((2, 28), dtype=np.float64)
    s_csr, level_ids, _ = build_hierarchy_matrix(meta)
    scales, _, _ = compute_scales_and_weights(s_csr, level_ids, y_train, prices)

    y_agg = s_csr @ y_train
    l1_idx = int(np.where(level_ids == 1)[0][0])
    l12_indices = np.where(level_ids == 12)[0]

    # L1 becomes active at t=0 due to Item 0, so L1 scale includes zeros between t=1..59.
    expected_l1_scale = float(np.mean(np.diff(y_agg[l1_idx, 0:]) ** 2))
    # Item 1 at L12 trims its leading zeros to t0=60, yielding diff^2 == 4.0 everywhere.
    expected_item1_scale = float(np.mean(np.diff(y_train[1, 60:]) ** 2))
    naive_item1_untrimmed_scale = float(np.mean(np.diff(y_train[1, 0:]) ** 2))

    assert np.isclose(scales[l1_idx], expected_l1_scale, atol=1e-12)
    assert np.isclose(scales[l12_indices[1]], expected_item1_scale, atol=1e-12)
    assert not np.isclose(scales[l12_indices[1]], naive_item1_untrimmed_scale, atol=1e-6)
    l1_trimmed_60 = float(np.mean(np.diff(y_agg[l1_idx, 60:]) ** 2))
    assert not np.isclose(scales[l1_idx], l1_trimmed_60, atol=1e-6)


def test_wrmsse_zero_series_nan_guard_and_weight_renormalization() -> None:
    """Test 5: Guard 0 * inf = NaN on zero-scale / all-zero series and renormalize valid weights."""
    meta = pl.DataFrame(
        [
            ("FOODS_1_001_CA_1_evaluation", "FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA"),
            ("FOODS_1_002_CA_1_evaluation", "FOODS_1_002", "FOODS_1", "FOODS", "CA_1", "CA"),
        ],
        schema=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
        orient="row",
    )

    # Case A: All-zero train matrix must return finite 0.0 without NaN or Inf.
    y_zero = np.zeros((2, 60), dtype=np.float64)
    prices = np.ones((2, 28), dtype=np.float64)
    ev_zero = WRMSSEEvaluator.from_raw(meta, y_zero, prices)
    score_zero = ev_zero.evaluate(np.ones((2, 28)), np.zeros((2, 28)))
    assert np.isfinite(score_zero)
    assert score_zero == 0.0

    # Case B: Item 0 has a single positive sale only at t=T-1 (scale == 0, weight > 0).
    y_edge = np.zeros((2, 60), dtype=np.float64)
    y_edge[0, -1] = 10.0
    y_edge[1, :] = np.tile([1.0, 3.0], 30)
    prices_edge = np.array([np.full(28, 2.0), np.full(28, 1.0)], dtype=np.float64)

    s_csr, level_ids, _ = build_hierarchy_matrix(meta)
    scales, weights, n_edge = compute_scales_and_weights(s_csr, level_ids, y_edge, prices_edge)
    # Item 0 sits alone in L10, L11, L12 -> 3 edge series with scale==0 and weight>0.
    assert n_edge == 3

    ev_edge = WRMSSEEvaluator.from_raw(meta, y_edge, prices_edge)
    y_true = np.zeros((2, 28), dtype=np.float64)
    # Introduce large error on edge item 0 and known unit error on valid item 1.
    y_pred = np.vstack([np.full(28, 50.0), np.ones(28)])
    score_edge = ev_edge.evaluate(y_true, y_pred)
    assert np.isfinite(score_edge)

    # Analytical check: at L10, L11, L12, Item 1 is the only valid series so it receives full 1/12
    # weight per level (3 * 1/12 = 0.25). Across L1..L9 both items are aggregated so scale > 0 and
    # weight = 1/12 per level (9 * 1/12 = 0.75). Error on aggregated series is 50 + 1 = 51.
    agg_scale = float(np.mean(np.diff(y_edge[0] + y_edge[1]) ** 2))
    item1_scale = float(np.mean(np.diff(y_edge[1]) ** 2))
    expected_score = (9.0 / 12.0) * (51.0 / np.sqrt(agg_scale)) + (3.0 / 12.0) * (
        1.0 / np.sqrt(item1_scale)
    )
    assert np.isclose(score_edge, expected_score, atol=1e-10)
    assert np.isclose(float(np.sum(weights)), 1.0, atol=1e-12)


def test_make_store_wrmsse_feval_lgbm_and_ragged_alignment() -> None:
    """Test 6: 4-level (L3+L8+L9+L12) feval with LightGBM 4.x and ragged/unsorted validation."""
    lgb = pytest.importorskip("lightgbm")

    # Intentionally unsorted store metadata (HOBBIES before FOODS, matching raw CSV order).
    store_meta = pl.DataFrame(
        [
            (
                "HOBBIES_1_001_CA_1_evaluation",
                "HOBBIES_1_001",
                "HOBBIES_1",
                "HOBBIES",
                "CA_1",
                "CA",
                2,
            ),
            ("FOODS_1_001_CA_1_evaluation", "FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA", 0),
            ("FOODS_2_001_CA_1_evaluation", "FOODS_2_001", "FOODS_2", "FOODS", "CA_1", "CA", 1),
        ],
        schema=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "item_id_code"],
        orient="row",
    )

    n_items = store_meta.height
    t_train = 80
    horizon = 28
    rng = np.random.default_rng(123)
    y_train_store = rng.integers(1, 10, size=(n_items, t_train)).astype(np.float64)
    prices = np.full((n_items, horizon), 2.0, dtype=np.float64)

    # Part A: Ragged validation alignment (item code 2 has only 14 validation days; sorted by code).
    eval_start_d = 101
    val_rows: list[tuple[int, int, float, float]] = []
    for code in [0, 1, 2]:
        days = range(eval_start_d, eval_start_d + (14 if code == 2 else horizon))
        for d in days:
            val_rows.append((code, d, float(rng.uniform(0.5, 5.0)), float(rng.uniform(0.5, 5.0))))

    val_item_codes = np.array([r[0] for r in val_rows], dtype=np.int16)
    val_days = np.array([r[1] for r in val_rows], dtype=np.int16)
    val_true_flat = np.array([r[2] for r in val_rows], dtype=np.float64)
    val_pred_flat = np.array([r[3] for r in val_rows], dtype=np.float64)

    feval_ragged = make_store_wrmsse_feval(
        store_meta_df=store_meta,
        y_train_store=y_train_store,
        prices_weight_window=prices,
        y_val_true=val_true_flat,
        horizon=horizon,
        val_days=val_days,
        eval_start_d=eval_start_d,
        store_item_codes=store_meta["item_id_code"].to_numpy(),
        val_item_codes=val_item_codes,
    )

    dummy_ds = lgb.Dataset(np.zeros((len(val_rows), 2)), label=val_true_flat, free_raw_data=False)
    metric_name, feval_score, is_higher_better = feval_ragged(val_pred_flat, dummy_ds)
    assert metric_name == "store_wrmsse"
    assert is_higher_better is False
    assert isinstance(feval_score, float) and np.isfinite(feval_score)

    # Verify exact 4-level (L3, L8, L9, L12, weight 0.25 each) math with code-aligned scatter.
    s_full, level_ids_full, _ = build_hierarchy_matrix(store_meta)
    mask_4lv = np.isin(level_ids_full, [3, 8, 9, 12])
    s_4lv = s_full[mask_4lv]
    lv_4lv = level_ids_full[mask_4lv]
    scales_4lv, weights_4lv, _ = compute_scales_and_weights(s_4lv, lv_4lv, y_train_store, prices)

    code_to_row = {int(c): idx for idx, c in enumerate(store_meta["item_id_code"].to_list())}
    y_true_mat = np.zeros((n_items, horizon), dtype=np.float64)
    y_pred_mat = np.zeros((n_items, horizon), dtype=np.float64)
    for code, d, y_t, y_p in val_rows:
        r_idx = code_to_row[code]
        c_idx = d - eval_start_d
        y_true_mat[r_idx, c_idx] = y_t
        y_pred_mat[r_idx, c_idx] = y_p

    err_4lv = s_4lv @ (y_true_mat - y_pred_mat)
    mse_4lv = np.mean(err_4lv**2, axis=1)
    expected_4lv = float(np.sum(weights_4lv * np.sqrt(mse_4lv / scales_4lv)))
    assert np.isclose(feval_score, expected_4lv, atol=1e-10)

    # Part B: LightGBM 4.x training integration with Tweedie objective and callbacks.
    x_train = rng.normal(size=(120, 4)).astype(np.float32)
    y_train_lgb = rng.poisson(3.0, size=120).astype(np.float32)
    x_val = rng.normal(size=(len(val_rows), 4)).astype(np.float32)

    train_ds = lgb.Dataset(x_train, label=y_train_lgb)
    val_ds = lgb.Dataset(x_val, label=val_true_flat.astype(np.float32), reference=train_ds)

    evals_result: dict[str, dict[str, list[float]]] = {}
    booster = lgb.train(
        params={
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "metric": "None",
            "learning_rate": 0.1,
            "num_leaves": 7,
            "boost_from_average": True,
            "num_threads": -1,
            "deterministic": True,
            "seed": 42,
            "verbosity": -1,
        },
        train_set=train_ds,
        num_boost_round=5,
        valid_sets=[val_ds],
        valid_names=["val"],
        feval=feval_ragged,
        callbacks=[
            lgb.early_stopping(3, verbose=False),
            lgb.record_evaluation(evals_result),
        ],
    )
    assert booster.current_iteration() >= 1
    recorded = evals_result["val"]["store_wrmsse"]
    assert len(recorded) >= 1
    assert all(np.isfinite(val) and val >= 0.0 for val in recorded)
