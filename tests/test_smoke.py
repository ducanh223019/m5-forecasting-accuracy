"""Kiểm thử smoke Ngày 0 xác minh khung gói, cấu hình khóa cứng và chuẩn sạch bản thiết kế kho mã."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

import m5_forecasting

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_stub_metadata() -> None:
    """Xác minh khung gói có thể import được và mang nhãn giai đoạn Ngày 0."""
    assert m5_forecasting.__version__.startswith("0.1.0")
    assert m5_forecasting.PACKAGE_STAGE == "day0-blueprint"


def test_locked_yaml_configs() -> None:
    """Xác minh 4 tệp cấu hình YAML tách biệt tồn tại và tuân thủ các bất biến đã khóa."""
    project = yaml.safe_load((REPO_ROOT / "configs" / "project.yaml").read_text(encoding="utf-8"))
    features = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text(encoding="utf-8"))
    lgbm = yaml.safe_load((REPO_ROOT / "configs" / "lgbm_params.yaml").read_text(encoding="utf-8"))
    eval_inv = yaml.safe_load(
        (REPO_ROOT / "configs" / "eval_inventory.yaml").read_text(encoding="utf-8")
    )

    assert project["seed"] == 42
    assert len(project["stores"]) == 10
    assert project["splits"]["locked_test"]["test_start_d"] == 1914
    assert project["splits"]["locked_test"]["test_end_d"] == 1941

    assert features["forbid_float16"] is True
    assert features["forbid_polars_categorical_to_lgb"] is True
    assert features["forbid_lag_365"] is True

    shared = lgbm["shared_invariants"]
    assert shared["num_threads"] == -1
    assert shared["boost_from_average"] is True
    assert shared["seed"] == 42
    assert lgbm["locked_test_policy"]["valid_sets"] is None
    assert lgbm["locked_test_policy"]["use_frozen_iterations"] is True

    assert eval_inv["store_feval_levels"] == ["L3", "L8", "L9", "L12"]
    assert eval_inv["inventory_simulation"]["rounding_mode"] == "ceil"
    assert eval_inv["inventory_simulation"]["h_daily_formula"] == "c_s / (7 * r)"


def test_blueprint_docs_and_no_personal_paths() -> None:
    """Xác minh tài liệu bản thiết kế/ADR Ngày 0 tồn tại và không chứa đường dẫn Windows cục bộ."""
    required_paths = [
        "README.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "requirements_colab.txt",
        "docs/plan/m5_project_framework_and_2week_plan.md",
        "docs/audit/m5_subagent_cross_verification_audit.md",
        "docs/adr/README.md",
        "docs/adr/0000-adr-template.md",
        "docs/adr/0001-store-partitioned-pa3-on-colab.md",
        "docs/adr/0002-lightgbm-4x-polars-arrow-contract.md",
        "docs/adr/0003-temporal-cv-wrmsse-and-leakage-guards.md",
    ]
    bad_uri = "file:///" + "C:/Users"
    bad_win = "C:\\" + "Users\\"
    for rel in required_paths:
        path = REPO_ROOT / rel
        assert path.exists(), f"Thiếu tệp bắt buộc của Ngày 0: {rel}"
        text = path.read_text(encoding="utf-8")
        assert bad_uri not in text
        assert bad_win not in text


def test_experiments_ledger_schema() -> None:
    """Xác minh experiments.csv tồn tại và giữ nguyên tiêu đề chuẩn."""
    ledger = REPO_ROOT / "outputs" / "metrics" / "experiments.csv"
    assert ledger.exists()
    with ledger.open("r", encoding="utf-8", newline="") as handle:
        reader = list(csv.reader(handle))
    assert reader[0] == [
        "run_id",
        "timestamp_utc",
        "exp_id",
        "model_family",
        "scope",
        "fold",
        "git_sha",
        "seed",
        "wrmsse_12lv",
        "rmse",
        "wape",
        "bias_pct",
        "peak_rss_gb",
        "runtime_sec",
        "config_path",
        "notes",
    ]
