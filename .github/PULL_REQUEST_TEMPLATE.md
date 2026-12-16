## Summary
<!-- What does this PR change and why? -->
Closes #

## Type of Change
- [ ] Feature / Pipeline (`src/m5_forecasting/`)
- [ ] Modeling Experiment (`configs/` / `outputs/metrics/`)
- [ ] Bug Fix / Leakage Fix
- [ ] Docs / ADR (`docs/`)
- [ ] CI / Infra (`chore/`)

## Experiment & Resource Impact (if applicable)
| Metric | Before | After | Notes |
| :--- | :--- | :--- | :--- |
| 12-Level Val WRMSSE | | | |
| Peak RAM (Colab 12.7 GB cap) | | | |
| Runtime | | | |

## ML & Engineering Checklist
- [ ] **Zero Data Leakage:** Chronological splits only; lags/rolling stats shifted `>= H`; expanding price & encodings fit strictly on `d <= cutoff_d`.
- [ ] **Reproducibility:** `seed: 42`, hyperparameters in `configs/*.yaml`, results logged to `outputs/metrics/experiments.csv`.
- [ ] **Colab & Arrow Contract:** Uses Polars `.unpivot()` + `Int16`/`Int8` codes (zero `pl.Categorical` to LightGBM `4.x`, zero `float16`), `num_threads: -1`, `boost_from_average: true`.
- [ ] **Quality & Tests:** `ruff check .`, `ruff format --check .`, and `pytest -q` pass locally.
- [ ] **Repo Hygiene:** No raw CSV/Parquet/weights/`kaggle.json` staged; `.ipynb` outputs stripped (`nbstripout`).
