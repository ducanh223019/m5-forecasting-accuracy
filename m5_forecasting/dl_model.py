"""Nhánh Deep Learning gọn nhẹ `E13`: PyTorch MLP + Entity Embeddings ở cấp `L9` (70 Store×Dept).

Dùng chung đúng bộ dữ liệu gốc `origin -> h=1..28` sạch rò rỉ từ `improvements.py` để so sánh
công bằng 1-1 giữa GBDT (`E12` LightGBM L9) và Neural Network (`E13` PyTorch MLP L9) trên 9/12
cấp WRMSSE, rồi kiểm chứng Nested LOFO Reconciliation/Blend với `E08` (và `E11` nếu có).

Ràng buộc phần cứng: `< 5 phút` / 5 folds và `< 1 GB` VRAM trên RTX 4060 Laptop GPU.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from m5_forecasting.config import M5Paths
from m5_forecasting.improvements import (
    L9_CONTINUOUS_COLS,
    _output_dir,
    build_l9_origin_dataset,
    compare_vs_reference,
    nested_lofo_l9_reconcile,
    reconcile_l9_to_l12,
    score_l9_wrmsse,
)
from m5_forecasting.stage5 import (
    Stage5Context,
    load_oof_artifact,
    load_stage5_context,
    score_oof,
)
from m5_forecasting.train import DEFAULT_SEED

ANCHOR_COL_IDX = L9_CONTINUOUS_COLS.index("origin_roll_mean_28")


def _seed_torch(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    return np.sign(arr) * np.log1p(np.abs(arr))


def fit_fold_scaler(x_num_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation + `StandardScaler` trên `signed_log1p` CHỈ từ tập Train của fold."""
    medians = np.nanmedian(x_num_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(x_num_train), x_num_train, medians[None, :])
    trans = _signed_log1p(filled.astype(np.float64))
    mean = trans.mean(axis=0)
    std = trans.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return medians.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def apply_fold_scaler(
    x_num: np.ndarray,
    medians: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    filled = np.where(np.isfinite(x_num), x_num, medians[None, :])
    trans = _signed_log1p(filled.astype(np.float64))
    return ((trans - mean[None, :]) / std[None, :]).astype(np.float32)


def tweedie_log_loss(
    log_mu: torch.Tensor,
    y_true: torch.Tensor,
    weights: torch.Tensor,
    p: float = 1.1,
) -> torch.Tensor:
    """Weighted Tweedie deviance (modulo constant) tính ổn định trong `float32` từ `log_mu`."""
    lm = log_mu.float().clamp(-10.0, 12.0)
    y = y_true.float().clamp(min=0.0)
    w = weights.float()
    loss_i = torch.exp((2.0 - p) * lm) / (2.0 - p) - y * torch.exp((1.0 - p) * lm) / (1.0 - p)
    return torch.sum(w * loss_i) / torch.clamp(torch.sum(w), min=1e-9)


class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class M5L9EntityEmbeddingMLP(nn.Module):
    """Residual MLP + Entity Embeddings gọn nhẹ (~83k tham số) neo `log(origin_roll_mean_28)`."""

    def __init__(
        self,
        n_num_features: int,
        ev1_vocab_size: int,
        et1_vocab_size: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        emb_specs = [
            (70, 8),  # l9_group_id
            (10, 4),  # store_id
            (7, 4),  # dept_id
            (3, 2),  # cat_id
            (3, 2),  # state_id
            (7, 3),  # wday
            (12, 4),  # month
            (max(2, int(ev1_vocab_size)), 6),  # event_name_1
            (max(2, int(et1_vocab_size)), 3),  # event_type_1
        ]
        self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in emb_specs])
        in_dim = sum(d for _, d in emb_specs) + int(n_num_features)

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.block2 = _ResidualMLPBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward_log_mu(
        self,
        x_cat: torch.Tensor,
        x_num: torch.Tensor,
        log_anchor: torch.Tensor,
    ) -> torch.Tensor:
        emb_list = [
            emb(x_cat[:, i].clamp(0, emb.num_embeddings - 1))
            for i, emb in enumerate(self.embeddings)
        ]
        x = torch.cat(emb_list + [x_num], dim=1)
        h = self.input_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        delta = self.head(h).squeeze(-1)
        return (log_anchor + delta).clamp(-10.0, 12.0)

    def forward(
        self,
        x_cat: torch.Tensor,
        x_num: torch.Tensor,
        log_anchor: torch.Tensor,
    ) -> torch.Tensor:
        return torch.exp(self.forward_log_mu(x_cat, x_num, log_anchor))


def _make_tensors(
    cat_arr: np.ndarray,
    num_raw: np.ndarray,
    y_arr: np.ndarray,
    w_arr: np.ndarray,
    scaler: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    anchor = np.log(np.maximum(num_raw[:, ANCHOR_COL_IDX].astype(np.float32), 0.0) + 1e-3)
    num_sc = apply_fold_scaler(num_raw, *scaler)
    return (
        torch.from_numpy(cat_arr.astype(np.int64)).to(device),
        torch.from_numpy(num_sc).to(device),
        torch.from_numpy(anchor.astype(np.float32)).to(device),
        torch.from_numpy(y_arr.astype(np.float32)).to(device),
        torch.from_numpy(w_arr.astype(np.float32)).to(device),
    )


def _train_single_run(
    model: M5L9EntityEmbeddingMLP,
    train_tensors: tuple[torch.Tensor, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    val_tensors: tuple[torch.Tensor, ...] | None = None,
    patience: int = 8,
    p: float = 1.1,
) -> tuple[int, dict[str, torch.Tensor]]:
    tr_cat, tr_num, tr_anc, tr_y, tr_w = train_tensors
    n = tr_cat.shape[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"

    best_loss = float("inf")
    best_epoch = epochs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                log_mu = model.forward_log_mu(tr_cat[idx], tr_num[idx], tr_anc[idx])
            loss = tweedie_log_loss(log_mu, tr_y[idx], tr_w[idx], p=p)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        if val_tensors is not None:
            model.eval()
            va_cat, va_num, va_anc, va_y, va_w = val_tensors
            with torch.no_grad():
                va_lm = model.forward_log_mu(va_cat, va_num, va_anc)
                va_loss = float(tweedie_log_loss(va_lm, va_y, va_w, p=p).item())
            if va_loss < best_loss - 1e-5:
                best_loss = va_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        else:
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return best_epoch, best_state


def _nested_lofo_l9_blend_reconcile(
    base_oof: np.ndarray,
    e12_l9: np.ndarray,
    e13_l9: np.ndarray,
    group_codes: np.ndarray,
    ctx: Stage5Context,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Chọn cặp `(w_dl, lambda)` nghiêm ngặt qua Nested Leave-One-Fold-Out."""
    w_grid = [round(i * 0.1, 1) for i in range(11)]
    lam_grid = [round(i * 0.05, 2) for i in range(21)]
    price_masks = [ctx.price_mat[:, sp["val_idx"]] for sp in ctx.fold_splits]
    n_folds = len(ctx.fold_splits)

    grid_pairs: list[tuple[float, float]] = []
    scores = []
    for w_dl in w_grid:
        blended_l9 = (1.0 - w_dl) * e12_l9 + w_dl * e13_l9
        for lam in lam_grid:
            rec = reconcile_l9_to_l12(base_oof, blended_l9, group_codes, lam, price_masks)
            fs, _ = score_oof(rec, ctx)
            grid_pairs.append((w_dl, lam))
            scores.append(fs)
    score_mat = np.vstack(scores)  # (len(grid_pairs), n_folds)

    out = np.empty_like(base_oof, dtype=np.float64)
    chosen: list[tuple[float, float]] = []
    for f in range(n_folds):
        other = [j for j in range(n_folds) if j != f]
        best_idx = int(np.argmin(score_mat[:, other].mean(axis=1)))
        w_dl, lam = grid_pairs[best_idx]
        chosen.append((w_dl, lam))
        blended_f = (1.0 - w_dl) * e12_l9[f : f + 1] + w_dl * e13_l9[f : f + 1]
        out[f] = reconcile_l9_to_l12(
            base_oof[f : f + 1], blended_f, group_codes, lam, [price_masks[f]]
        )[0]
    return out, chosen


def _plot_l9_comparison(
    out_path: Path,
    e08_l9_folds: np.ndarray,
    e12_l9_folds: np.ndarray,
    e13_l9_folds: np.ndarray,
    summary_df: pd.DataFrame,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), layout="constrained")
    x = np.arange(len(e08_l9_folds))
    w = 0.25
    axes[0].bar(x - w, e08_l9_folds, w, label="E08 (sum L12->L9)", color="tab:blue")
    axes[0].bar(x, e12_l9_folds, w, label="E12 (LightGBM L9)", color="tab:orange")
    axes[0].bar(x + w, e13_l9_folds, w, label="E13 (PyTorch MLP L9)", color="tab:green")
    axes[0].set_xticks(x, [f"Fold {i}" for i in x])
    axes[0].set_ylim(
        0.0,
        float(max(e08_l9_folds.max(), e12_l9_folds.max(), e13_l9_folds.max())) * 1.20,
    )
    axes[0].set_ylabel("L9 WRMSSE (thấp hơn tốt hơn)")
    axes[0].set_title("So sánh trực tiếp cấp L9 (70 Store × Dept)")
    axes[0].legend(fontsize=8, loc="upper center", ncol=2)
    axes[0].grid(axis="y", alpha=0.3)

    names = summary_df["model"].tolist()
    vals = summary_df["wrmsse_mean"].tolist()
    colors = [
        "tab:blue"
        if n == "E08"
        else "tab:green"
        if ("E13" in n or "MLP" in n or "Blend" in n)
        else "tab:orange"
        if "E12" in n
        else "tab:purple"
        for n in names
    ]
    axes[1].barh(names[::-1], vals[::-1], color=colors[::-1])
    for i, v in enumerate(vals[::-1]):
        axes[1].text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8)
    axes[1].set_xlim(min(vals) - 0.015, max(vals) + 0.038)
    axes[1].set_xlabel("WRMSSE 12 cấp (trung bình 5 fold)")
    axes[1].set_title("Tổng hợp 5-fold CV (E08 vs cải tiến & DL)")
    axes[1].grid(axis="x", alpha=0.3)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_e13_mlp_l9(
    ctx: Stage5Context,
    paths: M5Paths,
    max_epochs: int = 35,
    batch_size: int = 4096,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
) -> dict[str, Any]:
    """Huấn luyện 5 fold `M5L9EntityEmbeddingMLP` trên RTX 4060 GPU và so sánh với `E08`/`E12`."""
    _seed_torch(DEFAULT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out_dir = _output_dir(paths)
    t0 = time.perf_counter()

    ds = build_l9_origin_dataset(ctx, stride=3)
    ds["ctx_val_idx"] = [sp["val_idx"] for sp in ctx.fold_splits]
    n_folds = len(ds["folds"])
    n_g = len(ds["l9_meta"])
    n_num = len(ds["num_cols"])

    raw_l9 = np.empty((n_folds, n_g, 28), dtype=np.float32)
    best_epochs: list[int] = []
    fold_times: list[float] = []
    param_count = 0

    for f_pos, fd in enumerate(ds["folds"]):
        tf = time.perf_counter()
        _seed_torch(DEFAULT_SEED + f_pos)
        tr_cat, tr_num, tr_y, tr_w = fd["train"]
        iv_cat, iv_num, iv_y, iv_w = fd["inner_val"]
        ft_cat, ft_num, ft_y, ft_w = fd["full_train"]
        va_cat, va_num, va_y, va_w = fd["val"]

        # Fit scaler strictly on inner train for early stopping
        in_scaler = fit_fold_scaler(tr_num)
        tr_t = _make_tensors(tr_cat, tr_num, tr_y, tr_w, in_scaler, device)
        iv_t = _make_tensors(iv_cat, iv_num, iv_y, iv_w, in_scaler, device)
        model_es = M5L9EntityEmbeddingMLP(
            n_num_features=n_num,
            ev1_vocab_size=fd["ev1_vocab_size"],
            et1_vocab_size=fd["et1_vocab_size"],
        ).to(device)
        if param_count == 0:
            param_count = sum(p.numel() for p in model_es.parameters())
        be, _ = _train_single_run(
            model_es, tr_t, max_epochs, batch_size, lr, weight_decay, device,
            val_tensors=iv_t, patience=patience, p=1.1,
        )
        best_epochs.append(be)

        # Refit on full train (fit fresh scaler strictly on full_train) for `be` epochs
        _seed_torch(DEFAULT_SEED + 100 + f_pos)
        ft_scaler = fit_fold_scaler(ft_num)
        ft_t = _make_tensors(ft_cat, ft_num, ft_y, ft_w, ft_scaler, device)
        va_t = _make_tensors(va_cat, va_num, va_y, va_w, ft_scaler, device)
        model = M5L9EntityEmbeddingMLP(
            n_num_features=n_num,
            ev1_vocab_size=fd["ev1_vocab_size"],
            et1_vocab_size=fd["et1_vocab_size"],
        ).to(device)
        _, state = _train_single_run(
            model, ft_t, be, batch_size, lr, weight_decay, device,
            val_tensors=None, patience=patience, p=1.1,
        )
        model.load_state_dict({k: v.to(device) for k, v in state.items()})
        model.eval()
        with torch.no_grad():
            pred_flat = model(va_t[0], va_t[1], va_t[2]).detach().cpu().numpy()
        raw_l9[f_pos] = np.clip(pred_flat, 0.0, None).reshape(28, n_g).T.astype(np.float32)

        torch.save(
            {
                "state_dict": state,
                "ev1_vocab_size": fd["ev1_vocab_size"],
                "et1_vocab_size": fd["et1_vocab_size"],
                "n_num_features": n_num,
                "scaler_medians": ft_scaler[0],
                "scaler_mean": ft_scaler[1],
                "scaler_std": ft_scaler[2],
                "best_epoch": be,
            },
            paths.models_dir / f"e13_mlp_l9_fold_{fd['fold']}.pt",
        )
        fold_times.append(round(time.perf_counter() - tf, 2))

    train_time = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    np.save(paths.models_dir / "oof_e13_mlp_l9_raw.npy", raw_l9)

    e08_oof = load_oof_artifact("E08", ctx.oof_shape, paths).oof.astype(np.float64)
    e08_l9 = np.stack(
        [
            np.vstack([e08_oof[f, ds["group_codes"] == g].sum(axis=0) for g in range(n_g)])
            for f in range(n_folds)
        ]
    )
    e08_l9_folds = score_l9_wrmsse(e08_l9, ds["sales_l9"], ds)
    e13_l9_folds = score_l9_wrmsse(raw_l9.astype(np.float64), ds["sales_l9"], ds)

    rec_e13, lams_e13 = nested_lofo_l9_reconcile(
        e08_oof, raw_l9.astype(np.float64), ds["group_codes"], ctx
    )
    np.save(paths.models_dir / "oof_e13_mlp_l9_reconciled.npy", rec_e13.astype(np.float32))

    rows = [
        compare_vs_reference("E08", e08_oof, "E08", e08_oof, ctx),
        compare_vs_reference("E13(E08+MLP)", rec_e13, "E08", e08_oof, ctx),
    ]
    e12_raw_path = paths.models_dir / "oof_e12_l9_raw.npy"
    e12_l9_folds = np.zeros_like(e08_l9_folds)
    blend_choices: list[tuple[float, float]] = []
    if e12_raw_path.exists():
        e12_raw = np.load(e12_raw_path).astype(np.float64)
        e12_l9_folds = score_l9_wrmsse(e12_raw, ds["sales_l9"], ds)
        rec_e12, _ = nested_lofo_l9_reconcile(e08_oof, e12_raw, ds["group_codes"], ctx)
        rows.append(compare_vs_reference("E12(E08+L9)", rec_e12, "E08", e08_oof, ctx))
        rec_blend, blend_choices = _nested_lofo_l9_blend_reconcile(
            e08_oof, e12_raw, raw_l9.astype(np.float64), ds["group_codes"], ctx
        )
        rows.append(compare_vs_reference("E08+Blend(E12,E13)", rec_blend, "E08", e08_oof, ctx))

    e11_oof_path = paths.models_dir / "oof_e11_xgboost_trend.npy"
    if e11_oof_path.exists():
        e11_oof = np.load(e11_oof_path).astype(np.float64)
        rows.append(compare_vs_reference("E11", e11_oof, "E08", e08_oof, ctx))
        rec_e11_mlp, _ = nested_lofo_l9_reconcile(
            e11_oof, raw_l9.astype(np.float64), ds["group_codes"], ctx
        )
        rows.append(compare_vs_reference("E11+MLP(L9)", rec_e11_mlp, "E08", e08_oof, ctx))
        if e12_raw_path.exists():
            e12_raw = np.load(e12_raw_path).astype(np.float64)
            rec_e11_bl, _ = _nested_lofo_l9_blend_reconcile(
                e11_oof, e12_raw, raw_l9.astype(np.float64), ds["group_codes"], ctx
            )
            rows.append(compare_vs_reference("E11+Blend(E12,E13)", rec_e11_bl, "E08", e08_oof, ctx))

    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(out_dir / "e13_dl_comparison.csv", index=False)
    cmp_df.to_csv(out_dir / "tv3_improvements_summary.csv", index=False)

    _plot_l9_comparison(
        out_dir / "e13_l9_comparison.png",
        e08_l9_folds,
        e12_l9_folds if e12_raw_path.exists() else e08_l9_folds,
        e13_l9_folds,
        cmp_df,
    )

    meta = {
        "exp_id": "E13",
        "model_name": "mlp_l9_entity_embeddings",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "param_count": int(param_count),
        "train_time_sec": round(train_time, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "fold_times_sec": fold_times,
        "best_epochs": best_epochs,
        "l9_wrmsse_e08_sum": round(float(e08_l9_folds.mean()), 6),
        "l9_wrmsse_e12_raw": (
            round(float(e12_l9_folds.mean()), 6) if e12_raw_path.exists() else None
        ),
        "l9_wrmsse_e13_raw": round(float(e13_l9_folds.mean()), 6),
        "l9_fold_wrmsse_e13_raw": [round(float(v), 6) for v in e13_l9_folds],
        "nested_lofo_lambdas_e08": lams_e13,
        "nested_lofo_blend_choices_w_dl_lam": [[w, lm] for w, lm in blend_choices],
        "feature_cols": ds["feature_cols"],
    }
    (paths.models_dir / "e13_mlp_l9_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== E13 PYTORCH MLP + ENTITY EMBEDDINGS (L9) ===")
    print(
        f"device={meta['gpu_name']} params={param_count} time={train_time:.1f}s "
        f"peak_vram={peak_vram_mb:.1f} MB | L9 WRMSSE: E08-sum={e08_l9_folds.mean():.4f}, "
        f"E12={e12_l9_folds.mean():.4f}, E13={e13_l9_folds.mean():.4f}"
    )
    print(
        cmp_df[
            [
                "model",
                "wrmsse_mean",
                "fold_4",
                "delta_vs_ref",
                "ci_low",
                "ci_high",
                "wins_vs_ref",
                "dm_p",
                "foods_neg_stores",
                "wi2_rmsse",
            ]
        ].to_string(index=False)
    )
    return {"meta": meta, "comparison": cmp_df}


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    paths = M5Paths.from_root()
    ctx = load_stage5_context(paths)
    run_e13_mlp_l9(ctx, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
