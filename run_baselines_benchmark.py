"""Baseline comparison for Monotonic-TabM v2 on 3 medical datasets:
  1. Framingham Heart Study (N=4,240, 15 features, 5-seed)
  2. Cardiovascular Disease 70K (N=68,678, 11 features, 3-seed)
  3. UCI Heart Disease Cleveland (N=303, 13 features, 5-seed — extreme low-data)

Compares:
  - TabM-mini (unconstrained)
  - CMNN (Constrained Monotonic MLP: PartialMonotoneLinear + MixedMonotoneActivation)
  - XGBoost (monotone_constraints)
  - Monotonic-TabM (v2 Dual)
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from monotonic_tabm import DualStreamMonotonicTabM, TabMMini
from run_medical_benchmark import (
    DATA_DIR,
    evaluate_classifier,
    load_cardio,
    load_framingham,
    preprocess_split_3way,
    stratified_train_val_test_split,
    train_classifier,
)


def load_cleveland() -> Tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    path = os.path.join(DATA_DIR, "cleveland.data")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            vals = [float("nan") if v.strip() == "?" else float(v) for v in s.split(",")]
            rows.append(vals)
    arr = np.array(rows, dtype=np.float64)
    feature_names = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal",
    ]
    X = arr[:, :-1]
    y = (arr[:, -1] > 0).astype(np.int64)
    sign_map = {
        "age": +1,
        "sex": 0,
        "cp": 0,
        "trestbps": +1,
        "chol": +1,
        "fbs": +1,
        "restecg": 0,
        "thalach": -1,
        "exang": +1,
        "oldpeak": +1,
        "slope": 0,
        "ca": +1,
        "thal": 0,
    }
    mono_signs = [sign_map[c] for c in feature_names]
    return X, y, feature_names, mono_signs


class CMNNActivation(nn.Module):
    """Exact 3-branch monotonic activation from CMNN (Runje & Shankaranarayana, ICML 2023):
    convex ReLU(x), concave -ReLU(-x), and saturated clamp(x, -1, 1).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        c1 = d // 3
        c2 = (2 * d) // 3
        a = F.relu(x[..., :c1])
        b = -F.relu(-x[..., c1:c2])
        c = x[..., c2:].clamp(-1.0, 1.0)
        return torch.cat([a, b, c], dim=-1)


class CMNNLinear(nn.Module):
    """CMNN linear layer constraining monotone input weights via |W| >= 0."""

    def __init__(self, in_features: int, out_features: int, n_mono_in: int):
        super().__init__()
        self.n_mono_in = n_mono_in
        self.n_free_in = in_features - n_mono_in
        bound = 1.0 / math.sqrt(max(in_features, 1))
        self.weight_mono = (
            nn.Parameter(torch.empty(out_features, n_mono_in).uniform_(-bound, bound))
            if n_mono_in > 0
            else None
        )
        self.weight_free = (
            nn.Parameter(torch.empty(out_features, self.n_free_in).uniform_(-bound, bound))
            if self.n_free_in > 0
            else None
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bias
        if self.weight_mono is not None:
            out = out + F.linear(x[..., : self.n_mono_in], self.weight_mono.abs())
        if self.weight_free is not None:
            out = out + F.linear(x[..., self.n_mono_in :], self.weight_free)
        return out


class ConstrainedMonotonicMLP(nn.Module):
    """Constrained Monotonic Neural Network (CMNN, Runje & Shankaranarayana, ICML 2023).

    Reorders inputs into [monotone (sign-flipped to +1), free], constrains monotone
    weights with |W|, applies 3-branch CMNNActivation + Dropout across hidden layers,
    and returns (B, 1) logits to match the (B, k) interface of TabM classifiers.
    """

    def __init__(
        self,
        mono_signs: Sequence[int],
        d_hidden: int = 64,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        mono_idx = [i for i, s in enumerate(mono_signs) if s != 0]
        free_idx = [i for i, s in enumerate(mono_signs) if s == 0]
        self.register_buffer("perm", torch.tensor(mono_idx + free_idx, dtype=torch.long))
        flip = [float(mono_signs[i]) for i in mono_idx] + [1.0] * len(free_idx)
        self.register_buffer("flip", torch.tensor(flip, dtype=torch.float32))

        n_mono = len(mono_idx)
        d_in = len(mono_signs)
        layers: list[nn.Module] = []
        in_dim = d_in
        for _ in range(n_layers):
            layers.append(CMNNLinear(in_dim, d_hidden, n_mono_in=n_mono))
            layers.append(CMNNActivation())
            layers.append(nn.Dropout(dropout))
            in_dim = d_hidden
            # All hidden activations are monotone non-decreasing, so all hidden units
            # remain monotone wrt the monotone input subset.
            n_mono = d_hidden
        self.net = nn.Sequential(*layers)
        self.head = CMNNLinear(d_hidden, 1, n_mono_in=d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ord = x[:, self.perm] * self.flip
        h = self.net(x_ord)
        return self.head(h)  # (B, 1)


def evaluate_xgboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    mono_signs: list[int],
    seed: int,
    n_estimators: int = 500,
    early_stopping_rounds: int = 20,
    candidates: list[dict] | None = None,
) -> dict[str, float]:
    grid = candidates or [
        {"max_depth": 3, "min_child_weight": 1},
        {"max_depth": 3, "min_child_weight": 5},
        {"max_depth": 4, "min_child_weight": 1},
        {"max_depth": 4, "min_child_weight": 5},
    ]
    best_clf: XGBClassifier | None = None
    best_val_loss = float("inf")
    for cfg in grid:
        clf = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=cfg["max_depth"],
            min_child_weight=cfg["min_child_weight"],
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            monotone_constraints=tuple(mono_signs),
            eval_metric="logloss",
            early_stopping_rounds=early_stopping_rounds,
            random_state=seed,
            n_jobs=4,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        val_probs = np.clip(clf.predict_proba(X_val)[:, 1], 1e-6, 1.0 - 1e-6)
        val_loss = float(-np.mean(y_val * np.log(val_probs) + (1.0 - y_val) * np.log(1.0 - val_probs)))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_clf = clf

    assert best_clf is not None
    probs = best_clf.predict_proba(X_te)[:, 1]
    roc_auc = float(roc_auc_score(y_te, probs))
    pr_auc = float(average_precision_score(y_te, probs))
    brier = float(np.mean((probs - y_te) ** 2))

    # Pairwise perturbation check matching evaluate_classifier
    rng = np.random.default_rng(999)
    n_perturb = 5000
    idx = rng.integers(0, X_te.shape[0], size=n_perturb)
    x_base = X_te[idx]
    p_base = best_clf.predict_proba(x_base)[:, 1]
    total_viol = 0
    total_checks = 0
    for j, sign in enumerate(mono_signs):
        if sign == 0:
            continue
        x_p = x_base.copy()
        x_p[:, j] += rng.uniform(0.05, 1.55, size=n_perturb)
        p_pert = best_clf.predict_proba(x_p)[:, 1]
        if sign > 0:
            total_viol += int(np.sum(p_pert < p_base - 1e-6))
        else:
            total_viol += int(np.sum(p_pert > p_base + 1e-6))
        total_checks += n_perturb
    pair_viol_pct = 100.0 * total_viol / total_checks

    return {
        "params": 0,  # Tree ensemble (non-parametric)
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "pair_viol_pct": pair_viol_pct,
        "grad_viol_pct": float("nan"),
        "diversity": float("nan"),
        "stopped_epoch": float(best_clf.best_iteration + 1),
    }


def _select_best_nn_on_val(
    candidates: list[tuple[callable, float]],
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    seed: int,
    max_epochs: int,
    batch_size: int,
    patience: int,
) -> tuple[nn.Module, dict[str, float]]:
    best_model: nn.Module | None = None
    best_info: dict[str, float] = {"best_val_loss": float("inf"), "stopped_epoch": 0.0}
    for builder, wd in candidates:
        torch.manual_seed(seed)
        model = builder()
        info = train_classifier(
            model,
            X_tr,
            y_tr,
            epochs=max_epochs,
            batch_size=batch_size,
            weight_decay=wd,
            x_val=X_val,
            y_val=y_val,
            patience=patience,
        )
        if info["best_val_loss"] < best_info["best_val_loss"]:
            best_info = info
            best_model = model
    assert best_model is not None
    return best_model, best_info


def run_dataset_benchmark(
    title: str,
    X: np.ndarray,
    y: np.ndarray,
    mono_signs: list[int],
    seeds: list[int],
    max_epochs: int = 200,
    patience: int = 15,
    batch_size: int = 128,
    val_budget: int = 4,
    xgb_n_estimators: int = 500,
    xgb_early_stopping: int = 20,
) -> None:
    pos_rate = 100.0 * y.mean()
    n_mono = sum(1 for s in mono_signs if s != 0)
    print(
        f"\n=== {title} | N={len(y):,}, Features={X.shape[1]} "
        f"(Mono={n_mono}, Free={X.shape[1]-n_mono}), Pos={pos_rate:.1f}% | "
        f"Split=64/16/20, val_budget={val_budget}/model, max_epochs={max_epochs}, patience={patience} ==="
    )
    names = ["TabM-mini (gốc)", "CMNN (ICML 2023)", "XGBoost (Mono)", "Monotonic-TabM (v2 Dual)"]
    results = {name: [] for name in names}

    xgb_grid_4 = [
        {"max_depth": 3, "min_child_weight": 1},
        {"max_depth": 3, "min_child_weight": 5},
        {"max_depth": 4, "min_child_weight": 1},
        {"max_depth": 4, "min_child_weight": 5},
    ]
    xgb_grid = xgb_grid_4[:val_budget] if val_budget == 4 else [
        {"max_depth": 3, "min_child_weight": 1},
        {"max_depth": 4, "min_child_weight": 1},
    ]

    for seed in seeds:
        X_tr_np, y_tr_np, X_val_np, y_val_np, X_te_np, y_te_np = stratified_train_val_test_split(
            X, y, test_ratio=0.2, val_ratio_of_train=0.2, seed=seed
        )
        X_tr, X_val, X_te = preprocess_split_3way(X_tr_np, X_val_np, X_te_np)
        y_tr = torch.tensor(y_tr_np, dtype=torch.float32)
        y_val = torch.tensor(y_val_np, dtype=torch.float32)

        results["XGBoost (Mono)"].append(
            evaluate_xgboost(
                X_tr.numpy(),
                y_tr_np,
                X_val.numpy(),
                y_val_np,
                X_te.numpy(),
                y_te_np,
                mono_signs,
                seed,
                n_estimators=xgb_n_estimators,
                early_stopping_rounds=xgb_early_stopping,
                candidates=xgb_grid,
            )
        )

        d_in = X.shape[1]
        if val_budget == 4:
            tabm_cands = [
                (lambda: TabMMini(d_in=d_in, k=16, d_block=32, n_blocks=2, dropout=0.2), 1e-3),
                (lambda: TabMMini(d_in=d_in, k=16, d_block=32, n_blocks=2, dropout=0.1), 1e-4),
                (lambda: TabMMini(d_in=d_in, k=32, d_block=64, n_blocks=2, dropout=0.1), 1e-4),
                (lambda: TabMMini(d_in=d_in, k=32, d_block=64, n_blocks=2, dropout=0.2), 1e-3),
            ]
            cmnn_cands = [
                (lambda: ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=32, n_layers=2, dropout=0.2), 1e-3),
                (lambda: ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=32, n_layers=2, dropout=0.1), 1e-4),
                (lambda: ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=64, n_layers=2, dropout=0.1), 1e-4),
                (lambda: ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=64, n_layers=2, dropout=0.2), 1e-3),
            ]
            v2_cands = [
                (
                    lambda: DualStreamMonotonicTabM(
                        mono_signs=mono_signs, x_train_ref=X_tr, n_bins=3, k=16, d_mono=16, d_free=16, n_blocks=2, dropout=0.2
                    ),
                    1e-3,
                ),
                (
                    lambda: DualStreamMonotonicTabM(
                        mono_signs=mono_signs, x_train_ref=X_tr, n_bins=4, k=16, d_mono=24, d_free=16, n_blocks=2, dropout=0.1
                    ),
                    1e-4,
                ),
                (
                    lambda: DualStreamMonotonicTabM(
                        mono_signs=mono_signs, x_train_ref=X_tr, n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2, dropout=0.1
                    ),
                    1e-4,
                ),
                (
                    lambda: DualStreamMonotonicTabM(
                        mono_signs=mono_signs, x_train_ref=X_tr, n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2, dropout=0.2
                    ),
                    1e-3,
                ),
            ]
        else:
            tabm_cands = [
                (lambda: TabMMini(d_in=d_in, k=32, d_block=64, n_blocks=2, dropout=0.1), 1e-4),
                (lambda: TabMMini(d_in=d_in, k=32, d_block=64, n_blocks=2, dropout=0.2), 1e-3),
            ]
            cmnn_cands = [
                (lambda: ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=64, n_layers=2, dropout=0.1), 1e-4),
                (lambda: ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=64, n_layers=2, dropout=0.2), 1e-3),
            ]
            v2_cands = [
                (
                    lambda: DualStreamMonotonicTabM(
                        mono_signs=mono_signs, x_train_ref=X_tr, n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2, dropout=0.1
                    ),
                    1e-4,
                ),
                (
                    lambda: DualStreamMonotonicTabM(
                        mono_signs=mono_signs, x_train_ref=X_tr, n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2, dropout=0.2
                    ),
                    1e-3,
                ),
            ]

        nn_grids = {
            "TabM-mini (gốc)": tabm_cands,
            "CMNN (ICML 2023)": cmnn_cands,
            "Monotonic-TabM (v2 Dual)": v2_cands,
        }
        for name, cands in nn_grids.items():
            best_model, best_info = _select_best_nn_on_val(
                cands, X_tr, y_tr, X_val, y_val, seed, max_epochs, batch_size, patience
            )
            m = evaluate_classifier(best_model, X_te, y_te_np, mono_signs)
            m["stopped_epoch"] = best_info["stopped_epoch"]
            results[name].append(m)

    header = (
        f"{'Model':<25} | {'Params':>6} | {'StopEp':>6} | {'ROC-AUC':>13} | {'PR-AUC':>13} | "
        f"{'Brier':>13} | {'Pair%':>6} | {'Grad%':>6} | {'Div':>6}"
    )
    print(header)
    print("-" * len(header))
    for name in names:
        rows = results[name]
        p_mean = int(round(float(np.mean([r["params"] for r in rows]))))
        p_str = " trees" if p_mean == 0 else f"{p_mean:>6d}"
        ep_m = np.mean([r["stopped_epoch"] for r in rows])
        auc_m, auc_s = np.mean([r["roc_auc"] for r in rows]), np.std([r["roc_auc"] for r in rows])
        pr_m, pr_s = np.mean([r["pr_auc"] for r in rows]), np.std([r["pr_auc"] for r in rows])
        br_m, br_s = np.mean([r["brier"] for r in rows]), np.std([r["brier"] for r in rows])
        pv = np.mean([r["pair_viol_pct"] for r in rows])
        gv = rows[0]["grad_viol_pct"]
        dv = rows[0]["diversity"]
        gv_str = "   n/a" if np.isnan(gv) else f"{np.mean([r['grad_viol_pct'] for r in rows]):>5.2f}%"
        dv_str = "   n/a" if np.isnan(dv) else f"{np.mean([r['diversity'] for r in rows]):>6.4f}"
        print(
            f"{name:<25} | {p_str} | {ep_m:>6.1f} | {auc_m:>6.4f}±{auc_s:<6.4f} | {pr_m:>6.4f}±{pr_s:<6.4f} | "
            f"{br_m:>6.4f}±{br_s:<6.4f} | {pv:>5.2f}% | {gv_str} | {dv_str}"
        )

    # Paired per-split differences: Monotonic-TabM (v2 Dual) minus each competitor
    v2_rows = results["Monotonic-TabM (v2 Dual)"]
    n_splits = len(seeds)
    print("Paired Δ (v2 Dual − Competitor, per split):")
    for comp in ["TabM-mini (gốc)", "CMNN (ICML 2023)", "XGBoost (Mono)"]:
        c_rows = results[comp]
        d_auc = np.array([v2_rows[i]["roc_auc"] - c_rows[i]["roc_auc"] for i in range(n_splits)])
        d_pr = np.array([v2_rows[i]["pr_auc"] - c_rows[i]["pr_auc"] for i in range(n_splits)])
        d_br = np.array([v2_rows[i]["brier"] - c_rows[i]["brier"] for i in range(n_splits)])
        w_auc = int(np.sum(d_auc > 0))
        w_br = int(np.sum(d_br < 0))
        print(
            f"  vs {comp:<18} | ΔROC={d_auc.mean():+.4f}±{d_auc.std():.4f} (win {w_auc}/{n_splits}) | "
            f"ΔPR={d_pr.mean():+.4f}±{d_pr.std():.4f} | ΔBrier={d_br.mean():+.4f}±{d_br.std():.4f} (win {w_br}/{n_splits})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="3-dataset medical benchmark for Monotonic-TabM v2.")
    parser.add_argument("--smoke", action="store_true", help="Run fast 1-seed smoke test across all 3 datasets.")
    args = parser.parse_args()

    max_epochs = 5 if args.smoke else 200
    patience = 3 if args.smoke else 15
    xgb_n_estimators = 20 if args.smoke else 500
    xgb_early_stopping = 5 if args.smoke else 20
    seeds_5 = [42] if args.smoke else [42, 43, 44, 45, 46]
    seeds_3 = [42] if args.smoke else [42, 43, 44]
    budget_small = 2 if args.smoke else 4

    X_cl, y_cl, _, signs_cl = load_cleveland()
    run_dataset_benchmark(
        "UCI Heart Disease Cleveland (5-seed)" if not args.smoke else "UCI Heart Disease Cleveland (smoke)",
        X_cl,
        y_cl,
        signs_cl,
        seeds=seeds_5,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=32,
        val_budget=budget_small,
        xgb_n_estimators=xgb_n_estimators,
        xgb_early_stopping=xgb_early_stopping,
    )

    X_f, y_f, _, signs_f = load_framingham()
    run_dataset_benchmark(
        "Framingham Heart Study (5-seed)" if not args.smoke else "Framingham Heart Study (smoke)",
        X_f,
        y_f,
        signs_f,
        seeds=seeds_5,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=128,
        val_budget=budget_small,
        xgb_n_estimators=xgb_n_estimators,
        xgb_early_stopping=xgb_early_stopping,
    )

    X_c, y_c, _, signs_c = load_cardio()
    run_dataset_benchmark(
        "Cardiovascular Disease 70K (3-seed)" if not args.smoke else "Cardiovascular Disease 70K (smoke)",
        X_c,
        y_c,
        signs_c,
        seeds=seeds_3,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=512,
        val_budget=2,
        xgb_n_estimators=xgb_n_estimators,
        xgb_early_stopping=xgb_early_stopping,
    )


if __name__ == "__main__":
    main()
