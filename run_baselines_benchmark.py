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

import os
from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from monotonic_tabm import (
    DualStreamMonotonicTabM,
    MixedMonotoneActivation,
    PartialMonotoneLinear,
    TabMMini,
)
from run_medical_benchmark import (
    DATA_DIR,
    evaluate_classifier,
    load_cardio,
    load_framingham,
    preprocess_split,
    stratified_split,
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


class ConstrainedMonotonicMLP(nn.Module):
    """Single-network Constrained Monotonic MLP (CMNN baseline).

    Reorders inputs into [monotone (sign-flipped to +1), free] and applies
    PartialMonotoneLinear + MixedMonotoneActivation across all layers.
    Returns (B, 1) logits to match the (B, k) interface of TabM classifiers.
    """

    def __init__(self, mono_signs: Sequence[int], d_hidden: int = 64, n_layers: int = 2):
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
            layers.append(PartialMonotoneLinear(in_dim, d_hidden, n_mono_in=n_mono))
            layers.append(MixedMonotoneActivation())
            in_dim = d_hidden
            # All hidden activations are monotone non-decreasing, so all hidden units
            # remain monotone wrt the monotone input subset.
            n_mono = d_hidden
        self.net = nn.Sequential(*layers)
        self.head = PartialMonotoneLinear(d_hidden, 1, n_mono_in=d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ord = x[:, self.perm] * self.flip
        h = self.net(x_ord)
        return self.head(h)  # (B, 1)


def evaluate_xgboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    mono_signs: list[int],
    seed: int,
) -> dict[str, float]:
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        monotone_constraints=tuple(mono_signs),
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    roc_auc = float(roc_auc_score(y_te, probs))
    pr_auc = float(average_precision_score(y_te, probs))
    brier = float(np.mean((probs - y_te) ** 2))

    # Pairwise perturbation check matching evaluate_classifier
    rng = np.random.default_rng(999)
    n_perturb = 5000
    idx = rng.integers(0, X_te.shape[0], size=n_perturb)
    x_base = X_te[idx]
    p_base = clf.predict_proba(x_base)[:, 1]
    total_viol = 0
    total_checks = 0
    for j, sign in enumerate(mono_signs):
        if sign == 0:
            continue
        x_p = x_base.copy()
        x_p[:, j] += rng.uniform(0.05, 1.55, size=n_perturb)
        p_pert = clf.predict_proba(x_p)[:, 1]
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
    }


def run_dataset_benchmark(
    title: str,
    X: np.ndarray,
    y: np.ndarray,
    mono_signs: list[int],
    seeds: list[int],
    epochs: int,
    batch_size: int,
    v2_kwargs: dict | None = None,
    v2_weight_decay: float = 1e-4,
) -> None:
    v2_cfg = dict(n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2, dropout=0.1)
    if v2_kwargs:
        v2_cfg.update(v2_kwargs)
    pos_rate = 100.0 * y.mean()
    n_mono = sum(1 for s in mono_signs if s != 0)
    print(
        f"\n=== {title} | N={len(y):,}, Features={X.shape[1]} "
        f"(Mono={n_mono}, Free={X.shape[1]-n_mono}), Pos={pos_rate:.1f}% ==="
    )
    names = ["TabM-mini (gốc)", "CMNN (Mono-MLP)", "XGBoost (Mono)", "Monotonic-TabM (v2 Dual)"]
    results = {name: [] for name in names}

    for seed in seeds:
        X_tr_np, y_tr_np, X_te_np, y_te_np = stratified_split(X, y, test_ratio=0.2, seed=seed)
        X_tr, X_te = preprocess_split(X_tr_np, X_te_np)
        y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

        # XGBoost on standardized/imputed numpy arrays
        results["XGBoost (Mono)"].append(
            evaluate_xgboost(X_tr.numpy(), y_tr_np, X_te.numpy(), y_te_np, mono_signs, seed)
        )

        nn_builders = {
            "TabM-mini (gốc)": lambda: TabMMini(d_in=X.shape[1], k=32, d_block=64, n_blocks=2),
            "CMNN (Mono-MLP)": lambda: ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=64, n_layers=2),
            "Monotonic-TabM (v2 Dual)": lambda: DualStreamMonotonicTabM(
                mono_signs=mono_signs, x_train_ref=X_tr, **v2_cfg
            ),
        }
        for name, builder in nn_builders.items():
            torch.manual_seed(seed)
            model = builder()
            wd = v2_weight_decay if name == "Monotonic-TabM (v2 Dual)" else 1e-4
            train_classifier(model, X_tr, y_tr, epochs=epochs, batch_size=batch_size, weight_decay=wd)
            m = evaluate_classifier(model, X_te, y_te_np, mono_signs)
            results[name].append(m)

    header = (
        f"{'Model':<25} | {'Params':>6} | {'ROC-AUC':>13} | {'PR-AUC':>13} | "
        f"{'Brier':>13} | {'Pair%':>6} | {'Grad%':>6} | {'Div':>6}"
    )
    print(header)
    print("-" * len(header))
    for name in names:
        rows = results[name]
        p_str = " trees" if rows[0]["params"] == 0 else f"{rows[0]['params']:>6d}"
        auc_m, auc_s = np.mean([r["roc_auc"] for r in rows]), np.std([r["roc_auc"] for r in rows])
        pr_m, pr_s = np.mean([r["pr_auc"] for r in rows]), np.std([r["pr_auc"] for r in rows])
        br_m, br_s = np.mean([r["brier"] for r in rows]), np.std([r["brier"] for r in rows])
        pv = np.mean([r["pair_viol_pct"] for r in rows])
        gv = rows[0]["grad_viol_pct"]
        dv = rows[0]["diversity"]
        gv_str = "   n/a" if np.isnan(gv) else f"{np.mean([r['grad_viol_pct'] for r in rows]):>5.2f}%"
        dv_str = "   n/a" if np.isnan(dv) else f"{np.mean([r['diversity'] for r in rows]):>6.4f}"
        print(
            f"{name:<25} | {p_str} | {auc_m:>6.4f}±{auc_s:<6.4f} | {pr_m:>6.4f}±{pr_s:<6.4f} | "
            f"{br_m:>6.4f}±{br_s:<6.4f} | {pv:>5.2f}% | {gv_str} | {dv_str}"
        )


def main() -> None:
    X_cl, y_cl, _, signs_cl = load_cleveland()
    run_dataset_benchmark(
        "UCI Heart Disease Cleveland (5-seed)",
        X_cl, y_cl, signs_cl, seeds=[42, 43, 44, 45, 46], epochs=100, batch_size=32,
        v2_kwargs=dict(n_bins=3, k=16, d_mono=16, d_free=16, n_blocks=2, dropout=0.2),
        v2_weight_decay=1e-3,
    )

    X_f, y_f, _, signs_f = load_framingham()
    run_dataset_benchmark(
        "Framingham Heart Study (5-seed)",
        X_f, y_f, signs_f, seeds=[42, 43, 44, 45, 46], epochs=60, batch_size=128,
    )

    X_c, y_c, _, signs_c = load_cardio()
    run_dataset_benchmark(
        "Cardiovascular Disease 70K (3-seed)",
        X_c, y_c, signs_c, seeds=[42, 43, 44], epochs=25, batch_size=512,
    )


if __name__ == "__main__":
    main()
