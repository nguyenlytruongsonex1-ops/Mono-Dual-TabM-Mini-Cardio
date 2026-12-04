"""Real-world Medical Domain Benchmark helpers for Monotonic-TabM v2:
  Dataset 1: Framingham Heart Study (10-year CHD risk, 4,240 patients, 15 features)
  Dataset 2: Cardiovascular Disease (70K screening records, 11 features)

Compares:
  - TabM-mini (unconstrained baseline)
  - Monotonic-TabM v2 (Dual-Stream + BoundedMonotonePLE + Log-Normal init + MixedActivation)

Metrics:
  - ROC-AUC, PR-AUC, Brier Score, Pairwise Violation %, Autograd Gradient Violation %, Diversity
"""

from __future__ import annotations

import copy
import csv
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from monotonic_tabm import DualStreamMonotonicTabM, TabMMini

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# --------------------------- Metrics (pure NumPy) ---------------------------

def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = np.sum(y_sorted == 1)
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks for ties
    scores_sorted = y_score[order]
    ranks = np.empty(len(scores_sorted), dtype=np.float64)
    i = 0
    while i < len(scores_sorted):
        j = i
        while j + 1 < len(scores_sorted) and scores_sorted[j + 1] == scores_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = np.sum(ranks[y_sorted == 1])
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = np.sum(y_sorted == 1)
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y_sorted == 1)
    precision = tp / (np.arange(len(y_sorted)) + 1.0)
    return float(np.sum(precision[y_sorted == 1]) / n_pos)


def stratified_split(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    n_pos_test = int(len(pos_idx) * test_ratio)
    n_neg_test = int(len(neg_idx) * test_ratio)
    test_idx = np.concatenate([pos_idx[:n_pos_test], neg_idx[:n_neg_test]])
    train_idx = np.concatenate([pos_idx[n_pos_test:], neg_idx[n_neg_test:]])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


def stratified_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.2,
    val_ratio_of_train: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """64/16/20 stratified split by applying 80/20 twice, keeping test identical to stratified_split."""
    X_tr_full, y_tr_full, X_te, y_te = stratified_split(X, y, test_ratio=test_ratio, seed=seed)
    X_tr, y_tr, X_val, y_val = stratified_split(
        X_tr_full, y_tr_full, test_ratio=val_ratio_of_train, seed=seed + 1000
    )
    return X_tr, y_tr, X_val, y_val, X_te, y_te


def preprocess_split(
    X_train: np.ndarray, X_test: np.ndarray
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Median imputation fitted ONLY on train
    medians = np.nanmedian(X_train, axis=0)
    X_tr = np.where(np.isnan(X_train), medians, X_train)
    X_te = np.where(np.isnan(X_test), medians, X_test)
    # Standardize with positive std (strictly preserves monotonicity)
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    X_tr = (X_tr - mean) / std
    X_te = (X_te - mean) / std
    return torch.tensor(X_tr, dtype=torch.float32), torch.tensor(X_te, dtype=torch.float32)


def preprocess_split_3way(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit median imputation and z-score scaling ONLY on X_train; transform val and test."""
    medians = np.nanmedian(X_train, axis=0)
    X_tr = np.where(np.isnan(X_train), medians, X_train)
    X_va = np.where(np.isnan(X_val), medians, X_val)
    X_te = np.where(np.isnan(X_test), medians, X_test)
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std
    X_te = (X_te - mean) / std
    return (
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(X_va, dtype=torch.float32),
        torch.tensor(X_te, dtype=torch.float32),
    )


# --------------------------- Dataset Loaders ---------------------------

def load_framingham() -> Tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    path = os.path.join(DATA_DIR, "framingham.csv")
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = []
        for row in reader:
            if not row:
                continue
            vals = [float("nan") if v.strip() in ("", "NA", "NaN", "?") else float(v) for v in row]
            rows.append(vals)
    arr = np.array(rows, dtype=np.float64)
    feature_names = header[:-1]
    X, y = arr[:, :-1], arr[:, -1].astype(np.int64)
    sign_map = {
        "male": 0,
        "age": +1,
        "education": 0,
        "currentSmoker": 0,
        "cigsPerDay": +1,
        "BPMeds": 0,
        "prevalentStroke": +1,
        "prevalentHyp": +1,
        "diabetes": +1,
        "totChol": +1,
        "sysBP": +1,
        "diaBP": 0,
        "BMI": 0,
        "heartRate": 0,
        "glucose": +1,
    }
    mono_signs = [sign_map[c] for c in feature_names]
    return X, y, feature_names, mono_signs


def load_cardio() -> Tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    path = os.path.join(DATA_DIR, "cardio.arff")
    attrs = []
    rows = []
    in_data = False
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not in_data:
                low = s.lower()
                if low.startswith("@attribute"):
                    parts = s.split()
                    attrs.append(parts[1].strip("'\""))
                elif low.startswith("@data"):
                    in_data = True
            else:
                vals = [float(v.strip().strip("'\"")) for v in s.split(",")]
                rows.append(vals)
    arr = np.array(rows, dtype=np.float64)
    col_idx = {name: i for i, name in enumerate(attrs)}
    feature_names = [
        "age", "gender", "height", "weight", "ap_hi", "ap_lo",
        "cholesterol", "gluc", "smoke", "alco", "active"
    ]
    X = np.stack([arr[:, col_idx[c]] for c in feature_names], axis=1)
    y = arr[:, col_idx["cardio"]].astype(np.int64)

    # Standard clinical outlier filtering (remove corrupted BP values like negative or >250)
    ap_hi = X[:, feature_names.index("ap_hi")]
    ap_lo = X[:, feature_names.index("ap_lo")]
    valid = (ap_hi >= 50) & (ap_hi <= 250) & (ap_lo >= 30) & (ap_lo <= 200) & (ap_hi > ap_lo)
    X, y = X[valid], y[valid]
    # Convert age from days to years
    X[:, 0] = X[:, 0] / 365.25

    sign_map = {
        "age": +1,
        "gender": 0,
        "height": 0,
        "weight": 0,
        "ap_hi": +1,
        "ap_lo": 0,
        "cholesterol": +1,
        "gluc": +1,
        "smoke": +1,
        "alco": 0,
        "active": -1,
    }
    mono_signs = [sign_map[c] for c in feature_names]
    return X, y, feature_names, mono_signs


# --------------------------- Training & Evaluation ---------------------------

def train_classifier(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    x_val: torch.Tensor | None = None,
    y_val: torch.Tensor | None = None,
    patience: int = 15,
) -> dict[str, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)

    use_val = x_val is not None and y_val is not None
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    stopped_epoch = epochs

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)  # (B, k)
            targets = yb.unsqueeze(1).expand_as(logits)
            loss = criterion(logits, targets)
            loss.backward()
            opt.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val)
                val_probs = torch.sigmoid(val_logits).mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
                val_loss = F.binary_cross_entropy(val_probs, y_val).item()
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    stopped_epoch = epoch
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {"stopped_epoch": float(stopped_epoch), "best_val_loss": float(best_val_loss)}


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test_np: np.ndarray,
    mono_signs: list[int],
    n_perturb: int = 5000,
) -> dict[str, float]:
    model.eval()
    logits = model(x_test)  # (N, k)
    probs_k = torch.sigmoid(logits)
    probs = probs_k.mean(dim=1).numpy()
    diversity = probs_k.std(dim=1).mean().item() if probs_k.shape[1] > 1 else float("nan")

    roc_auc = roc_auc_score_np(y_test_np, probs)
    pr_auc = pr_auc_score_np(y_test_np, probs)
    brier = float(np.mean((probs - y_test_np) ** 2))

    # 1. Pairwise perturbation test on real test samples
    g = torch.Generator().manual_seed(999)
    idx_sample = torch.randint(0, x_test.shape[0], (n_perturb,), generator=g)
    x_base = x_test[idx_sample]
    p_base = torch.sigmoid(model(x_base)).mean(dim=1)
    total_checks = 0
    total_viol = 0
    for j, sign in enumerate(mono_signs):
        if sign == 0:
            continue
        x_p = x_base.clone()
        delta = torch.rand(n_perturb, generator=g) * 1.5 + 0.05
        x_p[:, j] += delta
        p_pert = torch.sigmoid(model(x_p)).mean(dim=1)
        if sign > 0:
            viol = (p_pert < p_base - 1e-6).sum().item()
        else:
            viol = (p_pert > p_base + 1e-6).sum().item()
        total_viol += viol
        total_checks += n_perturb
    pair_viol_pct = 100.0 * total_viol / total_checks

    # 2. Exact autograd gradient sign check on test samples
    with torch.enable_grad():
        n_g = min(2000, x_test.shape[0])
        x_grad = x_test[:n_g].clone().detach().requires_grad_(True)
        p_sum = torch.sigmoid(model(x_grad)).mean(dim=1).sum()
        grads = torch.autograd.grad(p_sum, x_grad)[0]
        g_viol = 0
        g_checks = 0
        for j, sign in enumerate(mono_signs):
            if sign == 0:
                continue
            if sign > 0:
                g_viol += (grads[:, j] < -1e-6).sum().item()
            else:
                g_viol += (grads[:, j] > 1e-6).sum().item()
            g_checks += n_g
        grad_viol_pct = 100.0 * g_viol / g_checks

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "params": n_params,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "pair_viol_pct": pair_viol_pct,
        "grad_viol_pct": grad_viol_pct,
        "diversity": diversity,
    }


def run_benchmark(
    title: str,
    X: np.ndarray,
    y: np.ndarray,
    mono_signs: list[int],
    seeds: list[int],
    epochs: int,
    batch_size: int,
) -> None:
    pos_rate = 100.0 * y.mean()
    n_mono = sum(1 for s in mono_signs if s != 0)
    print(f"\n=== {title} | N={len(y):,}, Features={X.shape[1]} (Mono={n_mono}, Free={X.shape[1]-n_mono}), Pos={pos_rate:.1f}% ===")
    names = ["TabM-mini (gốc)", "Monotonic-TabM (v2 Dual)"]
    results = {name: [] for name in names}

    for seed in seeds:
        X_tr_np, y_tr_np, X_te_np, y_te_np = stratified_split(X, y, test_ratio=0.2, seed=seed)
        X_tr, X_te = preprocess_split(X_tr_np, X_te_np)
        y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

        builders = {
            "TabM-mini (gốc)": lambda: TabMMini(d_in=X.shape[1], k=32, d_block=64, n_blocks=2),
            "Monotonic-TabM (v2 Dual)": lambda: DualStreamMonotonicTabM(
                mono_signs=mono_signs, x_train_ref=X_tr, n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2
            ),
        }
        for name in names:
            torch.manual_seed(seed)
            model = builders[name]()
            train_classifier(model, X_tr, y_tr, epochs=epochs, batch_size=batch_size)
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
        p = rows[0]["params"]
        auc_m, auc_s = np.mean([r["roc_auc"] for r in rows]), np.std([r["roc_auc"] for r in rows])
        pr_m, pr_s = np.mean([r["pr_auc"] for r in rows]), np.std([r["pr_auc"] for r in rows])
        br_m, br_s = np.mean([r["brier"] for r in rows]), np.std([r["brier"] for r in rows])
        pv = np.mean([r["pair_viol_pct"] for r in rows])
        gv = np.mean([r["grad_viol_pct"] for r in rows])
        dv = np.mean([r["diversity"] for r in rows])
        print(
            f"{name:<25} | {p:>6d} | {auc_m:>6.4f}±{auc_s:<6.4f} | {pr_m:>6.4f}±{pr_s:<6.4f} | "
            f"{br_m:>6.4f}±{br_s:<6.4f} | {pv:>5.2f}% | {gv:>5.2f}% | {dv:>6.4f}"
        )


def main() -> None:
    X_f, y_f, _, signs_f = load_framingham()
    run_benchmark(
        "Framingham Heart Study (5-seed)",
        X_f, y_f, signs_f, seeds=[42, 43, 44, 45, 46], epochs=60, batch_size=128
    )

    X_c, y_c, _, signs_c = load_cardio()
    run_benchmark(
        "Cardiovascular Disease 70K (3-seed)",
        X_c, y_c, signs_c, seeds=[42, 43, 44], epochs=25, batch_size=512
    )


if __name__ == "__main__":
    main()
