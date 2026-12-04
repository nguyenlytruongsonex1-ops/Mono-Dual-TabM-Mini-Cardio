"""Verification & 5-seed benchmark script for Monotonic-TabM (v1 & v2).

Evaluates:
  1. In-distribution Test RMSE
  2. Out-of-Distribution (OOD) Extrapolation RMSE
  3. Monotonicity Violation Rate (%) via:
       - Pairwise perturbation test (10,000 random samples per monotone feature)
       - Exact autograd partial-derivative sign check
  4. Ensemble Diversity (mean std across the k=32 ensemble member predictions)
  5. Parameter count
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from monotonic_tabm import (
    DualStreamMonotonicTabM,
    MonotonicTabMMini,
    NaiveMonotonicTabMMini,
    TabMMini,
)


def true_risk_function(x: torch.Tensor) -> torch.Tensor:
    """Synthetic credit/medical risk ground-truth with partial monotonicity:
      - x0 (debt ratio):   monotone INCREASING, S-shaped (tests convexity trap!)
      - x1 (delinquency):  monotone INCREASING, smooth linear-tail growth
      - x2 (income):       monotone DECREASING, smooth decay
      - x3 (age):          FREE (U-shaped risk: young and elderly higher risk)
      - x4 (blood/score):  FREE (sinusoidal non-monotonic pattern)
    """
    f0 = 2.0 * torch.sigmoid(2.5 * x[:, 0])               # S-curve (increasing)
    f1 = 0.8 * torch.log1p(torch.exp(1.5 * x[:, 1]))      # softplus (increasing)
    f2 = -1.2 * torch.sigmoid(1.8 * x[:, 2])              # decreasing
    f3 = 0.45 * (x[:, 3] ** 2)                            # U-shaped (free)
    f4 = 0.35 * torch.sin(2.0 * x[:, 4])                  # non-monotonic (free)
    return f0 + f1 + f2 + f3 + f4


def make_dataset(n_train: int = 800, n_test: int = 1000, n_ood: int = 1000, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    x_train = torch.randn(n_train, 5, generator=g)
    y_train = true_risk_function(x_train) + 0.30 * torch.randn(n_train, generator=g)

    x_test = torch.randn(n_test, 5, generator=g)
    y_test = true_risk_function(x_test)

    x_ood = torch.randn(n_ood, 5, generator=g)
    x_ood[:, 0] = x_ood[:, 0].abs() + 1.5
    x_ood[:, 1] = x_ood[:, 1].abs() + 1.5
    x_ood[:, 2] = -x_ood[:, 2].abs() - 1.5
    y_ood = true_risk_function(x_ood)

    return (x_train, y_train), (x_test, y_test), (x_ood, y_ood)


def train_model(model: nn.Module, x_train: torch.Tensor, y_train: torch.Tensor, epochs: int = 180, lr: float = 3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            preds = model(xb)
            loss = ((preds - yb.unsqueeze(1)) ** 2).mean()
            loss.backward()
            opt.step()


@torch.no_grad()
def evaluate_metrics(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    x_ood: torch.Tensor,
    y_ood: torch.Tensor,
    mono_signs: list[int],
    n_perturb: int = 10_000,
) -> dict[str, float]:
    model.eval()
    preds_test = model(x_test)
    mean_test = preds_test.mean(dim=1)
    test_rmse = torch.sqrt(((mean_test - y_test) ** 2).mean()).item()
    diversity = preds_test.std(dim=1).mean().item()

    preds_ood = model(x_ood).mean(dim=1)
    ood_rmse = torch.sqrt(((preds_ood - y_ood) ** 2).mean()).item()

    g = torch.Generator().manual_seed(999)
    x_rand = torch.randn(n_perturb, x_test.shape[1], generator=g) * 2.0
    base_y = model(x_rand).mean(dim=1)
    total_checks = 0
    total_violations = 0
    for idx, sign in enumerate(mono_signs):
        if sign == 0:
            continue
        x_p = x_rand.clone()
        delta = torch.rand(n_perturb, generator=g) * 1.5 + 0.05
        x_p[:, idx] += delta
        pert_y = model(x_p).mean(dim=1)
        if sign > 0:
            viol = (pert_y < base_y - 1e-6).sum().item()
        else:
            viol = (pert_y > base_y + 1e-6).sum().item()
        total_violations += viol
        total_checks += n_perturb
    pair_viol_pct = 100.0 * total_violations / total_checks

    with torch.enable_grad():
        x_grad = (torch.randn(2000, x_test.shape[1], generator=g) * 2.0).requires_grad_(True)
        y_sum = model(x_grad).mean(dim=1).sum()
        grads = torch.autograd.grad(y_sum, x_grad)[0]
        g_viol = 0
        g_checks = 0
        for idx, sign in enumerate(mono_signs):
            if sign == 0:
                continue
            if sign > 0:
                g_viol += (grads[:, idx] < -1e-6).sum().item()
            else:
                g_viol += (grads[:, idx] > 1e-6).sum().item()
            g_checks += x_grad.shape[0]
        grad_viol_pct = 100.0 * g_viol / g_checks

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "params": n_params,
        "test_rmse": test_rmse,
        "ood_rmse": ood_rmse,
        "pair_viol_pct": pair_viol_pct,
        "grad_viol_pct": grad_viol_pct,
        "diversity": diversity,
    }


def main():
    mono_signs = [+1, +1, -1, 0, 0]
    seeds = [42, 43, 44, 45, 46]
    names = [
        "TabM-mini (gốc)",
        "Naive Mono-TabM",
        "Monotonic-TabM (v1)",
        "Monotonic-TabM (v2 Dual)",
    ]
    results = {name: [] for name in names}

    for seed in seeds:
        (x_train, y_train), (x_test, y_test), (x_ood, y_ood) = make_dataset(seed=seed)
        builders = {
            "TabM-mini (gốc)": lambda: TabMMini(d_in=5, k=32, d_block=64, n_blocks=2),
            "Naive Mono-TabM": lambda: NaiveMonotonicTabMMini(mono_signs=mono_signs, k=32, d_block=64, n_blocks=2),
            "Monotonic-TabM (v1)": lambda: MonotonicTabMMini(
                mono_signs=mono_signs, x_train_ref=x_train, n_bins=8, k=32, d_block=64, n_blocks=2
            ),
            "Monotonic-TabM (v2 Dual)": lambda: DualStreamMonotonicTabM(
                mono_signs=mono_signs, x_train_ref=x_train, n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2
            ),
        }
        for name in names:
            torch.manual_seed(seed)
            model = builders[name]()
            train_model(model, x_train, y_train)
            m = evaluate_metrics(model, x_test, y_test, x_ood, y_ood, mono_signs)
            results[name].append(m)

    header = (
        f"{'Model (5-seed mean)':<26} | {'Params':>6} | {'Test RMSE':>13} | {'OOD RMSE':>13} | "
        f"{'Pair Viol%':>10} | {'Grad Viol%':>10} | {'Diversity':>9}"
    )
    print(header)
    print("-" * len(header))
    for name in names:
        rows = results[name]
        params = rows[0]["params"]
        t_mean, t_std = np.mean([r["test_rmse"] for r in rows]), np.std([r["test_rmse"] for r in rows])
        o_mean, o_std = np.mean([r["ood_rmse"] for r in rows]), np.std([r["ood_rmse"] for r in rows])
        pv = np.mean([r["pair_viol_pct"] for r in rows])
        gv = np.mean([r["grad_viol_pct"] for r in rows])
        div = np.mean([r["diversity"] for r in rows])
        print(
            f"{name:<26} | {params:>6d} | {t_mean:>6.4f}±{t_std:<6.4f} | {o_mean:>6.4f}±{o_std:<6.4f} | "
            f"{pv:>9.2f}% | {gv:>9.2f}% | {div:>9.4f}"
        )


if __name__ == "__main__":
    main()
