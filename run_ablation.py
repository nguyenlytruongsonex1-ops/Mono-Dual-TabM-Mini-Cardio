"""Ablation & Architectural Progression Study for Monotonic-TabM
on UCI Heart Disease Cleveland (5-seed) and Framingham Heart Study (5-seed).

Compares under the exact 64/16/20 + early stopping protocol (sklearn AP/ROC):
  0. Full v2 Dual                       (all 4 components enabled)
  1. Single-Stream Mono-TabM            (same PLE/LogNormal/MixedAct, single stream d_block=d_m+d_f)
  2. w/o BoundedMonotonePLE             (use_ple=False)
  3. w/o Log-Normal Init                (diversity_sigma=0.0)
  4. w/o MixedMonotoneAct               (use_mixed_act=False -> ReLU)
  5. w/o Conditioning (h_f->h_m)        (use_conditioning=False)
  6. w/o Conditioning (param-matched)   (use_conditioning=False, widened d_mono to match Full params)
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from monotonic_tabm import (
    BoundedMonotonePLE,
    DualStreamMonotonicTabM,
    LinearEnsembleHead,
    MixedMonotoneActivation,
    PartialMonotoneLinear,
    inv_softplus,
)
from run_baselines_benchmark import load_cleveland
from run_medical_benchmark import (
    evaluate_classifier,
    load_framingham,
    preprocess_split_3way,
    stratified_train_val_test_split,
    train_classifier,
)


class SingleStreamMonotonicTabM(nn.Module):
    """Single-stream Monotonic TabM-mini control for isolating the Dual-Stream benefit.

    Uses the exact same BoundedMonotonePLE, Log-Normal positive r_mono, binary r_free,
    MixedMonotoneActivation, and PartialMonotoneLinear as DualStreamMonotonicTabM,
    but mixes monotone and free features into a single shared backbone stream.
    """

    def __init__(
        self,
        mono_signs: Sequence[int],
        x_train_ref: torch.Tensor,
        n_bins: int = 8,
        k: int = 32,
        d_block: int = 64,
        n_blocks: int = 2,
        dropout: float = 0.1,
        diversity_sigma: float = 0.65,
    ):
        super().__init__()
        self.k = k
        mono_idx = [i for i, s in enumerate(mono_signs) if s != 0]
        free_idx = [i for i, s in enumerate(mono_signs) if s == 0]
        flip = [float(mono_signs[i]) for i in mono_idx]

        self.register_buffer("mono_idx", torch.tensor(mono_idx, dtype=torch.long))
        self.register_buffer("free_idx", torch.tensor(free_idx, dtype=torch.long))
        self.register_buffer("mono_flip", torch.tensor(flip, dtype=torch.float32))

        x_mono_ref = x_train_ref[:, self.mono_idx] * self.mono_flip
        self.mono_ple = BoundedMonotonePLE.from_data(x_mono_ref, n_bins=n_bins)
        n_mono_in = len(mono_idx) * (n_bins + 1)
        n_free_in = len(free_idx)
        d_in = n_mono_in + n_free_in

        raw_scales = torch.exp(torch.randn(k, n_mono_in) * diversity_sigma)
        raw_scales = raw_scales / raw_scales.mean(dim=-1, keepdim=True)
        self.r_mono_raw = nn.Parameter(inv_softplus(raw_scales))
        self.r_free = (
            nn.Parameter(torch.randint(0, 2, (k, n_free_in)).float() * 2.0 - 1.0)
            if n_free_in > 0
            else None
        )

        layers: list[nn.Module] = [
            PartialMonotoneLinear(d_in, d_block, n_mono_in=n_mono_in),
            MixedMonotoneActivation(),
            nn.Dropout(dropout),
        ]
        for _ in range(n_blocks - 1):
            layers.extend(
                [
                    PartialMonotoneLinear(d_block, d_block, n_mono_in=d_block),
                    MixedMonotoneActivation(),
                    nn.Dropout(dropout),
                ]
            )
        self.backbone = nn.Sequential(*layers)
        self.head = LinearEnsembleHead(k, d_block, 1, positive=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mono = x[:, self.mono_idx] * self.mono_flip
        h_mono = self.mono_ple(x_mono).unsqueeze(1) * F.softplus(self.r_mono_raw).unsqueeze(0)
        if self.r_free is not None:
            h_free = x[:, self.free_idx].unsqueeze(1) * self.r_free.unsqueeze(0)
            h = torch.cat([h_mono, h_free], dim=-1)
        else:
            h = h_mono
        h = self.backbone(h)
        return self.head(h).squeeze(-1)


def run_ablation_dataset(
    title: str,
    X: np.ndarray,
    y: np.ndarray,
    mono_signs: list[int],
    seeds: list[int],
    batch_size: int,
    base_cfg: dict,
    param_matched_d_mono: int,
    weight_decay: float,
    max_epochs: int = 200,
    patience: int = 15,
) -> None:
    d_block_single = base_cfg["d_mono"] + base_cfg["d_free"]

    def make_variants(x_ref: torch.Tensor) -> list[tuple[str, nn.Module]]:
        def dual(**overrides) -> nn.Module:
            cfg = dict(base_cfg)
            cfg.update(overrides)
            return DualStreamMonotonicTabM(mono_signs=mono_signs, x_train_ref=x_ref, **cfg)

        single = SingleStreamMonotonicTabM(
            mono_signs=mono_signs,
            x_train_ref=x_ref,
            n_bins=base_cfg["n_bins"],
            k=base_cfg["k"],
            d_block=d_block_single,
            n_blocks=base_cfg["n_blocks"],
            dropout=base_cfg["dropout"],
        )
        return [
            ("Full v2 Dual", dual()),
            ("Single-Stream Mono-TabM", single),
            ("w/o BoundedMonotonePLE", dual(use_ple=False)),
            ("w/o Log-Normal Init", dual(diversity_sigma=0.0)),
            ("w/o MixedMonotoneAct", dual(use_mixed_act=False)),
            ("w/o Conditioning (h_f->h_m)", dual(use_conditioning=False)),
            (
                "w/o Cond. (param-matched)",
                dual(use_conditioning=False, d_mono=param_matched_d_mono),
            ),
        ]

    names = [
        "Full v2 Dual",
        "Single-Stream Mono-TabM",
        "w/o BoundedMonotonePLE",
        "w/o Log-Normal Init",
        "w/o MixedMonotoneAct",
        "w/o Conditioning (h_f->h_m)",
        "w/o Cond. (param-matched)",
    ]
    results: dict[str, list[dict[str, float]]] = {name: [] for name in names}

    pos_rate = 100.0 * y.mean()
    n_mono = sum(1 for s in mono_signs if s != 0)
    print(
        f"\n=== Ablation: {title} | N={len(y):,}, Features={X.shape[1]} "
        f"(Mono={n_mono}, Free={X.shape[1]-n_mono}), Pos={pos_rate:.1f}% | "
        f"Split=64/16/20, max_epochs={max_epochs}, patience={patience} ==="
    )

    for seed in seeds:
        X_tr_np, y_tr_np, X_val_np, y_val_np, X_te_np, y_te_np = stratified_train_val_test_split(
            X, y, test_ratio=0.2, val_ratio_of_train=0.2, seed=seed
        )
        X_tr, X_val, X_te = preprocess_split_3way(X_tr_np, X_val_np, X_te_np)
        y_tr = torch.tensor(y_tr_np, dtype=torch.float32)
        y_val = torch.tensor(y_val_np, dtype=torch.float32)

        for name in names:
            torch.manual_seed(seed)
            model = dict(make_variants(X_tr))[name]
            train_info = train_classifier(
                model,
                X_tr,
                y_tr,
                epochs=max_epochs,
                batch_size=batch_size,
                weight_decay=weight_decay,
                x_val=X_val,
                y_val=y_val,
                patience=patience,
            )
            m = evaluate_classifier(model, X_te, y_te_np, mono_signs)
            m["stopped_epoch"] = train_info["stopped_epoch"]
            results[name].append(m)

    base_auc = float(np.mean([r["roc_auc"] for r in results["Full v2 Dual"]]))
    header = (
        f"{'Variant':<28} | {'Params':>6} | {'StopEp':>6} | {'ROC-AUC':>13} | {'ΔAUC':>7} | "
        f"{'PR-AUC':>13} | {'Brier':>13} | {'Pair%':>6} | {'Grad%':>6} | {'Div':>6}"
    )
    print(header)
    print("-" * len(header))
    for name in names:
        rows = results[name]
        p = int(rows[0]["params"])
        ep_m = float(np.mean([r["stopped_epoch"] for r in rows]))
        auc_m, auc_s = float(np.mean([r["roc_auc"] for r in rows])), float(np.std([r["roc_auc"] for r in rows]))
        delta = auc_m - base_auc
        delta_str = "   base" if name == "Full v2 Dual" else f"{delta:+7.4f}"
        pr_m, pr_s = float(np.mean([r["pr_auc"] for r in rows])), float(np.std([r["pr_auc"] for r in rows]))
        br_m, br_s = float(np.mean([r["brier"] for r in rows])), float(np.std([r["brier"] for r in rows]))
        pv = float(np.mean([r["pair_viol_pct"] for r in rows]))
        gv = float(np.mean([r["grad_viol_pct"] for r in rows]))
        dv = float(np.mean([r["diversity"] for r in rows]))
        print(
            f"{name:<28} | {p:>6d} | {ep_m:>6.1f} | {auc_m:>6.4f}±{auc_s:<6.4f} | {delta_str} | "
            f"{pr_m:>6.4f}±{pr_s:<6.4f} | {br_m:>6.4f}±{br_s:<6.4f} | {pv:>5.2f}% | {gv:>5.2f}% | {dv:>6.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation study for DualStreamMonotonicTabM.")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed fast smoke test.")
    args = parser.parse_args()

    seeds = [42] if args.smoke else [42, 43, 44, 45, 46]
    max_epochs = 5 if args.smoke else 200
    patience = 3 if args.smoke else 15

    X_cl, y_cl, _, signs_cl = load_cleveland()
    run_ablation_dataset(
        "UCI Heart Disease Cleveland (5-seed)" if not args.smoke else "UCI Heart Disease Cleveland (smoke)",
        X_cl,
        y_cl,
        signs_cl,
        seeds=seeds,
        batch_size=32,
        base_cfg=dict(n_bins=3, k=16, d_mono=16, d_free=16, n_blocks=2, dropout=0.2),
        param_matched_d_mono=19,
        weight_decay=1e-3,
        max_epochs=max_epochs,
        patience=patience,
    )

    X_f, y_f, _, signs_f = load_framingham()
    run_ablation_dataset(
        "Framingham Heart Study (5-seed)" if not args.smoke else "Framingham Heart Study (smoke)",
        X_f,
        y_f,
        signs_f,
        seeds=seeds,
        batch_size=128,
        base_cfg=dict(n_bins=8, k=32, d_mono=40, d_free=24, n_blocks=2, dropout=0.1),
        param_matched_d_mono=44,
        weight_decay=1e-4,
        max_epochs=max_epochs,
        patience=patience,
    )


if __name__ == "__main__":
    main()
