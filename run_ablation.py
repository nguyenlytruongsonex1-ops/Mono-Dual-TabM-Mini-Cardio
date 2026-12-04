"""Leave-One-Out Ablation Study for DualStreamMonotonicTabM (v2 Dual)
on UCI Heart Disease Cleveland (5-seed) and Framingham Heart Study (5-seed).

Evaluates 5 variants under the exact 64/16/20 + early stopping protocol:
  0. Full v2 Dual (all 4 components enabled)
  1. w/o BoundedMonotonePLE   (use_ple=False)
  2. w/o Log-Normal Init      (diversity_sigma=0.0)
  3. w/o MixedMonotoneAct     (use_mixed_act=False -> ReLU)
  4. w/o Conditioning h_f->h_m (use_conditioning=False)
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from monotonic_tabm import DualStreamMonotonicTabM
from run_baselines_benchmark import load_cleveland
from run_medical_benchmark import (
    evaluate_classifier,
    load_framingham,
    preprocess_split_3way,
    stratified_train_val_test_split,
    train_classifier,
)


def run_ablation_dataset(
    title: str,
    X: np.ndarray,
    y: np.ndarray,
    mono_signs: list[int],
    seeds: list[int],
    batch_size: int,
    base_cfg: dict,
    weight_decay: float,
    max_epochs: int = 200,
    patience: int = 15,
) -> None:
    variants: list[tuple[str, dict]] = [
        ("Full v2 Dual", {}),
        ("w/o BoundedMonotonePLE", {"use_ple": False}),
        ("w/o Log-Normal Init", {"diversity_sigma": 0.0}),
        ("w/o MixedMonotoneAct", {"use_mixed_act": False}),
        ("w/o Conditioning (h_f->h_m)", {"use_conditioning": False}),
    ]
    results: dict[str, list[dict[str, float]]] = {name: [] for name, _ in variants}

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

        for name, overrides in variants:
            cfg = dict(base_cfg)
            cfg.update(overrides)
            torch.manual_seed(seed)
            model = DualStreamMonotonicTabM(mono_signs=mono_signs, x_train_ref=X_tr, **cfg)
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
    for name, _ in variants:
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
        weight_decay=1e-4,
        max_epochs=max_epochs,
        patience=patience,
    )


if __name__ == "__main__":
    main()
