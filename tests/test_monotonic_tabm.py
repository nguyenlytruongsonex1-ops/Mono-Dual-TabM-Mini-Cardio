"""Unit tests for streamlined Monotonic-TabM models and 64/16/20 evaluation pipeline."""

from __future__ import annotations

import unittest

import numpy as np
import torch

import monotonic_tabm
import run_medical_benchmark as rmb
from monotonic_tabm import DualStreamMonotonicTabM, TabMMini
from run_baselines_benchmark import ConstrainedMonotonicMLP


class TestStreamlinedModels(unittest.TestCase):
    def test_deprecated_models_removed(self) -> None:
        for removed in ("NaiveMonotonicTabMMini", "MonotonicTabMMini", "MonotonePLE"):
            self.assertFalse(
                hasattr(monotonic_tabm, removed),
                f"{removed} should be removed from monotonic_tabm",
            )
        self.assertTrue(hasattr(monotonic_tabm, "TabMMini"))
        self.assertTrue(hasattr(monotonic_tabm, "DualStreamMonotonicTabM"))

    def test_shapes_and_gradients(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(32, 6)
        mono_signs = [+1, -1, +1, 0, 0, -1]

        models = [
            (TabMMini(d_in=6, k=8, d_block=16, n_blocks=2), (32, 8)),
            (
                DualStreamMonotonicTabM(
                    mono_signs=mono_signs, x_train_ref=x, n_bins=4, k=8, d_mono=12, d_free=8, n_blocks=2
                ),
                (32, 8),
            ),
            (ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=16, n_layers=2), (32, 1)),
        ]
        for model, expected_shape in models:
            out = model(x)
            self.assertEqual(tuple(out.shape), expected_shape)
            loss = out.mean()
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            self.assertGreater(len(grads), 0)
            for g in grads:
                self.assertTrue(torch.isfinite(g).all())

    def test_hard_monotonicity_zero_violations(self) -> None:
        torch.manual_seed(42)
        x_train = torch.randn(128, 6)
        y_train = (x_train[:, 0] - x_train[:, 1] + 0.5 * x_train[:, 2] > 0).float()
        x_test = torch.randn(64, 6)
        y_test_np = (x_test[:, 0] - x_test[:, 1] > 0).numpy().astype(np.int64)
        mono_signs = [+1, -1, +1, 0, 0, -1]

        models = [
            DualStreamMonotonicTabM(
                mono_signs=mono_signs, x_train_ref=x_train, n_bins=4, k=8, d_mono=12, d_free=8, n_blocks=2
            ),
            ConstrainedMonotonicMLP(mono_signs=mono_signs, d_hidden=16, n_layers=2),
        ]
        for model in models:
            # Train a few steps so weights move away from initialization
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
            loss_fn = torch.nn.BCEWithLogitsLoss()
            for _ in range(5):
                opt.zero_grad()
                logits = model(x_train)
                loss = loss_fn(logits, y_train.unsqueeze(1).expand_as(logits))
                loss.backward()
                opt.step()

            metrics = rmb.evaluate_classifier(model, x_test, y_test_np, mono_signs, n_perturb=500)
            self.assertEqual(metrics["pair_viol_pct"], 0.0)
            self.assertEqual(metrics["grad_viol_pct"], 0.0)

    def test_cmnn_paper_spec_abs_and_dropout(self) -> None:
        from run_baselines_benchmark import CMNNActivation, CMNNLinear

        act = CMNNActivation()
        # 3 units: [convex ReLU, concave -ReLU(-x), saturated clamp(-1, 1)]
        x = torch.tensor([[-2.0, -2.0, -2.0], [0.5, 0.5, 0.5], [2.0, 2.0, 2.0]])
        y = act(x)
        expected = torch.tensor([[0.0, -2.0, -1.0], [0.5, 0.0, 0.5], [2.0, 0.0, 1.0]])
        torch.testing.assert_close(y, expected)

        layer = CMNNLinear(in_features=4, out_features=3, n_mono_in=2)
        with torch.no_grad():
            layer.weight_mono.zero_()
            layer.weight_free.zero_()
            layer.bias.zero_()
        # |W| allows exact zero weight (unlike softplus)
        out = layer(torch.ones(2, 4))
        torch.testing.assert_close(out, torch.zeros(2, 3))

        model = ConstrainedMonotonicMLP(mono_signs=[+1, -1, 0, 0], d_hidden=12, n_layers=2, dropout=0.1)
        has_dropout = any(isinstance(m, torch.nn.Dropout) for m in model.modules())
        self.assertTrue(has_dropout)

    def test_dual_stream_ablation_variants(self) -> None:
        torch.manual_seed(7)
        x_tr = torch.randn(64, 6)
        x_te = torch.randn(32, 6)
        y_te_np = (x_te[:, 0] - x_te[:, 1] > 0).numpy().astype(np.int64)
        mono_signs = [+1, -1, +1, 0, 0, -1]

        variants = [
            dict(use_ple=False),
            dict(diversity_sigma=0.0),
            dict(use_mixed_act=False),
            dict(use_conditioning=False),
        ]
        for kwargs in variants:
            model = DualStreamMonotonicTabM(
                mono_signs=mono_signs,
                x_train_ref=x_tr,
                n_bins=4,
                k=8,
                d_mono=12,
                d_free=8,
                n_blocks=2,
                **kwargs,
            )
            out = model(x_te)
            self.assertEqual(tuple(out.shape), (32, 8))
            out.mean().backward()
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            self.assertGreater(len(grads), 0)
            for g in grads:
                self.assertTrue(torch.isfinite(g).all())
            m = rmb.evaluate_classifier(model, x_te, y_te_np, mono_signs, n_perturb=300)
            self.assertEqual(m["pair_viol_pct"], 0.0, f"Failed pair monotonicity for {kwargs}")
            self.assertEqual(m["grad_viol_pct"], 0.0, f"Failed grad monotonicity for {kwargs}")

    def test_single_stream_mono_tabm_zero_violations(self) -> None:
        from run_ablation import SingleStreamMonotonicTabM

        torch.manual_seed(11)
        x_tr = torch.randn(64, 6)
        x_te = torch.randn(32, 6)
        y_te_np = (x_te[:, 0] - x_te[:, 1] > 0).numpy().astype(np.int64)
        mono_signs = [+1, -1, +1, 0, 0, -1]

        model = SingleStreamMonotonicTabM(
            mono_signs=mono_signs, x_train_ref=x_tr, n_bins=4, k=8, d_block=20, n_blocks=2, dropout=0.1
        )
        out = model(x_te)
        self.assertEqual(tuple(out.shape), (32, 8))
        out.mean().backward()
        m = rmb.evaluate_classifier(model, x_te, y_te_np, mono_signs, n_perturb=300)
        self.assertEqual(m["pair_viol_pct"], 0.0)
        self.assertEqual(m["grad_viol_pct"], 0.0)

    def test_evaluate_classifier_matches_sklearn_ap_with_ties(self) -> None:
        from sklearn.metrics import average_precision_score

        class ConstantModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[:, :2] * 0.0

        x_te = torch.randn(20, 4)
        y_te_np = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0] * 2, dtype=np.int64)
        m = rmb.evaluate_classifier(ConstantModel(), x_te, y_te_np, [+1, 0, 0, 0], n_perturb=50)
        expected_ap = float(average_precision_score(y_te_np, np.full(20, 0.5)))
        self.assertAlmostEqual(m["pr_auc"], expected_ap, places=6)


class TestSplitAndEarlyStopping(unittest.TestCase):
    def test_stratified_64_16_20_split_and_no_leakage(self) -> None:
        rng = np.random.default_rng(7)
        n = 500
        # Unique IDs in col 0 to verify zero overlap
        X = np.column_stack([np.arange(n, dtype=np.float64), rng.normal(size=(n, 3))])
        y = np.array([1] * 150 + [0] * 350, dtype=np.int64)

        X_tr, y_tr, X_val, y_val, X_te, y_te = rmb.stratified_train_val_test_split(X, y, seed=42)
        self.assertEqual(len(y_tr) + len(y_val) + len(y_te), n)
        self.assertAlmostEqual(len(y_te) / n, 0.20, delta=0.01)
        self.assertAlmostEqual(len(y_val) / n, 0.16, delta=0.01)
        self.assertAlmostEqual(len(y_tr) / n, 0.64, delta=0.01)

        # Zero overlap across train / val / test
        ids_tr = set(X_tr[:, 0].tolist())
        ids_val = set(X_val[:, 0].tolist())
        ids_te = set(X_te[:, 0].tolist())
        self.assertTrue(ids_tr.isdisjoint(ids_val))
        self.assertTrue(ids_tr.isdisjoint(ids_te))
        self.assertTrue(ids_val.isdisjoint(ids_te))

        # Test split must match original 80/20 stratified_split with same seed
        _, _, X_te_orig, y_te_orig = rmb.stratified_split(X, y, test_ratio=0.2, seed=42)
        np.testing.assert_array_equal(X_te, X_te_orig)
        np.testing.assert_array_equal(y_te, y_te_orig)

        # Preprocessing fits ONLY on train (perturbing val/test must not alter X_tr_t)
        X_tr_a, X_val_a, X_te_a = rmb.preprocess_split_3way(X_tr, X_val, X_te)
        X_tr_b, _, _ = rmb.preprocess_split_3way(X_tr, X_val * 100.0 + 50.0, X_te * -100.0)
        torch.testing.assert_close(X_tr_a, X_tr_b)
        self.assertEqual(X_val_a.shape, X_val.shape)
        self.assertEqual(X_te_a.shape, X_te.shape)

    def test_early_stopping_stops_and_restores_best(self) -> None:
        torch.manual_seed(123)
        # Noisy small dataset that overfits quickly
        x_tr = torch.randn(40, 8)
        y_tr = torch.randint(0, 2, (40,)).float()
        x_val = torch.randn(40, 8)
        y_val = torch.randint(0, 2, (40,)).float()

        model = TabMMini(d_in=8, k=4, d_block=32, n_blocks=2)
        info = rmb.train_classifier(
            model,
            x_tr,
            y_tr,
            epochs=200,
            batch_size=16,
            lr=1e-2,
            x_val=x_val,
            y_val=y_val,
            patience=10,
        )
        self.assertIsInstance(info, dict)
        self.assertLess(info["stopped_epoch"], 200)
        # Verify returned model matches the best validation loss
        model.eval()
        with torch.no_grad():
            logits = model(x_val)
            probs = torch.sigmoid(logits).mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
            restored_val_loss = torch.nn.functional.binary_cross_entropy(probs, y_val).item()
        self.assertAlmostEqual(restored_val_loss, info["best_val_loss"], places=5)


if __name__ == "__main__":
    unittest.main()
