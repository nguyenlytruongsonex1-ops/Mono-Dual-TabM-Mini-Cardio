"""Prototype implementation of Monotonic-TabM (v1 & v2 Dual-Stream, built on TabM-mini).

Compares four lightweight tabular architectures:
1. TabMMini: Standard TabM-mini (unconstrained).
2. NaiveMonotonicTabMMini: Hard monotonicity via softplus weights + ReLU + uniform positive init.
3. MonotonicTabMMini (v1): MonotonePLE + Split Positive/Free ScaleEnsemble
   with Log-Normal diversity init + MixedMonotoneActivation + Partial-Monotone MLP.
4. DualStreamMonotonicTabM (v2): Dual-stream h_mono / h_free with one-way h_free -> h_mono
   conditioning + BoundedMonotonePLE (clipped bins + linear residual) + Dual LinearEnsemble head.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def inv_softplus(y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Numerically stable inverse of softplus: log(exp(y) - 1)."""
    y = y.clamp(min=eps)
    return y + torch.log(-torch.expm1(-y))


class MonotonePLE(nn.Module):
    """Piecewise-Linear Embeddings that strictly preserve non-decreasing monotonicity."""

    def __init__(self, bin_edges: torch.Tensor):
        super().__init__()
        widths = (bin_edges[:, 1:] - bin_edges[:, :-1]).clamp(min=1e-6)
        self.register_buffer("left_edges", bin_edges[:, :-1])
        self.register_buffer("widths", widths)
        self.n_features, self.n_bins = widths.shape

    @staticmethod
    def from_data(x: torch.Tensor, n_bins: int = 8) -> "MonotonePLE":
        quantiles = torch.linspace(0.0, 1.0, n_bins + 1, device=x.device, dtype=x.dtype)
        edges = torch.quantile(x, quantiles, dim=0).T
        for j in range(1, edges.shape[1]):
            edges[:, j] = torch.maximum(edges[:, j], edges[:, j - 1] + 1e-4)
        return MonotonePLE(edges)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.unsqueeze(-1) - self.left_edges) / self.widths
        if self.n_bins == 1:
            return z.reshape(x.shape[0], -1)
        first = z[:, :, :1].clamp(max=1.0)
        last = z[:, :, -1:].clamp(min=0.0)
        if self.n_bins == 2:
            out = torch.cat([first, last], dim=-1)
        else:
            mid = z[:, :, 1:-1].clamp(0.0, 1.0)
            out = torch.cat([first, mid, last], dim=-1)
        return out.reshape(x.shape[0], -1)


class BoundedMonotonePLE(nn.Module):
    """Clipped [0, 1] Piecewise-Linear Embeddings + raw linear residual.

    Every coordinate is strictly non-decreasing (derivative >= 0 everywhere).
    Clipped bins naturally capture saturating S-curves in OOD tails, while the
    concatenated raw coordinate allows linear extrapolation when needed.
    """

    def __init__(self, bin_edges: torch.Tensor):
        super().__init__()
        widths = (bin_edges[:, 1:] - bin_edges[:, :-1]).clamp(min=1e-6)
        self.register_buffer("left_edges", bin_edges[:, :-1])
        self.register_buffer("widths", widths)
        self.n_features, self.n_bins = widths.shape

    @staticmethod
    def from_data(x: torch.Tensor, n_bins: int = 8) -> "BoundedMonotonePLE":
        quantiles = torch.linspace(0.0, 1.0, n_bins + 1, device=x.device, dtype=x.dtype)
        edges = torch.quantile(x, quantiles, dim=0).T
        for j in range(1, edges.shape[1]):
            edges[:, j] = torch.maximum(edges[:, j], edges[:, j - 1] + 1e-4)
        return BoundedMonotonePLE(edges)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = ((x.unsqueeze(-1) - self.left_edges) / self.widths).clamp(0.0, 1.0)
        return torch.cat([z.reshape(x.shape[0], -1), x], dim=-1)


class MixedMonotoneActivation(nn.Module):
    """Monotone non-decreasing activation combining convex, concave, and S-shaped units."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        c1 = d // 3
        c2 = (2 * d) // 3
        a = F.relu(x[..., :c1])
        b = -F.relu(-x[..., c1:c2])
        c = torch.tanh(x[..., c2:])
        return torch.cat([a, b, c], dim=-1)


class PartialMonotoneLinear(nn.Module):
    """Linear layer where the first `n_mono_in` input columns are constrained >= 0."""

    def __init__(self, in_features: int, out_features: int, n_mono_in: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_mono_in = n_mono_in
        self.n_free_in = in_features - n_mono_in

        bound = 1.0 / math.sqrt(max(in_features, 1))
        if self.n_mono_in > 0:
            init_pos = torch.empty(out_features, self.n_mono_in).uniform_(0.05 * bound, bound)
            self.weight_mono_raw = nn.Parameter(inv_softplus(init_pos))
        else:
            self.weight_mono_raw = None

        if self.n_free_in > 0:
            self.weight_free = nn.Parameter(
                torch.empty(out_features, self.n_free_in).uniform_(-bound, bound)
            )
        else:
            self.weight_free = None

        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bias
        if self.weight_mono_raw is not None:
            w_mono = F.softplus(self.weight_mono_raw)
            out = out + F.linear(x[..., : self.n_mono_in], w_mono)
        if self.weight_free is not None:
            out = out + F.linear(x[..., self.n_mono_in :], self.weight_free)
        return out


class LinearEnsembleHead(nn.Module):
    """Per-member output head (k independent linear projections)."""

    def __init__(self, k: int, in_features: int, out_features: int = 1, positive: bool = False):
        super().__init__()
        self.positive = positive
        bound = 1.0 / math.sqrt(max(in_features, 1))
        if positive:
            init_pos = torch.empty(k, in_features, out_features).uniform_(0.05 * bound, bound)
            self.weight_raw = nn.Parameter(inv_softplus(init_pos))
        else:
            self.weight_raw = nn.Parameter(
                torch.empty(k, in_features, out_features).uniform_(-bound, bound)
            )
        self.bias = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softplus(self.weight_raw) if self.positive else self.weight_raw
        return torch.einsum("bkd,kdo->bko", x, w) + self.bias


class TabMMini(nn.Module):
    """Standard TabM-mini baseline (unconstrained)."""

    def __init__(
        self,
        d_in: int,
        k: int = 32,
        d_block: int = 64,
        n_blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k = k
        signs = torch.randint(0, 2, (k, d_in)).float() * 2.0 - 1.0
        self.r = nn.Parameter(signs)

        layers: list[nn.Module] = []
        in_dim = d_in
        for _ in range(n_blocks):
            layers.extend([nn.Linear(in_dim, d_block), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = d_block
        self.backbone = nn.Sequential(*layers)
        self.head = LinearEnsembleHead(k, d_block, 1, positive=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(1) * self.r.unsqueeze(0)
        h = self.backbone(h)
        return self.head(h).squeeze(-1)


class NaiveMonotonicTabMMini(nn.Module):
    """Naive hard-monotonic TabM-mini (softplus weights + ReLU + constant positive r_k init)."""

    def __init__(
        self,
        mono_signs: Sequence[int],
        k: int = 32,
        d_block: int = 64,
        n_blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k = k
        mono_idx = [i for i, s in enumerate(mono_signs) if s != 0]
        free_idx = [i for i, s in enumerate(mono_signs) if s == 0]
        flip = [float(mono_signs[i]) for i in mono_idx]

        self.register_buffer("mono_idx", torch.tensor(mono_idx, dtype=torch.long))
        self.register_buffer("free_idx", torch.tensor(free_idx, dtype=torch.long))
        self.register_buffer("mono_flip", torch.tensor(flip, dtype=torch.float32))

        n_mono = len(mono_idx)
        n_free = len(free_idx)
        d_in = n_mono + n_free

        self.r_mono_raw = nn.Parameter(inv_softplus(torch.ones(k, n_mono)))
        self.r_free = (
            nn.Parameter(torch.randint(0, 2, (k, n_free)).float() * 2.0 - 1.0)
            if n_free > 0
            else None
        )

        layers: list[nn.Module] = []
        layers.extend([PartialMonotoneLinear(d_in, d_block, n_mono_in=n_mono), nn.ReLU(), nn.Dropout(dropout)])
        for _ in range(n_blocks - 1):
            layers.extend([PartialMonotoneLinear(d_block, d_block, n_mono_in=d_block), nn.ReLU(), nn.Dropout(dropout)])
        self.backbone = nn.Sequential(*layers)
        self.head = LinearEnsembleHead(k, d_block, 1, positive=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mono = x[:, self.mono_idx] * self.mono_flip
        h_mono = x_mono.unsqueeze(1) * F.softplus(self.r_mono_raw).unsqueeze(0)
        if self.r_free is not None:
            x_free = x[:, self.free_idx]
            h_free = x_free.unsqueeze(1) * self.r_free.unsqueeze(0)
            h = torch.cat([h_mono, h_free], dim=-1)
        else:
            h = h_mono
        h = self.backbone(h)
        return self.head(h).squeeze(-1)


class MonotonicTabMMini(nn.Module):
    """Monotonic-TabM v1 (single mixed stream)."""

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
        self.mono_ple = MonotonePLE.from_data(x_mono_ref, n_bins=n_bins)
        n_mono_emb = len(mono_idx) * n_bins
        n_free = len(free_idx)
        d_in = n_mono_emb + n_free

        raw_scales = torch.exp(torch.randn(k, n_mono_emb) * diversity_sigma)
        raw_scales = raw_scales / raw_scales.mean(dim=-1, keepdim=True)
        self.r_mono_raw = nn.Parameter(inv_softplus(raw_scales))

        self.r_free = (
            nn.Parameter(torch.randint(0, 2, (k, n_free)).float() * 2.0 - 1.0)
            if n_free > 0
            else None
        )

        layers: list[nn.Module] = []
        layers.extend(
            [
                PartialMonotoneLinear(d_in, d_block, n_mono_in=n_mono_emb),
                MixedMonotoneActivation(),
                nn.Dropout(dropout),
            ]
        )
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
        emb_mono = self.mono_ple(x_mono)
        h_mono = emb_mono.unsqueeze(1) * F.softplus(self.r_mono_raw).unsqueeze(0)
        if self.r_free is not None:
            x_free = x[:, self.free_idx]
            h_free = x_free.unsqueeze(1) * self.r_free.unsqueeze(0)
            h = torch.cat([h_mono, h_free], dim=-1)
        else:
            h = h_mono
        h = self.backbone(h)
        return self.head(h).squeeze(-1)


class DualStreamMonotonicTabM(nn.Module):
    """Monotonic-TabM v2: Dual-stream architecture separating h_mono and h_free.

    - Free stream (h_free) depends ONLY on x_free with unconstrained weights and ReLU,
      preserving full non-monotonic expressivity (e.g., U-shaped / periodic patterns).
    - Monotone stream (h_mono) uses BoundedMonotonePLE + Log-Normal positive r_k^(mono),
      positive mono->mono weights, MixedMonotoneActivation, and ONE-WAY unconstrained
      conditioning from h_free -> h_mono (rich free-monotone interaction with
      mathematically guaranteed 0% violation since d(h_free)/d(x_mono) == 0).
    - Dual output head: positive weights on h_mono + unconstrained weights on h_free.
    """

    def __init__(
        self,
        mono_signs: Sequence[int],
        x_train_ref: torch.Tensor,
        n_bins: int = 8,
        k: int = 32,
        d_mono: int = 40,
        d_free: int = 24,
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
        self.has_free = n_free_in > 0

        raw_scales = torch.exp(torch.randn(k, n_mono_in) * diversity_sigma)
        raw_scales = raw_scales / raw_scales.mean(dim=-1, keepdim=True)
        self.r_mono_raw = nn.Parameter(inv_softplus(raw_scales))

        if self.has_free:
            self.r_free = nn.Parameter(
                torch.randint(0, 2, (k, n_free_in)).float() * 2.0 - 1.0
            )
        else:
            self.r_free = None

        self.mono_layers = nn.ModuleList()
        self.free_layers = nn.ModuleList()
        self.mono_act = MixedMonotoneActivation()
        self.free_act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        in_m = n_mono_in
        in_f = n_free_in
        for _ in range(n_blocks):
            if self.has_free:
                self.free_layers.append(nn.Linear(in_f, d_free))
                self.mono_layers.append(
                    PartialMonotoneLinear(in_m + in_f, d_mono, n_mono_in=in_m)
                )
                in_f = d_free
            else:
                self.mono_layers.append(
                    PartialMonotoneLinear(in_m, d_mono, n_mono_in=in_m)
                )
            in_m = d_mono

        self.head_mono = LinearEnsembleHead(k, d_mono, 1, positive=True)
        self.head_free = (
            LinearEnsembleHead(k, d_free, 1, positive=False) if self.has_free else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mono = x[:, self.mono_idx] * self.mono_flip
        h_m = self.mono_ple(x_mono).unsqueeze(1) * F.softplus(self.r_mono_raw).unsqueeze(0)

        if self.has_free:
            h_f = x[:, self.free_idx].unsqueeze(1) * self.r_free.unsqueeze(0)
            for m_layer, f_layer in zip(self.mono_layers, self.free_layers):
                h_m_next = self.drop(self.mono_act(m_layer(torch.cat([h_m, h_f], dim=-1))))
                h_f_next = self.drop(self.free_act(f_layer(h_f)))
                h_m, h_f = h_m_next, h_f_next
            out = self.head_mono(h_m) + self.head_free(h_f)
        else:
            for m_layer in self.mono_layers:
                h_m = self.drop(self.mono_act(m_layer(h_m)))
            out = self.head_mono(h_m)
        return out.squeeze(-1)
