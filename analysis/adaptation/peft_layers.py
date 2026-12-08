"""LoRA and DoRA adapters for nn.Linear, including fused-QKV projections.

LoRA (Hu et al., ICLR 2022): y = x W0^T + b + (alpha/r) * dropout(x) A^T B^T,
A ~ Kaiming-uniform, B = 0 so the adapted model starts identical to the base.

DoRA (Liu et al., ICML 2024): W' = m * (W0 + (alpha/r) B A) / ||W0 + (alpha/r) B A||,
with the norm taken per output row (the convention of the reference `peft`
implementation for an nn.Linear weight of shape [out, in]); m is initialised to
||W0|| so the adapted model starts identical to the base. As in the paper (Sec. 4.3)
and `peft`, the norm is detached from the graph to save memory.

Fused QKV (timm `attn.qkv`, output = [q | k | v]): each selected slice gets its own
(A, B) pair, so adapting "q,v" leaves the k slice exactly equal to the base. For DoRA
on a fused layer, only rows of adapted slices receive a trainable magnitude; rows of
non-adapted slices keep W0 unchanged.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# Row-norm floor: some pretrained rows are exactly zero (CONCH has 247 all-zero mlp.fc1
# rows), which would give 0/0 in the DoRA rescaling. m = 0 on those rows, so they stay 0;
# nonzero rows are unaffected.
NORM_EPS = 1e-6


class _LowRank(nn.Module):
    def __init__(self, in_features: int, out_features: int, r: int):
        super().__init__()
        self.A = nn.Parameter(torch.empty(r, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta(self) -> torch.Tensor:  # [out, in]
        return self.B @ self.A


class AdaptedLinear(nn.Module):
    """Wraps a frozen nn.Linear with LoRA or DoRA on selected output slices.

    slices: list of (start, stop) output-row ranges to adapt; None = whole layer.
    """

    def __init__(self, base: nn.Linear, method: str, r: int, alpha: float, dropout: float,
                 slices: Sequence[tuple[int, int]] | None = None):
        super().__init__()
        assert method in ("lora", "dora"), method
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.method, self.r, self.scaling = method, int(r), float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        out_f, in_f = base.out_features, base.in_features
        self.slices = sorted(tuple(s) for s in (slices or [(0, out_f)]))
        assert all(s1[1] <= s2[0] for s1, s2 in zip(self.slices, self.slices[1:])), "overlapping slices"
        self.adapters = nn.ModuleList(_LowRank(in_f, b - a, r) for a, b in self.slices)
        if method == "dora":
            with torch.no_grad():
                w = base.weight.detach().float()
                self.magnitudes = nn.ParameterList(
                    nn.Parameter(w[a:b].norm(p=2, dim=1).to(base.weight.dtype)) for a, b in self.slices
                )

    def _full_delta(self) -> torch.Tensor:
        w = self.base.weight
        delta = torch.zeros_like(w)
        for (a, b), ad in zip(self.slices, self.adapters):
            delta[a:b] = ad.delta().to(w.dtype) * self.scaling
        return delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.method == "lora":
            out = self.base(x)
            xd = self.dropout(x)
            parts = []
            for (a, b), ad in zip(self.slices, self.adapters):
                parts.append(((a, b), F.linear(F.linear(xd, ad.A.to(xd.dtype)), ad.B.to(xd.dtype)) * self.scaling))
            if len(self.slices) == 1 and self.slices[0] == (0, self.base.out_features):
                return out + parts[0][1]
            pad = torch.zeros_like(out)
            for (a, b), v in parts:
                pad[..., a:b] = v
            return out + pad
        # DoRA, activation form of the reference `peft` implementation: the frozen path
        # sees the undropped input, the low-rank path the dropped input, and both are
        # rescaled by m / ||W0 + s·BA|| (norm detached), with the bias added back after.
        w0, bias = self.base.weight, self.base.bias
        out = self.base(x)
        xd = self.dropout(x)
        pieces, cursor = [], 0
        for (a, b), ad, m in zip(self.slices, self.adapters, self.magnitudes):
            if a > cursor:
                pieces.append(out[..., cursor:a])
            v = w0[a:b] + ad.delta().to(w0.dtype) * self.scaling
            scale = m.to(out.dtype) / v.norm(p=2, dim=1).detach().clamp_min(NORM_EPS).to(out.dtype)
            base_rows = out[..., a:b] - (bias[a:b] if bias is not None else 0)
            lora_rows = F.linear(F.linear(xd, ad.A.to(xd.dtype)), ad.B.to(xd.dtype)) * self.scaling
            rows = scale * (base_rows + lora_rows)
            pieces.append(rows + (bias[a:b] if bias is not None else 0))
            cursor = b
        if cursor < out.shape[-1]:
            pieces.append(out[..., cursor:])
        return torch.cat(pieces, dim=-1)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """Equivalent dense weight (for verification)."""
        if self.method == "lora":
            return self.base.weight + self._full_delta()
        w0, w = self.base.weight, self.base.weight.clone()
        for (a, b), ad, m in zip(self.slices, self.adapters, self.magnitudes):
            v = w0[a:b] + ad.delta().to(w0.dtype) * self.scaling
            w[a:b] = (m.unsqueeze(1) / v.norm(p=2, dim=1, keepdim=True).clamp_min(NORM_EPS)) * v
        return w


def fused_slices(out_features: int, which: Iterable[str]) -> list[tuple[int, int]]:
    """Row ranges of q/k/v inside a fused qkv output of size 3*d."""
    assert out_features % 3 == 0, out_features
    d = out_features // 3
    pos = {"q": 0, "k": 1, "v": 2}
    return [(pos[w] * d, (pos[w] + 1) * d) for w in which]


def replace_linear(parent: nn.Module, name: str, **kw) -> AdaptedLinear:
    base = getattr(parent, name)
    assert isinstance(base, nn.Linear), (name, type(base))
    wrapped = AdaptedLinear(base, **kw)
    setattr(parent, name, wrapped)
    return wrapped
