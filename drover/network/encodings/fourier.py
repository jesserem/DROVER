"""Plain sin/cos Fourier-ID encoding (UniCO, Pan et al. ICLR 2025).

Deterministic, parameter-free featurization of the integer node id:
no learnable table, no long tail, no vocab cap. The same id always
maps to the same vector, so the encoder learns one alignment function
instead of 10k row-by-row alignments.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .base import NodeIdEncoding, register_encoding


def fourier_id(
    ids: torch.Tensor, d: int, dtype, base: float = 2500.0
) -> torch.Tensor:
    """sin/cos Fourier features of integer node ids. Shape: ``(..., d)``.

    Deterministic, parameter-free, generalizes to any id range. This is
    the exact function the old ``TSPNet._fourier_id`` static method
    implemented; it remains importable for tests.
    """
    half = d // 2
    if half == 0:
        return torch.zeros(*ids.shape, d, device=ids.device, dtype=dtype)
    freqs = torch.exp(
        -math.log(base)
        * torch.arange(half, device=ids.device, dtype=torch.float32) / half
    )
    angles = ids.float().unsqueeze(-1) * freqs                       # (..., half)
    out = torch.cat([angles.sin(), angles.cos()], dim=-1)            # (..., 2*half)
    if out.shape[-1] < d:  # d odd → pad one zero
        pad_shape = list(out.shape)
        pad_shape[-1] = d - out.shape[-1]
        out = torch.cat([out, out.new_zeros(*pad_shape)], dim=-1)
    return out.to(dtype)


@register_encoding("fourier")
class FourierEncoding(NodeIdEncoding):
    """Plain sin/cos Fourier-ID. Hyperparameter: ``base`` (hardcoded)."""

    def __init__(
        self, dim: int, max_id: int = 1000, base: float = 1000.0, use_projection: bool = False, **kwargs
    ):
        super().__init__(dim, max_id, **kwargs)
        self.base = base
        self.use_projection = use_projection
        self.fourier_dim = dim
        if use_projection:
            self.fourier_dim = dim // 2
            self.proj = nn.Sequential(
                nn.Linear(self.fourier_dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )

    def forward(
        self, node_ids: torch.Tensor, ref_dtype: torch.dtype
    ) -> torch.Tensor:
        out = fourier_id(node_ids, self.fourier_dim, dtype=ref_dtype, base=self.base)
        if self.use_projection:
            out = self.proj(out)
        return out
