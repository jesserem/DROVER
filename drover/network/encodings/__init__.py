"""Node-id identity encodings.

Each encoding is a :class:`NodeIdEncoding` subclass registered under a short name and
selected with ``--node_id_encoding <name>``:

    fourier   sin/cos Fourier features of the node id (all released models)

Add one by subclassing :class:`NodeIdEncoding`, decorating it with
``@register_encoding("name")`` and importing its module below.
"""

from __future__ import annotations

import torch

from .base import (
    NodeIdEncoding,
    _ENCODING_REGISTRY,
    register_encoding,
)

# Importing each module runs its @register_encoding decorators.
from .fourier import FourierEncoding, fourier_id

DEFAULT_ENCODING = "fourier"


def available_encodings() -> list[str]:
    """Sorted list of registered encoding names (for argparse choices)."""
    return sorted(_ENCODING_REGISTRY)


def build_node_id_encoding(
    name: str,
    dim: int,
    max_id: int = 1_000,
    dtype: torch.dtype = torch.float32,
    init_weights: bool = True,
) -> NodeIdEncoding:
    """Construct the registered encoding ``name``.

    Every encoding shares this uniform constructor; encoding-specific
    hyperparameters are hardcoded as the subclass's own ``__init__``
    defaults.
    """
    if name not in _ENCODING_REGISTRY:
        raise ValueError(
            f"Unknown node-id encoding {name!r}; "
            f"choices: {available_encodings()}"
        )
    cls = _ENCODING_REGISTRY[name]
    return cls(dim=dim, max_id=max_id, dtype=dtype, init_weights=init_weights)


__all__ = [
    "NodeIdEncoding",
    "register_encoding",
    "available_encodings",
    "build_node_id_encoding",
    "DEFAULT_ENCODING",
    "fourier_id",
    "FourierEncoding",
]
