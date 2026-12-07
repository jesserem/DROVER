"""Node-id identity encodings — base class, registry and shared helpers.

A *node-id encoding* maps integer node ids to a ``dim``-wide identity
feature that the encoder adds to the coordinate token embedding. All
options that used to be scattered through ``TSPnet.py`` (a learnable
lookup, plain Fourier, FoNE, the mixed-radix clock, modular pyramids)
now live in this package, each as a single ``NodeIdEncoding`` subclass.

To prototype a new encoding:

1. subclass :class:`NodeIdEncoding`,
2. decorate the class with ``@register_encoding("my_name")``,
3. hardcode its hyperparameters as ``__init__`` defaults
   (training does not expose encoding hyperparameters as CLI flags),
4. import the module in ``encodings/__init__.py``.

It is then selectable from training via ``--node_id_encoding my_name``.
"""

from __future__ import annotations


import torch
from torch import nn

# name -> NodeIdEncoding subclass. Populated by @register_encoding.
_ENCODING_REGISTRY: dict[str, type["NodeIdEncoding"]] = {}


def register_encoding(name: str):
    """Class decorator: register a NodeIdEncoding under ``name``."""

    def _deco(cls: type["NodeIdEncoding"]) -> type["NodeIdEncoding"]:
        if name in _ENCODING_REGISTRY:
            raise ValueError(f"Node-id encoding {name!r} already registered.")
        if not issubclass(cls, NodeIdEncoding):
            raise TypeError(f"{cls!r} must subclass NodeIdEncoding.")
        cls.encoding_name = name
        _ENCODING_REGISTRY[name] = cls
        return cls

    return _deco


class NodeIdEncoding(nn.Module):
    """Base class for all node-id identity encodings.

    Subclasses implement :meth:`forward`:

    * ``node_ids`` — integer (long) tensor of arbitrary shape ``(...)``.
    * ``ref_dtype`` — the autocast-correct dtype the caller expects the
      feature in. Deterministic (parameter-free) encodings must return
      ``.to(ref_dtype)``; learnable encodings may ignore it and rely on
      autocast for their ``nn.Linear`` / ``nn.Embedding`` outputs.

    Returns a float tensor of shape ``(*node_ids.shape, dim)``.

    The constructor signature is uniform on purpose so the factory in
    ``encodings/__init__.py`` can build any encoding the same way.
    Encoding-specific hyperparameters are hardcoded as subclass
    ``__init__`` defaults — they are intentionally *not* CLI flags.
    """

    #: Set by @register_encoding.
    encoding_name: str = "base"
    #: True if the encoding has trainable parameters.
    is_learnable: bool = False

    def __init__(
        self,
        dim: int,
        max_id: int = 100_000,
        dtype: torch.dtype = torch.float32,
        init_weights: bool = True,
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive.")
        self.dim = dim
        self.max_id = max_id
        self.param_dtype = dtype
        self.init_weights = init_weights


# ════════════════════════════════════════════════════════════════════
#  Shared helpers (used by the digit / clock / pyramid encodings)
# ════════════════════════════════════════════════════════════════════
