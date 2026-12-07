import torch
import torch.nn as nn
from .tsp_net import TSPNet
from typing import Optional


class CVRPNet(TSPNet):
    """CVRP variant of TSPNet.

    Mirrors the JAX CVRPModel: the only architectural delta vs. TSP is
    `encoder_input_dim=3` (coords + demand) and a small learnable bias
    added to token 0 (the depot) after the input projection. Decoder,
    head, and conditioning are inherited unchanged.
    """

    def __init__(self, *args, encoder_input_dim: int = 3, softcap: Optional[float] = None, qk_norm: bool = True,
                 init_weights: bool = True, **kwargs):
        super().__init__(*args, encoder_input_dim=encoder_input_dim, softcap=softcap, qk_norm=qk_norm, init_weights=init_weights, **kwargs)
        # `torch.zeros` keeps `depot_bias` well-defined when init_weights=False
        # (raw nn.Parameter has no PyTorch-default reset_parameters).
        self.depot_bias = nn.Parameter(torch.zeros(self.hidden_dim))
        if init_weights:
            nn.init.normal_(self.depot_bias, std=0.02)

    def _embed_inputs(self, v_input: torch.Tensor, node_emb: torch.Tensor) -> torch.Tensor:
        v = super()._embed_inputs(v_input, node_emb)
        depot = v[:, :1] + self.depot_bias              # (B, 1, H)

        return torch.cat([depot, v[:, 1:]], dim=1)
