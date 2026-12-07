import torch
from torch import nn
from typing import Literal
from .lang_encoder import get_text_dim
from .timestep_embedding import TimestepEmbedding
from .layers import LightDecoderLayer, TextEncoderLayer
from .encodings import build_node_id_encoding, DEFAULT_ENCODING

# ═══════════════════════════════════════════════════════════════════
#  MIS network
#
#  Encoder-decoder graph diffusion model for Maximum Independent Set.
#
#  Unlike TSPNet / CVRPNet — which are *edge*-selection models whose
#  per-step state ``xt`` is an N×N adjacency and whose output is an N×N
#  edge heatmap — MIS is a *node*-selection problem:
#
#    * The fixed graph adjacency ``graph_adj`` (B, N, N), symmetric with
#      zero diagonal, is the structural input. It is fed as an additive
#      attention bias to BOTH the encoder and the decoder (mirroring the
#      JAX ``MISModel`` which passes ``adjmat`` as ``attn_options['bias']``
#      in encode AND decode). The graph never changes across NAE steps.
#
#    * The per-step state ``node_state`` (B, N) is the current partial
#      independent set (0/1 per node). It enters the decoder as a learned
#      additive ``chosen_bias`` on the selected node rows — exactly the
#      JAX ``chosen_bias * current_state[:, :, None]`` term. The encoder is
#      state-agnostic (geometry/identity only), so it is run once and the
#      decoder is run per state (NEXCO TOC: encode once, decode twice).
#
#    * The output is a single logit per node (B, N). A sigmoid turns each
#      into an independent Bernoulli "is this node in the optimal MIS?"
#      probability, matching the binary-cross-entropy training objective.
#
#  Variable instance sizes (the MIS datasets mix 40..60 nodes) are handled
#  by padding to the batch max and passing a boolean ``node_mask`` (B, N);
#  padded nodes are masked out of every attention and forced to a very
#  negative logit so their sigmoid is ~0.
# ═══════════════════════════════════════════════════════════════════
HIGH_BIAS_INIT = 0.02
LOW_BIAS_INIT = 1e-6

class MISNet(nn.Module):
    """Node-selection graph diffusion model for MIS (see module header)."""

    def __init__(
        self,
        n_encoder_layers: int = 16,
        n_decoder_layers: int = 6,
        hidden_dim: int = 256,
        out_channels=1,
        dropout_rate=0.0,
        use_lora=False,
        t5_model="t5-base",
        use_eos=False,
        head_dim=None,
        use_gradient_checkpointing=False,
        use_ordinal_embedding=False,
        num_heads=4,
        use_elementwise_affine=False,
        use_text_encoder=True,
        use_light_decoder=False,
        softcap=30.0,
        qk_norm=True,
        init_weights: bool = True,
        use_alpha_text_encoder=False,
        no_time: bool = False,
        append_emb: bool = False,
        emb_dim: int = 32,
        init_method: Literal['normal', 'sincos'] = 'normal',
        # ── Node-id identity feature path ────────────────────────────────
        # A single string selects how integer node ids become identity
        # features. Every option lives in
        # lang_guided_routing/network/encodings/ as a NodeIdEncoding
        # subclass; their hyperparameters are hardcoded there (not CLI
        # flags). Pick one from training with --node_id_encoding.
        node_id_encoding: str = DEFAULT_ENCODING,
        # ── Learned uncond embedding ─────────────────────────────────────
        # Same contract as TSPNet: when True the network owns an nn.Parameter
        # that stands in for the pooled embedding of the empty prompt, sized
        # at ``lang_output_dim`` so it drops into the (pooled, tokens, mask)
        # cond tuple unchanged.
        learned_embeddings: bool = False,
        # ── Structural degree features (id-independent graph signal) ─────
        # When True, an extra per-node channel of degree-based structural
        # features (normalized/log/inverse degree, mean-neighbour degree,
        # clustering) is projected and added to the node embedding. This gives
        # the unconditional/graph-only path an id-independent, symmetry-breaking
        # prior so it can rank MIS members from an empty state without a seed.
        use_degree_features: bool = False,
        # Random-walk positional encoding: number of walk steps K to append to
        # the structural feature channel (0 = off). Sign-invariant structural
        # signal (return probabilities of a 1..K-step random walk); encodes
        # degree + local connectivity and breaks empty-state symmetry.
        rwpe_steps: int = 0,
        # Number of log1p k-hop walk-count features (w^(k) = A^k 1) to append
        # to the structural feature channel (0 = off). The same degree-profile
        # signal the (r-)CDPE modes bundle internally, exposed here for the
        # struct_proj path — on near-degenerate-RWPE families (dense ER
        # 700-800) it carries the multi-hop density signal RWPE loses.
        walk_steps: int = 0,
        # Number of per-node i.i.d. standard-normal features appended to the
        # structural feature channel (0 = off). Resampled every forward pass so
        # it carries no fixed identity — it only breaks the permutation symmetry
        # between nodes with identical degree/RWPE signatures (MaskCO-style
        # random node features), giving attention a tie-breaker.
        rand_dim: int = 0,
        # Per-node input representation. Only 'structural' is supported: the
        # structural features above are projected (struct_proj) and form the
        # node input; the node-id encoding is added on top (structural_add_id).
        node_input_mode: str = 'structural',
        # With node_input_mode == 'structural', also add the node-id encoding so
        # the language path can still identify specific nodes (degree/RWPE
        # features are id-agnostic). True keeps language conditioning working;
        # set False for a pure structural-only ablation (unconditional diagnosis).
        structural_add_id: bool = True,
        # Gain on the node-id encoding added on top of struct_proj under
        # node_input_mode == 'structural' (the r-CDPE T2 'ID-gain fix' applied
        # to the plain Fourier-id path): the raw sin/cos encoding is unit-scale
        # per channel while the xavier struct_proj output is O(1) per node, so
        # at gain 1 the id channel can be too quiet for joint attention to bind
        # to. ~4 restores binding without a learnable scale (the encoding is
        # parameter-free, so nothing else can grow it).
        struct_id_gain: float = 1.0,
        # encoder_input_dim is accepted for API parity with TSPNet/CVRPNet
        # (the LightningModule passes it positionally/by-keyword). MIS has no
        # coordinate features — the graph adjacency is the only structural
        # input — so the value is ignored.
        encoder_input_dim: int = 2,
        *args, **kwargs,
    ):
        super().__init__()
        self.init_weights = init_weights

        print(f"[MISNet] Encoder layers: {n_encoder_layers}, Decoder layers: {n_decoder_layers}")
        if head_dim is None:
            head_dim = hidden_dim // num_heads
        self.light_decoder = use_light_decoder
        self.no_time = no_time
        if use_light_decoder:
            use_text_encoder = True
            print("[MISNet] Using light decoder → enabling text encoder for joint attention.")

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.hidden_dim = hidden_dim
        self.time_embed_dim = hidden_dim // 2
        self.lang_output_dim = get_text_dim(t5_model)
        self.use_ordinal_embedding = use_ordinal_embedding
        self.append_emb = append_emb

        # ═════════════════════════════════════════════════════════
        #  Input embedding (random init + node identity, no coords)
        # ═════════════════════════════════════════════════════════
        self.pos_embed = nn.Linear(hidden_dim, hidden_dim)
        if init_weights:
            nn.init.xavier_uniform_(self.pos_embed.weight)
            nn.init.normal_(self.pos_embed.bias, std=1e-6)
        output_dim_emb = hidden_dim

        # Per-node "selected" bias added in the decoder for the current state.
        self.chosen_bias = nn.Parameter(torch.zeros(hidden_dim))
        if init_weights:
            nn.init.normal_(self.chosen_bias, std=HIGH_BIAS_INIT)

        # ─── Node-id identity feature path ───────────────────────────
        self._output_dim_emb = output_dim_emb
        self.id_dim = output_dim_emb
        self.node_id_encoding_name = node_id_encoding
        self.node_id_encoding = build_node_id_encoding(
            node_id_encoding,
            dim=output_dim_emb,
            max_id=1_000,
            dtype=self.pos_embed.weight.dtype,
            init_weights=init_weights,
        )
        print(
            f"[MISNet] Node-id encoding: {node_id_encoding!r} "
            f"({type(self.node_id_encoding).__name__}, dim={output_dim_emb})"
        )
        self.register_buffer(
            "_node_id_range",
            torch.arange(10000),
            persistent=False,
        )

        # ─── Node input mode ──────────────────────────────────────────
        if node_input_mode != "structural":
            raise ValueError(
                f"Only node_input_mode='structural' is supported; got {node_input_mode!r}"
            )
        self.node_input_mode = node_input_mode
        self.structural_add_id = bool(structural_add_id)


        # ─── Structural feature path (id-independent): degree + RWPE ──
        # The structural features are the node input (struct_proj); the
        # node-id encoding is added on top (see _embed_inputs).
        self.use_degree_features = bool(use_degree_features)
        self.rwpe_steps = max(0, int(rwpe_steps))
        self.walk_steps = max(0, int(walk_steps))
        self.rand_dim = max(0, int(rand_dim))
        self.struct_id_gain = float(struct_id_gain)
        self._struct_is_input = True
        if (self._struct_is_input and not self.use_degree_features
                and self.rwpe_steps == 0 and self.walk_steps == 0):
            # Needs some structural feature; default to degree features.
            self.use_degree_features = True
            print("[MISNet] node_input_mode='structural' with no structural "
                  "features set → enabling degree features.")
        self._n_degree_features = 6 if self.use_degree_features else 0
        # The walk-count and random-noise channels are part of the feature
        # vector the projection MLPs (struct_proj / concat_proj) consume, so
        # they must be counted here so those Linear layers are sized to match
        # ``_structural_features``' width.
        self._n_struct_features = (
            self._n_degree_features + self.rwpe_steps + self.walk_steps
            + self.rand_dim
        )
        self.use_struct_features = self._n_struct_features > 0

        print(
            f"[MISNet] Node input mode: {self.node_input_mode!r}"
            + (f" (+id={self.structural_add_id}"
               f", id_gain={self.struct_id_gain:g})"
               if self.node_input_mode == "structural" else "")
        )
        if self.use_struct_features:
            self.struct_proj = nn.Sequential(
                nn.Linear(self._n_struct_features, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if init_weights:
                nn.init.xavier_uniform_(self.struct_proj[0].weight)
                nn.init.zeros_(self.struct_proj[0].bias)
                # struct_proj is the MAIN node-input path → init normally
                # so it carries signal from the start.
                nn.init.xavier_uniform_(self.struct_proj[2].weight)
                nn.init.zeros_(self.struct_proj[2].bias)
            role = "INPUT"
            print(
                f"[MISNet] Structural features ON ({role}: "
                f"degree={self._n_degree_features}, rwpe={self.rwpe_steps}, "
                f"walk={self.walk_steps}, rand={self.rand_dim} "
                f"→ {self._n_struct_features} feats → hidden {hidden_dim})"
            )

        # ─────────────────────────────────────────────────────────────
        self.use_text_encoder = use_text_encoder
        self.use_alpha_text_encoder = use_alpha_text_encoder
        self.encoder_layers = nn.ModuleList([
            TextEncoderLayer(
                hidden_dim, head_dim, num_heads,
                use_elementwise_affine=use_elementwise_affine,
                last_layer=(self.light_decoder and i == n_encoder_layers - 1),
                init_weights=init_weights,
            )
            for i in range(n_encoder_layers)
        ])

        # ═════════════════════════════════════════════════════════
        #  Encoder → Decoder bridge  (matches JAX mid_proj)
        # ═════════════════════════════════════════════════════════
        self.mid_proj = nn.Linear(hidden_dim, hidden_dim)
        self.mid_proj_text = None
        self.first_cond_proj = None
        self.first_cond_proj = nn.Linear(self.lang_output_dim, hidden_dim)
        if init_weights:
            nn.init.xavier_uniform_(self.first_cond_proj.weight)
            nn.init.normal_(self.first_cond_proj.bias, std=1e-6)

        if init_weights:
            nn.init.xavier_uniform_(self.mid_proj.weight)
            nn.init.normal_(self.mid_proj.bias, std=1e-6)

        def _init_mlp(*modules):
            if not init_weights:
                return
            for module in modules:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.normal_(module.bias, std=1e-6)

        # ═════════════════════════════════════════════════════════
        #  Decoder conditioning
        # ═════════════════════════════════════════════════════════
        self.time_emb = TimestepEmbedding(self.time_embed_dim)
        self.proj_time = nn.Sequential(
            nn.Linear(self.time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        _init_mlp(*self.proj_time)
        self.proj_lang_att = nn.Sequential(
            nn.Linear(self.lang_output_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        _init_mlp(*self.proj_lang_att)

        # ═════════════════════════════════════════════════════════
        #  Decoder
        # ═════════════════════════════════════════════════════════
        self.decoder_layers = nn.ModuleList([
            LightDecoderLayer(
                hidden_dim, head_dim, num_heads, softcap=softcap, norm_qk=qk_norm,
                init_weights=init_weights,
            )
            for _ in range(n_decoder_layers)
        ])

        # ═════════════════════════════════════════════════════════
        #  Learned uncond pooled embedding
        # ═════════════════════════════════════════════════════════
        self.learned_embeddings = learned_embeddings
        if learned_embeddings:
            self.learned_uncond_pooled = nn.Parameter(
                torch.zeros(self.lang_output_dim)
            )
            if init_weights:
                nn.init.normal_(self.learned_uncond_pooled, std=HIGH_BIAS_INIT)

        # ═════════════════════════════════════════════════════════
        #  Output head — one logit per node
        # ═════════════════════════════════════════════════════════
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=1e-6, bias=False, elementwise_affine=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        _init_mlp(*self.out)
        # Final scalar projection: (B, N, H) -> (B, N, 1) -> (B, N).
        self.node_out = nn.Linear(hidden_dim, 1)
        if init_weights:
            nn.init.xavier_uniform_(self.node_out.weight)
            nn.init.zeros_(self.node_out.bias)

        self.final_softcap = 50.0

    # ------------------------------------------------------------------
    # Learned cond-tuple helper (identical contract to TSPNet)
    # ------------------------------------------------------------------
    def make_learned_cond_tuple(self, kind: str, batch_size: int = 1, seq_len: int = 1):
        if kind != "uncond":
            raise ValueError(f"kind must be 'uncond'; got {kind!r}")
        param = self.learned_uncond_pooled
        pooled = param.unsqueeze(0).expand(batch_size, -1)
        tokens = param.new_zeros(batch_size, seq_len, self.lang_output_dim)
        mask = torch.zeros(
            batch_size, seq_len, dtype=torch.bool, device=param.device
        )
        return (pooled, tokens, mask)

    # ------------------------------------------------------------------
    # Node-id encoding helpers (shared with TSPNet)
    # ------------------------------------------------------------------

    def _resolve_node_ids(self, B, V, node_idx, device):
        """Integer node ids (B, V) from ``node_idx``, the stamped
        ``_ext_node_idx``, or a 0..V-1 arange fallback; broadcast/tiled to B."""
        if node_idx is None:
            node_idx = getattr(self, "_ext_node_idx", None)
        if node_idx is None:
            return self._node_id_range[:V].unsqueeze(0).expand(B, -1)
        node_ids = torch.as_tensor(node_idx, device=device, dtype=torch.long)
        if node_ids.dim() == 1:
            node_ids = node_ids.unsqueeze(0).expand(B, -1)
        n0, w = node_ids.shape
        if w != V:
            raise ValueError(
                f"node_idx width {w} != V {V}; it must align with node rows."
            )
        if n0 != B:
            if B % n0 != 0:
                raise ValueError(
                    f"node_idx batch {n0} does not divide node batch {B}."
                )
            node_ids = node_ids.repeat(B // n0, 1)
        return node_ids

    def _node_embeddings(self, B, V, node_idx, device, coords=None, encoding=None):
        node_ids = self._resolve_node_ids(B, V, node_idx, device)
        ref_dtype = (
            coords.dtype if coords is not None
            else self.pos_embed.weight.dtype
        )
        enc = encoding if encoding is not None else self.node_id_encoding
        return enc(node_ids, ref_dtype)

    def _embed_inputs(self, batch_size: int, num_nodes: int, node_emb: torch.Tensor,
                      graph_adj: torch.Tensor = None, node_mask=None,
                      node_idx=None) -> torch.Tensor:
        """Build the per-node input representation (``node_input_mode`` 'structural').

        MIS has no coordinates. The degree / RWPE structural features are
        projected by ``struct_proj``; the node-id encoding is added on top so
        the language path can refer to specific nodes.
        """
        feats = self._structural_features(graph_adj, node_mask)
        base = self.struct_proj(feats.to(self.struct_proj[0].weight.dtype))
        # Add the id encoding so the language path can still identify
        # specific nodes (structural features are id-agnostic). Toggle off
        # for a pure structural-only ablation. struct_id_gain (~4) lifts
        # the parameter-free encoding over the struct channel so joint
        # attention can bind to it (the r-CDPE 'ID-gain fix').
        if getattr(self, "structural_add_id", True):
            gain = float(getattr(self, "struct_id_gain", 1.0))
            base = base + gain * node_emb.to(base.dtype)
        return base

    def _degree_features(self, A, m, n):
        """6 per-node degree/structural features from a (already padding-masked)
        adjacency ``A`` (B, N, N), node mask ``m`` (B, N) or None, and real node
        count ``n`` (B, 1). For MIS, low degree ⇒ more likely in a large
        independent set (the min-degree-greedy prior). All per-graph normalized.
        """
        deg = A.sum(-1)                                     # (B, N)
        deg_norm = deg / (n - 1.0).clamp(min=1.0)           # ∈ [0, 1]
        mean_deg = (deg * (m if m is not None else 1.0)).sum(-1, keepdim=True) / n
        deg_rel = deg / mean_deg.clamp(min=1e-6)            # relative to graph mean
        log_deg = torch.log1p(deg)
        inv_deg = 1.0 / (1.0 + deg)                         # ∝ MIS-membership prior
        mean_nbr_deg = (A @ deg.unsqueeze(-1)).squeeze(-1) / deg.clamp(min=1.0)
        mean_nbr_deg_norm = mean_nbr_deg / (n - 1.0).clamp(min=1.0)
        # Local clustering coefficient: diag(A^3) / (deg * (deg - 1)).
        tri = ((A @ A) * A).sum(-1)                         # diag(A^3)
        clustering = tri / (deg * (deg - 1.0)).clamp(min=1.0)
        return torch.stack(
            [deg_norm, deg_rel, log_deg, inv_deg, mean_nbr_deg_norm, clustering],
            dim=-1,
        )                                                   # (B, N, 6)

    def _rwpe_features(self, A, K):
        """Random-walk positional encoding: landing/return probabilities of a
        1..K-step random walk, p_i^(k) = (M^k)_{ii} with M = D^{-1} A. Sign-
        invariant, no eigendecomposition; encodes degree + local connectivity.
        (k=1 is 0 for simple graphs with no self-loops; harmless.)
        """
        deg = A.sum(-1)                                     # (B, N)
        M = A / deg.clamp(min=1.0).unsqueeze(-1)            # D^{-1} A
        outs = []
        Mk = M
        for _ in range(K):
            outs.append(torch.diagonal(Mk, dim1=-2, dim2=-1))   # (B, N)
            Mk = Mk @ M
        return torch.stack(outs, dim=-1)                   # (B, N, K)

    def _structural_features(self, graph_adj, node_mask):
        """Concatenated id-independent structural features (B, N, F), F =
        ``_n_struct_features``: [degree | RWPE | log1p walk counts | RNI],
        each block present per its flag. Padded nodes are masked to zero so
        they neither pollute the statistics nor receive a feature."""
        A = graph_adj.to(torch.float32)
        B, N, _ = A.shape
        if node_mask is not None:
            m = node_mask.to(A.dtype)                       # (B, N)
            A = A * m.unsqueeze(1) * m.unsqueeze(2)         # drop padded rows/cols
            n = m.sum(-1, keepdim=True).clamp(min=1.0)      # real node count
        else:
            m = None
            n = torch.full((B, 1), float(N), device=A.device, dtype=A.dtype)

        parts = []
        if self._n_degree_features > 0:
            parts.append(self._degree_features(A, m, n))
        if self.rwpe_steps > 0:
            parts.append(self._rwpe_features(A, self.rwpe_steps))
        if self.rand_dim > 0:
            # Random normal features to break the permutation symmetry between
            # nodes with identical degree/RWPE signatures. Resampled each call.
            parts.append(self._node_noise(B, N, A.device, A.dtype))  # (B, N, rand_dim)
        feats = torch.cat(parts, dim=-1)                   # (B, N, F)
        if m is not None:
            feats = feats * m.unsqueeze(-1)
        return feats


    def _node_noise(self, B, N, device, dtype):
        """Per-node i.i.d. standard-normal features (B, N, ``rand_dim``).

        A fresh sample every forward pass — it holds no fixed node identity, it
        only breaks the permutation symmetry between otherwise-identical nodes
        (same degree, same RWPE) so attention has a tie-breaker. Padded rows are
        zeroed by the caller via the node mask."""
        return self._draw_init_noise(B, N, device, dim=self.rand_dim, dtype=dtype)

    def _draw_init_noise(self, B, N, device, dim=None, dtype=None):
        """Fresh i.i.d. standard-normal node features (B, N, dim).

        The per-forward noise source (the ``rand_dim`` structural channel) is
        drawn here so the CFG sampler can coordinate it: when the eval batch is
        ``cat([cond, uncond])`` of ``k`` identical blocks, the sampler stamps
        ``_ext_cfg_tile = k`` and the draw covers ``B // k`` rows and is tiled,
        so every block sees the SAME node features. Guidance must compare the
        two conditions on identical inputs — with independent draws the
        p_cond − p_uncond difference is contaminated by noise, not just
        conditioning. (Training and single-condition forwards read the default
        tile of 1 and are byte-identical to a plain ``torch.randn``.)
        """
        dim = self.hidden_dim if dim is None else dim
        tile = int(getattr(self, "_ext_cfg_tile", 1) or 1)
        if tile > 1 and B % tile == 0:
            noise = torch.randn(B // tile, N, dim, device=device, dtype=dtype)
            return noise.repeat(tile, 1, 1)
        return torch.randn(B, N, dim, device=device, dtype=dtype)

    def _add_structural_features(self, v, graph_adj, node_mask):
        """Add the projected structural channel (degree/RWPE/walks/RNI) to v.

        No-op when the structural features are the node input itself
        (``node_input_mode == 'structural'``) — there ``_embed_inputs`` already
        applied ``struct_proj``, so adding it again would double-count.
        """
        if not getattr(self, "use_struct_features", False):
            return v
        if getattr(self, "_struct_is_input", False):
            return v
        feats = self._structural_features(graph_adj, node_mask)
        return v + self.struct_proj(feats.to(v.dtype))

    # ------------------------------------------------------------------
    # Mask helpers
    # ------------------------------------------------------------------
    def _resolve_node_mask(self, node_mask, B, N, device):
        """node_mask (B, N) bool; falls back to the stamped ``_ext_node_mask``
        or to all-valid when absent (fixed-N datasets)."""
        if node_mask is None:
            node_mask = getattr(self, "_ext_node_mask", None)
        if node_mask is None:
            return None
        nm = torch.as_tensor(node_mask, device=device)
        if nm.dim() == 1:
            nm = nm.unsqueeze(0).expand(B, -1)
        if nm.shape[0] != B:
            if B % nm.shape[0] != 0:
                # Mirror _node_embeddings: a silent pass-through here would
                # surface later as an unrelated broadcast error.
                raise ValueError(
                    f"node_mask batch {nm.shape[0]} does not divide node "
                    f"batch {B}."
                )
            nm = nm.repeat(B // nm.shape[0], 1)
        return nm.bool()

    # ══════════════════════════════════════════════════════════════
    #  Encode  (graph adjacency as attention bias; state-agnostic)
    # ══════════════════════════════════════════════════════════════
    def encode_text(self, graph_adj, cond_tuple, node_idx=None, node_mask=None):
        B, N, _ = graph_adj.shape
        graph_adj = graph_adj.to(self.pos_embed.weight.dtype)
        node_mask = self._resolve_node_mask(node_mask, B, N, graph_adj.device)

        node_emb = self._node_embeddings(B, N, node_idx, graph_adj.device)
        v = self._embed_inputs(B, N, node_emb, graph_adj=graph_adj,
                               node_mask=node_mask, node_idx=node_idx)
        v = self._add_structural_features(v, graph_adj, node_mask)

        lang_cond_emb, tok_h, tok_mask = cond_tuple
        _, L, _ = tok_h.shape
        text = self.proj_lang_att(tok_h)
        cond = self.first_cond_proj(lang_cond_emb)

        neg_inf = torch.finfo(v.dtype).min
        text_bias = torch.where(tok_mask.bool(), v.new_zeros(()), v.new_full((), neg_inf))  # (B, L)
        if node_mask is None:
            node_bias = v.new_zeros(B, N)
        else:
            node_bias = torch.where(node_mask, v.new_zeros(()), v.new_full((), neg_inf))   # (B, N)
        joint_mask = torch.cat([node_bias, text_bias], dim=1).view(B, 1, 1, N + L)
        # (B, 1, N, N) so it broadcasts over the head dim when added into the
        # node-node block of the joint attention mask.
        e_bias = graph_adj.unsqueeze(1).to(v.dtype)
        # AlphaTextEncoderLayer re-injects the id encoding at every layer
        # through its zero-init alpha gate and takes it as an extra positional
        # arg (mirrors TSPNet.encode_text_alpha).
        id_args = (())
        for layer in self.encoder_layers:
            v, text = layer(v, text, joint_mask, cond, *id_args, e_bias=e_bias)
        return v, text


    # ══════════════════════════════════════════════════════════════
    #  Decode  (graph adjacency bias + node-state chosen_bias)
    # ══════════════════════════════════════════════════════════════
    def _node_logits(self, v, node_mask):
        """(B, N, H) features -> (B, N) per-node logits (fp32, softcapped)."""
        v = self.out(v)
        logits = self.node_out(v).squeeze(-1)              # (B, N)
        logits = logits.float()
        if self.final_softcap is not None:
            logits = self.final_softcap * torch.tanh(logits / self.final_softcap)
        if node_mask is not None:
            logits = torch.where(
                node_mask, logits, logits.new_full((), 0.5 * torch.finfo(logits.dtype).min)
            )
        return logits

    def _apply_state_bias(self, v, node_state):
        chosen = self.chosen_bias.to(v.dtype)[None, None, :] * node_state[:, :, None].to(v.dtype)
        return v + chosen

    def decode_light(self, v, graph_adj, node_state, timesteps, text, cond, node_mask=None):
        B, N, _ = v.shape
        node_mask = self._resolve_node_mask(node_mask, B, N, v.device)
        v = self.mid_proj(v)
        v = self._apply_state_bias(v, node_state)
        e_bias = graph_adj.unsqueeze(1).to(v.dtype)            # (B, 1, N, N)
        if node_mask is not None:
            neg_inf = torch.finfo(v.dtype).min
            key_bias = torch.where(
                node_mask[:, None, None, :], v.new_zeros(()), v.new_full((), neg_inf)
            )
            e_bias = e_bias + key_bias
        for layer in self.decoder_layers:
            v = layer(v, e_bias)
        return self._node_logits(v, node_mask)


    def decode_text(self, v, graph_adj, node_state, timesteps, text, cond, node_mask=None):
        return self.decode_light(v, graph_adj, node_state, timesteps, text, cond, node_mask)


    # ══════════════════════════════════════════════════════════════
    #  Unified forward
    # ══════════════════════════════════════════════════════════════
