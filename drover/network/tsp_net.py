import torch
from torch import nn
from .lang_encoder import get_text_dim
from .timestep_embedding import TimestepEmbedding
from .layers import LightDecoderLayer, TextEncoderLayer
from .encodings import build_node_id_encoding, DEFAULT_ENCODING

# ═══════════════════════════════════════════════════════════════════
#  Full model
# ═══════════════════════════════════════════════════════════════════

class TSPNet(nn.Module):
    """
    Encoder-decoder graph diffusion model for TSP.

    Mirrors the JAX TSPModel architecture:
      - **Encoder** (deep, plain transformer): learns rich node
        representations from coordinates alone. No timestep, no xt,
        no language — just pure geometric reasoning.
      - **Decoder** (shallow, DiT blocks): conditions on timestep +
        language via adaLN, sees xt as attention bias + message-passing
        input, and jointly attends to language tokens.

    Args:
        n_layers: int or tuple (n_encoder, n_decoder).
                  int → treated as (n_layers - 6, 6) for backward compat.
        hidden_dim: model width (same for encoder and decoder).
    """

    def __init__(
        self,
        n_encoder_layers: int = 16,
        n_decoder_layers: int = 6,
        hidden_dim: int = 256,
        encoder_input_dim: int = 2,
        out_channels=1,
        dropout_rate=0.0,
        use_lora=False,
        t5_model="t5-base",
        use_eos=False,
        head_dim=None,
        use_gradient_checkpointing=False,
        use_ordinal_embedding=False,
        num_heads=8,
        use_elementwise_affine=False,
        use_text_encoder=True,
        use_light_decoder=False,
        softcap=30.0,
        qk_norm=False,
        init_weights: bool = True,
        use_alpha_text_encoder=False,
        no_time: bool = False,
        append_emb: bool = False,
        emb_dim: int = 32,
        # ── Node-id identity feature path ────────────────────────────────
        # A single string selects how integer node ids become identity
        # features. Every option lives in
        # lang_guided_routing/network/encodings/ as a NodeIdEncoding
        # subclass; their hyperparameters are hardcoded there (not CLI
        # flags). Pick one from training with --node_id_encoding.
        #
        #   "fourier_number"  (default) FoNE projection — the previous
        #                     default (use_fourier_number_embedding=True).
        #   "learned_lookup"  legacy nn.Embedding(10000, d) table,
        #                     checkpoint-compatible with old lookup runs.
        #   ... see encodings/__init__.py for the full list.
        node_id_encoding: str = DEFAULT_ENCODING,
        # ── Learned uncond embedding ─────────────────────────────────────
        # When True, the network owns an nn.Parameter that stands in for the
        # pooled embedding of the empty prompt. Sized at
        # ``lang_output_dim`` (the language model's hidden_size) so they
        # drop into the existing cond tuple (pooled, tokens, mask) and flow
        # through ``first_cond_proj`` / ``proj_lang_cond`` unchanged — the
        # CFG concat in the diffusion samplers then just sees a normal
        # pooled vector. The accompanying token sequence is a single dummy
        # token with mask=False, so the joint attention path masks it out.
        learned_embeddings: bool = False,
        # When True, the encoder self-attention runs its math (projections +
        # QK-norm + SDPA) and backward in float32 even under bf16 autocast.
        # Default False is byte-identical to the previous bf16 encoder.
        fp32_attention: bool = False,
        # ── Ablation toggles (mutually independent, may be combined) ─────
        # The default TSP setup conditions on language through BOTH a joint
        # node-text attention and AdaLN-zero modulation. These flags remove one
        # mechanism at a time for ablation studies:
        #   no_joint_attention: nodes attend only to nodes; the language token
        #     stream is dropped, so language reaches the model only via the
        #     adaLN pooled path.
        #   no_adaln: drop AdaLN-zero (plain learnable-affine norms, ungated
        #     residuals); language reaches the model only via joint attention.
        #     The timestep — which normally rides the decoder adaLN cond_vec —
        #     is injected additively into the node features instead (mirroring
        #     the light decoder), and the pooled-language conditioning (which
        #     only ever flowed through adaLN) is dropped.
        # Both default False → byte-identical to the previous network, so all
        # existing checkpoints load unchanged.
        no_joint_attention: bool = False,
        no_adaln: bool = False,
        *args, **kwargs,
    ):
        super().__init__()
        self.init_weights = init_weights
        self.fp32_attention = fp32_attention
        self.no_joint_attention = no_joint_attention
        self.no_adaln = no_adaln

        print(f"Encoder layers: {n_encoder_layers}, Decoder layers: {n_decoder_layers}")
        if head_dim is None:
            head_dim = hidden_dim // num_heads
        self.light_decoder = use_light_decoder
        self.no_time = no_time
        if use_light_decoder:
            use_text_encoder = True
            print("Using light decoder → enabling text encoder for joint attention.")

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.hidden_dim = hidden_dim
        self.time_embed_dim = hidden_dim // 2
        self.lang_output_dim = get_text_dim(t5_model)
        self.use_ordinal_embedding = use_ordinal_embedding
        self.append_emb = append_emb
        self.emb_dim = emb_dim

        # ═════════════════════════════════════════════════════════
        #  Encoder
        # ═════════════════════════════════════════════════════════
        self.encoder_input_dim = encoder_input_dim
        input_dim_pos = encoder_input_dim
        self.pos_embed = nn.Linear(input_dim_pos, hidden_dim)
        if init_weights:
            nn.init.xavier_uniform_(self.pos_embed.weight)
            nn.init.normal_(self.pos_embed.bias, std=1e-6)
        output_dim_emb = hidden_dim

        # ─── Node-id identity feature path ───────────────────────────
        # The selected encoding maps integer node ids → an
        # ``output_dim_emb``-wide identity feature. Implementation and
        # (hardcoded) hyperparameters live in
        # lang_guided_routing/network/encodings/. ``_node_id_range``
        # supplies canonical 0..V-1 ids when node_idx=None.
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
            f"Node-id encoding: {node_id_encoding!r} "
            f"({type(self.node_id_encoding).__name__}, dim={output_dim_emb})"
        )
        # Cached canonical node-id indices so `encode_text` does not
        # allocate arange per forward. Non-persistent ⇒ no state_dict
        # change, but still follows .to(device).
        self.register_buffer(
            "_node_id_range",
            torch.arange(10000),
            persistent=False,
        )
        # ─────────────────────────────────────────────────────────────
        self.use_text_encoder = use_text_encoder
        self.use_alpha_text_encoder = use_alpha_text_encoder
        # When the light decoder is in use, the last encoder layer's text
        # update is unused downstream — drop those parameters.
        self.encoder_layers = nn.ModuleList([
            TextEncoderLayer(
                hidden_dim, head_dim, num_heads,
                use_elementwise_affine=use_elementwise_affine,
                last_layer=(self.light_decoder and i == n_encoder_layers - 1),
                init_weights=init_weights,
                fp32_attention=fp32_attention,
                no_joint_attention=no_joint_attention,
                no_adaln=no_adaln,
            )
            for i in range(n_encoder_layers)
        ])

        # ═════════════════════════════════════════════════════════
        #  Encoder → Decoder bridge  (matches JAX mid_proj)
        # ═════════════════════════════════════════════════════════
        self.mid_proj = nn.Linear(hidden_dim, hidden_dim)
        self.mid_proj_text = None
        self.first_cond_proj = None
        # ``first_cond_proj`` projects the pooled language embedding into the
        # encoder adaLN ``cond``. Under no_adaln the encoder has no adaLN path,
        # so it would be dead — skip it.
        if not self.no_adaln:
            self.first_cond_proj = nn.Linear(self.lang_output_dim, hidden_dim)
            if init_weights:
                nn.init.xavier_uniform_(self.first_cond_proj.weight)
                nn.init.normal_(self.first_cond_proj.bias, std=1e-6)
        # ``mid_proj_text`` bridges the encoder text stream into the heavy
        # decoder's joint attention. Under no_joint_attention there is no text
        # stream in the decoder, so it would be dead — skip it.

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
        # ``proj_lang_cond`` projects pooled language into the heavy decoder's
        # adaLN cond_vec. Under no_adaln the decoder has no adaLN — skip it.
        # ``proj_lang_att`` projects the language token sequence into the joint
        # attention text stream. Under no_joint_attention there is no text
        # stream — skip it.
        self.proj_lang_att = None
        if not self.no_joint_attention:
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
        # See the class docstring at the top of the file for the rationale.
        # The parameter dimension is ``lang_output_dim`` so the LightningModule
        # can hand these straight to the diffusion samplers as the pooled
        # slot of a (pooled, tokens, mask) tuple — first_cond_proj /
        # proj_lang_cond then project them into hidden_dim like any real T5
        # pooled vector.
        self.learned_embeddings = learned_embeddings
        if learned_embeddings:
            self.learned_uncond_pooled = nn.Parameter(
                torch.zeros(self.lang_output_dim)
            )
            if init_weights:
                nn.init.normal_(self.learned_uncond_pooled, std=0.02)

        # ═════════════════════════════════════════════════════════
        #  Output head
        # ═════════════════════════════════════════════════════════
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=1e-6, bias=False, elementwise_affine=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        _init_mlp(*self.out)
        self.final_norm_layer = nn.LayerNorm(hidden_dim, eps=1e-6, bias=False, elementwise_affine=True)


    def make_learned_cond_tuple(self, kind: str, batch_size: int = 1, seq_len: int = 1):
        """Build a (pooled, tokens, mask) tuple from a learned param.

        Shaped to the existing cond contract so the diffusion samplers' CFG
        concat works without special-casing:
          - pooled: (batch_size, lang_output_dim) — the learned param,
            broadcast (not detached), so gradients flow back to the param
            when this tuple is used inside a training forward.
          - tokens: (batch_size, seq_len, lang_output_dim) — all zeros; the
            mask masks them out so their values are irrelevant.
          - mask:   (batch_size, seq_len) bool, all False — fully attention-
            masks every token via the ``text_bias`` path in
            encode_text_normal.

        ``seq_len`` exists because the DFM/NEXCO ``guided_forward`` paths
        concat the uncond token sequence with the cond one along the batch
        axis, truncating uncond to ``cond_hs.size(1)``. If uncond's seq_len
        is shorter than cond's, the cat shape-mismatches. Callers building
        the tuple for inference should pass ``seq_len = args.max_length``
        (which is ≥ any cond's token length, fixed or variable-length).

        ``kind`` must be 'uncond'. Requires learned_embeddings=True.
        """
        if kind != "uncond":
            raise ValueError(f"kind must be 'uncond'; got {kind!r}")
        param = self.learned_uncond_pooled
        # ``expand`` (not ``repeat``) keeps the result a view of param so
        # backward writes a single accumulated gradient into the param.
        pooled = param.unsqueeze(0).expand(batch_size, -1)
        tokens = param.new_zeros(batch_size, seq_len, self.lang_output_dim)
        mask = torch.zeros(
            batch_size, seq_len, dtype=torch.bool, device=param.device
        )
        return (pooled, tokens, mask)

    def _embed_inputs(self, v_input: torch.Tensor, node_emb: torch.Tensor) -> torch.Tensor:
        """Project raw node features to hidden_dim. Subclasses override to
        add per-token biases (e.g., CVRP's learnable depot bias on token 0)."""
        v_pos = self.pos_embed(v_input)
        v = v_pos + node_emb
        return v


    # ════════════════════════════════════════════════════════════════
    #  Node-id encodings now live in
    #  lang_guided_routing/network/encodings/ (one NodeIdEncoding
    #  subclass per option, selected via --node_id_encoding). This
    #  static shim is kept because tests still call
    #  TSPNet._fourier_id(ids, d, dtype=...).
    # ════════════════════════════════════════════════════════════════


    def _node_embeddings(self, B, V, node_idx, device, coords=None):
        """Node identity embeddings via ``self.node_id_encoding``.

        Resolves ``node_idx`` to a ``(B, V)`` long tensor ``node_ids``
        (canonical 0..V-1 when None, with sampler batch-tiling), then
        delegates to the selected NodeIdEncoding to produce the
        ``id_dim``-wide identity feature. ``coords`` (from ``v_input``)
        only picks the autocast-correct output dtype.
        """
        if node_idx is None:
            # Fallback used by the diffusion-sampler path, where model is
            # called with the fixed (x,t,v,cond) signature and node_idx is
            # supplied out-of-band by the LightningModule.
            node_idx = getattr(self, "_ext_node_idx", None)
        if node_idx is None:
            node_ids = self._node_id_range[:V].unsqueeze(0).expand(B, -1)
        else:
            node_ids = torch.as_tensor(node_idx, device=device, dtype=torch.long)
            if node_ids.dim() == 1:
                node_ids = node_ids.unsqueeze(0).expand(B, -1)
            n0, w = node_ids.shape
            if w != V:
                raise ValueError(
                    f"node_idx width {w} != V {V}; it must align with "
                    f"v_input node rows."
                )
            if n0 != B:
                # Samplers tile the batch with `torch.cat([v, v], dim=0)`
                # (classifier-free guidance: cond block then uncond block) and
                # similar whole-batch repeats. The node graph is identical in
                # every copy, so tile node_idx the same way. repeat(k,1) ==
                # cat of k copies, matching cat([v]*k, dim=0).
                if B % n0 != 0:
                    raise ValueError(
                        f"node_idx batch {n0} does not divide v_input batch "
                        f"{B}; cannot align node ids to v_input rows."
                    )
                node_ids = node_ids.repeat(B // n0, 1)

        # Reference dtype: prefer coords (autocast-correct); fall back to
        # the input projection's weight dtype. Learnable encodings ignore
        # it and rely on autocast; deterministic ones cast to it.
        ref_dtype = (
            coords.dtype if coords is not None
            else self.pos_embed.weight.dtype
        )
        return self.node_id_encoding(node_ids, ref_dtype)


    def encode_text(self, v_input, cond_tuple, node_idx=None):
        return self.encode_text_normal(v_input, cond_tuple, node_idx=node_idx)

    def encode_text_normal(self, v_input, cond_tuple, node_idx=None):
        B, V, _ = v_input.shape

        node_emb = self._node_embeddings(B, V, node_idx, v_input.device, coords=v_input)

        v = self._embed_inputs(v_input, node_emb)


        lang_cond_emb, tok_h, tok_mask = cond_tuple
        # Pooled-language adaLN cond (None under no_adaln); joint attention text
        # stream + mask (None under no_joint_attention). See __init__ docstring.
        cond = None if self.no_adaln else self.first_cond_proj(lang_cond_emb)
        if self.no_joint_attention:
            text = None
            joint_mask = None
        else:
            _, L, _ = tok_h.shape
            text = self.proj_lang_att(tok_h)
            # Float additive mask broadcast over the query dim: SDPA keeps the Flash
            # / mem-efficient fast path. Bool masks force the math backend.
            neg_inf = torch.finfo(v.dtype).min
            text_bias = torch.where(tok_mask.bool(), v.new_zeros(()), v.new_full((), neg_inf))  # (B, L)
            node_bias = v.new_zeros(B, V)                                                       # (B, V)
            joint_mask = torch.cat([node_bias, text_bias], dim=1).view(B, 1, 1, V + L)          # (B,1,1,V+L)
        for layer in self.encoder_layers:
            v, text = layer(v, text, joint_mask, cond)
        return v, text

    def decode_light(self, v, e, timesteps, text, cond):
        v = self.mid_proj(v)
        e_bias = e.unsqueeze(1)  # (B, 1, V, V) — shared across all decoder layers
        for layer in self.decoder_layers:
            v = layer(v, e_bias)
        v = self.out(v)  # (B, V, out_channels)
        v = self.feature2logit(v)
        return v


    def decode_text(self, v, e, timesteps, text, cond):
        # Build conditioning vector
        return self.decode_light(v, e, timesteps, text, cond)


    def feature2logit(self, features: torch.Tensor) -> torch.Tensor:
        features = self.final_norm_layer(features)

        logits = torch.bmm(features, features.transpose(1, 2))
        logits = logits * (16 / self.hidden_dim)

        mask_value = 0.5 * torch.finfo(features.dtype).min
        logits.diagonal(dim1=1, dim2=2).fill_(mask_value)

        return logits
