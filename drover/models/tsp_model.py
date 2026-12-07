import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_info, rank_zero_warn
import time
from drover.conditions.condition_type import ConditionType
from drover.network.tsp_net import TSPNet
from drover.network.encodings import DEFAULT_ENCODING
from drover.network.cvrp_net import CVRPNet


from drover.diffusion.nexco import NexcoTextEncoderCategoricalDiffusionSingle


from drover.network.lang_encoder import get_tokenizer
from drover.decoding.tsp import TSPEvaluator, merge_tours
from drover.conditions.tsp import eval_cond

from typing import Union

import torch._dynamo
torch._dynamo.config.recompile_limit = 64        # generous; 32 is usually enough
torch._dynamo.config.accumulated_recompile_limit = 256  # see note below

Number = Union[int, float]


# Keys for the per-instance heatmap-quality diagnostics. Used in
# _consistency_test_step and aggregated globally + per-condition in
# _flush_consistency_metrics.
TSP_DIAG_KEYS = [
    "diag_top1_acc",
    "diag_top2_acc",
    "diag_gt_edge_mass",
    "diag_nongt_edge_mass",
    "diag_entropy",
]


def nexco_row_nll_loss(
    out: torch.Tensor,        # (B, N, N) raw logits
    adj: torch.Tensor,        # (B, N, N) ground-truth binary adjacency
    problem_type: str = 'tsp',
) -> torch.Tensor:
    """
    Per-sample row-softmax NLL on binary GT — the JAX reference loss.

        log_p = log_softmax(logits, dim=-1)
        loss_b = -(log_p * adj).mean(over N,N) * (N + 1) / 2

    Returns shape (B,). `.mean()` over the batch recovers the original scalar
    aggregate, so this is backwards-compatible at the optimizer level.

    For CVRP: drop the depot row from loss aggregation (T:none).
    """
    B, N, _ = out.shape
    log_probs = F.log_softmax(out, dim=-1)

    if problem_type == 'cvrp':
        log_probs = log_probs[:, 1:]
        target = adj[:, 1:]
    else:
        target = adj

    return -(log_probs * target).mean(dim=(-1, -2)) * ((N + 1) / 2.0)


def _resolve_encode_decode(model):
    """Return (encode_fn, decode_fn) for this model.

    encode_fn(points, cond_input) -> (v, text_or_None)
    decode_fn(v, xt, t_net, text_or_None, cond_input) -> logits
        (signature unified across all three paths; the no-text path
         ignores its `text` argument)
    """


    def encode_fn(points, cond_input):
        # may return (v, None) when light_decoder
        return model.encode_text(points, cond_input)

    def decode_fn(v, xt, t_net, text, cond_input):
        return model.decode_light(v, xt, t_net, text, cond_input)
    return encode_fn, decode_fn


def build_microsoft_ortho_param_groups(
    model: nn.Module,
    *,
    matrix_algorithm: str,
    lr: float,
    weight_decay: float,
    scalar_algorithm: str = "adamw",
    scalar_weight_decay: float = 0.0,
    embedding_weight_decay: float = 0.0,
    adamw_lr=None,
    adamw_weight_decay=None,
    force_embedding_names: tuple = (),
    force_adamw_decay_names: tuple = ("pos_embed.weight",),
):
    """
    Build parameter groups for Microsoft Dion2 / Muon.

    Robust to wrapper modules that prepend a prefix to parameter names:
        - torch.compile  -> "_orig_mod."
        - DDP            -> "module."
        - nested combos  -> "module._orig_mod.", "_orig_mod.module.", etc.

    The names in `force_embedding_names` / `force_adamw_decay_names` are matched
    against the *canonical* (un-prefixed) parameter name, so you can pass
    "pos_embed.weight" regardless of whether the model is compiled or DDP-wrapped.

    force_embedding_names:
        Param names that should be treated as embeddings (AdamW, embedding_weight_decay)
        even if they live inside an nn.Linear / other module.

    force_adamw_decay_names:
        Param names that should run AdamW with the *full* weight_decay (i.e. matrix-style
        decay) but skip the matrix optimizer. Use for layers like Linear(2, hidden_dim)
        where Newton-Schulz orthogonalization is degenerate but the layer is still a
        normal hidden transformation that benefits from decay.

    adamw_lr:
        Learning rate for the AdamW-side groups (scalar / embedding / adamw-decay).
        The matrix (Muon/Dion) group always keeps ``lr``. ``None`` -> use ``lr`` (so the
        default is byte-identical to a single shared learning rate).

    adamw_weight_decay:
        Weight decay for the generic AdamW-decay group (the ``force_adamw_decay_names``
        params, previously pinned to the full ``weight_decay``). ``None`` -> use
        ``weight_decay``. The scalar / embedding groups keep their own
        ``scalar_weight_decay`` / ``embedding_weight_decay``.
    """
    import warnings

    # Resolve the AdamW-side lr / weight_decay fallbacks. Keeping these equal to
    # lr / weight_decay reproduces the previous single-value behaviour exactly.
    adamw_lr = lr if adamw_lr is None else adamw_lr
    adamw_weight_decay = (
        weight_decay if adamw_weight_decay is None else adamw_weight_decay
    )

    if matrix_algorithm not in {"dion2", "muon"}:
        raise ValueError(
            f"matrix_algorithm must be 'dion2' or 'muon', got {matrix_algorithm}")
    if scalar_algorithm not in {"adamw", "lion"}:
        raise ValueError(
            f"scalar_algorithm must be 'adamw' or 'lion', got {scalar_algorithm}")

    # ---- prefix stripping ------------------------------------------------
    _WRAP_PREFIXES = ("_orig_mod.", "module.")

    def _canonical(name: str) -> str:
        """Strip any leading wrapper prefixes ('_orig_mod.', 'module.'), repeatedly,
        so nested wrappers like DDP-around-compile collapse to the underlying name."""
        changed = True
        while changed:
            changed = False
            for p in _WRAP_PREFIXES:
                if name.startswith(p):
                    name = name[len(p):]
                    changed = True
        return name
    # ----------------------------------------------------------------------

    force_embedding_set = set(force_embedding_names)
    force_adamw_decay_set = set(force_adamw_decay_names)

    overlap = force_embedding_set & force_adamw_decay_set
    if overlap:
        raise ValueError(
            f"Parameter names cannot be in both force_embedding_names and "
            f"force_adamw_decay_names: {sorted(overlap)}"
        )

    # Map raw (possibly-prefixed) name -> (owning_module, local_param_name).
    # We keep the raw name as the key because that's what `model.named_parameters()`
    # will yield below, so the lookup is exact.
    param_to_module = {}
    for module_name, module in model.named_modules():
        for local_name, param in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{local_name}" if module_name else local_name
            param_to_module[full_name] = (module, local_name)

    # Set of canonical names actually present in the model, used for the
    # "unknown override" warning below.
    canonical_param_names = {_canonical(n) for n in param_to_module.keys()}

    matrix_params, scalar_params, embedding_params, adamw_decay_params = [], [], [], []
    matrix_numel = scalar_numel = embedding_numel = adamw_decay_numel = 0

    seen = set()
    for raw_name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))

        canonical_name = _canonical(raw_name)
        # Module lookup uses the raw name, since param_to_module was built
        # by walking the same (wrapped) model.
        module, local_name = param_to_module.get(raw_name, (None, None))

        # Override 1: AdamW with full weight decay (e.g. pos_embed)
        if canonical_name in force_adamw_decay_set:
            adamw_decay_params.append(param)
            adamw_decay_numel += param.numel()
            continue

        # Override 2: embedding group (AdamW with embedding_weight_decay)
        if canonical_name in force_embedding_set:
            embedding_params.append(param)
            embedding_numel += param.numel()
            continue

        if isinstance(module, nn.Embedding):
            embedding_params.append(param)
            embedding_numel += param.numel()
            continue

        if isinstance(module, nn.Linear) and local_name == "weight" and param.ndim == 2:
            matrix_params.append(param)
            matrix_numel += param.numel()
            continue

        scalar_params.append(param)
        scalar_numel += param.numel()

    # Warn on overrides that don't match any actual parameter, comparing on
    # canonical names so "pos_embed.weight" matches "_orig_mod.pos_embed.weight".
    missing = (force_embedding_set | force_adamw_decay_set) - \
        canonical_param_names
    if missing:
        warnings.warn(
            f"force_*_names contains unknown parameter names: {sorted(missing)}")

    param_groups = []

    if matrix_params:
        param_groups.append({
            "params": matrix_params,
            "algorithm": matrix_algorithm,
            "lr": lr,
            "weight_decay": weight_decay,
        })

    if adamw_decay_params:
        param_groups.append({
            "params": adamw_decay_params,
            "algorithm": scalar_algorithm,
            "lr": adamw_lr,
            "weight_decay": adamw_weight_decay,   # AdamW decay (defaults to weight_decay)
        })

    if scalar_params:
        param_groups.append({
            "params": scalar_params,
            "algorithm": scalar_algorithm,
            "lr": adamw_lr,
            "weight_decay": scalar_weight_decay,
        })

    if embedding_params:
        param_groups.append({
            "params": embedding_params,
            "algorithm": scalar_algorithm,
            "lr": adamw_lr,
            "weight_decay": embedding_weight_decay,
        })

    stats = {
        "matrix_params": len(matrix_params),
        "matrix_numel": matrix_numel,
        "scalar_params": len(scalar_params),
        "scalar_numel": scalar_numel,
        "embedding_params": len(embedding_params),
        "embedding_numel": embedding_numel,
        "adamw_decay_params": len(adamw_decay_params),
        "adamw_decay_numel": adamw_decay_numel,
    }

    return param_groups, stats


def maybe_skip_nonfinite_grad_step(module, optimizer, *, enabled,
                                   device=None, distributed=None):
    """Skip an optimizer step whose gradients are non-finite (Option 3).

    When ``enabled`` is False this is a no-op and returns False, so the
    optimizer path is byte-identical to before. When enabled, it checks every
    parameter gradient for non-finite values; in DDP it all-reduces a single
    boolean (MAX) so every rank makes the SAME decision and they never desync.
    If any rank has a non-finite grad, ``optimizer.zero_grad(set_to_none=True)``
    is called so the subsequent step (and any momentum/Newton-Schulz math) is a
    no-op for this batch instead of poisoning the weights, and True is returned.

    Returns True iff the step was skipped.
    """
    if not enabled:
        return False

    local_nonfinite = False
    for p in module.parameters():
        g = p.grad
        if g is not None and not torch.isfinite(g).all():
            local_nonfinite = True
            break

    if distributed is None:
        distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )
    if distributed:
        if device is None:
            device = next(
                (p.device for p in module.parameters()), torch.device("cpu")
            )
        flag = torch.tensor(
            [1.0 if local_nonfinite else 0.0], device=device
        )
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        any_nonfinite = bool(flag.item() > 0.0)
    else:
        any_nonfinite = local_nonfinite

    if any_nonfinite:
        optimizer.zero_grad(set_to_none=True)
        return True
    return False


class TSPModel(pl.LightningModule):
    def __init__(self, param_args):
        super(TSPModel, self).__init__()
        # Persist all CLI args in the Lightning checkpoint under
        # `hyper_parameters` (and in the logger's hparams.yaml). Stored once
        # at __init__ time so every saved checkpoint carries the full run
        # config without per-step overhead. argparse.Namespace → dict for a
        # clean, picklable representation; reconstruct with
        #   argparse.Namespace(**ckpt["hyper_parameters"])
        # when loading. Subclasses (e.g. CVRPModel) inherit this via super().
        self.save_hyperparameters(vars(param_args))
        self.args = param_args
        self.diffusion_schedule = self.args.diffusion_schedule
        self.diffusion_steps = self.args.diffusion_steps
        self.complex_sent = self.args.complex_sent
        self.add_noise = self.args.add_noise

        self.gamma0 = self.args.guidance
        self.gammaT = self.args.guidance

        self.no_noise = self.args.no_noise

        self.mode = self.args.mode
        self.new_network = self.args.new_network

        self.loss_fn = nn.CrossEntropyLoss(reduction="none")
        assert self.mode in ['dfm', 'categorical', 't2t', 'fast_t2t', 'nexco'], \
            "mode should be in ['dfm', 'categorical', 't2t', 'fast_t2t', 'nexco']"
        self.out_channels = 2
        self.use_gc = getattr(param_args, 'use_gradient_checkpointing', False)
        self.model = None

        print("Self.mode is set to:", self.mode)

        self.use_ema = self.args.use_ema or self.mode == "fast_t2t_ema"

        self.tokenizer = get_tokenizer(self.args.t5_model)

        if self.args.embedding_folder is not None:
            print("Using embedding folder:", self.args.embedding_folder)
            cache_dir = os.path.join(
                self.args.embedding_folder, "embedding_cache")
        else:
            print("Using default storage path for embedding cache:",
                  self.args.storage_path)
            cache_dir = os.path.join(self.args.storage_path, "embedding_cache")
        print("Using eos token:", self.args.use_eos)
        self.cache_dir = cache_dir

        # Dataset placeholders (populated in setup())
        self.train_dataset = None
        self.test_dataset = None
        self.validation_dataset = None
        # ``uncond_embeddings`` is exposed as a @property below so that
        # --learned_embeddings can route reads through the network's
        # nn.Parameter; setup / on_load_checkpoint write this storage slot.
        self._uncond_embeddings_storage = None

        self.lam_new = self.args.lam_new
        self.gamma_new = self.args.gamma_new

        self.boundary_func = "truncate"
        self.sigma_max = self.diffusion_steps
        self.sigma_min = 0
        nexco_kwargs = dict(
            T=self.diffusion_steps,
            problem_type=getattr(self.args, 'problem_type', 'tsp'),
            depot_index=getattr(self.args, 'depot_index', 0),
            retention_schedule=getattr(
                self.args, "nexco_retention_schedule", "remaining"),
            alpha=getattr(self.args, 'nexco_alpha', 0.05),
            train_distortion=getattr(
                self.args, 'nexco_train_distortion', 'identity'),
            dummy_t_value=getattr(self.args, 'nexco_dummy_t', 0.0),
            symmetric_edges=True,
            add_noise=getattr(self.args, 'add_noise', False),
            head_type=getattr(self.args, 'nexco_head_type', 'row_softmax'),
            depot_dilution_fix=getattr(
                self.args, 'depot_dilution_fix', False),
            cfg_standard=getattr(self.args, 'cfg_standard', False),
            guidance_schedule=getattr(
                self.args, 'guidance_schedule', 'linear'),
            guidance_sigmoid_k=getattr(
                self.args, 'guidance_sigmoid_k', 0.5),
            guidance_sigmoid_m=getattr(
                self.args, 'guidance_sigmoid_m', 'auto'),
        )
        self.diffusion = NexcoTextEncoderCategoricalDiffusionSingle(
            **nexco_kwargs)

        self.las_sampler = None
        self.num_training_steps_cached = None
        self.cond_dropout = 0.2

        # Update ema weightss every n steps instead of every step (for faster training with minimal EMA staleness increase).
        self.n_step_ema = 5
        # Pre-allocated loss function with per-sample reduction (avoids a new
        # nn.Module allocation on every training step).
        # self.loss_fn_none = nn.CrossEntropyLoss(reduction='none')

        # Accumulate per-step drop values for successful cases only (categorical mode).
        # Cleared at epoch end; keyed by split name.
        self._success_drops: dict[str, list[float]] = {}
        self._best_success_drops: dict[str, list[float]] = {}
        # Accumulate dynamic-key cond metrics to log manually at epoch end (categorical mode).
        self._cond_metrics_accum: dict[str, list[float]] = {}
        # Per-step output accumulator for consistency (fast_t2t) test/val steps.
        # Keyed by split name; gathered across ranks and logged at epoch end.
        self._consistency_outputs: dict[str, list[dict]] = {}
        # Counter of route figures already saved this run; capped by
        # `args.n_print_routes`. Keyed by split.
        self._n_printed_routes: dict[str, int] = {}
        # Counter of denoising-trajectory figures saved (--show_denoinising);
        # same per-split quota convention as `_n_printed_routes`.
        self._n_denoising_figures: dict[str, int] = {}

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------
    def configure_model(self):
        # Idempotent: the Lightning Trainer calls this hook during fit, but it
        # may also have been invoked manually beforehand (e.g. by the
        # --resume_weight_only path in train.py, which builds the inner network
        # so a state_dict can be applied before training starts). Without this
        # guard a second call would replace the just-loaded weights with a
        # freshly-initialized TSPNet.
        if self.model is not None:
            return

        EncoderCls = CVRPNet if getattr(
            self.args, "problem_type", "tsp") == "cvrp" else TSPNet
        # split self.args.n_layers properly
        n_enc, n_dec = self.args.n_encoder_layers, self.args.n_decoder_layers

        # Pass num_heads only when explicitly set so an unset arg keeps the
        # network's own default (8 for TSP/CVRP).
        _num_heads = getattr(self.args, "num_heads", None)
        _num_heads_kwargs = {} if _num_heads is None else {"num_heads": _num_heads}

        # qk_norm is opt-in for TSP only (--use_norm_qk_tsp); CVRPNet hard-
        # defaults to True and must not be overridden, so the kwarg is only
        # threaded for TSPNet.
        _qk_norm_kwargs = {} if EncoderCls is CVRPNet else {
            "qk_norm": getattr(self.args, "use_norm_qk_tsp", False)
        }


        self.model = EncoderCls(
            n_encoder_layers=n_enc,
            n_decoder_layers=n_dec,
            hidden_dim=self.args.hidden_dim,
            encoder_input_dim=3 if self.args.problem_type == "cvrp" else 2,
            out_channels=self.out_channels,
            head_dim=self.args.head_dim,
            **_num_heads_kwargs,
            t5_model=self.args.t5_model,
            use_lora=self.args.use_lora,
            use_eos=self.args.use_eos,
            use_gradient_checkpointing=self.use_gc,
            dropout_rate=self.args.dropout_rate,
            use_ordinal_embedding=self.args.use_ordinal_embedding,
            use_text_encoder=self.args.use_text_encoder,
            use_light_decoder=self.args.use_light_decoder,
            **_qk_norm_kwargs,
            no_time=getattr(self.args, "no_time", False),
            node_id_encoding=getattr(
                self.args, "node_id_encoding", DEFAULT_ENCODING
            ),
            learned_embeddings=getattr(
                self.args, "learned_embeddings", False
            ),
            fp32_attention=getattr(self.args, "fp32_encoder_attention", False),
            # Architecture ablations (TSP/CVRP; CVRPNet inherits TSPNet). Both
            # default False → unchanged network, so old checkpoints load.
            no_joint_attention=getattr(self.args, "no_joint_attention", False),
            no_adaln=getattr(self.args, "no_adaln", False),
        )
        self.model = torch.compile(self.model)


    # ------------------------------------------------------------------
    # uncond embedding — learned-mode aware
    # ------------------------------------------------------------------
    # When --learned_embeddings is on, the network owns an nn.Parameter for
    # the uncond pooled vector (see TSPNet.learned_uncond_pooled). The
    # property below routes reads through
    # the network's ``make_learned_cond_tuple`` so every downstream call
    # site (CFG sampling, checkpointing) sees the *current* parameter
    # values rather than a stale snapshot. seq_len = max_length keeps the
    # dummy token sequence at least as long as any cond_input the
    # dataloader emits, so the guided_forward CFG concat (which truncates
    # uncond's L to cond's L) shape-matches.
    #
    # Setters always write to the underlying storage slot, so the existing
    # assignment-based writes in setup() / on_load_checkpoint still work
    # for the non-learned legacy path.
    @property
    def uncond_embeddings(self):
        if self._is_learned_embeddings_active():
            net = self._unwrapped_net()
            seq_len = int(getattr(self.args, "max_length", 1))
            return net.make_learned_cond_tuple(
                "uncond", batch_size=1, seq_len=seq_len,
            )
        return self._uncond_embeddings_storage


    def _is_learned_embeddings_active(self) -> bool:
        """Both the CLI flag must be on AND the network must already be built
        with the matching flag (configure_model may run lazily)."""
        net = self._unwrapped_net()
        return net is not None and getattr(net, "learned_embeddings", False)

    def _unwrapped_net(self):
        """Return the inner network, peeling torch.compile's ``_orig_mod``
        wrapper when present."""
        net = getattr(self, "model", None)
        return getattr(net, "_orig_mod", net) if net is not None else None

    def _substitute_learned_in_cond_input(
        self,
        cond_input,
        cond_types,
        cond_dropout_mask=None,
    ):
        """Replace dataloader-filled uncond pooled vectors with the
        network's learned nn.Parameter so gradients flow back during
        training and inference is consistent with what was learned.

        Slot semantics — mirrors what the dataloader's collate fills in:
          - cond_dropout_mask=True (CFG-null slot, --guide_training cfg) and
            cond_type == STANDARD rows: filled with the empty-prompt
            embedding → learned_uncond
          - Other rows carry the real language condition → left untouched.

        For every substituted row we also zero out its mask so the model
        does not attend to the dataloader's tokens (which carry the real
        empty-prompt token sequence). Pooled is the only signal the
        model should see from substituted rows.
        """
        if not self._is_learned_embeddings_active():
            return cond_input

        pooled, tokens, mask = cond_input
        if pooled.shape[0] == 0:
            return cond_input

        device = pooled.device
        pooled_dtype = pooled.dtype
        is_standard = (cond_types == ConditionType.STANDARD.value)
        if cond_dropout_mask is None:
            cond_dropout_mask = torch.zeros_like(is_standard)

        # Dropped rows share the null the sampler uses at inference
        # (learned_uncond). The mask is all-False unless --cond_dropout > 0,
        # so CRG training (STANDARD rows only) is unchanged.
        is_uncond_slot = is_standard | cond_dropout_mask.bool()

        # DDP + static_graph requires the same set of parameters to receive
        # gradients on every iteration. Gating these torch.where calls on
        # ``is_*_slot.any()`` would drop the learned params out of the
        # autograd graph on batches with no matching rows, desynchronizing
        # the static graph (and across ranks on the first iteration). Keep
        # them in-graph unconditionally — torch.where with an all-False
        # mask returns ``pooled`` unchanged while still creating the
        # backward edge to the param (with zero gradient contribution).
        net = self._unwrapped_net()
        learned_unc = net.learned_uncond_pooled.to(
            device=device, dtype=pooled_dtype,
        )
        new_pooled = torch.where(
            is_uncond_slot.unsqueeze(-1),
            learned_unc.unsqueeze(0).expand_as(pooled),
            pooled,
        )

        substituted = is_uncond_slot
        new_mask = mask.clone()
        new_mask[substituted] = False
        return (new_pooled, tokens, new_mask)

    def setup(self, stage=None):
        # Embeddings loaded from a checkpoint (via on_load_checkpoint) win over
        # the datamodule's freshly-derived ones. The fresh embedding for `""`
        # can drift across jobs (bf16 / HF weight reinit), which silently
        # breaks STANDARD inference for any model trained against the original
        # vector. See recover_uncond.py for how legacy ckpts get their values
        # filled in.
        #
        # When --learned_embeddings is on, the property accessors route
        # reads through the network's nn.Parameters, so the dm-derived
        # tuples are never consulted at inference. We still leave the
        # storage slots populated for compatibility with any non-learned
        # code path that may share this LightningModule.
        dm = self.trainer.datamodule
        if self._uncond_embeddings_storage is None:
            self._uncond_embeddings_storage = dm.uncond_embeddings

    def on_save_checkpoint(self, checkpoint):
        # Persist the uncond vector with the weights so any future
        # load_from_checkpoint / trainer.test on a fresh node reuses the exact
        # tensors this model was trained against. In --learned_embeddings
        # mode the learned nn.Parameters are already part of the model's
        # state_dict, so skip the redundant top-level entries (and avoid
        # accidentally pinning a stale param snapshot beside the live one).
        if self._is_learned_embeddings_active():
            return
        if self._uncond_embeddings_storage is not None:
            checkpoint["uncond_embeddings"] = tuple(
                t.detach().cpu().contiguous() for t in self._uncond_embeddings_storage
            )

    def on_load_checkpoint(self, checkpoint):
        # Legacy path only; in --learned_embeddings mode the values come
        # from the network state_dict and these top-level keys are absent.
        uncond = checkpoint.get("uncond_embeddings")
        if uncond is not None:
            self._uncond_embeddings_storage = tuple(uncond)


    def _nexco_training_step_new_network(self, batch, batch_idx):
        """
        NEXCO TOC training step.

        Eq. 6 of the paper: sample two random corruption levels (t1, t2),
        apply the absorbing forward at both, run the network on each, and
        supervise both predictions toward x*. Time-agnostic: the network
        receives a fixed dummy timestep at both forward passes, so the only
        information it has about the corruption level is the mask density of
        its input xt.

        Loss head matches the DFM step: row-softmax KL against the row-
        normalized adjacency. For CVRP we drop the depot row from loss
        aggregation (T:none, same as the DFM step).
        """
        _, points, adj_matrix, _, cond_input, cond_types, _, _, cond_dropout_mask, node_idx = batch
        cond_input = self._substitute_learned_in_cond_input(
            cond_input, cond_types, cond_dropout_mask,
        )
        self._set_net_node_idx(node_idx)

        B = points.shape[0]
        device = points.device

        # Encode once, decode twice (saves a full pass of the language encoder).
        encode_fn, decode_raw_fn = _resolve_encode_decode(self.model)
        v_enc, text_enc = encode_fn(points, cond_input)

        # Sample two corruption levels for TOC.
        # If loss-aware sampling is enabled, draw (t1, t2) jointly from the EMA
        # grid; otherwise fall back to the original i.i.d. distortion path.
        # Note: LAS bypasses --nexco_train_distortion on purpose — the grid is
        # defined in uniform-t space.
        if getattr(self, 'las_sampler', None) is not None:
            t1, t2 = self.las_sampler.sample(
                B, device=device, eps_t=self.diffusion.eps)
        else:
            train_dist = getattr(
                self.args, 'nexco_train_distortion', 'identity')
            t1, t2 = self.diffusion.sample_t_double(
                B, device=device, distortion=train_dist)

        # Absorbing forward: every xt is a strict subset of x*.
        adj_matrix_onehot = torch.stack([1.0 - adj_matrix, adj_matrix], dim=-1)

        N = adj_matrix_onehot.shape[-1]
        E = N * (N - 1) // 2
        u = torch.rand(B, E, device=adj_matrix_onehot.device)
        xt1, xt2 = self.diffusion.get_xt_double(adj_matrix_onehot, t1, t2, u=u)


        # Time-agnostic: same dummy t for both forwards.
        t_net1 = self.diffusion._to_net_time(t1).float()
        t_net2 = self.diffusion._to_net_time(t2).float()
        xt1_input = xt1
        xt2_input = xt2

        out1 = decode_raw_fn(v_enc, xt1_input, t_net1, text_enc, cond_input)
        out2 = decode_raw_fn(v_enc, xt2_input, t_net2, text_enc, cond_input)
        if isinstance(out1, tuple):
            out1 = out1[0]
        if isinstance(out2, tuple):
            out2 = out2[0]

        # Row-softmax KL loss against row-normalized GT (matches DFM head).


        pt = getattr(self.args, "problem_type", "tsp")
        loss_t1_per_sample = nexco_row_nll_loss(
            out1, adj_matrix, problem_type=pt)
        loss_t2_per_sample = nexco_row_nll_loss(
            out2, adj_matrix, problem_type=pt)
        loss = loss_t1_per_sample.mean() + loss_t2_per_sample.mean()

        # Logging — split of the per-sample loss by CFG role, mirroring
        # _substitute_learned_in_cond_input: uncond rows (STANDARD, or dropped
        # by --cond_dropout) and cond rows (language, not dropped).
        mask_std = (cond_types == ConditionType.STANDARD.value)
        dropped = (
            cond_dropout_mask.bool()
            if cond_dropout_mask is not None
            else torch.zeros_like(mask_std)
        )
        is_uncond = mask_std | dropped
        is_cond = (~mask_std) & (~dropped)

        # One consistent per-sample loss for every branch (both TOC terms), so
        # cond / uncond are directly comparable.
        loss_ps = loss_t1_per_sample + loss_t2_per_sample

        def _branch_mean(m):
            mf = m.float()
            return (loss_ps * mf).sum() / mf.sum().clamp(min=1)

        # Cheap per-step telemetry: scalar losses + branch split. The heavy
        # calibration probes below run only on log-emit steps because at small
        # N they otherwise dominate step time (full softmax over (B, N, N),
        # CVRP inference-pipeline depot probe, many GPU torch.quantile sorts).
        with torch.no_grad():
            log_payload = {
                "train/loss":          loss,
                "train/loss_t1":       loss_t1_per_sample.mean(),
                "train/loss_t2":       loss_t2_per_sample.mean(),
                "train/cond_loss":     _branch_mean(is_cond),
                "train/non_cond_loss": _branch_mean(is_uncond),
                "debug/per_cond":      is_cond.float().mean(),
                "debug/per_non_cond":  is_uncond.float().mean(),
                "debug/per_dropped":   dropped.float().mean(),
                "debug/t1_mean":       t1.mean(),
                "debug/t2_mean":       t2.mean(),
                "debug/xt1_mask_density": xt1.mean(),
                "debug/xt2_mask_density": xt2.mean(),
            }

        calib_interval = max(
            1, int(getattr(self.args, "calib_log_interval", 50))
        )
        if (batch_idx % calib_interval) == 0:
            with torch.no_grad():
                is_cvrp = getattr(self.args, "problem_type", "tsp") == "cvrp"
                # Keep the full N×N logits — the inference-style probe below needs
                # them before any row slicing (the depot-row transpose and the
                # prob-space symmetrize both require the square matrix).
                out1_full = out1
                out2_full = out2
                if is_cvrp:
                    # For CVRP, boundary rows (depot) are always zero and add no signal,
                    # so we evaluate calibration only on customer rows (T:none).
                    # NOTE: with the sigmoid head, depot edges are independent and
                    # informative — but we still slice them out here so that the
                    # calibration metrics are directly comparable across head types.
                    adj_calib = adj_matrix[:, 1:]
                    out1_calib = out1[:, 1:, :]
                    out2_calib = out2[:, 1:, :]
                else:
                    adj_calib = adj_matrix
                    out1_calib = out1
                    out2_calib = out2
                # the same p1 you use at inference
                p1 = (torch.softmax(out1_calib, dim=-1) * 2).float()
                p2 = (torch.softmax(out2_calib, dim=-1) * 2).float()
                p1 = p1.clamp(0, 1)
                p2 = p2.clamp(0, 1)

                gt_bool = (adj_calib > 0.5)
                triu = torch.triu(torch.ones_like(gt_bool), diagonal=1) > 0
                # Depot column = column 0 of the row-sliced matrix (customer→depot edges).
                # No triu mask: the depot row was already removed, so each customer↔depot
                # edge is counted exactly once. Using `gt_bool & triu` here would shape-
                # mismatch and (since col 0 sits in the lower triangle) filter out everything.
                p1_depot_column = p1[:, :, 0]
                p2_depot_column = p2[:, :, 0]
                depot_gt = gt_bool[:, :, 0]

                p1_depot_gt = p1_depot_column[depot_gt]
                p1_depot_no = p1_depot_column[~depot_gt]

                p2_depot_gt = p2_depot_column[depot_gt]
                p2_depot_no = p2_depot_column[~depot_gt]

                # Cache the four depot means: each appears twice in the
                # payload (once raw, once as margin). Computing once keeps
                # the GPU sort/reduce count down.
                p1_depot_gt_m = p1_depot_gt.mean()
                p1_depot_no_m = p1_depot_no.mean()
                p2_depot_gt_m = p2_depot_gt.mean()
                p2_depot_no_m = p2_depot_no.mean()

                log_payload.update({
                    "debug/t1_p10":  t1.quantile(0.1),
                    "debug/t1_p90":  t1.quantile(0.9),
                    "calib/p1_depot_at_gt_mean": p1_depot_gt_m,
                    "calib/p1_depot_at_no_mean": p1_depot_no_m,
                    "calib/p2_depot_at_gt_mean": p2_depot_gt_m,
                    "calib/p2_depot_at_no_mean": p2_depot_no_m,
                    "calib/p1_depot_margin": p1_depot_gt_m - p1_depot_no_m,
                    "calib/p2_depot_margin": p2_depot_gt_m - p2_depot_no_m,
                })

                # Inference-style depot probe: applies the full _to_prob pipeline
                # (logit-space symmetrize → diag mask → row-softmax*2 → depot-row
                # substitution → prob-space symmetrize) to the same logits. If
                # p1_infer_depot_at_gt_mean ≪ p1_depot_at_gt_mean on the same
                # batch, the inference pipeline is destroying the depot column
                # (most likely the logit-space symmetrize averaging the trained
                # depot column with the untrained depot row).
                if is_cvrp:
                    N_full = out1_full.shape[-1]
                    diag_full = torch.eye(
                        N_full, dtype=torch.bool, device=out1_full.device,
                    ).unsqueeze(0)
                    depot_mask_full = torch.zeros(
                        B, N_full, dtype=torch.bool, device=out1_full.device,
                    )
                    depot_mask_full[:, 0] = True
                    depot_row_mask = depot_mask_full.unsqueeze(
                        -1).expand(-1, -1, N_full)
                    mask_val_full = 0.9 * torch.finfo(out1_full.dtype).min

                    def _infer_pipeline(o):
                        o_sym = 0.5 * (o + o.transpose(-1, -2))
                        o_sym = o_sym.masked_fill(diag_full, mask_val_full)
                        p_inf = (torch.softmax(o_sym, dim=-1)
                                 * 2.0).float().clamp(0, 1)
                        p_inf = torch.where(
                            depot_row_mask, p_inf.transpose(-1, -2), p_inf)
                        p_inf = 0.5 * (p_inf + p_inf.transpose(-1, -2))
                        return p_inf.masked_fill(diag_full, 0.0)

                    p1_infer_full = _infer_pipeline(out1_full)
                    p2_infer_full = _infer_pipeline(out2_full)
                    # Row-slice the depot row so the comparison matches the
                    # existing customer-row-only probe above (depot_gt has shape
                    # (B, N-1) from gt_bool[:, :, 0] after the row slice).
                    p1_infer_depot_column = p1_infer_full[:, 1:, 0]
                    p2_infer_depot_column = p2_infer_full[:, 1:, 0]
                    p1_infer_gt_m = p1_infer_depot_column[depot_gt].mean()
                    p1_infer_no_m = p1_infer_depot_column[~depot_gt].mean()
                    p2_infer_gt_m = p2_infer_depot_column[depot_gt].mean()
                    p2_infer_no_m = p2_infer_depot_column[~depot_gt].mean()
                    log_payload.update({
                        "calib/p1_infer_depot_at_gt_mean": p1_infer_gt_m,
                        "calib/p1_infer_depot_at_no_mean": p1_infer_no_m,
                        "calib/p2_infer_depot_at_gt_mean": p2_infer_gt_m,
                        "calib/p2_infer_depot_at_no_mean": p2_infer_no_m,
                        "calib/p1_infer_depot_margin": p1_infer_gt_m - p1_infer_no_m,
                        "calib/p2_infer_depot_margin": p2_infer_gt_m - p2_infer_no_m,
                    })

                # Per-time-bin calibration: split p1/p2 by the t value of the sample
                # they came from. Lets us see whether the model is well-calibrated in
                # the easy (low-t) vs. hard (high-t) regimes separately.
                #
                # Build the edge/no-edge selection once per predictor instead
                # of re-indexing inside a (predictor × bin) loop. Each call to
                # `p_tensor[bin_mask]` was triggering a fresh GPU index_select
                # + boolean-mask kernel; the flat layout below shares
                # `gt_flat` / `no_flat` across all 5 t-bins for each predictor.
                t_bins = (
                    (0.0, 0.2), (0.2, 0.5), (0.5, 0.8),
                    (0.8, 1.0), (0.95, 1.0),
                )
                edge_mask = gt_bool & triu
                no_edge_mask = (~gt_bool) & triu
                # Expand the per-sample t value to per-edge so we can mask
                # the flat (B*E,) buffers directly. `t_per_edge_*` is (B, N, N)
                # but only the triu entries matter — flatten by selecting
                # `edge_mask` / `no_edge_mask` rows of the same broadcast.
                for t_val, p_tensor, suffix in (
                    (t1, p1, "p1"),
                    (t2, p2, "p2"),
                ):
                    t_per_edge = t_val.view(-1, 1, 1).expand_as(p_tensor)
                    p_gt = p_tensor[edge_mask]
                    p_no = p_tensor[no_edge_mask]
                    t_gt = t_per_edge[edge_mask]
                    t_no = t_per_edge[no_edge_mask]
                    for lo, hi in t_bins:
                        tag = f"calib_{suffix}_t{lo:.1f}_{hi:.1f}"
                        m_gt = (t_gt >= lo) & (t_gt < hi)
                        m_no = (t_no >= lo) & (t_no < hi)
                        p_gt_bin = p_gt[m_gt]
                        p_no_bin = p_no[m_no]
                        gt_has = p_gt_bin.numel() > 0
                        no_has = p_no_bin.numel() > 0
                        if gt_has:
                            gt_mean = p_gt_bin.mean()
                            log_payload[f"{tag}/p_gt_mean"] = gt_mean
                            log_payload[f"{tag}/p_gt_p10"] = p_gt_bin.quantile(
                                0.1)
                        if no_has:
                            no_mean = p_no_bin.mean()
                            log_payload[f"{tag}/p_no_mean"] = no_mean
                            log_payload[f"{tag}/p_no_p99"] = p_no_bin.quantile(
                                0.99)
                        if gt_has and no_has:
                            log_payload[f"{tag}/margin"] = gt_mean - no_mean

        self.log_dict(
            log_payload,
            on_step=True, on_epoch=False, prog_bar=False, sync_dist=False,
        )

        return loss


    # ------------------------------------------------------------------
    # Training epoch hook (update DistributedSampler seed)
    # ------------------------------------------------------------------

    def on_train_epoch_start(self):
        dm = self.trainer.datamodule
        if dm is not None and hasattr(dm, "set_train_epoch"):
            dm.set_train_epoch(self.current_epoch)

    # ------------------------------------------------------------------
    # Training steps
    # ------------------------------------------------------------------


    def on_before_optimizer_step(self, optimizer):
        """
        Hook called after the backward pass but before the optimizer step.
        This is the correct place to check for missing gradients.
        """
        # Option 3: skip this optimizer step (and EMA update) when any gradient
        # is non-finite, so a rare bf16-backward NaN is survived instead of
        # poisoning the weights / spreading through the optimizer + all-reduce.
        # No-op (and byte-identical to before) unless --skip_nonfinite_grads.
        if maybe_skip_nonfinite_grad_step(
            self, optimizer,
            enabled=getattr(self.args, "skip_nonfinite_grads", False),
            device=self.device,
        ):
            self._n_nonfinite_skips = getattr(
                self, "_n_nonfinite_skips", 0) + 1
            # Tell the EMA callback to skip THIS step's shadow update (the live
            # weights were not updated, so the EMA would otherwise lerp toward a
            # stale/clean state — harmless, but skipping keeps the bookkeeping
            # exact). Reset by the callback after one use.
            self._skip_ema_update_once = True
            rank_zero_warn(
                f"[skip_nonfinite_grads] step {self.global_step}: non-finite "
                f"gradient detected — zeroed grads and skipped this optimizer "
                f"step (total skipped: {self._n_nonfinite_skips})."
            )
            return


        #     if unused_params:
        #         # from pytorch_lightning.utilities import rank_zero_warn
        #         rank_zero_warn(
        #             f"Step {self.global_step}: The following parameters have requires_grad=True "
        #             f"but received no gradients: {unused_params}"
        #         )
        # # else:
        #     rank_zero_info(f"Step {self.global_step}: All parameters with requires_grad=True have gradients computed.")
        # Optional: You can add an else block here to print a success message,
        # but it might get spammy every step!


    # ------------------------------------------------------------------


    def training_step(self, batch, batch_idx):
        return self._nexco_training_step_new_network(batch, batch_idx)


    # ------------------------------------------------------------------
    # Evaluation steps
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_diagnostics(final_p1: torch.Tensor, gt_adj: torch.Tensor) -> dict:
        """Per-instance heatmap quality diagnostics for TSP.

        TSP has no depot; every node lies on a single Hamiltonian cycle and
        therefore has exactly two GT neighbors. Metrics:
          - diag_top1_acc: row argmax is one of the 2 GT neighbors.
          - diag_top2_acc: top-2 row indices exactly equal the 2 GT neighbors.
          - diag_gt_edge_mass: mean per-row mass on the 2 GT edges (~1.0 at optimum).
          - diag_nongt_edge_mass: mean per-row mass on non-GT edges (excluding self).
          - diag_entropy: mean per-row entropy of normalized softmax (sharpness proxy).

        Args:
            final_p1: (N, N) tensor — final-step p1 for one instance.
            gt_adj:   (N, N) tensor — ground-truth adjacency (cycle edges = 1).
        """
        N = final_p1.shape[0]
        gt_mask = (gt_adj > 0).float()

        # Mask self-loops out of argmax — the diagonal is not a valid edge.
        scores = final_p1.clone()
        scores.fill_diagonal_(-float("inf"))

        top1_correct = 0
        top2_correct = 0
        n_rows = 0
        for i in range(N):
            gt_neighbors_set = set(
                (gt_adj[i] > 0).nonzero(as_tuple=True)[0].tolist()
            )
            if not gt_neighbors_set:
                continue
            top1 = int(scores[i].argmax().item())
            if top1 in gt_neighbors_set:
                top1_correct += 1
            if len(gt_neighbors_set) >= 2:
                top2 = set(scores[i].topk(2).indices.tolist())
                if top2 == gt_neighbors_set:
                    top2_correct += 1
            n_rows += 1

        top1_acc = top1_correct / max(n_rows, 1)
        top2_acc = top2_correct / max(n_rows, 1)

        # Mass-based: per-row mass on GT edges (2 per row at optimum) vs non-GT
        # edges (excluding self-loops on the diagonal).
        gt_mass_per_row = (final_p1 * gt_mask).sum(dim=-1)
        diag_self = torch.diagonal(final_p1)
        nongt_mass_per_row = (final_p1 * (1 - gt_mask)).sum(dim=-1) - diag_self
        gt_edge_mass = float(gt_mass_per_row.mean().item())
        nongt_edge_mass = float(nongt_mass_per_row.mean().item())

        # Per-row entropy of normalized p1.
        p1_norm = final_p1 / final_p1.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        entropy_per_row = - \
            (p1_norm * (p1_norm.clamp(min=1e-9)).log()).sum(dim=-1)
        avg_entropy = float(entropy_per_row.mean().item())

        return {
            "diag_top1_acc":        top1_acc,
            "diag_top2_acc":        top2_acc,
            "diag_gt_edge_mass":    gt_edge_mass,
            "diag_nongt_edge_mass": nongt_edge_mass,
            "diag_entropy":         avg_entropy,
        }

    def _get_coord_scale(self, split: str, instance_id) -> float:
        """Per-instance scale that maps normalized → original coord units.

        `original_cost = scale * normalized_cost`. Returns 1.0 if the data
        module didn't attach `pre_coord_scales` (the no-op coord_normalize
        case, or data-module variants that haven't been wired). Looks up
        the per-instance scale by global sample index.
        """
        try:
            dm = self.trainer.datamodule
        except Exception:
            return 1.0
        if dm is None:
            return 1.0
        ds = getattr(dm, "test_dataset", None) if split == "test" else getattr(
            dm, "val_dataset", None)
        if ds is None:
            return 1.0
        scales = getattr(ds, "pre_coord_scales", None)
        if scales is None:
            return 1.0
        try:
            idx = int(instance_id.item() if hasattr(
                instance_id, "item") else instance_id)
        except Exception:
            return 1.0
        if idx < 0 or idx >= len(scales):
            return 1.0
        return float(scales[idx])

    def _get_instance_name(self, split: str, instance_id):
        """Benchmark stem of a sample (its data line's trailing " NAME <stem>" tag).

        Looks up ``pre_instance_names`` / ``get_instance_name`` on the split's
        data store by global sample index -- the same mechanism as
        _get_coord_scale. Returns None for ordinary (untagged) datasets or
        data-module variants that don't expose the store, so callers can
        treat "no names" as "no per-instance benchmark results".
        """
        try:
            dm = self.trainer.datamodule
        except Exception:
            return None
        if dm is None:
            return None
        ds = getattr(dm, "test_dataset", None) if split == "test" else getattr(
            dm, "val_dataset", None)
        if ds is None:
            return None
        try:
            idx = int(instance_id.item() if hasattr(
                instance_id, "item") else instance_id)
        except Exception:
            return None
        names = getattr(ds, "pre_instance_names", None)
        if names is not None:
            return names[idx] if 0 <= idx < len(names) else None
        getter = getattr(ds, "get_instance_name", None)
        if getter is None:
            return None
        try:
            return getter(idx)
        except Exception:
            return None

    def _export_instance_results(self, split: str, all_outputs):
        """Per-instance benchmark CSVs for NAME-tagged splits (TSPLIB / CVRPLIB).

        Aggregates the flushed eval records per condition and instance (see
        lang_guided_routing/utils/instance_results.py for the columns), writes
        one CSV per condition plus a combined one under
        ``<instance_results_dir>/<wandb_logger_name>/`` on rank 0, uploads the
        files to the wandb run and logs them as wandb Tables.  No-op for
        ordinary datasets (no tags).  Returns the output directory or None.

        Gap columns: ``average_gap`` / ``standard_deviation_gap`` (and the
        ``best_*`` variants) are taken over the SUCCESSFUL samples of an
        instance only -- the per-instance analogue of ``success_greedy_drop``
        -- and ``average_penalized_gap`` / ``standard_deviation_penalized_gap``
        over all samples with every failed sample charged a gap of 100
        (``instance_results.PENALIZED_GAP_FAILURE``).
        """
        from drover.utils.instance_results import (
            aggregate_instance_results,
            tagged_records,
            write_instance_result_csvs,
        )
        rows_by_cond = aggregate_instance_results(all_outputs)
        if not rows_by_cond:
            return None
        n_tagged = len(tagged_records(all_outputs))
        if n_tagged != len(all_outputs):
            rank_zero_warn(
                f"[instance_results] {split}: {len(all_outputs) - n_tagged} of "
                f"{len(all_outputs)} records carry no NAME tag and are left out "
                f"of the per-instance CSVs.")
        trainer = getattr(self, "trainer", None)
        if trainer is not None and not getattr(trainer, "is_global_zero", True):
            return None  # every rank holds the same records; rank 0 writes
        args = getattr(self, "args", None)
        base = getattr(args, "instance_results_dir", None) or "./instance_results"
        run_name = getattr(args, "wandb_logger_name", None) or "run"
        out_dir = os.path.join(base, str(run_name))
        paths, combined = write_instance_result_csvs(rows_by_cond, out_dir, split)
        n_inst = sum(len(r) for r in rows_by_cond.values())
        rank_zero_info(
            f"[instance_results] {split}: wrote {len(paths)} per-condition CSVs "
            f"({n_inst} instance rows) + combined file -> {out_dir}")
        self._upload_instance_results(
            split, rows_by_cond, list(paths.values()) + [combined], out_dir)
        return out_dir

    def _dump_test_records(self, split: str, all_outputs):
        """--dump_test_records DIR: write the gathered per-instance records of
        the test split to DIR/<wandb_logger_name>.jsonl on rank 0, so two
        checkpoints can be compared instance by instance."""
        out_dir = getattr(self.args, "dump_test_records", None)
        if not out_dir or split != "test":
            return
        trainer = getattr(self, "trainer", None)
        if trainer is not None and not getattr(trainer, "is_global_zero", True):
            return
        os.makedirs(out_dir, exist_ok=True)
        name = getattr(self.args, "wandb_logger_name", None) or "run"
        path = os.path.join(out_dir, f"{name}.jsonl")
        with open(path, "w") as fh:
            for o in all_outputs:
                fh.write(json.dumps(o) + "\n")
        rank_zero_info(f"[dump_test_records] {len(all_outputs)} records -> {path}")

    def _upload_instance_results(self, split, rows_by_cond, files, out_dir):
        """Upload the CSVs to the wandb run (Files tab) and log them as Tables."""
        from drover.utils.instance_results import (
            COLUMNS,
            COMBINED_COLUMNS,
            table_rows,
        )
        logger = getattr(self, "logger", None)
        exp = getattr(logger, "experiment", None) if logger is not None else None
        if exp is None or not hasattr(exp, "save"):
            return  # no wandb run (e.g. --debug): local files only
        try:
            for path in files:
                exp.save(path, base_path=out_dir, policy="now")
        except Exception as exc:  # never fail an evaluation over an upload
            rank_zero_warn(f"[instance_results] wandb file upload failed: {exc}")
        log_table = getattr(logger, "log_table", None)
        if log_table is None:
            return
        try:
            for cond, rows in rows_by_cond.items():
                log_table(key=f"{split}_instance_results/{cond}",
                          columns=COLUMNS, data=table_rows(rows))
            combined_rows = [row for cond, rows in rows_by_cond.items()
                             for row in table_rows(rows, cond=cond)]
            log_table(key=f"{split}_instance_results/all_conditions",
                      columns=COMBINED_COLUMNS, data=combined_rows)
        except Exception as exc:
            rank_zero_warn(f"[instance_results] wandb table logging failed: {exc}")

    def _maybe_save_route_figure(
        self,
        problem: str,
        split: str,
        np_points,
        route,
        raw_cond,
        cond_label: str,
        instance_id,
        demands=None,
        success=None,
        success_score=None,
    ):
        """Save a PNG route figure if the per-split print quota isn't full yet.

        Returns the saved file path or None if printing is disabled / quota
        exhausted. `problem` is 'tsp' or 'cvrp'. `success` should be 0/1/bool
        for conditional instances (drawn as a green/red badge) or None for
        unconditional ones (no badge).
        """
        n_target = int(getattr(self.args, "n_print_routes", 0) or 0)
        folder = getattr(self.args, "print_folder", None)
        if n_target <= 0 or not folder:
            return None
        seen = self._n_printed_routes.get(split, 0)
        if seen >= n_target:
            return None

        try:
            from lang_guided_routing.utils.route_figures import plot_tsp_route, plot_cvrp_route
        except Exception as e:  # noqa: BLE001 — never crash eval over plotting.
            rank_zero_info(f"[route_figures] import failed: {e}; skipping.")
            return None

        try:
            inst_id = (
                int(instance_id.item()) if hasattr(instance_id, "item")
                else int(instance_id)
            )
        except Exception:
            inst_id = seen

        rank_id = int(getattr(self, "global_rank", 0) or 0)
        fname = (
            f"{problem}_{split}_rank{rank_id}_idx{inst_id:06d}_{seen:04d}.png"
        )
        save_path = os.path.join(folder, fname)
        title = f"{problem.upper()} | split={split} | inst={inst_id} | cond={cond_label}"

        try:
            if problem == "cvrp":
                plot_cvrp_route(
                    np_points, demands, route, raw_cond,
                    save_path=save_path, title=title,
                    success=success, success_score=success_score,
                )
            else:
                plot_tsp_route(
                    np_points, route, raw_cond,
                    save_path=save_path, title=title,
                    success=success, success_score=success_score,
                )
        except Exception as e:  # noqa: BLE001
            rank_zero_info(f"[route_figures] plot failed for {fname}: {e}")
            return None

        self._n_printed_routes[split] = seen + 1
        return save_path


    def _nexco_test_step_tsp(self, batch, batch_idx, split: str = "test"):
        """NEXCO-specific TSP test step. Mirrors ``_nexco_test_step_cvrp`` on
        the CVRP side: encode runs once per instance inside diffusion.sample
        (via the new ``parallel_sampling=P`` kwarg), the projector samples
        the per-step commits stochastically when P > 1, and the per-instance
        aggregate is "lowest gap among candidates that satisfied the
        command" with fallback to the global cost-minimum when none do.
        """
        device = batch[1].device
        real_batch_idx, points, adj_matrix, gt_tour, cond_input, condition_type, raw_cond, extra_str, node_idx = batch

        N = points.shape[1]
        P = self.args.parallel_sampling

        is_uncond_mask = (condition_type == ConditionType.STANDARD.value)
        # --learned_embeddings substitution (see _consistency_test_step).
        cond_input = self._substitute_learned_in_cond_input(
            cond_input, condition_type, cond_dropout_mask=None,
        )
        pooled, tokens, mask = cond_input

        for group_label, group_idx in [
            ('cond',   (~is_uncond_mask).nonzero(as_tuple=True)[0]),
            ('uncond', is_uncond_mask.nonzero(as_tuple=True)[0]),
        ]:
            if len(group_idx) == 0:
                continue

            Bg = len(group_idx)
            points_g = points[group_idx]
            adj_matrix_g = adj_matrix[group_idx]

            # Same convention as CVRP nexco: don't pre-repeat by P; the
            # network's _node_embeddings tiles node_idx by 2 to match the
            # cfg cond+uncond block built inside encode_text.
            if node_idx is not None:
                ni_g = node_idx[group_idx]
                self._set_net_node_idx(ni_g)
            else:
                self._set_net_node_idx(None)

            if group_label == 'uncond':
                cond_g = (
                    pooled[group_idx].to(device),
                    tokens[group_idx].to(device),
                    mask[group_idx].to(device),
                )
                gamma0, gammat = 0, 0
            else:
                cond_g = (
                    pooled[group_idx].to(device),
                    tokens[group_idx].to(device),
                    mask[group_idx].to(device),
                )
                gamma0 = self.gamma0
                gammat = self.gammaT

            final_states_seq: list[torch.Tensor] = []
            # Full per-step trajectory of the last sequential sample, kept
            # only when --show_denoinising needs it (CPU copy per group).
            log_dict: dict = {}
            return_log_dict = bool(
                getattr(self.args, 'return_log_dict', False))
            t0_sample = time.time()
            with torch.no_grad():
                for _ in range(self.args.sequential_sampling):
                    # NAE starts from x_1 = 0; xt is ignored by sample().
                    xt = torch.zeros_like(adj_matrix_g, dtype=torch.long)
                    sample_kwargs = dict(
                        model=self.inference_model,
                        xt=xt,
                        v=points_g,
                        inference_step=self.args.inference_diffusion_steps,
                        inference_schedule=self.args.inference_schedule,
                        device=device,
                        cond=cond_g,
                        uncond=self.uncond_embeddings,
                        gamma0=gamma0,
                        gammaT=gammat,
                        return_log_dict=return_log_dict,
                        adj_matrix=adj_matrix_g,
                        parallel_sampling=P,
                        stochastic_tau=float(
                            getattr(self.args, "nexco_stochastic_tau", 0.5)),
                    )

                    sample_out = self.diffusion.sample(**sample_kwargs)
                    if return_log_dict:
                        xt_history, log_dict = sample_out
                    else:
                        xt_history = sample_out
                        log_dict = {}
                    T_steps = self.args.inference_diffusion_steps
                    xt_history = xt_history.reshape(T_steps, Bg * P, N, N)
                    final_states_seq.append(xt_history[-1].float().cpu())
            # Per-group diffusion-sampling wall time, amortized per instance.
            sample_time_per_inst = (time.time() - t0_sample) / max(Bg, 1)

            for gi, b in enumerate(group_idx.tolist()):
                np_points_b = points[b].cpu().numpy()
                np_gt_tour_b = gt_tour[b].cpu().numpy()
                tsp_solver = TSPEvaluator(np_points_b)
                gt_cost = tsp_solver.evaluate(np_gt_tour_b)

                # Decode every (sequential * P) final state into a tour.
                candidate_tours: list[np.ndarray] = []
                for final_states in final_states_seq:
                    # (Bg*P, N, N) → (P, N, N) for this instance.
                    states_b = final_states.reshape(Bg, P, N, N)[gi]
                    adj_b = states_b.numpy() + 1e-6  # (P, N, N)
                    tours_b, _ = merge_tours(
                        adj_b, np_points_b,
                        parallel_sampling=P,
                        no_dist_div=getattr(self.args, 'no_dist_div', False),
                    )
                    candidate_tours.extend(tours_b)

                # Diagnostics on the first parallel sample of the last
                # sequential sample (same convention as the CVRP path).
                final_p1 = final_states_seq[-1].reshape(Bg, P, N, N)[gi, 0]
                gt_adj_t = adj_matrix[b].cpu()
                last_diag_metrics = self._compute_diagnostics(
                    final_p1, gt_adj_t)

                all_costs = [tsp_solver.evaluate(t) for t in candidate_tours]
                arg_min = int(np.argmin(all_costs))
                last_cost = float(all_costs[-1])

                # ── 2-opt refinement (standard / uncond condition only) ──
                # Refine every candidate tour with the C++ kernel, then let
                # the existing best-pick logic re-select among the improved
                # ones. Skipped for conditional instances because constraint
                # satisfaction can flip when the tour is locally rewritten.
                two_opt_iters_cfg = int(getattr(
                    self.args, 'two_opt_iterations', 0))
                two_opt_time = 0.0
                two_opt_best_cost_reduction = 0.0
                two_opt_last_cost_reduction = 0.0
                pre_two_opt_best_cost = float(all_costs[arg_min])
                pre_two_opt_last_cost = last_cost
                two_opt_applied = (
                    two_opt_iters_cfg > 0 and bool(is_uncond_mask[b])
                )
                if two_opt_applied:
                    from drover.diffusion.projections.two_opt import (
                        two_opt_tsp_batch,
                    )
                    tours_arr = np.stack(
                        [np.asarray(t, dtype=np.int64)
                         for t in candidate_tours],
                        axis=0,
                    )
                    t0 = time.time()
                    tours_out, _ = two_opt_tsp_batch(
                        np_points_b, tours_arr, max_iters=two_opt_iters_cfg,
                    )
                    two_opt_time = time.time() - t0
                    candidate_tours = [
                        np.asarray(tours_out[k], dtype=np.int64)
                        for k in range(tours_out.shape[0])
                    ]
                    all_costs = [
                        tsp_solver.evaluate(t) for t in candidate_tours
                    ]
                    arg_min = int(np.argmin(all_costs))
                    last_cost = float(all_costs[-1])
                    two_opt_best_cost_reduction = (
                        pre_two_opt_best_cost - float(all_costs[arg_min])
                    )
                    two_opt_last_cost_reduction = (
                        pre_two_opt_last_cost - last_cost
                    )

                if is_uncond_mask[b]:
                    cand_success = [1] * len(candidate_tours)
                    cand_score = [1.0] * len(candidate_tours)
                    success_rate = 1
                    success_score = 1.0
                else:
                    cond_b = (extra_str[b],)
                    ct_b = condition_type[b]
                    ni_b = None if node_idx is None else node_idx[b].tolist()
                    cand_success: list[int] = []
                    cand_score: list[float] = []
                    for t in candidate_tours:
                        sr, ss = eval_cond(t, cond_b, ct_b, node_idx=ni_b)
                        cand_success.append(int(sr))
                        cand_score.append(float(ss))
                    success_rate = cand_success[-1]
                    success_score = cand_score[-1]

                # Same best-among-successful aggregation as CVRP nexco.
                succ_idx = [i for i, s in enumerate(cand_success) if s == 1]
                if succ_idx:
                    best_idx = min(succ_idx, key=lambda i: all_costs[i])
                    best_success_rate = 1
                else:
                    best_idx = arg_min
                    best_success_rate = 0
                best_cost = float(all_costs[best_idx])
                best_success_score = float(cand_score[best_idx])

                cond_label = ConditionType(condition_type[b].item()).label

                self._maybe_save_route_figure(
                    problem='tsp',
                    split=split,
                    np_points=np_points_b,
                    route=candidate_tours[-1],
                    raw_cond=raw_cond[b] if b < len(raw_cond) else "",
                    cond_label=cond_label,
                    instance_id=real_batch_idx[b],
                    success=None if is_uncond_mask[b] else success_rate,
                    success_score=None if is_uncond_mask[b] else success_score,
                )


                scale_b = self._get_coord_scale(split, real_batch_idx[b])
                out_record = {
                    'idx':                int(real_batch_idx[b]),
                    'instance_name':      self._get_instance_name(split, real_batch_idx[b]),
                    'num_nodes':          int(points.shape[1]),
                    'gt_cost':            float(gt_cost),
                    'best_greedy_cost':   best_cost,
                    'last_greedy_cost':   last_cost,
                    'last_drop':          float((last_cost - gt_cost) / gt_cost * 100),
                    'best_drop':          float((best_cost - gt_cost) / gt_cost * 100),
                    'success_rate':       float(success_rate),
                    'best_success_rate':  float(best_success_rate),
                    'success_score':      float(success_score),
                    'best_success_score': float(best_success_score),
                    'cond_label':         cond_label,
                    'all_greedy_time':    float(sample_time_per_inst + two_opt_time),
                    # Unnormalized (original coord-unit) costs. Equal to the
                    # normalized counterparts when --coord_normalize='none'.
                    'gt_cost_raw':          float(gt_cost * scale_b),
                    'best_greedy_cost_raw': float(best_cost * scale_b),
                    'last_greedy_cost_raw': float(last_cost * scale_b),
                    'coord_scale':          float(scale_b),
                    **last_diag_metrics,
                    **log_dict,
                }
                if two_opt_applied:
                    pre_best_drop = (
                        float((pre_two_opt_best_cost - gt_cost) / gt_cost * 100)
                        if gt_cost > 0 else 0.0
                    )
                    pre_last_drop = (
                        float((pre_two_opt_last_cost - gt_cost) / gt_cost * 100)
                        if gt_cost > 0 else 0.0
                    )
                    out_record.update({
                        'two_opt_time':                 float(two_opt_time),
                        'two_opt_pre_best_cost':        float(pre_two_opt_best_cost),
                        'two_opt_pre_last_cost':        float(pre_two_opt_last_cost),
                        'two_opt_best_cost_reduction':  float(two_opt_best_cost_reduction),
                        'two_opt_last_cost_reduction':  float(two_opt_last_cost_reduction),
                        # Pre / post 2-opt gaps as percentage points of GT cost,
                        # so they line up with `best_drop` / `last_drop`. The
                        # *_post_* fields duplicate `best_drop`/`last_drop` for
                        # the refined subset, which lets the aggregator compute
                        # an apples-to-apples average over the same instances.
                        'two_opt_pre_best_drop':        pre_best_drop,
                        'two_opt_pre_last_drop':        pre_last_drop,
                        'two_opt_post_best_drop':       float((best_cost - gt_cost) / gt_cost * 100) if gt_cost > 0 else 0.0,
                        'two_opt_post_last_drop':       float((last_cost - gt_cost) / gt_cost * 100) if gt_cost > 0 else 0.0,
                        # Reduction expressed as percentage points of GT cost,
                        # so it's directly comparable to `best_drop` etc.
                        'two_opt_best_drop_reduction':
                            float(two_opt_best_cost_reduction /
                                  gt_cost * 100) if gt_cost > 0 else 0.0,
                        'two_opt_last_drop_reduction':
                            float(two_opt_last_cost_reduction /
                                  gt_cost * 100) if gt_cost > 0 else 0.0,
                    })
                self._consistency_outputs.setdefault(
                    split, []).append(out_record)


    def test_step(self, batch, batch_idx, split='test'):
        return self._nexco_test_step_tsp(batch, batch_idx, split)

    def validation_step(self, batch, batch_idx):
        return self.test_step(batch, batch_idx, split='val')

    def _log_success_drops(self, split: str):
        """Log mean drop over successful cases only (categorical mode); clear accumulators."""
        drops_and_labels = self._success_drops.pop(split, [])
        best_drops_and_labels = self._best_success_drops.pop(split, [])
        if drops_and_labels:
            drops = [d for d, _ in drops_and_labels]
            self.log(f"{split}/success_greedy_drop",
                     sum(drops) / len(drops), sync_dist=True)
            # Per-condition breakdown — sync_dist=False to avoid hangs when ranks see
            # different condition types (same pattern as _cond_metrics_accum below).
            by_cond: dict[str, list[float]] = {}
            for d, label in drops_and_labels:
                by_cond.setdefault(label, []).append(d)
            for label, cond_drops in by_cond.items():
                self.log(
                    f"{split}_{label}/success_greedy_drop",
                    sum(cond_drops) / len(cond_drops),
                    sync_dist=False,
                )
        if best_drops_and_labels:
            best_drops = [d for d, _ in best_drops_and_labels]
            self.log(f"{split}/best_success_greedy_drop",
                     sum(best_drops) / len(best_drops), sync_dist=True)
            by_cond: dict[str, list[float]] = {}
            for d, label in best_drops_and_labels:
                by_cond.setdefault(label, []).append(d)
            for label, cond_drops in by_cond.items():
                self.log(
                    f"{split}_{label}/best_success_greedy_drop",
                    sum(cond_drops) / len(cond_drops),
                    sync_dist=False,
                )
        # Flush dynamic-key cond metrics accumulated during the epoch.
        # Logged without sync_dist to avoid hang when ranks see different keys.
        keys_to_remove = [
            k for k in self._cond_metrics_accum if k.startswith(f"{split}_")]
        for k in keys_to_remove:
            vals = self._cond_metrics_accum.pop(k)
            self.log(k, sum(vals) / len(vals), sync_dist=False)

    def _flush_consistency_metrics(self, split: str):
        """Gather per-step results from all ranks, compute epoch metrics, log on every rank."""
        outputs = self._consistency_outputs.pop(split, [])

        # ALL ranks must participate in the collective regardless of local output count.
        # Returning early before all_gather_object would deadlock every other rank.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, outputs)
            all_outputs = [item for rank_out in gathered for item in rank_out]
        else:
            all_outputs = outputs

        if not all_outputs:
            return

        # Per-instance benchmark CSVs (TSPLIB / CVRPLIB splits tagged with NAME).
        self._export_instance_results(split, all_outputs)
        self._dump_test_records(split, all_outputs)

        # After all_gather_object every rank has the full all_outputs list, so every
        # rank computes exactly the same metric values.  Calling self.log with
        # sync_dist=True then does a no-op all-reduce (mean of N identical values = same
        # value) which: (a) silences the "recommended to use sync_dist=True" warning,
        # (b) ensures all ranks have the keys in callback_metrics so that ModelCheckpoint
        # and EarlyStopping can find the monitored metric on every rank.
        def mean(key):
            return float(np.mean([o[key] for o in all_outputs]))

        def mean_if_present(key):
            vals = [o[key] for o in all_outputs if key in o]
            return float(np.mean(vals)) if vals else None

        metrics = {
            f"{split}/gt_cost":               mean('gt_cost'),
            f"{split}/greedy_cost":           mean('best_greedy_cost'),
            f"{split}/last_greedy_cost":      mean('last_greedy_cost'),
            f"{split}/greedy_drop":           mean('best_drop'),
            f"{split}/last_greedy_drop":      mean('last_drop'),
            f"{split}_command/success_greedy":            mean('success_rate'),
            f"{split}_command/best_success_greedy":       mean('best_success_rate'),
            f"{split}_command/success_score_greedy":      mean('success_score'),
            f"{split}_command/best_success_score_greedy": mean('best_success_score'),
            f"{split}/all_greedy_time": mean('all_greedy_time'),
        }
        # Unnormalized (original coord-unit) costs. Equal to the normalized
        # counterparts when --coord_normalize='none'.
        for raw_key, dst_key in [
            ('gt_cost_raw',          f"{split}/gt_cost_raw"),
            ('best_greedy_cost_raw', f"{split}/greedy_cost_raw"),
            ('last_greedy_cost_raw', f"{split}/last_greedy_cost_raw"),
            ('coord_scale',          f"{split}/coord_scale"),
        ]:
            v = mean_if_present(raw_key)
            if v is not None:
                metrics[dst_key] = v

        # Per-instance heatmap diagnostics, aggregated GLOBALLY. Guarded by
        # presence so older code paths that don't populate diag_* still work.
        for key in TSP_DIAG_KEYS:
            if all_outputs and key in all_outputs[0]:
                metrics[f"{split}/{key}"] = float(np.mean([o[key]
                                                  for o in all_outputs]))

        # 2-opt refinement metrics — populated only on instances where the
        # refinement actually ran (currently: standard/uncond, with
        # `--two_opt_iterations > 0`). Time is summed (wall-clock-like);
        # reductions are averaged across the refined instances.
        two_opt_total_time = sum(
            o['two_opt_time'] for o in all_outputs if 'two_opt_time' in o
        )
        if any('two_opt_time' in o for o in all_outputs):
            metrics[f"{split}/two_opt_time"] = float(two_opt_total_time)
        for key in (
            'two_opt_pre_best_drop',
            'two_opt_pre_last_drop',
            'two_opt_post_best_drop',
            'two_opt_post_last_drop',
            'two_opt_best_cost_reduction',
            'two_opt_last_cost_reduction',
            'two_opt_best_drop_reduction',
            'two_opt_last_drop_reduction',
        ):
            v = mean_if_present(key)
            if v is not None:
                metrics[f"{split}/{key}"] = v

        # Per-condition-type breakdowns — all ranks see identical all_outputs so the
        # dynamic key set is the same on every rank; sync_dist=True is safe.
        by_cond: dict[str, list] = {}
        for o in all_outputs:
            by_cond.setdefault(o['cond_label'], []).append(o)
        for label, cond_outputs in by_cond.items():
            metrics[f"{split}_{label}/count"] = float(len(cond_outputs))
            metrics[f"{split}_{label}/success_rate"] = float(
                np.mean([o['success_rate'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/best_success_rate"] = float(
                np.mean([o['best_success_rate'] for o in cond_outputs])
            )
            # Per-condition cost / drop / runtime over ALL instances of this
            # condition (unrestricted by constraint satisfaction). Mirrors the
            # global f"{split}/..." block so each condition reports its own
            # gt_cost, achieved cost, gap, and per-instance sampling time.
            metrics[f"{split}_{label}/gt_cost"] = float(
                np.mean([o['gt_cost'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/greedy_cost"] = float(
                np.mean([o['best_greedy_cost'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/last_greedy_cost"] = float(
                np.mean([o['last_greedy_cost'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/greedy_drop"] = float(
                np.mean([o['best_drop'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/last_greedy_drop"] = float(
                np.mean([o['last_drop'] for o in cond_outputs])
            )
            metrics[f"{split}_{label}/all_greedy_time"] = float(
                np.mean([o['all_greedy_time'] for o in cond_outputs])
            )
            # Unnormalized (original coord-unit) per-condition costs, when present.
            for raw_key, dst_key in [
                ('gt_cost_raw',          f"{split}_{label}/gt_cost_raw"),
                ('best_greedy_cost_raw', f"{split}_{label}/greedy_cost_raw"),
                ('last_greedy_cost_raw',
                 f"{split}_{label}/last_greedy_cost_raw"),
            ]:
                raw_vals = [o[raw_key] for o in cond_outputs if raw_key in o]
                if raw_vals:
                    metrics[dst_key] = float(np.mean(raw_vals))
            # Per-condition drop restricted to examples where the constraint was satisfied.
            # All ranks have identical all_outputs after all_gather_object, so sync_dist=True is safe.
            success_cond = [
                o for o in cond_outputs if o['success_rate'] == 1.0]
            best_success_cond = [
                o for o in cond_outputs if o['best_success_rate'] == 1.0]
            if success_cond:
                metrics[f"{split}_{label}/success_greedy_drop"] = float(
                    np.mean([o['last_drop'] for o in success_cond])
                )
                # Achieved cost restricted to constraint-satisfying instances.
                metrics[f"{split}_{label}/success_greedy_cost"] = float(
                    np.mean([o['last_greedy_cost'] for o in success_cond])
                )
                # Same, as tour length in original coord units (the cost
                # above is in normalized units under --coord_normalize).
                raw_vals = [o['last_greedy_cost_raw']
                            for o in success_cond if 'last_greedy_cost_raw' in o]
                if raw_vals:
                    metrics[f"{split}_{label}/successful_tour_length"] = float(
                        np.mean(raw_vals))
            if best_success_cond:
                metrics[f"{split}_{label}/best_success_greedy_drop"] = float(
                    np.mean([o['best_drop'] for o in best_success_cond])
                )
                metrics[f"{split}_{label}/best_success_greedy_cost"] = float(
                    np.mean([o['best_greedy_cost'] for o in best_success_cond])
                )
            # Per-instance heatmap diagnostics, aggregated PER CONDITION.
            for key in TSP_DIAG_KEYS:
                if cond_outputs and key in cond_outputs[0]:
                    metrics[f"{split}_{label}/{key}"] = float(
                        np.mean([o[key] for o in cond_outputs])
                    )
            # 2-opt metrics per condition — populated only on the condition(s)
            # where the refinement actually ran (currently only standard).
            two_opt_cond_time = sum(
                o['two_opt_time'] for o in cond_outputs if 'two_opt_time' in o
            )
            if any('two_opt_time' in o for o in cond_outputs):
                metrics[f"{split}_{label}/two_opt_time"] = float(
                    two_opt_cond_time)
            for key in (
                'two_opt_pre_best_drop',
                'two_opt_pre_last_drop',
                'two_opt_post_best_drop',
                'two_opt_post_last_drop',
                'two_opt_best_cost_reduction',
                'two_opt_last_cost_reduction',
                'two_opt_best_drop_reduction',
                'two_opt_last_drop_reduction',
            ):
                vals = [o[key] for o in cond_outputs if key in o]
                if vals:
                    metrics[f"{split}_{label}/{key}"] = float(np.mean(vals))

        # Drop restricted to examples where the constraint was satisfied.
        success_outputs = [o for o in all_outputs if o['success_rate'] == 1.0]
        best_success_outputs = [
            o for o in all_outputs if o['best_success_rate'] == 1.0]
        if success_outputs:
            metrics[f"{split}/success_greedy_drop"] = float(
                np.mean([o['last_drop'] for o in success_outputs])
            )
            metrics[f"{split}/success_greedy_cost"] = float(
                np.mean([o['last_greedy_cost'] for o in success_outputs])
            )
            raw_vals = [o['last_greedy_cost_raw']
                        for o in success_outputs if 'last_greedy_cost_raw' in o]
            if raw_vals:
                metrics[f"{split}/successful_tour_length"] = float(
                    np.mean(raw_vals))
        if best_success_outputs:
            metrics[f"{split}/best_success_greedy_drop"] = float(
                np.mean([o['best_drop'] for o in best_success_outputs])
            )
            metrics[f"{split}/best_success_greedy_cost"] = float(
                np.mean([o['best_greedy_cost'] for o in best_success_outputs])
            )

        for k, v in metrics.items():
            self.log(k, float(v), sync_dist=True)

        final_log_values = {
            f"{split}_command_success_greedy": metrics[f"{split}_command/success_greedy"],
            f"{split}_success_greedy_drop": metrics.get(f"{split}/success_greedy_drop", 0.0),
        }
        self.log_dict(
            final_log_values,
            prog_bar=True, logger=False, sync_dist=True,
        )

    @property
    def ema_model(self):
        ema_cb = getattr(self, "_ema_callback", None)
        if ema_cb is None:
            return None
        return ema_cb.ema_model

    @property
    def inference_model(self):
        if self.ema_model is not None:
            return self.ema_model.module
        return self.model

    # ------------------------------------------------------------------
    # NodeIdx (relabel.py) plumbing
    # ------------------------------------------------------------------
    def _prep_net_node_idx(self, node_idx):
        """Shape per-instance NodeIdx labels to the network's node rows.

        TSP: v_input rows are exactly the N canonical nodes, so the raw
        (B, N) NodeIdx already aligns. CVRP overrides this to prepend the
        depot row. Returns None (legacy) when no NodeIdx is present.
        """
        return node_idx

    def _net_node_idx_modules(self):
        """Underlying network modules to stamp ``_ext_node_idx`` on.

        Covers torch.compile wrappers (``_orig_mod``) and the EMA shadow so
        both the direct-forward and diffusion-sampler paths see it.
        """
        mods = []
        for m in (getattr(self, "model", None),
                  self.ema_model.module if (getattr(self, "ema_model", None)
                                            is not None) else None):
            if m is None:
                continue
            mods.append(getattr(m, "_orig_mod", m))
        return mods

    def _set_net_node_idx(self, node_idx):
        """Stamp (or clear with None) the NodeIdx used by node_id_embed."""
        ni = self._prep_net_node_idx(node_idx)
        self._forward_node_idx = ni
        for m in self._net_node_idx_modules():
            m._ext_node_idx = ni

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if isinstance(batch, tuple) and torch.is_tensor(batch[1]) and batch[1].device == device:
            return batch
        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    def on_validation_start(self):
        pass  # inference_model is a property; no assignment needed.

    def on_test_start(self):
        pass  # inference_model is a property; no assignment needed.

    def on_validation_epoch_end(self):
        self._flush_consistency_metrics("val")
        self._log_success_drops("val")

    def on_test_epoch_end(self):
        self._flush_consistency_metrics("test")
        self._log_success_drops("test")

    # ------------------------------------------------------------------
    # Optimiser / scheduler
    # ------------------------------------------------------------------
    def configure_optimizers(self):  # [cite: 1]
        rank_zero_info(  # [cite: 1]
            'Parameters: %d' % sum(p.numel()
                                   # [cite: 1]
                                   for p in self.model.parameters())
        )  # [cite: 1]

        total_steps = self.trainer.estimated_stepping_batches
        rank_zero_info('Estimated steps: %d' % total_steps)  # [cite: 1]

        use_dion = getattr(self.args, "use_dion", False)
        use_new_muon = getattr(self.args, "use_new_muon", False)

        if use_dion and use_new_muon:
            raise ValueError("Use only one of --use_dion and --use_new_muon.")

        lr = self.args.learning_rate
        weight_decay = self.args.weight_decay

        # AdamW-side lr / weight_decay for the Muon-family optimizers. Both fall
        # back to the shared lr / weight_decay so unset flags reproduce the
        # previous single-value behaviour exactly.
        adamw_lr = getattr(self.args, "adamw_lr", None)
        adamw_lr = lr if adamw_lr is None else float(adamw_lr)
        adamw_weight_decay = getattr(self.args, "adamw_weight_decay", None)
        adamw_weight_decay = (
            weight_decay if adamw_weight_decay is None else float(adamw_weight_decay)
        )

        if use_dion or use_new_muon:
            try:
                from dion import Dion2, Muon as MicrosoftMuon
            except ImportError as exc:
                raise ImportError(
                    "Microsoft Dion is not installed. Install it with:\n"
                    "    pip install git+https://github.com/microsoft/dion.git"
                ) from exc

            matrix_algorithm = "dion2" if use_dion else "muon"
            param_groups, group_stats = build_microsoft_ortho_param_groups(
                self.model,
                matrix_algorithm=matrix_algorithm,
                lr=lr,
                weight_decay=weight_decay,
                scalar_algorithm=getattr(
                    self.args, "dion_scalar_algorithm", "adamw"),
                scalar_weight_decay=getattr(
                    self.args, "scalar_weight_decay", 0),
                embedding_weight_decay=getattr(
                    self.args, "embedding_weight_decay", 0),
                adamw_lr=adamw_lr,
                adamw_weight_decay=adamw_weight_decay,
                force_adamw_decay_names=getattr(
                    self.args, "force_adamw_decay_names", ("pos_embed.weight",)
                ),
            )

            rank_zero_info(
                f"Using Microsoft {matrix_algorithm.upper()} optimizer: "
                f"{group_stats['matrix_params']} matrix tensors "
                f"({group_stats['matrix_numel']:,} params), "
                f"{group_stats['scalar_params']} scalar/vector tensors "
                f"({group_stats['scalar_numel']:,} params), "
                f"{group_stats['embedding_params']} embedding tensors "
                f"({group_stats['embedding_numel']:,} params), "
                f"{group_stats['adamw_decay_params']} adamw-decay tensors "
                f"({group_stats['adamw_decay_numel']:,} params)."
            )

            if use_dion:
                optimizer = Dion2(
                    param_groups,
                    lr=lr,
                    fraction=getattr(self.args, "dion_fraction", 0.25),
                    ef_decay=getattr(self.args, "dion_ef_decay", 0.95),
                    betas=(
                        getattr(self.args, "dion_beta1", 0.9),
                        getattr(self.args, "dion_beta2", 0.95),
                    ),
                    weight_decay=weight_decay,
                    epsilon=getattr(self.args, "dion_eps", 1e-8),
                    adjust_lr=getattr(
                        self.args, "dion_adjust_lr", "spectral_norm"),
                    flatten=False,
                    use_triton=getattr(self.args, "dion_use_triton", False),
                    use_polar_express=getattr(
                        self.args, "dion_use_polar_express", True),
                    verbose=getattr(self.args, "dion_verbose", False),
                )

            else:
                optimizer = MicrosoftMuon(
                    param_groups,
                    lr=lr,
                    mu=getattr(self.args, "new_muon_mu", 0.95),
                    betas=(
                        getattr(self.args, "new_muon_beta1", 0.9),
                        getattr(self.args, "new_muon_beta2", 0.95),
                    ),
                    weight_decay=weight_decay,
                    cautious_wd=getattr(
                        self.args, "new_muon_cautious_wd", False),
                    epsilon=getattr(self.args, "new_muon_eps", 1e-8),
                    nesterov=getattr(self.args, "new_muon_nesterov", True),
                    adjust_lr=getattr(
                        self.args, "new_muon_adjust_lr", "rms_norm"),
                    flatten=False,
                    use_triton=getattr(
                        self.args, "new_muon_use_triton", False),
                    use_polar_express=getattr(
                        self.args, "new_muon_use_polar_express", True),
                )
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
                fused=torch.cuda.is_available(),
            )


        # 1. Define Warmup steps (use arg if available, else 5% of total steps capped at 10k)
        warmup_steps = int(self.args.warmup_steps)

        # 2. Minimum Learning Rate to decay to (e.g., 1e-6)
        min_lr = self.args.min_lr
        min_lr_ratio = min_lr / self.args.learning_rate

        # 3. Create Cosine with Linear Warmup Lambda
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                # Linear warmup phase
                return float(current_step) / float(max(1, warmup_steps))
            # Cosine decay phase
            progress = float(current_step - warmup_steps) / \
                float(max(1, total_steps - warmup_steps))
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return max(min_lr_ratio, cosine_decay)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {  # [cite: 1]
            "optimizer": optimizer,  # [cite: 1]
            # [cite: 1]
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }  # [cite: 1]

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _get_uncond_cache_path(self):
        from drover.utils.cache_keys import get_uncond_cache_key
        file_hash = get_uncond_cache_key(
            self.args.t5_model, self.args.max_length, self.args.use_eos
        )
        return os.path.join(self.cache_dir, f"uncond_{file_hash}.pt")
