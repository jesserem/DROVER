"""Train and test DROVER (TSP, CVRP, MIS).

Embeddings of the commands must be precomputed first (precompute_embeddings.py).
See README.md and scripts/ for the exact commands of every released model.
"""
import os
from argparse import ArgumentParser
from typing import Optional

import torch
import torch.multiprocessing as _mp

# Tensor-sharing strategy for the main process and fork-mode DataLoader workers.
_mp.set_sharing_strategy(
    os.environ.get("PYTORCH_MULTIPROCESSING_SHARING_STRATEGY", "file_system")
)

from pytorch_lightning import Callback, Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.utilities import rank_zero_info
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from drover.checkpoint import (
    check_release_config,
    ema_as_state_dict,
    is_release_file,
    load_checkpoint_dict,
)
from drover.models.tsp_model import TSPModel
from drover.network.encodings import DEFAULT_ENCODING, available_encodings

torch.backends.cuda.enable_flash_sdp(True)
# Mem-efficient SDPA as a fallback for masked cases where Flash can't be used.
torch.backends.cuda.enable_mem_efficient_sdp(True)


# Settings shared by every run in the paper. They are not command-line options; the code
# paths for other values were removed.
FIXED_ARGS = {
    'adamw_lr': None,
    'adamw_weight_decay': None,
    'add_noise': False,
    'calib_log_interval': 50,
    'cfg_standard': False,
    'complex_sent': False,
    'coord_normalize': 'mean',
    'debug': False,
    'debug_nexco': False,
    'depot_dilution_fix': False,
    'diffusion_schedule': 'linear',
    'diffusion_steps': 1000,
    'drop_last': True,
    'dropout_rate': 0,
    'fp16': True,
    'gamma_new': 0.95,
    'guidance_schedule': 'linear',
    'guidance_sigmoid_k': 0.5,
    'guidance_sigmoid_m': 'auto',
    'inference_schedule': 'cosine',
    'lam_new': 2.0,
    'learned_embeddings': True,
    'length_bucket_factor': 8,
    'length_bucket_multiple_of': 8,
    'lr_scheduler': 'cosine-decay',
    'mis_node_input': 'structural',
    'mis_relabel_a': 0,
    'mis_relabel_b': 1199,
    'mis_relabel_close_frac': 0.3,
    'mis_structural_drop_id': False,
    'mis_uncond_diagnostic': False,
    'mis_walk_steps': 0,
    'mode': 'nexco',
    'n_print_routes': 0,
    'nan_debug': False,
    'new_network': True,
    'nexco_head_type': 'row_softmax',
    'nexco_retention_schedule': 'remaining',
    'nexco_train_distortion': 'polydec',
    'nexco_use_defog': False,
    'no_dist_div': True,
    'no_noise': False,
    'no_time': True,
    'node_idx_relabel_a': 0,
    'print_folder': None,
    'reload_cache': False,
    'resident_shared_memmap': True,
    'sequential_sampling': 1,
    'show_denoinising': False,
    'skip_nonfinite_grads': False,
    'use_dion': False,
    'use_ema': True,
    'use_eos': False,
    'use_gds': False,
    'use_gradient_checkpointing': False,
    'use_light_decoder': True,
    'use_lora': False,
    'use_new_muon': True,
    'use_ordinal_embedding': False,
    'use_ram': False,
    'use_sharded_memmap': False,
    'use_text_encoder': True,
    'variable_length': True,
}


def make_parser():
    parser = ArgumentParser(description="Train and test DROVER.", allow_abbrev=False)

    g = parser.add_argument_group("data and paths")
    g.add_argument("--training_split", type=str, default=None)
    g.add_argument("--validation_split", type=str, default=None)
    g.add_argument("--test_split", type=str, default=None)
    g.add_argument("--embedding_folder", type=str, default=None,
                   help="Folder with the precomputed embeddings (precompute_embeddings.py "
                        "--embedding_folder). Default: --storage_path.")
    g.add_argument("--storage_path", type=str, default="",
                   help="Output folder for logs and checkpoints.")

    g = parser.add_argument_group("what to run")
    g.add_argument("--do_train", action="store_true")
    g.add_argument("--do_test", action="store_true",
                   help="Without --do_train: validate on --validation_split, then test on "
                        "--test_split. With --do_train: test the best checkpoint after training.")
    g.add_argument("--do_test_only", action="store_true",
                   help="Test on --test_split without the validation pass.")
    g.add_argument("--do_valid_only", action="store_true",
                   help="Validate on --validation_split only.")
    g.add_argument("--ckpt_path", type=str, default=None,
                   help="Released .safetensors file or Lightning .ckpt file. Test: the "
                        "weights to test. Train: resume a run (full state), or warm-start "
                        "with --resume_weight_only.")
    g.add_argument("--resume_weight_only", action="store_true",
                   help="Start training from the weights of --ckpt_path only (new optimizer, "
                        "schedule and epoch count). The EMA continues from the checkpoint's EMA.")
    g.add_argument("--ema_ckpt_start", action="store_true",
                   help="With --resume_weight_only: start from the checkpoint's EMA weights "
                        "instead of its raw weights.")
    g.add_argument("--test_weights", type=str, default="raw", choices=["raw", "ema"],
                   help="Weights used for testing. The paper reports the raw weights.")

    g = parser.add_argument_group("logging")
    g.add_argument("--logger", type=str, default="wandb", choices=["wandb", "csv"])
    g.add_argument("--project_name", type=str, default="drover")
    g.add_argument("--wandb_entity", type=str, default=None)
    g.add_argument("--wandb_logger_name", type=str, default="run",
                   help="Run name (also names the per-instance result files).")
    g.add_argument("--instance_results_dir", type=str, default="./instance_results",
                   help="Per-instance test results are written to <dir>/<run name>/.")
    g.add_argument("--dump_test_records", type=str, default=None,
                   help="Folder for a JSONL file with every test instance's decoded solution.")

    g = parser.add_argument_group("model")
    g.add_argument("--problem_type", type=str, default="tsp", choices=["tsp", "cvrp", "mis"])
    g.add_argument("--hidden_dim", type=int, default=256)
    g.add_argument("--head_dim", type=int, default=32)
    g.add_argument("--num_heads", type=int, default=None,
                   help="Default: the network's own (8 for TSP/CVRP, 4 for MIS).")
    g.add_argument("--n_encoder_layers", type=int, default=16)
    g.add_argument("--n_decoder_layers", type=int, default=6)
    g.add_argument("--node_id_encoding", type=str, default=DEFAULT_ENCODING,
                   choices=available_encodings())
    g.add_argument("--t5_model", type=str, default="google/gemma-4-E2B-it",
                   help="Hugging Face id of the frozen text encoder.")
    g.add_argument("--max_length", type=int, default=256,
                   help="Token length of the null placeholder sequence (and part of the "
                        "embedding cache key).")
    g.add_argument("--use_norm_qk_tsp", action="store_true",
                   help="QK-norm in the TSP encoder attention.")
    g.add_argument("--fp32_encoder_attention", action="store_true",
                   help="Run the encoder attention in fp32 (used to train TSP-1000).")
    g.add_argument("--no_adaln", action="store_true", help="Ablation (Table 5).")
    g.add_argument("--no_joint_attention", action="store_true", help="Ablation (Table 5).")
    g.add_argument("--mis_degree_features", action="store_true")
    g.add_argument("--mis_rwpe_steps", type=int, default=0)
    g.add_argument("--rand_dim", type=int, default=0)
    g.add_argument("--mis_struct_id_gain", type=float, default=1.0)

    g = parser.add_argument_group("training")
    g.add_argument("--batch_size", type=int, default=64, help="Per GPU.")
    g.add_argument("--num_epochs", type=int, default=50)
    g.add_argument("--learning_rate", type=float, default=2e-4)
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--warmup_steps", type=int, default=5000)
    g.add_argument("--min_lr", type=float, default=1e-6)
    g.add_argument("--ema_decay", type=float, default=0.9999)
    g.add_argument("--data_augment", type=int, default=3, choices=[0, 1, 2, 3],
                   help="Coordinate augmentation: 0 off, 1 flip+90deg, 2 rotation, "
                        "3 rotation+flip (MIS: always off).")
    g.add_argument("--mis_relabel_unmentioned", action="store_true",
                   help="MIS: redraw the ids of nodes the command does not mention.")
    g.add_argument("--guide_training", type=str, default="crg", choices=["crg", "cfg", "none"],
                   help="crg: the null is trained on the reference rows (DROVER). cfg: the "
                        "reference rows are dropped and the null is trained by conditional "
                        "dropout. none: no null (Table 5 ablations).")
    g.add_argument("--cond_dropout", type=float, default=None,
                   help="Conditional dropout rate for --guide_training cfg (default 0.2).")
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--prefetch_factor", type=int, default=4)
    g.add_argument("--shard_prefetch_depth", type=int, default=1)
    g.add_argument("--no_persistent_workers", action="store_true")
    g.add_argument("--validation_examples", type=int, default=512)

    g = parser.add_argument_group("sampling (validation and test)")
    g.add_argument("--inference_diffusion_steps", type=int, default=10, help="T_s.")
    g.add_argument("--guidance", type=float, default=1.0, help="Guidance weight w.")
    g.add_argument("--nexco_alpha", type=float, default=0.1,
                   help="Sampler gate alpha for TSP and CVRP.")
    g.add_argument("--mis_alpha", type=float, default=0.5, help="Sampler gate alpha for MIS.")
    g.add_argument("--eval_batch_size", type=int, default=1)
    g.add_argument("--parallel_sampling", type=int, default=1, help="Samples per instance (P).")
    g.add_argument("--nexco_stochastic_tau", type=float, default=0.2,
                   help="Sampling temperature of the extra samples when P > 1.")
    g.add_argument("--two_opt_iterations", type=int, default=0,
                   help="2-opt iterations on unconstrained (standard) instances.")
    return parser


def arg_parser(argv=None):
    args = make_parser().parse_args(argv)
    for key, value in FIXED_ARGS.items():
        setattr(args, key, value)
    return args


def resolve_guide_training(args):
    """Validate --guide_training and fill in its --cond_dropout default."""
    mode = args.guide_training
    if mode == "crg":
        return
    if mode == "cfg":
        if args.cond_dropout is None:
            args.cond_dropout = 0.2
        if not args.cond_dropout > 0:
            raise ValueError("--guide_training cfg needs --cond_dropout > 0.")
    else:
        if args.cond_dropout is None:
            args.cond_dropout = 0.0
        if args.cond_dropout != 0:
            raise ValueError("--guide_training none trains no null; leave --cond_dropout unset.")
        if args.guidance != 1.0:
            rank_zero_info("[guide_training none] the null is untrained; only --guidance 1 is meaningful.")
    if args.do_train:
        rank_zero_info(
            f"[guide_training {mode}] reference rows dropped from the training stream; "
            f"cond_dropout={args.cond_dropout}"
        )


class EMACallback(Callback):
    def __init__(self, decay: float = 0.999, update_every_n_steps: int = 1):
        super().__init__()
        self.decay = decay
        self.update_every_n_steps = update_every_n_steps
        self.ema_model: Optional[AveragedModel] = None
        self._last_seen_global_step = 0
        self._pending_state = None
        # Pre-grouped (device, dtype) -> (ema_list, src_list). Built once at
        # fit_start so the per-step update is just one _foreach_lerp_ call per
        # group, with no Python iteration over parameters and no
        # _group_tensors_by_device_and_dtype overhead.
        self._param_groups: list = []
        self._one_minus_effective_decay: float = 0.0
        self._ema_stream: Optional["torch.cuda.Stream"] = None
        self._ema_device: Optional[torch.device] = None

    @staticmethod
    def _unwrap_model(model):
        return getattr(model, "_orig_mod", model)

    def _build_param_groups(self, source_model):
        from collections import OrderedDict
        groups: "OrderedDict[tuple, tuple[list, list]]" = OrderedDict()
        src_iter = source_model.parameters()
        ema_iter = self.ema_model.module.parameters()
        for sp, ep in zip(src_iter, ema_iter):
            key = (ep.device, ep.dtype)
            if key not in groups:
                groups[key] = ([], [])
            groups[key][0].append(ep.detach())
            groups[key][1].append(sp.detach())
        self._param_groups = [(ema_list, src_list) for (ema_list, src_list) in groups.values()]
        if self._param_groups:
            first_ema = self._param_groups[0][0][0]
            self._ema_device = first_ema.device
        else:
            self._ema_device = None

    def _sync_ema_stream(self):
        if self._ema_stream is None or self._ema_device is None:
            return
        torch.cuda.current_stream(self._ema_device).wait_stream(self._ema_stream)

    def on_fit_start(self, trainer, pl_module):
        pl_module._ema_callback = self

        source_model = self._unwrap_model(pl_module.model)
        if self.ema_model is None:
            effective_decay = self.decay ** self.update_every_n_steps
            self.ema_model = AveragedModel(
                source_model,
                multi_avg_fn=get_ema_multi_avg_fn(effective_decay),
            )
            for p in self.ema_model.parameters():
                p.requires_grad_(False)
            self._one_minus_effective_decay = 1.0 - effective_decay
        else:
            effective_decay = self.decay ** self.update_every_n_steps
            self._one_minus_effective_decay = 1.0 - effective_decay

        if self._pending_state is not None:
            ema_state = self._pending_state.get("ema_model", None)
            strict = self._pending_state.get("strict", True)
            if ema_state is not None:
                try:
                    self.ema_model.load_state_dict(ema_state, strict=strict)
                except RuntimeError:
                    if strict:
                        raise
                    # Weight-only seed with an incompatible EMA state (shape
                    # drift): load_state_dict may have partially overwritten
                    # the shadow, so reset n_averaged to force the next update
                    # to hard-copy the live weights — the standard-weights
                    # fallback.
                    rank_zero_info(
                        "[EMA] checkpoint EMA state incompatible with the "
                        "current model; starting the EMA from the live "
                        "weights instead."
                    )
                    self.ema_model.n_averaged.zero_()
            self._last_seen_global_step = self._pending_state.get("last_seen_global_step", 0)
            self._pending_state = None

        self._build_param_groups(source_model)

        if (
            self._ema_device is not None
            and self._ema_device.type == "cuda"
            and torch.cuda.is_available()
        ):
            self._ema_stream = torch.cuda.Stream(device=self._ema_device)
        else:
            self._ema_stream = None

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Option 3: when the optimizer step was skipped for a non-finite gradient
        # (set by TSPModel.on_before_optimizer_step under --skip_nonfinite_grads),
        # skip this step's EMA update too. The flag is one-shot. When the option
        # is off the flag is never set, so this is a no-op.
        if getattr(pl_module, "_skip_ema_update_once", False):
            pl_module._skip_ema_update_once = False
            return

        if self.ema_model is None or not self._param_groups:
            return

        if trainer.global_step <= self._last_seen_global_step:
            return

        self._last_seen_global_step = trainer.global_step

        if trainer.global_step % self.update_every_n_steps != 0:
            return

        first_update = int(self.ema_model.n_averaged.item()) == 0
        w = self._one_minus_effective_decay

        if self._ema_stream is not None:
            current = torch.cuda.current_stream(self._ema_device)
            self._ema_stream.wait_stream(current)
            with torch.cuda.stream(self._ema_stream):
                for ema_list, src_list in self._param_groups:
                    if first_update:
                        torch._foreach_copy_(ema_list, src_list)
                    else:
                        torch._foreach_lerp_(ema_list, src_list, w)
        else:
            for ema_list, src_list in self._param_groups:
                if first_update:
                    torch._foreach_copy_(ema_list, src_list)
                else:
                    torch._foreach_lerp_(ema_list, src_list, w)

        self.ema_model.n_averaged += 1

    def on_validation_start(self, trainer, pl_module):
        self._sync_ema_stream()

    def on_test_start(self, trainer, pl_module):
        self._sync_ema_stream()

    def state_dict(self):
        if self._ema_stream is not None:
            self._ema_stream.synchronize()
        return {
            "ema_model": None if self.ema_model is None else self.ema_model.state_dict(),
            "last_seen_global_step": self._last_seen_global_step,
        }

    def load_state_dict(self, state_dict):
        self._pending_state = state_dict

    def seed_from_checkpoint_state(self, ema_state):
        """Stage a checkpoint's EMA AveragedModel state for a weight-only restart.

        Unlike the Lightning full-resume path (load_state_dict), the step
        counter restarts at 0: keeping the old run's global step would make
        the `global_step <= _last_seen_global_step` guard skip every EMA
        update of the new run. n_averaged comes from the checkpoint (> 0), so
        the first update lerps from the seeded weights instead of hard-copying
        the live ones. Loaded non-strict at fit start; an incompatible state
        falls back to the live weights.
        """
        self._pending_state = {
            "ema_model": ema_state,
            "last_seen_global_step": 0,
            "strict": False,
        }


def extract_ckpt_ema_state(ckpt: dict) -> Optional[dict]:
    """Return the EMACallback AveragedModel state_dict stored in a Lightning
    checkpoint, or None when there is no usable EMA state.

    The EMA shadow lives under ckpt["callbacks"]["EMACallback..."] (the
    callback's state_key), NOT in ckpt["state_dict"]. 'Usable' requires
    n_averaged > 0: at 0 the shadow is still the deepcopy taken at fit start,
    not a trained average.
    """
    for key, cb_state in (ckpt.get("callbacks") or {}).items():
        if not key.startswith("EMACallback"):
            continue
        ema_state = (cb_state or {}).get("ema_model")
        if not ema_state:
            continue
        n_averaged = ema_state.get("n_averaged")
        if n_averaged is None or int(n_averaged) < 1:
            continue
        return ema_state
    return None


def overlay_ema_on_state_dict(state_dict: dict, ema_state: dict):
    """Return (copy of state_dict with the inner-network weights replaced by
    the EMA shadow, number of tensors replaced) — the --ema_ckpt_start load.

    EMA keys are 'module.<param>' relative to the unwrapped pl_module.model;
    the LightningModule state_dict holds the same params as 'model.<param>'
    ('model._orig_mod.<param>' when saved from a torch.compile-wrapped model).
    Only keys already present in state_dict are touched, so non-network
    entries keep their raw values and architecture drift still surfaces in
    the strict=False load report.
    """
    prefix = (
        "model._orig_mod."
        if any(k.startswith("model._orig_mod.") for k in state_dict)
        else "model."
    )
    merged = dict(state_dict)
    replaced = 0
    for key, value in ema_state.items():
        if not key.startswith("module."):
            continue  # skips n_averaged
        target = prefix + key[len("module."):]
        if target in merged:
            merged[target] = value
            replaced += 1
    return merged, replaced


def remap_compile_prefix(state_dict: dict, model) -> tuple:
    """Align the torch.compile key convention between a checkpoint and the
    live module. Returns (state_dict', n_remapped).

    configure_model wraps the inner net in torch.compile, so checkpoints
    normally carry 'model._orig_mod.<param>' keys. Any mode that runs eager
    (--nan_debug skips compile) exposes the same params as 'model.<param>'.
    Loading across that mismatch with strict=False matches ZERO keys and
    silently leaves the network at random init, so the prefix must be
    rewritten to whatever the LIVE model's state_dict uses.
    """
    live_compiled = any(
        k.startswith("model._orig_mod.") for k in model.state_dict()
    )
    ckpt_compiled = any(
        k.startswith("model._orig_mod.") for k in state_dict
    )
    if live_compiled == ckpt_compiled:
        return state_dict, 0
    remapped = {}
    n = 0
    for k, v in state_dict.items():
        if ckpt_compiled and k.startswith("model._orig_mod."):
            k = "model." + k[len("model._orig_mod."):]
            n += 1
        elif live_compiled and k.startswith("model."):
            k = "model._orig_mod." + k[len("model."):]
            n += 1
        remapped[k] = v
    return remapped, n


def load_resume_weight_only(model, ckpt_path, args, callbacks):
    """--resume_weight_only load: model weights (the EMA shadow instead when
    --ema_ckpt_start is set and available) + re-seed any EMACallback from the
    checkpoint's EMA so the new average continues from the smoothed weights
    rather than restarting from the raw ones.
    """
    ckpt = load_checkpoint_dict(ckpt_path)
    state_dict = ckpt["state_dict"]
    ema_state = extract_ckpt_ema_state(ckpt)

    # Must happen BEFORE the EMA overlay: overlay_ema_on_state_dict detects
    # its target prefix from this dict, so it follows the remapped keys.
    state_dict, n_remapped = remap_compile_prefix(state_dict, model)
    if n_remapped:
        rank_zero_info(
            f"[resume_weight_only] remapped the torch.compile prefix on "
            f"{n_remapped} keys to match the live model "
            f"(ckpt and run differ in compile wrapping, e.g. --nan_debug)."
        )

    if getattr(args, "ema_ckpt_start", False):
        if ema_state is None:
            rank_zero_info(
                "[resume_weight_only] --ema_ckpt_start: no usable EMA state "
                "in checkpoint; starting from the raw weights."
            )
        else:
            state_dict, replaced = overlay_ema_on_state_dict(state_dict, ema_state)
            rank_zero_info(
                f"[resume_weight_only] --ema_ckpt_start: main model starts "
                f"from the checkpoint EMA weights ({replaced} tensors)."
            )

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    rank_zero_info(
        f"[resume_weight_only] loaded {ckpt_path} | "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )
    if missing:
        rank_zero_info(f"[resume_weight_only] first missing: {missing[:5]}")
    if unexpected:
        rank_zero_info(f"[resume_weight_only] first unexpected: {unexpected[:5]}")

    # strict=False makes a total key mismatch a SILENT no-op (random-init
    # network "fine-tunes" from scratch). Fail loudly if not a single
    # network tensor came from the checkpoint.
    net_keys = [k for k in model.state_dict() if k.startswith("model.")]
    n_loaded = len(net_keys) - sum(1 for k in missing if k.startswith("model."))
    if net_keys and n_loaded == 0:
        raise RuntimeError(
            f"[resume_weight_only] checkpoint {ckpt_path} loaded ZERO of the "
            f"{len(net_keys)} network tensors — key layout mismatch "
            f"(first model key: {net_keys[0]!r}; first ckpt key: "
            f"{next(iter(state_dict))!r}). Refusing to silently train from "
            f"random init."
        )
    rank_zero_info(
        f"[resume_weight_only] {n_loaded}/{len(net_keys)} network tensors "
        f"taken from the checkpoint."
    )

    if ema_state is not None:
        for cb in callbacks:
            if isinstance(cb, EMACallback):
                cb.seed_from_checkpoint_state(ema_state)
                rank_zero_info(
                    "[resume_weight_only] EMA re-seeded from the checkpoint "
                    "EMA weights."
                )
    return missing, unexpected


def build_logger(args):
    save_dir = os.path.join(args.storage_path, "checkpoints")
    if args.logger == "csv":
        logger = CSVLogger(save_dir=save_dir, name=args.wandb_logger_name)
        run_id = f"version_{logger.version}"
    else:
        import wandb
        run_id = wandb.util.generate_id()
        logger = WandbLogger(
            name=args.wandb_logger_name,
            project=args.project_name,
            entity=args.wandb_entity,
            save_dir=save_dir,
            id=run_id,
        )
    ckpt_dir = os.path.join(save_dir, args.wandb_logger_name, run_id, "checkpoints")
    return logger, ckpt_dir


def load_weights_for_test(model, ckpt_path, args):
    """Load released or EMA weights into the model before validate/test."""
    model.configure_model()
    ckpt = load_checkpoint_dict(ckpt_path)
    state_dict = ckpt["state_dict"] if args.test_weights == "raw" else ema_as_state_dict(ckpt)
    state_dict, _ = remap_compile_prefix(state_dict, model)
    model.load_state_dict(state_dict, strict=True)
    rank_zero_info(f"[test] {args.test_weights} weights loaded from {ckpt_path}")


def main(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    if args.do_test_only:
        if args.do_valid_only:
            raise ValueError("--do_test_only and --do_valid_only are mutually exclusive.")
        args.do_test = True
    resolve_guide_training(args)

    _pt = args.problem_type
    if args.mis_relabel_unmentioned:
        if _pt != "mis":
            raise ValueError("--mis_relabel_unmentioned is MIS-only.")
        # Published to the environment so the setting reaches the dataloader workers.
        os.environ["MIS_RELABEL_A"] = str(int(args.mis_relabel_a))
        os.environ["MIS_RELABEL_B"] = str(int(args.mis_relabel_b))
        os.environ["MIS_RELABEL_CLOSE_FRAC"] = str(float(args.mis_relabel_close_frac))

    if args.ckpt_path is not None and is_release_file(args.ckpt_path):
        check_release_config(args.ckpt_path, args)

    if _pt == "cvrp":
        from drover.models.cvrp_model import CVRPModel as model_class
        from drover.data.cvrp_resident import CVRPLangDataModuleResidentSharded as dm_class
    elif _pt == "mis":
        from drover.models.mis_model import MISModel as model_class
        from drover.data.mis_resident import MISLangDataModuleResidentSharded as dm_class
    else:
        from drover.data.tsp_resident import TSPLangDataModule as dm_class
        model_class = TSPModel
    model = model_class(param_args=args)

    callback_list = [TQDMProgressBar(refresh_rate=50), LearningRateMonitor(logging_interval="step")]
    logger, ckpt_dir = build_logger(args)
    rank_zero_info(f"Checkpoints: {ckpt_dir}")
    checkpoint_callback = ModelCheckpoint(
        monitor="val_command/success_greedy", mode="max",
        save_top_k=3, save_last=True, verbose=True,
        filename="epoch={epoch:02d}_val_command_success_greedy={val_command/success_greedy:.2f}",
        auto_insert_metric_name=False,
        dirpath=ckpt_dir,
    )
    checkpoint_callback_gap = ModelCheckpoint(
        monitor="val/success_greedy_drop", mode="min",
        save_top_k=3, save_last=True, verbose=True,
        filename="epoch={epoch:02d}_val_success_greedy_drop={val/success_greedy_drop:.2f}",
        auto_insert_metric_name=False,
        dirpath=ckpt_dir,
    )
    callback_list += [checkpoint_callback, checkpoint_callback_gap]
    if args.use_ema:
        callback_list.append(EMACallback(decay=args.ema_decay, update_every_n_steps=10))

    _n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    trainer = Trainer(
        accelerator="auto",
        devices=_n_gpus if _n_gpus > 0 else None,
        max_epochs=args.num_epochs,
        num_nodes=1,
        callbacks=callback_list,
        logger=logger,
        check_val_every_n_epoch=1,
        num_sanity_val_steps=2,
        accumulate_grad_batches=1,
        strategy=DDPStrategy(
            static_graph=True,
            gradient_as_bucket_view=True,
            find_unused_parameters=False,
        ) if _n_gpus > 1 else "auto",
        precision="bf16-mixed",
        use_distributed_sampler=True,
        log_every_n_steps=50,
    )

    dm = dm_class(
        args=args,
        cache_dir=model.cache_dir,
        uncond_cache_path=model._get_uncond_cache_path(),
    )

    ckpt_path = args.ckpt_path
    if args.do_train:
        if args.resume_weight_only:
            # configure_model builds self.model, which the weight load needs.
            model.configure_model()
            load_resume_weight_only(model, ckpt_path, args, callback_list)
            trainer.fit(model, datamodule=dm)
        else:
            if is_release_file(ckpt_path):
                raise ValueError("A released checkpoint has no training state to resume; "
                                 "use --resume_weight_only to train from it.")
            trainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
        if args.do_test:
            trainer.test(ckpt_path=checkpoint_callback.best_model_path, datamodule=dm)
    elif args.do_test or args.do_valid_only:
        if ckpt_path is not None and (is_release_file(ckpt_path) or args.test_weights == "ema"):
            load_weights_for_test(model, ckpt_path, args)
            ckpt_path = None
        if not args.do_test_only:
            trainer.validate(model, ckpt_path=ckpt_path, datamodule=dm)
        if not args.do_valid_only:
            trainer.test(model, ckpt_path=ckpt_path, datamodule=dm)
    logger.finalize("success")
    rank_zero_info("Parameters: %d" % sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main(arg_parser())
