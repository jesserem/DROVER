"""Export a Lightning training checkpoint to the release format: one .safetensors file with
the raw (trained) network weights. Its metadata entry ``config`` is a JSON string with the
architecture and a whitelist of training settings.

No optimizer state, no EMA or other callback state (it holds absolute paths), no data/log paths.

    python scripts/export_checkpoint.py --ckpt path/to/epoch=..ckpt --out release/tsp_50.safetensors \
        [--name tsp_50] [--n_gpus 2] [--init_from tsp_100]
"""
import argparse
import json
import os

import torch
from safetensors.torch import save_file

NET_PREFIX = "model._orig_mod."

# Settings needed to rebuild the network (must match at load time).
ARCH_KEYS = [
    "problem_type", "hidden_dim", "head_dim", "num_heads", "n_encoder_layers", "n_decoder_layers",
    "node_id_encoding", "t5_model", "max_length", "use_norm_qk_tsp", "fp32_encoder_attention",
    "no_adaln", "no_joint_attention",
]
MIS_ARCH_KEYS = ["mis_degree_features", "mis_rwpe_steps", "rand_dim", "mis_node_input", "mis_struct_id_gain"]
# Settings the run was trained with (provenance only).
TRAIN_KEYS = [
    "batch_size", "num_epochs", "learning_rate", "weight_decay", "warmup_steps", "min_lr",
    "lr_scheduler", "ema_decay", "use_new_muon", "data_augment", "coord_normalize",
    "nexco_train_distortion", "guidance", "num_workers", "validation_examples", "variable_length",
    "length_bucket_factor", "length_bucket_multiple_of", "fp16", "resume_weight_only", "ema_ckpt_start",
]
MIS_TRAIN_KEYS = ["mis_relabel_unmentioned"]
# Defaults for keys that older checkpoints predate (the code default at release time).
ABSENT_DEFAULTS = {
    "num_heads": None, "use_norm_qk_tsp": False, "fp32_encoder_attention": False,
    "no_adaln": False, "no_joint_attention": False, "ema_ckpt_start": False,
    "mis_relabel_unmentioned": False,
}


FORMAT = "drover-release-v2"


def release_metadata(config):
    """safetensors metadata (string values only) of a released file."""
    return {"format": FORMAT, "weights": "raw", "config": json.dumps(config, indent=2)}


def network_state(state_dict, prefix):
    out = {}
    for k, v in state_dict.items():
        if not k.startswith(prefix):
            raise KeyError(f"unexpected key {k!r} (expected prefix {prefix!r})")
        out[k[len(prefix):]] = v.detach().to("cpu").contiguous().clone()
    return out


def pick(hp, keys):
    out = {}
    for k in keys:
        if k in hp:
            out[k] = hp[k]
        elif k in ABSENT_DEFAULTS:
            out[k] = ABSENT_DEFAULTS[k]
        else:
            raise KeyError(f"checkpoint hyper_parameters lack {k!r}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True, help="output file, ending in .safetensors")
    p.add_argument("--name", default=None, help="model name (default: the file name without suffix)")
    p.add_argument("--n_gpus", type=int, default=None, help="GPUs the run trained on (provenance)")
    p.add_argument("--init_from", default=None, help="the warm-start parent (provenance)")
    args = p.parse_args()
    if not args.out.endswith(".safetensors"):
        p.error("--out must end in .safetensors")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp = dict(ck["hyper_parameters"])
    raw = network_state(ck["state_dict"], NET_PREFIX)

    arch_keys = ARCH_KEYS + (MIS_ARCH_KEYS if hp["problem_type"] == "mis" else [])
    train_keys = TRAIN_KEYS + (MIS_TRAIN_KEYS if hp["problem_type"] == "mis" else [])
    config = {
        "name": args.name or os.path.basename(args.out)[: -len(".safetensors")],
        "format": FORMAT,
        "model": pick(hp, arch_keys),
        "training": {
            **pick(hp, train_keys),
            "n_gpus": args.n_gpus,
            "init_from": args.init_from,
            "epoch": int(ck["epoch"]),
            "global_step": int(ck["global_step"]),
        },
        "n_tensors": len(raw),
        "n_parameters": int(sum(v.numel() for v in raw.values())),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(raw, args.out, metadata=release_metadata(config))
    print(f"{config['name']}: {len(raw)} tensors, {config['n_parameters']:,} parameters, "
          f"epoch {config['training']['epoch']} -> {args.out}")


if __name__ == "__main__":
    main()
