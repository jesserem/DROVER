"""Load released checkpoints (one ``.safetensors`` file per model, written by
scripts/export_checkpoint.py) as well as Lightning training checkpoints.

A released file holds the raw network weights; its metadata entry ``config`` is a JSON
string with the architecture and the training settings. It is turned into the dictionary
layout of a Lightning checkpoint (``state_dict`` with ``model._orig_mod.`` keys), so the
train/test code paths treat both alike.
"""
import json
import os

import torch

RELEASE_SUFFIX = ".safetensors"
NET_PREFIX = "model._orig_mod."


def is_release_file(path) -> bool:
    return path is not None and str(path).endswith(RELEASE_SUFFIX) and os.path.isfile(path)


def read_release_config(path) -> dict:
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    if "config" not in meta:
        raise ValueError(f"{path} has no 'config' metadata (not a DROVER release file)")
    return json.loads(meta["config"])


# Recorded in the config but free to change at test time (numerics / null-placeholder length).
UNCHECKED_KEYS = {"fp32_encoder_attention", "max_length"}


def check_release_config(path, args) -> None:
    """Fail early when the command line builds a different network than the checkpoint."""
    model_cfg = read_release_config(path)["model"]
    bad = []
    for key, value in model_cfg.items():
        if key in UNCHECKED_KEYS or not hasattr(args, key):
            continue
        current = getattr(args, key)
        if key == "num_heads" and (current is None or value is None):
            continue
        if current != value:
            bad.append(f"--{key} {current!r} (checkpoint: {value!r})")
    if bad:
        raise ValueError(
            f"Settings do not match the checkpoint {path}:\n  " + "\n  ".join(bad)
        )


def load_release_as_lightning_dict(path) -> dict:
    from safetensors.torch import load_file

    raw = load_file(path)
    return {"state_dict": {NET_PREFIX + k: v for k, v in raw.items()}}


def load_checkpoint_dict(path) -> dict:
    """Lightning-style checkpoint dictionary from a released file or a .ckpt file."""
    if is_release_file(path):
        return load_release_as_lightning_dict(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def ema_as_state_dict(ckpt: dict) -> dict:
    """The EMA shadow of a checkpoint dictionary, keyed like ``ckpt['state_dict']``."""
    for key, cb_state in (ckpt.get("callbacks") or {}).items():
        if key.startswith("EMACallback") and (cb_state or {}).get("ema_model"):
            ema = cb_state["ema_model"]
            prefix = (
                NET_PREFIX
                if any(k.startswith(NET_PREFIX) for k in ckpt["state_dict"])
                else "model."
            )
            return {prefix + k[len("module."):]: v for k, v in ema.items() if k.startswith("module.")}
    raise RuntimeError(
        "checkpoint has no EMA weights (released checkpoints hold the raw weights only; "
        "EMA weights are in the Lightning .ckpt files of your own runs)"
    )
