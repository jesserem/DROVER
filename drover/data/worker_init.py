"""Shared DataLoader ``worker_init_fn`` helpers.

PyTorch DataLoader workers spawned with the ``spawn`` start method (the
default for CUDA workloads) re-import modules in a fresh interpreter, so
module-level state set in the main process — including
``torch.multiprocessing.set_sharing_strategy(...)`` — is NOT inherited.
This module provides a small init function that re-applies the
sharing strategy inside every worker.

Why ``file_system`` matters
---------------------------
The default ``file_descriptor`` strategy uses POSIX shared memory backed
by ``/dev/shm`` (a tmpfs in RAM). Inside Apptainer / Docker containers
``/dev/shm`` is typically small, and large training batches (B×L×D_t at
D_t≈3000) overflow it, producing:

    Unexpected bus error encountered in worker. This might be caused by
    insufficient shared memory (shm).

``file_system`` routes the same data through memory-mapped regular files
under ``$TMPDIR``, which on HPC nodes is typically a large local NVMe.
"""
from __future__ import annotations

import os

# Strategy used when PYTORCH_MULTIPROCESSING_SHARING_STRATEGY is unset. Kept at
# the historical ``file_system`` so a bare ``python train.py`` (no env var)
# behaves exactly as before; the run_scripts export the env var to override it.
_DEFAULT_SHARING_STRATEGY = "file_system"


def _apply_sharing_strategy(strat: str) -> None:
    """Set the tensor-sharing strategy inside a worker, swallowing failures.

    Safe to call repeatedly; PyTorch validates the argument and the underlying
    setter is idempotent. Older platforms without multiprocessing support fall
    through silently rather than blowing up the worker.
    """
    try:
        import torch.multiprocessing as mp
        mp.set_sharing_strategy(strat)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[worker_init] Warning: failed to set sharing strategy to '{strat}'. "
            "This may cause OOM ('file_system') or fd-exhaustion ('file_descriptor') "
            "errors in workers when training with large batches. Original exception:"
            f" {exc}"
            )


def set_sharing_strategy_from_env(worker_id: int) -> None:  # noqa: ARG001
    """Apply the strategy named by ``PYTORCH_MULTIPROCESSING_SHARING_STRATEGY``.

    Defaults to ``file_system`` when the env var is unset. Mirrors what
    ``train.py`` applies in the main process so the producer (worker) and
    consumer (main / pin_memory thread) agree on the strategy. Use this instead
    of ``set_sharing_strategy_file_system`` so the run_scripts' env var is the
    single switch — e.g. ``file_descriptor`` to avoid the torch_shm_manager
    daemon (whose socket can time out under load and crash the pin_memory
    thread).
    """
    _apply_sharing_strategy(
        os.environ.get("PYTORCH_MULTIPROCESSING_SHARING_STRATEGY",
                       _DEFAULT_SHARING_STRATEGY)
    )
