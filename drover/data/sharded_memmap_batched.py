"""
Batched sharded-memmap dataset for language-conditioned TSP diffusion.

This is a faster training-only variant of tsp_data_sharded_memmap.py.  The
previous sharded implementation still yielded *one sample at a time*, so the
DataLoader had to recursively collate 64 nested tuples and the dataset still did
one np.array(...) copy per row.  This file makes the IterableDataset yield a
complete batch directly:

  - DataLoader(batch_size=None): no Python-side recursive collate over samples.
  - Conditional embeddings are read with batched np.memmap indexing per shard.
  - The returned tuple is already the same 9-tuple batch consumed by training.
  - Val/test stay on the simpler sample-yielding path from tsp_data_sharded_memmap.

It expects the same on-disk format produced by precompute_embeddings_sharded.py.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from drover.data.collate import load_sharded_lengths
from drover.data.sharded_memmap import (
    TSPShardedMemmapStreamDataset,
    TSPLangDataModule as _SampleShardedDataModule,
    SHARDED_SUFFIX,
    MANIFEST_FILE,
    DONE_FILE,
)


def _identity_collate(x):
    """Used with DataLoader(batch_size=None): return the dataset item unchanged."""
    return x


from drover.utils.cache_keys import get_cond_cache_key as _cond_cache_key  # noqa: E402
# Shared file-contents+encoder hash; must match the precompute scripts and the
# other data backends, so it has a single definition.


def _build_adjacency_batch(tours_np: np.ndarray) -> torch.Tensor:
    """Vectorised adjacency construction, matching tsp_data_optimized.

    The scatter is done in torch, not numpy: torch's advanced-index
    assignment into the (B, V, V) buffer is ~10x faster than numpy's
    fancy-index assignment (numpy's 3-D scatter into a multi-MB array is
    cache-unfriendly). Output is bit-identical (idempotent 0/1 writes).
    """
    B, _ = tours_np.shape
    V = int(tours_np.max()) + 1
    adjs = torch.zeros(B, V, V)
    src = torch.from_numpy(np.ascontiguousarray(tours_np[:, :-1]))
    dst = torch.from_numpy(np.ascontiguousarray(tours_np[:, 1:]))
    bidx = torch.arange(B).unsqueeze(1).expand_as(src)
    adjs[bidx, src, dst] = 1.0
    adjs[bidx, dst, src] = 1.0
    return adjs


class TSPShardedMemmapBatchStreamDataset(TSPShardedMemmapStreamDataset):
    """Training dataset that yields already-collated batches.

    The batch format is exactly what make_streaming_collate_fn(return_dropout_mask=True)
    would return:

        (idxs, points, adjs, tours, token_batch, cond_types,
         commands, extra_strs, dropout_mask)
    """

    def __init__(self, *args, batch_size: int,
                 variable_length: bool = False,
                 length_bucket_factor: int = 8,
                 length_multiple_of: int = 8,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = int(batch_size)
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.variable_length = bool(variable_length)
        self.length_bucket_factor = int(length_bucket_factor)
        self.length_multiple_of = int(length_multiple_of)
        # Per-conditional-row token lengths for length-bucketed batching.
        # None when disabled or when the cache predates v2 (no lengths.bin),
        # in which case we still trim per batch but skip bucketing.
        self._cond_lengths = None
        if self.variable_length and self._cond_pairs:
            max_cond = max(c for _, c in self._cond_pairs)
            self._cond_lengths = load_sharded_lengths(
                self.cache_path, self._shards, self._rows_per_shard, max_cond
            )

    def _item_len(self) -> int:
        # Same item-level length as the sample-yielding parent class.
        rank_items = self._global_total // self.world_size
        if not self.shuffle:
            return rank_items
        nw = self._num_workers_effective
        worker_limit = rank_items // nw
        return (worker_limit // self.batch_size) * self.batch_size * nw

    def __len__(self) -> int:
        # With DataLoader(batch_size=None), len(dataset) must be number of batches.
        return self._item_len() // self.batch_size


    def _uncond_len(self, mask_t) -> int:
        try:
            return int(mask_t.bool().sum().item())
        except Exception:
            return int(self._L)

    def _desc_length(self, desc) -> int:
        kind = desc["kind"]
        if kind == "cond" and self._cond_lengths is not None:
            c = int(desc["c_idx"])
            if 0 <= c < len(self._cond_lengths):
                return int(self._cond_lengths[c])
            return int(self._L)
        if kind == "null":
            return self._uncond_len(self.null_mask)
        if kind == "uncond":
            return self._uncond_len(self.uncond_mask)
        return int(self._L)


class TSPLangDataModule(_SampleShardedDataModule):
    """Batched training DataModule.

    Validation and test dataloaders are inherited from tsp_data_sharded_memmap
    and remain sample-yielding for compatibility.  Training uses the batched
    dataset above.
    """

    def _split_files_for_stage(self, stage=None):
        """Return split files needing legacy compatibility markers."""
        # Backwards compatibility: an older batched version passed a single
        # data_file directly. Lightning stages are the values below; any other
        # string is treated as a path.
        if isinstance(stage, str) and stage not in {"fit", "validate", "test"}:
            return [stage]

        files = []
        if stage in ("fit", None) and getattr(self.args, "training_split", None) is not None:
            files.append(self.args.training_split)
        if stage in ("fit", "validate", None) and getattr(self.args, "validation_split", None) is not None:
            files.append(self.args.validation_split)
        if stage in ("test", None) and getattr(self.args, "test_split", None) is not None:
            files.append(self.args.test_split)
        return list(dict.fromkeys(files))

    def _ensure_legacy_cache_markers(self, stage=None, require_sharded: bool = True) -> None:
        """Let TSPDataStore parse splits while embeddings live in *_sharded.

        The base sharded DataModule calls this as
        `_ensure_legacy_cache_markers(stage=..., require_sharded=True)`. The
        first batched version accidentally overrode it with a data-file-only
        signature, causing the reported TypeError.
        """
        if self.cache_dir is None:
            raise ValueError(
                "cache_dir is None. Pass cache_dir=model.cache_dir when constructing "
                "the sharded TSPLangDataModule."
            )

        os.makedirs(self.cache_dir, exist_ok=True)
        for data_file in self._split_files_for_stage(stage):
            if data_file is None:
                continue
            key = _cond_cache_key(data_file, self.args.t5_model, self.args.max_length, self.args.use_eos)
            flat_dir = os.path.join(self.cache_dir, key)
            sharded_dir = f"{flat_dir}{SHARDED_SUFFIX}"

            manifest_path = os.path.join(sharded_dir, MANIFEST_FILE)
            done_path = os.path.join(sharded_dir, DONE_FILE)
            if require_sharded and not (os.path.exists(manifest_path) and os.path.exists(done_path)):
                raise FileNotFoundError(
                    f"Expected sharded embedding cache at {sharded_dir}, but it is not complete. "
                    f"Missing {MANIFEST_FILE} or {DONE_FILE}. Run precompute_embeddings_sharded.py for {data_file}."
                )

            os.makedirs(flat_dir, exist_ok=True)
            marker = os.path.join(flat_dir, "_SHARDED_COMPAT")
            if not os.path.exists(marker):
                with open(marker, "w") as f:
                    f.write(f"payload={sharded_dir}\n")

    def prepare_data(self) -> None:
        # Use the base sharded DataModule's prepare_data(), not the original
        # optimized one. It will call the compatible helper above.
        super().prepare_data()
