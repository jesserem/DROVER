"""
tsp_lang_datamodule.py
======================

Optimised data loading stack for language-conditioned TSP diffusion on a
single H100 + 180 GB RAM + ~1 TB precomputed embeddings on NVMe.

Why this exists
---------------
The legacy ``TSPIterableDataset`` has four structural issues that manifest
as unstable GPU utilisation with large encoders (flan-t5-xl/xxl):

1. **Full-chunk clone on every boundary.** ``_load_chunk`` mmaps a
   safetensor chunk and immediately clones it into owned CPU memory.
   For flan-t5-xl (L=128, D=2048, chunk_size=20k) that is ~10 GB per
   chunk *per worker* and ~0.5–1.5 s of synchronous I/O on every
   transition — the dominant source of GPU dips.

2. **No proactive prefetch.** The kernel does not start reading chunk
   N+1 until it is explicitly opened; every transition pays a cold-cache
   stall.

3. **CFG dropout after I/O.** ``new_iterable_collate_fn`` overwrites
   ~p_drop of embeddings in the batch with the uncond embedding, after
   they have already been read from disk.

4. **Page-cache fragmentation.** Chunk-level worker sharding means N
   workers keep N distinct chunks hot (~40 GB for N=4) instead of
   cooperating on one.

Fixes shipped in this module
----------------------------
1. **Persistent mmap, per-sample row copies.** The mmap handle lives as
   long as the chunk is active; only the selected row (~512 kB for
   flan-t5-xl) is cloned lazily at yield time. Total data moved is the
   same, but it is amortised over sample emission instead of bursting at
   chunk boundaries.

2. **Double-buffered chunk loading.** A background thread fully
   materialises the next chunk into owned CPU RAM while the current
   chunk is being consumed. Chunk transitions are zero-wait.

3. **Dropout-at-fetch-time.** When ``cond_dropout > 0`` the dataset draws
   the Bernoulli coin *before* touching disk for each sample and swaps
   in the uncond embedding directly, skipping the read entirely. Saves
   ~p_drop of NVMe bandwidth. The dropout mask is still threaded into
   the batch so downstream logging (cond vs non-cond loss split) is
   preserved.

4. **Batched adjacency construction in collate.** Edges are written with
   a single vectorised scatter over the whole batch instead of one
   matrix per sample. Trivial for V=20 (still free) and meaningful for
   V≥100.

5. **``LightningDataModule`` wrapper.** Cleaner separation than holding
   datasets on the ``LightningModule``; also standardises the shuffle/
   rank/worker plumbing.

Tuning for single H100
----------------------
- ``num_workers=2`` (occasionally 4): more workers mostly widen the
  page-cache working set without raising throughput on this pipeline.
- ``prefetch_factor=4``
- ``persistent_workers=True``
- ``pin_memory=True``
- Double-buffering is always on; each worker keeps at most two chunks
  materialised at once (~21 GB for flan-t5-xl, ~42 GB for flan-t5-xxl).

Drop-in usage
-------------
Swap ``TSPIterableDataset`` for ``TSPChunkStreamDataset`` and
``new_iterable_collate_fn`` for ``make_streaming_collate_fn`` — both
preserve the existing batch tuple contract. Alternatively, delete the
``setup``/``train_dataloader``/``val_dataloader``/``test_dataloader``
methods on the LightningModule and instantiate ``TSPLangDataModule`` in
``train.py`` (see the integration notes at the bottom of this file).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_info


from drover.data.tsp_data import TSPDataStore  # existing parser/cache class
from drover.data.collate import trim_token_batch


class _StreamPrefetcher:
    """Overlaps CPU→GPU transfer for batch N+1 with GPU compute on batch N."""

    def __init__(self, loader, device):
        self.loader = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.next_batch = None
        self._preload()

    def _to_device(self, obj):
        if torch.is_tensor(obj):
            return obj.to(self.device, non_blocking=True)
        if isinstance(obj, tuple):
            return tuple(self._to_device(x) for x in obj)
        if isinstance(obj, list):
            return [self._to_device(x) for x in obj]
        return obj

    def _record(self, obj):
        stream = torch.cuda.current_stream()
        if torch.is_tensor(obj):
            obj.record_stream(stream)
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                self._record(x)

    def _preload(self):
        try:
            raw = next(self.loader)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = self._to_device(raw)

    def next(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.next_batch
        if batch is not None:
            self._record(batch)
            self._preload()
        return batch


class StreamPrefetchLoader:
    """Wraps a DataLoader and yields batches already on the target device,
    overlapping H2D transfer with GPU compute via a background CUDA stream."""

    def __init__(self, loader, device):
        self.loader = loader
        self.device = device

    @property
    def sampler(self):
        return self.loader.sampler

    @property
    def dataset(self):
        return self.loader.dataset

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        prefetcher = _StreamPrefetcher(self.loader, self.device)
        batch = prefetcher.next()
        while batch is not None:
            yield batch
            batch = prefetcher.next()


# ======================================================================
# Collate functions
# ======================================================================

def _build_adjacency_batch(tours_np: np.ndarray) -> torch.Tensor:
    """
    Vectorised batched adjacency construction.

    Arguments
    ---------
    tours_np : (B, V+1) int64 numpy array of tour indices (closed tour).

    Returns
    -------
    adjs : (B, V, V) float32 tensor with symmetric 0/1 adjacency.
    """
    B, L = tours_np.shape
    V = int(tours_np.max()) + 1
    adjs = np.zeros((B, V, V), dtype=np.float32)

    # (B, V) forward and backward index arrays
    src = tours_np[:, :-1]
    dst = tours_np[:, 1:]
    batch_idx = np.broadcast_to(
        np.arange(B)[:, None], src.shape
    )
    adjs[batch_idx, src, dst] = 1.0
    adjs[batch_idx, dst, src] = 1.0
    return torch.from_numpy(adjs)


def _stack_node_idx(node_idx_list):
    """Stack per-sample NodeIdx labels into a (B, N) long tensor.

    Returns None when the dataset has no NodeIdx (any sample None) — relabel.py
    relabels a whole file, so it is all-or-none. Ragged N (mixed problem
    sizes) falls back to a tuple of per-sample long tensors.
    """
    if any(n is None for n in node_idx_list):
        return None
    try:
        return torch.from_numpy(np.stack(node_idx_list)).long()
    except ValueError:
        return tuple(torch.as_tensor(n, dtype=torch.long) for n in node_idx_list)


def make_streaming_collate_fn(return_dropout_mask: bool = True,
                              variable_length: bool = False,
                              multiple_of: int = 8):
    """
    Build a collate that stacks the 9-tuple emitted by
    ``TSPChunkStreamDataset`` into batched tensors.

    If ``return_dropout_mask=False`` the last tuple element is dropped so
    the output matches the legacy 8-tuple from ``iterable_collate_fn``.

    When ``variable_length`` is set the stacked ``(pooled, tokens, mask)``
    batch is trimmed to its longest real sequence (see
    ``trim_token_batch``); this is numerically a no-op for the model.
    """
    def collate(batch):
        (idxs, points_list, tour_list, embeddings,
         cond_types, commands, extra_strs, dropped, node_idx_list) = zip(*batch)

        # -- stack numeric tensors once (single pass) --
        idxs_t = torch.as_tensor(idxs, dtype=torch.long)

        # points: stack numpy first then one from_numpy — avoids B small copies
        points_t = torch.from_numpy(np.stack(points_list)).float()
        tours_np = np.stack(tour_list).astype(np.int64)
        tours_t = torch.from_numpy(tours_np)

        adjs_t = _build_adjacency_batch(tours_np)

        # -- embeddings --
        pooled_list, tokens_list, mask_list = zip(*embeddings)
        pooled_t = torch.stack(pooled_list)
        tokens_t = torch.stack(tokens_list)
        mask_t = torch.stack(mask_list)
        if variable_length:
            pooled_t, tokens_t, mask_t = trim_token_batch(
                pooled_t, tokens_t, mask_t, multiple_of=multiple_of,
            )
        token_batch = (pooled_t, tokens_t, mask_t)

        cond_types_t = torch.as_tensor(cond_types, dtype=torch.long)
        dropout_mask = torch.as_tensor(dropped, dtype=torch.bool)
        node_idx_t = _stack_node_idx(node_idx_list)

        if return_dropout_mask:
            return (
                idxs_t, points_t, adjs_t, tours_t,
                token_batch, cond_types_t,
                commands, extra_strs, dropout_mask, node_idx_t,
            )
        return (
            idxs_t, points_t, adjs_t, tours_t,
            token_batch, cond_types_t,
            commands, extra_strs, node_idx_t,
        )

    return collate


# ======================================================================
# LightningDataModule
# ======================================================================

class TSPLangDataModule(pl.LightningDataModule):
    """
    LightningDataModule that owns the train / val / test dataset lifecycle
    and the cached empty-prompt (uncond) embedding. The sharded / resident
    data modules in this package subclass it.
    """

    def __init__(
        self,
        args,
        *,
        cache_dir: Optional[str] = None,
        uncond_cache_path: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        args
            The argparse namespace used by train.py. Only a handful of
            fields are read: ``training_split``, ``validation_split``,
            ``test_split``, ``t5_model``, ``max_length``, ``use_eos``,
            ``batch_size``, ``num_workers``, ``prefetch_factor``,
            ``drop_last``, ``validation_examples``,
            ``reload_cache``, ``do_train``, and (optionally)
            ``embedding_folder``.
        cache_dir
            Root directory for embedding caches. Defaults to
            ``args.embedding_folder``.
        uncond_cache_path
            Explicit path to the empty-string (uncond) embedding .pt
            file. If None, the path is derived from ``cache_dir`` using
            the same MD5 hashing scheme that ``TSPDataStore`` uses for
            its own uncond cache, so the default Just Works when you
            precomputed embeddings with the stock pipeline.
        """
        super().__init__()
        self.args = args
        self.cache_dir = cache_dir or getattr(args, "embedding_folder", None)
        self._uncond_cache_path = uncond_cache_path

        # Populated in setup() — after prepare_data has ensured the
        # caches on disk exist.
        self.uncond_embeddings: Optional[tuple] = None

        # Populated in setup()
        self.train_dataset: Optional[TSPDataStore] = None
        self.val_dataset: Optional[TSPDataStore] = None
        self.test_dataset: Optional[TSPDataStore] = None

        # Keep a ref to the streaming dataset for set_epoch on_train_epoch_start
        self._train_stream = None

    # ----- cache-path helpers --------------------------------------------

    # ----- Lightning hooks ------------------------------------------------

    def _default_uncond_cache_path(self) -> str:
        """Mirrors TSPDataStore._get_uncond_cache_key — so whatever
        precompute_embeddings.py wrote, we find."""
        from drover.utils.cache_keys import get_uncond_cache_key
        key = get_uncond_cache_key(
            self.args.t5_model, self.args.max_length, self.args.use_eos
        )
        fname = f"uncond_{key}.pt"
        if self.cache_dir is None:
            raise ValueError(
                "cache_dir is None; pass cache_dir= or set args.embedding_folder "
                "or provide uncond_cache_path explicitly."
            )
        return os.path.join(self.cache_dir, fname)

    def setup(self, stage: Optional[str] = None) -> None:
        """Runs on every rank. Lightweight: loads the small cached
        embeddings and parses text lines / chunk metadata. No embedding
        chunk payload is touched here."""

        # ---- 1. Load the cached uncond embedding (small, ~MB) ----
        # These live in self because the model may want to read them at
        # inference (CFG sampling), and model.setup() runs *after* this
        # method on every rank — so `self.trainer.datamodule.uncond_embeddings`
        # will be populated by the time any model code asks for it.
        if self.uncond_embeddings is None:
            path = self._uncond_cache_path or self._default_uncond_cache_path()
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Uncond embedding cache not found at {path}. "
                    f"Run precompute_embeddings.py first."
                )
            rank_zero_info(f"[TSPLangDataModule] Loading uncond embeddings from {path}")
            self.uncond_embeddings = torch.load(path, weights_only=True)

        # ---- 2. Parse data files and load chunk metadata ----------------
        if stage in ("fit", None) and self.train_dataset is None:
            self.train_dataset = TSPDataStore(
                data_file=self.args.training_split,
                precompute_cache=False,
                cache_dir=self.cache_dir,
                encoder_name=self.args.t5_model,
                reload_cache=False,
                max_length=self.args.max_length,
                use_eos=self.args.use_eos,
                batch_size=self.args.batch_size,
            )

        if stage in ("fit", "validate", None) and self.val_dataset is None:
            self.val_dataset = TSPDataStore(
                data_file=self.args.validation_split,
                precompute_cache=False,
                cache_dir=self.cache_dir,
                encoder_name=self.args.t5_model,
                reload_cache=False,
                max_length=self.args.max_length,
                use_eos=self.args.use_eos,
                batch_size=self.args.batch_size,
            )

        if stage in ("test", None) and self.test_dataset is None:
            self.test_dataset = TSPDataStore(
                data_file=self.args.test_split,
                precompute_cache=False,
                cache_dir=self.cache_dir,
                encoder_name=self.args.t5_model,
                reload_cache=False,
                max_length=self.args.max_length,
                use_eos=self.args.use_eos,
                batch_size=self.args.batch_size,
            )

        self._attach_pre_coord_scales()

    # ----- internal -------------------------------------------------------
    def _attach_pre_coord_scales(self) -> None:
        """Precompute the per-instance coord scale on val/test datasets so the
        model can report costs in original (pre-normalize) units.

        Idempotent and a no-op when `coord_normalize == "none"` (scales are
        all 1.0 anyway, so we still attach for a uniform attribute contract).
        """
        method = str(getattr(self.args, "coord_normalize", "none"))
        for ds in (self.val_dataset, self.test_dataset):
            if ds is None:
                continue
            if getattr(ds, "pre_coord_scales", None) is not None:
                continue
            if getattr(ds, "pre_points", None) is None:
                continue
            ds.pre_coord_scales = ds.compute_pre_coord_scales(method)

    def _make_stream(self, base_dataset, **kwargs):
        """Iterable dataset for one split; implemented by the sharded data modules."""
        raise NotImplementedError

    def _rank_ws(self) -> Tuple[int, int]:
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            return (
                torch.distributed.get_rank(),
                torch.distributed.get_world_size(),
            )
        return 0, 1


    # ----- dataloaders ----------------------------------------------------

    def val_dataloader(self) -> DataLoader:
        stream = self._make_stream(
            self.val_dataset,
            shuffle=False,
            max_examples=self.args.validation_examples,
            cond_dropout=0.0,
            coord_normalize=str(getattr(self.args, "coord_normalize", "none")),
        )
        # Val path: return the legacy 8-tuple (no dropout_mask) so
        # legacy validation_step code needs no changes. Trimming a B=1
        # eval batch to its own length is a pure win (no bucketing needed).
        collate = make_streaming_collate_fn(
            return_dropout_mask=False,
            variable_length=bool(getattr(self.args, "variable_length", False)),
            multiple_of=int(getattr(self.args, "length_bucket_multiple_of", 8)),
        )
        eval_bs = getattr(self.args, 'eval_batch_size', 1)
        return DataLoader(
            stream,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate,
        )

    def test_dataloader(self) -> DataLoader:
        stream = self._make_stream(
            self.test_dataset,
            shuffle=False,
            cond_dropout=0.0,
            coord_normalize=str(getattr(self.args, "coord_normalize", "none")),
        )
        collate = make_streaming_collate_fn(
            return_dropout_mask=False,
            variable_length=bool(getattr(self.args, "variable_length", False)),
            multiple_of=int(getattr(self.args, "length_bucket_multiple_of", 8)),
        )
        eval_bs = getattr(self.args, 'eval_batch_size', 1)
        return DataLoader(
            stream,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=collate,
        )

    # ----- helpers for the LightningModule --------------------------------
    def set_train_epoch(self, epoch: int) -> None:
        """Called from ``on_train_epoch_start`` on the LightningModule."""
        if self._train_stream is not None:
            self._train_stream.set_epoch(epoch)
