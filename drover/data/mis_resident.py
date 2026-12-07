"""
Sharded-memmap LightningDataModule for language-conditioned MIS diffusion.

Built on the same sharded-memmap embedding stack the production TSP/CVRP
pipeline uses (``precompute_embeddings_sharded.py`` writes the cache; the
``--use_sharded_memmap`` / ``--resident_shared_memmap`` flags select it). MIS
reuses that stack verbatim for the *language* embeddings and overrides only the
per-sample *graph* construction: instead of (coords, tour) -> edge adjacency, it
builds (symmetric graph adjacency, per-node label, node-validity mask) from the
parsed edge list + label vector, zero-padded to the batch max (MIS instances
have variable node counts).

The batch tuple mirrors the TSP layout positionally so the inherited
``TSPModel`` helpers keep working — train (10-tuple) / eval (9-tuple)::

    (idx, graph_adj, node_labels, node_mask, cond_input, cond_types,
     command, extra_str, [cond_dropout_mask,] node_idx)
"""

from __future__ import annotations

import os
import warnings
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from pytorch_lightning.utilities import rank_zero_info

from drover.data.mis_data import (
    MISDataStore,
    mis_relabel_unmentioned_list,
)
from drover.data.tsp_data_optimized import StreamPrefetchLoader
from drover.data.sharded_memmap import (
    TSPShardedMemmapStreamDataset,
)
from drover.data.sharded_memmap_batched import (
    TSPLangDataModule as _ShardedBatchedDM,
    _identity_collate,
)
from drover.data.tsp_resident import TSPResidentShardedBatchStreamDataset
from drover.data.collate import trim_token_batch
from drover.data.worker_init import (
    set_sharing_strategy_from_env as _worker_init_shm,
)


# ======================================================================
# Graph-sample padding helpers
# ======================================================================
def _adj_from_edges(edges: np.ndarray, n: int) -> np.ndarray:
    adj = np.zeros((n, n), dtype=np.float32)
    if edges.shape[0] > 0:
        adj[edges[:, 0], edges[:, 1]] = 1.0
        adj[edges[:, 1], edges[:, 0]] = 1.0     # symmetric; self-loops already removed
    np.fill_diagonal(adj, 0.0)
    return adj


def _ragged_arange(counts: np.ndarray) -> np.ndarray:
    """Vectorised ``np.concatenate([np.arange(c) for c in counts])``.

    Produces the within-row column index ``[0..c0-1, 0..c1-1, ...]`` for ragged
    rows without a Python-level loop over the batch, via the cumsum-reset trick:
    start an all-ones vector, then at each row boundary subtract the previous
    row length so the running cumsum restarts at 0.

    Assumes every count is >= 1 (every MIS instance has at least one node, and
    when present a node_idx vector has one entry per node), which guarantees the
    boundary indices are strictly increasing so the plain fancy-assignment is
    unambiguous.
    """
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    out = np.ones(total, dtype=np.int64)
    out[0] = 0
    if counts.shape[0] > 1:
        out[np.cumsum(counts[:-1])] = 1 - counts[:-1]
    return np.cumsum(out)


def _build_padded_graph_batch(edges_list, labels_list, node_idx_list):
    """Vectorised (edges -> padded graph batch) construction.

    Equivalent to ``_pad_graph_batch([_adj_from_edges(e, n) ...], labels,
    [ones(n) ...], node_idx_list)`` but skips the per-instance ``(n, n)``
    allocations and the per-instance ``from_numpy`` copies into the padded
    buffer. Instead it concatenates every batch edge once and writes the whole
    ``(B, Nmax, Nmax)`` adjacency with a SINGLE fused ``index_fill_`` on the
    flattened buffer.

    Adjacency is the dominant MIS-specific per-batch cost. Earlier versions:
      * the original Python loop:                ~15 ms/batch (B=512, Nmax=100)
      * torch scatter with np.ascontiguousarray: ~4.4 ms/batch
    Two things still cost more than they should there: the ``np.ascontiguousarray``
    copies that materialise the strided ``ev[:, 0]`` / ``ev[:, 1]`` columns before
    ``torch.from_numpy`` (numpy can't wrap a strided column), and the per-row
    ``np.arange`` Python loop for the label/node-idx column indices. We fix both:
    slice the columns as *torch* views of one contiguous ``from_numpy(ev)`` (torch
    advanced indexing accepts strided index tensors, so no copy), and build the
    ragged column indices with ``_ragged_arange``. The forward+reverse writes stay
    two ``index_put``s (measured faster than folding them into one); duplicate /
    self-loop edges are harmless (idempotent set + the diagonal is zeroed after).
    See tests/bench_mis_resident_opt.py for the per-phase numbers.
    """
    B = len(labels_list)
    labels_arrs = [np.asarray(l, dtype=np.float32) for l in labels_list]
    ns = np.fromiter((a.shape[0] for a in labels_arrs), dtype=np.int64, count=B)
    Nmax = int(ns.max()) if B else 0

    # Flat (row, col) coordinates of the live entries, shared by the label and
    # node-idx scatters: row b owns columns [0, ns[b]).
    row_ids = np.repeat(np.arange(B, dtype=np.int64), ns)
    col_ids = _ragged_arange(ns)

    # --- adjacency: fused torch scatter over every batch edge ---
    # Concatenate all batch edges once (np.repeat gives empty rows zero ids for
    # free, so no "nonempty" filter is needed), then write forward + reverse via
    # two index_put assignments. The (r, c) index tensors are taken as torch
    # views of the contiguous from_numpy(ev) — this avoids the np.ascontiguousarray
    # copies the strided ev[:, 0] / ev[:, 1] columns would otherwise force.
    graph_adj = torch.zeros(B, Nmax, Nmax)
    # Keep the store's native dtype (int32 since the compact preparse) and
    # widen to int64 ONCE on the concatenated result — torch index tensors
    # must be long, but a per-instance astype here would copy every edge
    # array on every batch.
    edge_arrs = [np.asarray(e) for e in edges_list]
    e_counts = np.fromiter((e.shape[0] for e in edge_arrs), dtype=np.int64, count=B)
    E_total = int(e_counts.sum())
    if E_total:
        bids_t = torch.from_numpy(np.repeat(np.arange(B, dtype=np.int64), e_counts))
        ev = np.concatenate(edge_arrs).astype(np.int64, copy=False)
        ev_t = torch.from_numpy(ev)                          # (E_total, 2) contiguous
        r_t = ev_t[:, 0]
        c_t = ev_t[:, 1]
        graph_adj[bids_t, r_t, c_t] = 1.0
        graph_adj[bids_t, c_t, r_t] = 1.0                    # symmetric
        graph_adj.diagonal(dim1=1, dim2=2).zero_()           # drop self-loops (matches _adj_from_edges)

    # --- labels: single flat scatter (no per-instance Python op) ---
    node_labels_np = np.zeros((B, Nmax), dtype=np.float32)
    if B:
        node_labels_np[row_ids, col_ids] = np.concatenate(labels_arrs)
    node_labels = torch.from_numpy(node_labels_np)

    # --- mask: fully vectorised (first ns[b] columns True) ---
    node_mask = torch.arange(Nmax).unsqueeze(0) < torch.from_numpy(ns).unsqueeze(1)

    if any(n is None for n in node_idx_list):
        node_idx_t = None
    else:
        ni_arrs = [np.asarray(ni, dtype=np.int64) for ni in node_idx_list]
        node_idx_np = np.zeros((B, Nmax), dtype=np.int64)
        # node-idx may be shorter than the label vector for an instance; scatter
        # each by its own length rather than reusing the label coordinates.
        ni_ns = np.fromiter((a.shape[0] for a in ni_arrs), dtype=np.int64, count=B)
        ni_rows = np.repeat(np.arange(B, dtype=np.int64), ni_ns)
        ni_cols = _ragged_arange(ni_ns)
        if ni_rows.size:
            node_idx_np[ni_rows, ni_cols] = np.concatenate(ni_arrs)
        node_idx_t = torch.from_numpy(node_idx_np)
    return graph_adj, node_labels, node_mask, node_idx_t


def _maybe_relabel_node_idx(stream, node_idx_list, commands, extra_strs, labels_list):
    """Train-time NodeIdx relabel of the unmentioned nodes (train.py
    ``--mis_relabel_unmentioned``).

    The MIS DataModules encode the flag as ``data_augment == 4`` on the train
    streams (the TSP level-4 convention; MIS has no coordinates, so no other
    augmentation level applies) — which also makes the inherited ``__iter__``
    seed ``_aug_rng`` per (epoch, rank, worker). Eval streams keep
    ``data_augment == 0``, so val/test ids are never touched. Mentioned ids are
    pinned inside :func:`mis_relabel_unmentioned_list`.
    """
    aug_rng = getattr(stream, "_aug_rng", None)
    if getattr(stream, "data_augment", 0) != 4 or aug_rng is None:
        return node_idx_list
    return mis_relabel_unmentioned_list(
        node_idx_list, commands, extra_strs,
        [int(np.asarray(l).shape[0]) for l in labels_list],
        aug_rng,
    )


def _pad_graph_batch(adjs, labels, masks, node_idx_list):
    """Pad a list of per-instance (adj, labels, mask, node_idx) to (B, Nmax)."""
    B = len(adjs)
    Nmax = max(int(a.shape[0]) for a in adjs)
    graph_adj = torch.zeros(B, Nmax, Nmax)
    node_labels = torch.zeros(B, Nmax)
    node_mask = torch.zeros(B, Nmax, dtype=torch.bool)
    for b in range(B):
        n = int(adjs[b].shape[0])
        graph_adj[b, :n, :n] = torch.from_numpy(np.asarray(adjs[b], dtype=np.float32))
        node_labels[b, :n] = torch.from_numpy(np.asarray(labels[b], dtype=np.float32))
        node_mask[b, :n] = torch.from_numpy(np.asarray(masks[b])).bool()
    if any(n is None for n in node_idx_list):
        node_idx_t = None
    else:
        node_idx_t = torch.zeros(B, Nmax, dtype=torch.long)
        for b, ni in enumerate(node_idx_list):
            ni = np.asarray(ni, dtype=np.int64)
            node_idx_t[b, : ni.shape[0]] = torch.from_numpy(ni)
    return graph_adj, node_labels, node_mask, node_idx_t


# ======================================================================
# Train stream (resident) — RAM-resident shards + fused torch gather
# ======================================================================
class MISResidentShardedBatchStreamDataset(TSPResidentShardedBatchStreamDataset):
    """Resident-shard MIS train dataset.

    Inherits the shard-disjoint worker partitioning, background shard
    prefetch, and the fused torch-gather conditional fill
    (``_fill_cond_from_residency``) from the TSP resident dataset — the same
    machinery that makes the TSP/CVRP resident path fast. Only the per-batch
    *graph* metadata assembly differs from TSP's coord/tour version, so we
    override ``_materialize_batch_vectorised`` to build the padded
    ``(B, Nmax, Nmax)`` adjacency / labels / mask via
    ``_build_padded_graph_batch``.
    """

    def _materialize_batch_vectorised(self, batch_descs):
        B = len(batch_descs)
        base = self.base

        g_idxs = np.empty(B, dtype=np.int64)
        c_idxs_or_neg = np.empty(B, dtype=np.int64)
        kinds = np.empty(B, dtype=np.int8)  # 0=cond, 1=null, 2=uncond
        dropped = np.empty(B, dtype=np.bool_)
        for b, desc in enumerate(batch_descs):
            g_idxs[b] = desc["g_idx"]
            kind = desc["kind"]
            if kind == "cond":
                kinds[b] = 0
                c_idxs_or_neg[b] = desc["c_idx"]
            else:
                c_idxs_or_neg[b] = -1
                kinds[b] = 1 if kind == "null" else 2
            dropped[b] = desc["is_dropped"]

        pre_ni = getattr(base, "pre_node_idx", None)
        edges_list = [base.pre_edges[int(g)] for g in g_idxs]
        labels_list = [base.pre_labels[int(g)] for g in g_idxs]
        commands = tuple(base.pre_commands[int(g)] for g in g_idxs)
        extra_strs = tuple(base.pre_extra_strs[int(g)] for g in g_idxs)
        cond_types = base.pre_cond_types[g_idxs].astype(np.int64, copy=False)
        node_idx_list = (
            [None] * B if pre_ni is None else [pre_ni[int(g)] for g in g_idxs]
        )
        node_idx_list = _maybe_relabel_node_idx(
            self, node_idx_list, commands, extra_strs, labels_list,
        )

        is_null = kinds == 1
        is_uncond = kinds == 2
        is_cond = kinds == 0

        # Pre-compute the token width we actually need (same logic as the TSP
        # resident parent) so the batch buffers are allocated AND filled at
        # the trimmed width. The previous full-width-then-trim allocated
        # (B, L, D_t) bf16 — ~270 MB per batch at B=256/L=256/D_t=2048 —
        # only to copy and discard most of it.
        L_alloc = self._compute_alloc_L(
            kinds, c_idxs_or_neg,
            has_cond=bool(is_cond.any()),
            has_null=bool(is_null.any()),
            has_uncond=bool(is_uncond.any()),
        )

        pooled_out = torch.empty((B, self._pooled_D), dtype=torch.bfloat16)
        tokens_out = torch.empty((B, L_alloc, self._tokens_D), dtype=torch.bfloat16)
        mask_out = torch.empty((B, L_alloc), dtype=torch.bool)

        if is_null.any():
            null_pos = torch.from_numpy(np.flatnonzero(is_null))
            pooled_out[null_pos] = self.null_pooled
            tokens_out[null_pos] = self.null_tokens[:L_alloc]
            mask_out[null_pos] = self.null_mask[:L_alloc]
        if is_uncond.any():
            uncond_pos = torch.from_numpy(np.flatnonzero(is_uncond))
            pooled_out[uncond_pos] = self.uncond_pooled
            tokens_out[uncond_pos] = self.uncond_tokens[:L_alloc]
            mask_out[uncond_pos] = self.uncond_mask[:L_alloc]

        if is_cond.any():
            cond_positions = np.flatnonzero(is_cond)
            cond_ci = c_idxs_or_neg[cond_positions]
            self._fill_cond_from_residency(
                pooled_out, tokens_out, mask_out, cond_positions, cond_ci,
                L_alloc=L_alloc,
            )

        # L_alloc already matches trim_token_batch's width; the post-hoc trim
        # remains only for the fallback where lengths.bin is missing and
        # L_alloc stayed at the full L.
        if self.variable_length and L_alloc >= self._L:
            pooled_out, tokens_out, mask_out = trim_token_batch(
                pooled_out, tokens_out, mask_out, multiple_of=self.length_multiple_of,
            )
        token_batch = (pooled_out, tokens_out, mask_out)

        graph_adj, node_labels, node_mask, node_idx_t = _build_padded_graph_batch(
            edges_list, labels_list, node_idx_list,
        )

        return (
            torch.from_numpy(g_idxs),
            graph_adj,
            node_labels,
            node_mask,
            token_batch,
            torch.from_numpy(cond_types),
            commands,
            extra_strs,
            torch.from_numpy(dropped),
            node_idx_t,
        )


# ======================================================================
# Eval stream (sample-yielding) + padding collate
# ======================================================================
class MISShardedMemmapStreamDataset(TSPShardedMemmapStreamDataset):
    """Sample-yielding MIS stream for val/test (collated by
    ``mis_sharded_sample_collate``)."""

    def _build_sample(self, global_idx: int, pooled, tokens, mask, is_dropped: bool):
        base = self.base
        edges = base.pre_edges[global_idx]
        labels = base.pre_labels[global_idx]
        command = base.pre_commands[global_idx]
        cond_type = int(base.pre_cond_types[global_idx])
        extra_str = base.pre_extra_strs[global_idx]
        pre_ni = getattr(base, "pre_node_idx", None)
        node_idx = None if pre_ni is None else pre_ni[global_idx]
        n = int(labels.shape[0])
        adj = _adj_from_edges(edges, n)
        return (
            int(global_idx),
            adj,
            np.asarray(labels, dtype=np.float32),
            np.ones(n, dtype=bool),
            (pooled, tokens, mask),
            int(cond_type),
            command,
            extra_str,
            bool(is_dropped),
            node_idx,
        )


def mis_sharded_sample_collate(batch):
    (idxs, adjs, labels, masks, embeddings, cond_types,
     commands, extra_strs, _dropped, node_idx_list) = zip(*batch)

    graph_adj, node_labels, node_mask, node_idx_t = _pad_graph_batch(
        list(adjs), list(labels), list(masks), list(node_idx_list)
    )
    pooled_list, tokens_list, mask_list = zip(*embeddings)
    token_batch = (
        torch.stack(pooled_list),
        torch.stack(tokens_list),
        torch.stack(mask_list),
    )
    return (
        torch.as_tensor(idxs, dtype=torch.long),
        graph_adj,
        node_labels,
        node_mask,
        token_batch,
        torch.as_tensor(cond_types, dtype=torch.long),
        tuple(commands),
        tuple(extra_strs),
        node_idx_t,
    )


# ======================================================================
# DataModule
# ======================================================================
class MISLangDataModule(_ShardedBatchedDM):
    """Sharded-memmap MIS DataModule. Reuses the parent's
    ``prepare_data`` / ``_ensure_legacy_cache_markers`` (which validate the
    sharded embedding cache and create the legacy-compat marker dirs that
    ``MISDataStore`` parses against). Only the graph-parsing DataStore and the
    streaming datasets are MIS-specific."""

    def setup(self, stage: Optional[str] = None) -> None:
        self._ensure_legacy_cache_markers(stage=stage, require_sharded=True)

        # ---- language embeddings (shared .pt; inherited path helpers) ----
        if self.uncond_embeddings is None:
            path = self._uncond_cache_path or self._default_uncond_cache_path()
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Uncond embedding cache not found at {path}."
                )
            rank_zero_info(f"[MISLangDataModule] Loading uncond embeddings from {path}")
            self.uncond_embeddings = torch.load(path, weights_only=True)

        # ---- graph DataStores (MIS parse) ----
        if stage in ("fit", None) and self.train_dataset is None:
            self.train_dataset = self._new_mis_store(self.args.training_split)
        if stage in ("fit", "validate", None) and self.val_dataset is None:
            self.val_dataset = self._new_mis_store(self.args.validation_split)
        if stage in ("test", None) and self.test_dataset is None:
            self.test_dataset = self._new_mis_store(self.args.test_split)

        self._attach_pre_coord_scales()

    def _new_mis_store(self, data_file) -> MISDataStore:
        return MISDataStore(
            data_file=data_file,
            precompute_cache=False,
            cache_dir=self.cache_dir,
            encoder_name=self.args.t5_model,
            reload_cache=False,
            max_length=self.args.max_length,
            use_eos=self.args.use_eos,
            batch_size=self.args.batch_size,
        )

    # ----- dataloaders -----

    def _make_eval_stream(self, base, max_examples=None) -> MISShardedMemmapStreamDataset:
        rank, world_size = self._rank_ws()
        stream = MISShardedMemmapStreamDataset(
            base_dataset=base,
            uncond_embeddings=self.uncond_embeddings,
            shuffle=False,
            seed=42,
            rank=rank,
            world_size=world_size,
            max_examples=max_examples,
            num_workers=0,
            cond_dropout=0.0,
            local_shuffle=False,
            sort_within_shard=True,
            data_augment=0,
            coord_normalize="none",
        )
        self._attach_ram_store(stream, base)
        return stream

    def val_dataloader(self) -> DataLoader:
        stream = self._make_eval_stream(
            self.val_dataset, max_examples=self.args.validation_examples,
        )
        return DataLoader(
            stream,
            batch_size=getattr(self.args, "eval_batch_size", 1),
            shuffle=False, num_workers=0, pin_memory=True,
            collate_fn=mis_sharded_sample_collate,
        )

    def test_dataloader(self) -> DataLoader:
        stream = self._make_eval_stream(self.test_dataset)
        return DataLoader(
            stream,
            batch_size=getattr(self.args, "eval_batch_size", 1),
            shuffle=False, num_workers=0, pin_memory=True,
            collate_fn=mis_sharded_sample_collate,
        )


# ======================================================================
# Resident-sharded DataModule (--resident_shared_memmap for MIS)
# ======================================================================
class MISLangDataModuleResidentSharded(MISLangDataModule):
    """MIS variant of the resident-sharded backend.

    Inherits MIS DataStore setup / language-embedding loading / eval
    dataloaders from ``MISLangDataModule``; only ``train_dataloader`` swaps
    in the resident-shard, fused-gather train stream
    (``MISResidentShardedBatchStreamDataset``). The worker-init plumbing
    (file_system shm sharing strategy) mirrors the TSP resident module.
    """

    def train_dataloader(self) -> DataLoader:
        warnings.filterwarnings(
            "ignore",
            message=r"Your `IterableDataset` has `__len__` defined",
            category=UserWarning,
            module=r"pytorch_lightning\.utilities\.data",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"Length of IterableDataset .* was reported to be",
            category=UserWarning,
        )

        p_drop = float(self.args.cond_dropout) if getattr(self.args, "cond_dropout", None) is not None else (0.0)
        rank, world_size = self._rank_ws()

        stream = MISResidentShardedBatchStreamDataset(
            base_dataset=self.train_dataset,
            uncond_embeddings=self.uncond_embeddings,
            shuffle=True,
            seed=42,
            rank=rank,
            world_size=world_size,
            max_examples=None,
            num_workers=self.args.num_workers,
            cond_dropout=p_drop,
            local_shuffle=getattr(self.args, "shard_local_shuffle", True),
            sort_within_shard=getattr(self.args, "shard_sort_within_shard", True),
            batch_size=self.args.batch_size,
            prefetch_depth=getattr(self.args, "shard_prefetch_depth", 1),
            # MIS has no coordinates; 4 = train-time NodeIdx relabel of the
            # nodes the language does not mention (--mis_relabel_unmentioned).
            data_augment=(
                4 if getattr(self.args, "mis_relabel_unmentioned", False) else 0
            ),
            coord_normalize="none",
            variable_length=bool(getattr(self.args, "variable_length", False)),
            length_bucket_factor=int(getattr(self.args, "length_bucket_factor", 8)),
            length_multiple_of=int(getattr(self.args, "length_bucket_multiple_of", 8)),
            drop_reference_rows=getattr(self.args, "guide_training", "crg") != "crg",
        )
        self._train_stream = stream

        # Main-process accounting of the conditional/unconditional split. Logged
        # here (not just in the worker __iter__) so it ALWAYS appears in the job
        # log regardless of DataLoader-worker stdout capture or epoch (resumed
        # runs skip the epoch-0 worker log). If total_cond == 0 the conditional
        # cache for the training split is empty (an upstream cache/parse issue);
        # otherwise the resident sampler will emit at this global ratio.
        _tc = len(stream._cond_pairs)
        _tu = len(stream._uncond_indices)
        _ns = len({c // stream._rows_per_shard for _, c in stream._cond_pairs})
        rank_zero_info(
            f"[resident-sampler/main] MIS train: total_cond={_tc} total_uncond={_tu} "
            f"(cond%={100.0 * _tc / max(1, _tc + _tu):.2f}) cond_shards={_ns} "
            f"num_workers={self.args.num_workers}"
        )

        worker_init_fn = _worker_init_shm

        kwargs = dict(
            batch_size=None,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True,
            collate_fn=_identity_collate,
        )
        if worker_init_fn is not None:
            kwargs["worker_init_fn"] = worker_init_fn
        if self.args.num_workers > 0:
            kwargs["persistent_workers"] = not getattr(
                self.args, "no_persistent_workers", False
            )
            kwargs["prefetch_factor"] = self.args.prefetch_factor

        loader = DataLoader(stream, **kwargs)
        if torch.cuda.is_available():
            try:
                device = self.trainer.strategy.root_device
            except Exception:
                device = torch.device("cuda")
            return StreamPrefetchLoader(loader, device)
        return loader
