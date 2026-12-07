"""
CVRP variants of every TSP DataModule backend in `train.py`.

For each TSP backend the CVRP variant changes only what's necessary:

  1. `setup()` builds `CVRPDataStore` instead of `TSPDataStore`, so
     pre-parsed `pre_points` is `(N, V, 3)` (xy + demand) and `pre_tours`
     is depot-padded `(N, max_route_len)`.
  2. The streaming dataset's `_build_sample` uses `augment_cvrp_features`
     and `normalize_cvrp_features`, which respect the demand column.
  3. The collate (or vectorised batch builder, for the batched/resident/
     gds backends) uses `build_cvrp_adjacency_batch`, which reads V from
     the features tensor and zeros the diagonal so depot-pad self-loops
     vanish.

Everything else — chunk safetensors caching, conditional/unconditional
index mapping, DDP+worker stride sharding, CFG dropout-at-fetch-time,
double-buffer / resident / GDS I/O paths — is inherited from the TSP
parents unchanged. Embedding precomputation is identical: the empty
embedding cache key is model-only and the per-line cache key is file +
model-only, so existing `precompute_embeddings_*.py` scripts work as-is.

Public DataModule classes (one per backend, mirroring train.py imports):

    CVRPLangDataModule              -- tsp_data_optimized
    CVRPLangDataModuleResidentSharded -- tsp_data_resident_sharded
"""

from __future__ import annotations

import os
import warnings
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from drover.data.cvrp_data import (
    CVRPDataStore,
    CvrpStreamSampleMixin,
    augment_cvrp_features,
    build_cvrp_adjacency_batch,
    extract_referenced_customers,
    gather_pre_rows,
    make_cvrp_streaming_collate_fn,
    normalize_cvrp_features,
    permute_cvrp_customers,
)
from drover.data.collate import trim_token_batch


# ============================================================================
# Backend 1: optimized chunked safetensors (tsp_data_optimized)
# ============================================================================

from drover.data.tsp_data_optimized import (
    StreamPrefetchLoader,
    TSPLangDataModule as _OptimizedDM,
    _stack_node_idx,
)


class CVRPLangDataModule(_OptimizedDM):
    """
    CVRP variant of `tsp_data_optimized.TSPLangDataModule`.

    All other CVRP DataModules in this file derive from `_OptimizedDM` (or
    its descendants) and reuse the setup() override here via inheritance —
    so changing CVRPDataStore wiring in one place propagates everywhere.
    """

    # ----- prepare_data: precompute embeddings via CVRPDataStore ----------

    # ----- setup: parse splits + load the uncond embedding -----------
    def setup(self, stage: Optional[str] = None) -> None:
        # Load small embedding caches (.pt files) — same paths as TSP.
        if self.uncond_embeddings is None:
            path = self._uncond_cache_path or self._default_uncond_cache_path()
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Uncond embedding cache not found at {path}. "
                    f"Run precompute_embeddings.py first."
                )
            self.uncond_embeddings = torch.load(path, weights_only=True)


        # Build CVRPDataStore for each requested split.
        common_kwargs = dict(
            precompute_cache=False,
            cache_dir=self.cache_dir,
            encoder_name=self.args.t5_model,
            reload_cache=False,
            max_length=self.args.max_length,
            use_eos=self.args.use_eos,
            batch_size=self.args.batch_size,
        )
        if stage in ("fit", None) and self.train_dataset is None:
            self.train_dataset = CVRPDataStore(
                data_file=self.args.training_split, **common_kwargs
            )
        if stage in ("fit", "validate", None) and self.val_dataset is None:
            self.val_dataset = CVRPDataStore(
                data_file=self.args.validation_split, **common_kwargs
            )
        if stage in ("test", None) and self.test_dataset is None:
            self.test_dataset = CVRPDataStore(
                data_file=self.args.test_split, **common_kwargs
            )

        self._attach_pre_coord_scales()

    # ----- _make_stream: wire in the CVRP-aware iterable -----------------

    # ----- dataloaders use the CVRP collate -------------------------------

    def val_dataloader(self) -> DataLoader:
        stream = self._make_stream(
            self.val_dataset,
            shuffle=False,
            max_examples=self.args.validation_examples,
            cond_dropout=0.0,
            coord_normalize=str(getattr(self.args, "coord_normalize", "none")),
        )
        eval_bs = getattr(self.args, "eval_batch_size", 1)
        return DataLoader(
            stream,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=make_cvrp_streaming_collate_fn(return_dropout_mask=False),
        )

    def test_dataloader(self) -> DataLoader:
        stream = self._make_stream(
            self.test_dataset,
            shuffle=False,
            cond_dropout=0.0,
            coord_normalize=str(getattr(self.args, "coord_normalize", "none")),
        )
        eval_bs = getattr(self.args, "eval_batch_size", 1)
        return DataLoader(
            stream,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=make_cvrp_streaming_collate_fn(return_dropout_mask=False),
        )


# ============================================================================
# Backend 3: sharded memmap, sample-yielding (tsp_data_sharded_memmap)
# ============================================================================

from drover.data.sharded_memmap import (
    TSPShardedMemmapStreamDataset,
    TSPLangDataModule as _SampleShardedDM,
)


class CvrpShardedMemmapStreamDataset(CvrpStreamSampleMixin, TSPShardedMemmapStreamDataset):
    pass


class _CvrpSampleShardedMixin:
    """Plumbing shared by every sharded CVRP DataModule.

    Re-runs the parent's sharded-cache validation but constructs
    CVRPDataStore via the CVRPLangDataModule.setup pathway. Inherits
    `_ensure_legacy_cache_markers` and friends from the TSP parent.

    Also pins `_make_stream` to the sharded sample-yielding dataset so
    val/test dataloaders (which call `_make_stream`) read from the
    sharded cache instead of falling through to
    `CVRPLangDataModule._make_stream`, which would try to open
    chunk_*.safetensors files that don't exist for sharded backends.
    """

    def prepare_data(self) -> None:
        # The TSP parent's prepare_data calls _ensure_legacy_cache_markers.
        # We need that side-effect AND we need to construct CVRPDataStore so
        # the chunk safetensors path gets verified. The simplest way is to
        # call the TSP parent's marker-setup, then run the CVRP precompute
        # walk from CVRPLangDataModule.prepare_data.
        _SampleShardedDM.prepare_data(self)  # creates the _SHARDED_COMPAT markers
        # Note: we deliberately don't run the original optimized.prepare_data
        # because its TSPDataStore construction would re-trigger the strict
        # sharded check via the legacy cache path.


    def _make_stream(
        self,
        base_dataset,
        shuffle: bool,
        max_examples: Optional[int] = None,
        cond_dropout: float = 0.0,
        data_augment: int = 0,
        coord_normalize: str = "none",
    ):
        """Sharded sample-yielding stream — used by val/test dataloaders.

        Train dataloaders for batched / resident / GDS variants build
        their own stream class directly inside `train_dataloader` and
        do NOT call this method, so this single override correctly
        services val/test for every sharded subclass.
        """
        rank, world_size = self._rank_ws()

        stream = CvrpShardedMemmapStreamDataset(
            base_dataset=base_dataset,
            uncond_embeddings=self.uncond_embeddings,
            shuffle=shuffle,
            seed=42,
            rank=rank,
            world_size=world_size,
            max_examples=max_examples,
            num_workers=self.args.num_workers,
            cond_dropout=cond_dropout,
            local_shuffle=getattr(self.args, "shard_local_shuffle", True),
            sort_within_shard=getattr(self.args, "shard_sort_within_shard", True),
            data_augment=data_augment,
            coord_normalize=coord_normalize,
        )
        self._attach_ram_store(stream, base_dataset)
        return stream


class CVRPLangDataModuleShardedMemmapSample(
    _CvrpSampleShardedMixin, CVRPLangDataModule, _SampleShardedDM
):
    """Sample-yielding sharded variant. Useful as a base class — train.py
    uses the *batched* sharded variant below by default. `_make_stream`
    is inherited from `_CvrpSampleShardedMixin`, so train/val/test all
    use the sharded sample-yielding stream here."""


# ============================================================================
# Backend 4: sharded memmap, batched (tsp_data_sharded_memmap_batched)
# ============================================================================

from drover.data.sharded_memmap_batched import _identity_collate


    # val/test inherit the sample-yielding CVRP path from CVRPLangDataModule,
    # which uses the CVRP collate.


# ============================================================================
# Backend 5: resident sharded (tsp_data_resident_sharded)
# ============================================================================

from drover.data.tsp_resident import (
    TSPResidentShardedBatchStreamDataset,
    TSPLangDataModule as _ResidentDM,
)


class CvrpResidentShardedBatchStreamDataset(TSPResidentShardedBatchStreamDataset):
    """CVRP variant of the resident-shard batched dataset.

    Overrides `_materialize_batch_vectorised` so the vectorised metadata
    assembly uses CVRP feature augmentation and CVRP adjacency. The
    resident-shard prefetch + cond fill paths are inherited unchanged.
    """

    def _materialize_batch_vectorised(self, batch_descs):
        B = len(batch_descs)
        base = self.base

        g_idxs = np.empty(B, dtype=np.int64)
        c_idxs_or_neg = np.empty(B, dtype=np.int64)
        kinds = np.empty(B, dtype=np.int8)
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

        if base.pre_points is not None:
            if isinstance(base.pre_points, np.ndarray):
                features = np.array(base.pre_points[g_idxs], copy=True)
                tours = np.array(base.pre_tours[g_idxs], copy=True)
            else:  # variable-size store (list rows): size-homogeneous batch required
                features, tours = gather_pre_rows(base.pre_points, base.pre_tours, g_idxs)
            cond_types = base.pre_cond_types[g_idxs].astype(np.int64, copy=False)
            commands = tuple(base.pre_commands[i] for i in g_idxs)
            extra_strs = tuple(base.pre_extra_strs[i] for i in g_idxs)
            pre_ni = getattr(base, "pre_node_idx", None)
            node_idx_list = (
                [None] * B if pre_ni is None
                else [pre_ni[int(i)] for i in g_idxs]
            )
        else:
            fl, tl, cmdl, ctl, exl, nil = [], [], [], [], [], []
            for g in g_idxs:
                f, t, cmd, ct, ex, ni = base.get_example(int(g))
                fl.append(f); tl.append(t); cmdl.append(cmd); ctl.append(ct)
                exl.append(ex); nil.append(ni)
            features = np.stack(fl)
            tours = np.stack(tl)
            cond_types = np.asarray(ctl, dtype=np.int64)
            commands = tuple(cmdl)
            extra_strs = tuple(exl)
            node_idx_list = nil

        tours = tours.astype(np.int64, copy=False)

        # Skip customer permutation when NodeIdx is present (would desync the
        # relabel.py labels, which are tied to canonical customer order).
        _has_node_idx = any(n is not None for n in node_idx_list)
        if (self._aug_rng is not None and self.data_augment > 0
                and not _has_node_idx):
            V = features.shape[1]
            for b in range(B):
                fixed_idx = extract_referenced_customers(commands[b], extra_strs[b], V)
                f_b, t_b = permute_cvrp_customers(
                    features[b], tours[b], fixed_idx, self._aug_rng
                )
                features[b] = f_b
                tours[b] = t_b

        if self._aug_rng is not None:
            features = augment_cvrp_features(features, self.data_augment, self._aug_rng)
        if self.coord_normalize != "none":
            features = normalize_cvrp_features(features, self.coord_normalize)

        # Cond/null/uncond embedding scatter — identical to parent logic.
        pooled_out = torch.empty((B, self._pooled_D), dtype=torch.bfloat16)
        tokens_out = torch.empty((B, self._L, self._tokens_D), dtype=torch.bfloat16)
        mask_out = torch.empty((B, self._L), dtype=torch.bool)

        is_null = kinds == 1
        is_uncond = kinds == 2
        if is_null.any():
            null_pos = torch.from_numpy(np.flatnonzero(is_null))
            pooled_out[null_pos] = self.null_pooled.to(torch.bfloat16)
            tokens_out[null_pos] = self.null_tokens.to(torch.bfloat16)
            mask_out[null_pos] = self.null_mask
        if is_uncond.any():
            uncond_pos = torch.from_numpy(np.flatnonzero(is_uncond))
            pooled_out[uncond_pos] = self.uncond_pooled.to(torch.bfloat16)
            tokens_out[uncond_pos] = self.uncond_tokens.to(torch.bfloat16)
            mask_out[uncond_pos] = self.uncond_mask

        is_cond = kinds == 0
        if is_cond.any():
            cond_positions = np.flatnonzero(is_cond)
            cond_ci = c_idxs_or_neg[cond_positions]
            self._fill_cond_from_residency(
                pooled_out, tokens_out, mask_out, cond_positions, cond_ci
            )

        if self.variable_length:
            pooled_out, tokens_out, mask_out = trim_token_batch(
                pooled_out, tokens_out, mask_out,
                multiple_of=self.length_multiple_of,
            )
        token_batch = (pooled_out, tokens_out, mask_out)
        V = int(features.shape[1])

        return (
            torch.from_numpy(g_idxs),
            torch.from_numpy(features).float(),
            build_cvrp_adjacency_batch(tours, V),
            torch.from_numpy(tours),
            token_batch,
            torch.from_numpy(cond_types),
            commands,
            extra_strs,
            torch.from_numpy(dropped),
            _stack_node_idx(node_idx_list),
        )


class CVRPLangDataModuleResidentSharded(
    _CvrpSampleShardedMixin, CVRPLangDataModule, _ResidentDM
):
    """Resident-sharded CVRP DataModule."""

    def setup(self, stage: Optional[str] = None) -> None:
        # _ResidentDM.setup() does its own per-split marker creation before
        # super().setup(); replicate that side-effect, then run the CVRP setup.
        for split in (
            self.args.training_split,
            self.args.validation_split,
            self.args.test_split,
        ):
            self._ensure_one_legacy_cache_marker(split)
        CVRPLangDataModule.setup(self, stage)

    def train_dataloader(self) -> DataLoader:
        warnings.filterwarnings(
            "ignore",
            message=r"Your `IterableDataset` has `__len__` defined",
            category=UserWarning,
            module=r"pytorch_lightning\.utilities\.data",
        )

        p_drop = float(self.args.cond_dropout) if getattr(self.args, "cond_dropout", None) is not None else (0.0)
        rank, world_size = self._rank_ws()

        stream = CvrpResidentShardedBatchStreamDataset(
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
            data_augment=int(getattr(self.args, "data_augment", 0)),
            coord_normalize=str(getattr(self.args, "coord_normalize", "none")),
            variable_length=bool(getattr(self.args, "variable_length", False)),
            length_bucket_factor=int(getattr(self.args, "length_bucket_factor", 8)),
            length_multiple_of=int(getattr(self.args, "length_bucket_multiple_of", 8)),
            drop_reference_rows=getattr(self.args, "guide_training", "crg") != "crg",
        )
        self._train_stream = stream

        kwargs = dict(
            batch_size=None,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True,
            collate_fn=_identity_collate,
        )
        if self.args.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = self.args.prefetch_factor

        loader = DataLoader(stream, **kwargs)
        if torch.cuda.is_available():
            try:
                device = self.trainer.strategy.root_device
            except Exception:
                device = torch.device("cuda")
            return StreamPrefetchLoader(loader, device)
        return loader


__all__ = [
    "CVRPLangDataModule",
    "CVRPLangDataModuleShardedMemmapSample",
    "CVRPLangDataModuleResidentSharded",
]
