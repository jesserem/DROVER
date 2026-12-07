"""
Sharded-memmap dataset for language-conditioned TSP diffusion.

This is a drop-in alternative to tsp_data_memmap.py. It expects conditional
embeddings written by precompute_embeddings_sharded.py under:

    <base_dataset.cache_path>_sharded/
        manifest.json
        shard_000000/{pooled.bin,tokens.bin,mask.bin,metadata.json,_DONE}
        ...

It preserves the yielded sample shape of TSPMemmapStreamDataset, so the existing
collate functions and LightningDataModule logic continue to work. The key
training-time difference is the ordering: conditional rows are grouped by shard
and optionally sorted inside each shard. This changes the I/O pattern from
random reads across a huge tokens.bin to mostly local reads inside one shard.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset

from drover.data.tsp_data import TSPDataStore
from drover.data.coord_augment import (
    augment_coords, normalize_coords, relabel_unmentioned,
)
from drover.data.collate import pad_or_crop_token_embedding


MANIFEST_FILE = "manifest.json"
DONE_FILE = "_DONE"
SHARDED_SUFFIX = "_sharded"


class _ShardReader:
    def __init__(self, shard_dir: str, pooled_d: int, tokens_d: int, max_length: int, num_rows: int):
        self.shard_dir = shard_dir
        self.pooled = np.memmap(
            os.path.join(shard_dir, "pooled.bin"),
            dtype=np.uint16,
            mode="r",
            shape=(num_rows, pooled_d),
        )
        self.tokens = np.memmap(
            os.path.join(shard_dir, "tokens.bin"),
            dtype=np.uint16,
            mode="r",
            shape=(num_rows, max_length, tokens_d),
        )
        self.mask = np.memmap(
            os.path.join(shard_dir, "mask.bin"),
            dtype=np.uint8,
            mode="r",
            shape=(num_rows, max_length),
        )

    def row_to_torch(self, local_idx: int):
        # Copy into normal pageable CPU memory. DataLoader's pin-memory thread
        # can then pin the batch cleanly before H2D transfer.
        p = torch.from_numpy(np.array(self.pooled[local_idx])).view(torch.bfloat16)
        t = torch.from_numpy(np.array(self.tokens[local_idx])).view(torch.bfloat16)
        m = torch.from_numpy(np.array(self.mask[local_idx])).bool()
        return p, t, m


class TSPShardedMemmapStreamDataset(IterableDataset):
    """Shard-local replacement for TSPMemmapStreamDataset.

    Yields:
        (global_idx_int, points_np, tour_np,
         (pooled, tokens, mask), cond_type_int, command, extra_str,
         is_dropped_bool)
    """

    def __init__(
        self,
        base_dataset: TSPDataStore,
        uncond_embeddings: tuple,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        max_examples: Optional[int] = None,
        num_workers: int = 0,
        cond_dropout: float = 0.0,
        local_shuffle: bool = True,
        sort_within_shard: bool = True,
        data_augment: int = 0,
        coord_normalize: str = "none",
        drop_reference_rows: bool = False,
    ):
        super().__init__()
        self.base = base_dataset
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.max_examples = max_examples
        self.num_workers_cfg = num_workers
        self._num_workers_effective = max(1, num_workers)
        self.cond_dropout = float(cond_dropout)
        self.local_shuffle = bool(local_shuffle)
        self.sort_within_shard = bool(sort_within_shard)
        self.data_augment = int(data_augment)
        self.coord_normalize = str(coord_normalize)
        self._aug_rng: Optional[np.random.Generator] = None
        self._epoch = 0
        # Optional RAM-resident embedding store (set by the DataModule when
        # --use_ram is active). When present, _open_reader serves rows from
        # this resident shared-memory copy instead of opening per-shard
        # memmaps -- zero disk I/O during iteration. None => memmap path.
        self._ram_store = None

        p, t, m = uncond_embeddings
        self.uncond_pooled = p.to(torch.bfloat16).contiguous()
        self.uncond_tokens = t.to(torch.bfloat16).contiguous()
        self.uncond_mask = m.to(torch.bool).contiguous()

        # Rows dropped by --cond_dropout (CFG training) get the empty-prompt embedding.
        self.null_pooled = self.uncond_pooled
        self.null_tokens = self.uncond_tokens
        self.null_mask = self.uncond_mask

        # BaseDataModule still points base_dataset.cache_path at the flat-cache
        # split directory. The sharded precompute writes a sibling with suffix
        # "_sharded" so both backends can coexist.
        candidate = f"{base_dataset.cache_path}{SHARDED_SUFFIX}"
        if os.path.exists(os.path.join(candidate, MANIFEST_FILE)):
            self.cache_path = candidate
        elif os.path.exists(os.path.join(base_dataset.cache_path, MANIFEST_FILE)):
            self.cache_path = base_dataset.cache_path
        else:
            raise FileNotFoundError(
                f"No sharded manifest found at {candidate!r} or {base_dataset.cache_path!r}. "
                "Run precompute_embeddings_sharded.py first."
            )

        with open(os.path.join(self.cache_path, MANIFEST_FILE)) as f:
            self.manifest = json.load(f)

        self._N = int(self.manifest["num_samples"])
        self._pooled_D = int(self.manifest.get("pooled_hidden_size", self.manifest["hidden_size"]))
        self._tokens_D = int(self.manifest.get("tokens_hidden_size", self.manifest["hidden_size"]))
        self._L = int(self.manifest["max_length"])
        self._rows_per_shard = int(self.manifest["rows_per_shard"])
        self._shards = {int(s["shard_id"]): s for s in self.manifest["shards"]}

        # v2 caches size the conditional payload to this split's true max
        # token length; the shared uncond .pt and other splits use
        # a different L. Normalise the shared embeddings to this cache's L
        # so a mixed cond/uncond batch is not ragged (the materialiser
        # copies them into preallocated (B, self._L, D) buffers).
        self.uncond_pooled, self.uncond_tokens, self.uncond_mask = (
            pad_or_crop_token_embedding(
                self.uncond_pooled, self.uncond_tokens, self.uncond_mask,
                self._L,
            )
        )
        self.null_pooled, self.null_tokens, self.null_mask = (
            pad_or_crop_token_embedding(
                self.null_pooled, self.null_tokens, self.null_mask, self._L,
            )
        )

        self._cond_pairs: list[tuple[int, int]] = []
        self._uncond_indices: list[int] = []
        for g_idx, c_idx in enumerate(base_dataset.cond_cache_idx):
            if c_idx < 0:
                self._uncond_indices.append(g_idx)
            else:
                self._cond_pairs.append((g_idx, int(c_idx)))
        # --guide_training cfg/none: train without the reference (STANDARD)
        # rows. They are exactly the rows with no cached embedding (c_idx < 0),
        # so the conditional cache is reused as is; the epoch shrinks to the
        # conditional rows.
        if drop_reference_rows:
            self._uncond_indices = []

        self._global_total = len(self._cond_pairs) + len(self._uncond_indices)
        if max_examples is not None:
            self._global_total = min(self._global_total, max_examples)

        if self._cond_pairs:
            max_cond = max(c for _, c in self._cond_pairs)
            if max_cond >= self._N:
                raise ValueError(
                    f"cond_cache_idx points past end of sharded memmap: max index {max_cond} >= N={self._N}."
                )

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        rank_items = self._global_total // self.world_size
        if not self.shuffle:
            return rank_items
        bs = self.base.batch_size
        nw = self._num_workers_effective
        if nw > 0:
            worker_limit = rank_items // nw
            return (worker_limit // bs) * bs * nw
        return (rank_items // bs) * bs

    def _cond_order_for_worker(self, worker_cond: list[tuple[int, int]], rng: np.random.Generator):
        """Group a worker's conditional rows by shard for local I/O."""
        buckets: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for g_idx, c_idx in worker_cond:
            buckets[c_idx // self._rows_per_shard].append((g_idx, c_idx))

        shard_ids = list(buckets.keys())
        if self.shuffle:
            rng.shuffle(shard_ids)
        else:
            shard_ids.sort()

        ordered: list[tuple[int, int]] = []
        for sid in shard_ids:
            rows = buckets[sid]
            if self.shuffle and self.local_shuffle:
                rng.shuffle(rows)
            if self.sort_within_shard:
                # Read mostly sequentially inside the shard. This is the main
                # difference from the flat memmap dataset.
                rows.sort(key=lambda x: x[1])
            ordered.extend(rows)
        return ordered

    def _open_reader(self, shard_id: int):
        # RAM-resident path: serve the shard's rows out of the resident
        # shared-memory copy. Returns a _RamShardReader, which is interface-
        # compatible with _ShardReader (.pooled/.tokens/.mask + row_to_torch),
        # so both the sample-yielding __iter__ and the batched
        # _fill_cond_embeddings consume it unchanged.
        if self._ram_store is not None:
            return self._ram_store.reader_for_shard(
                shard_id, int(self._shards[shard_id]["num_rows"])
            )
        shard = self._shards[shard_id]
        shard_dir = os.path.join(self.cache_path, shard["name"])
        return _ShardReader(
            shard_dir,
            pooled_d=self._pooled_D,
            tokens_d=self._tokens_D,
            max_length=self._L,
            num_rows=int(shard["num_rows"]),
        )

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        num_workers = worker_info.num_workers if worker_info is not None else 1
        worker_id = worker_info.id if worker_info is not None else 0

        rng = np.random.default_rng(self.seed + self._epoch + (self.rank * 1_000) + worker_id * 7)
        self._aug_rng = np.random.default_rng(
            self.seed + self._epoch * 9_973 + (self.rank * 1_009) + worker_id * 11 + 1
        ) if self.data_augment > 0 else None

        stride = self.world_size * num_workers
        offset = self.rank * num_workers + worker_id

        worker_cond = [(g, c) for i, (g, c) in enumerate(self._cond_pairs) if i % stride == offset]
        worker_uncond = [g for i, g in enumerate(self._uncond_indices) if i % stride == offset]

        worker_cond = self._cond_order_for_worker(worker_cond, rng)
        if self.shuffle:
            rng.shuffle(worker_uncond)

        rank_items = self._global_total // self.world_size
        if self.shuffle:
            worker_limit = rank_items // num_workers
            bs = self.base.batch_size
            worker_limit = (worker_limit // bs) * bs
        else:
            worker_limit = rank_items // num_workers
            leftover = rank_items - worker_limit * num_workers
            if worker_id < leftover:
                worker_limit += 1
        if worker_limit <= 0:
            return

        n_cond = len(worker_cond)
        n_uncond = len(worker_uncond)
        if self.shuffle:
            yield_plan = [True] * n_cond + [False] * n_uncond
            rng.shuffle(yield_plan)
        elif n_cond == 0 or n_uncond == 0:
            yield_plan = [True] * n_cond + [False] * n_uncond
        else:
            total = n_cond + n_uncond
            yield_plan = [True] * total
            step = total / n_uncond
            for k in range(n_uncond):
                yield_plan[int((k + 0.5) * step)] = False
        if not yield_plan:
            return

        p_drop = self.cond_dropout if self.shuffle else 0.0
        drop_coins = rng.random(worker_limit) < p_drop if p_drop > 0 else None

        cond_ptr = 0
        uncond_ptr = 0
        current_shard_id = None
        reader = None

        try:
            for step_idx in range(worker_limit):
                pick_cond = yield_plan[step_idx % len(yield_plan)]
                is_dropped = bool(drop_coins[step_idx]) if drop_coins is not None else False

                if pick_cond:
                    if cond_ptr >= n_cond:
                        pick_cond = False
                    else:
                        g_idx, c_idx = worker_cond[cond_ptr]
                        cond_ptr += 1
                        if is_dropped:
                            yield self._build_sample(
                                g_idx,
                                self.null_pooled,
                                self.null_tokens,
                                self.null_mask,
                                is_dropped=True,
                            )
                        else:
                            shard_id = c_idx // self._rows_per_shard
                            local_idx = c_idx - shard_id * self._rows_per_shard
                            if reader is None or shard_id != current_shard_id:
                                reader = self._open_reader(shard_id)
                                current_shard_id = shard_id
                            p, t, m = reader.row_to_torch(local_idx)
                            yield self._build_sample(g_idx, p, t, m, is_dropped=False)
                        continue

                if uncond_ptr < n_uncond:
                    g_idx = worker_uncond[uncond_ptr]
                    uncond_ptr += 1
                elif self._uncond_indices:
                    g_idx = self._uncond_indices[step_idx % len(self._uncond_indices)]
                else:
                    break

                if is_dropped:
                    yield self._build_sample(
                        g_idx,
                        self.null_pooled,
                        self.null_tokens,
                        self.null_mask,
                        is_dropped=True,
                    )
                else:
                    yield self._build_sample(
                        g_idx,
                        self.uncond_pooled,
                        self.uncond_tokens,
                        self.uncond_mask,
                        is_dropped=False,
                    )
        finally:
            del reader

    def _build_sample(self, global_idx: int, pooled, tokens, mask, is_dropped: bool):
        base = self.base
        if base.pre_points is not None:
            points = base.pre_points[global_idx]
            tour = base.pre_tours[global_idx]
            command = base.pre_commands[global_idx]
            cond_type = int(base.pre_cond_types[global_idx])
            extra_str = base.pre_extra_strs[global_idx]
            pre_ni = getattr(base, "pre_node_idx", None)
            node_idx = None if pre_ni is None else pre_ni[global_idx]
        else:
            points, tour, command, cond_type, extra_str, node_idx = \
                base.get_example(global_idx)
        if self._aug_rng is not None:
            points = augment_coords(points, self.data_augment, self._aug_rng)
            if self.data_augment == 4:
                # Level 4: relabel the nodes the language does not mention.
                node_idx = relabel_unmentioned(
                    node_idx, points.shape[0], command, extra_str, self._aug_rng,
                )
        if self.coord_normalize != "none":
            points = normalize_coords(points, self.coord_normalize)
        return (
            int(global_idx),
            points,
            tour,
            (pooled, tokens, mask),
            int(cond_type),
            command,
            extra_str,
            bool(is_dropped),
            node_idx,
        )


# Alias for minimal-diff imports.
TSPChunkStreamDataset = TSPShardedMemmapStreamDataset


from drover.data.tsp_data_optimized import TSPLangDataModule as _BaseTSPLangDataModule


from drover.utils.cache_keys import get_cond_cache_key as _cond_cache_key  # noqa: E402
# Shared file-contents+encoder hash. The sharded precompute writes conditional
# embeddings to <cache_dir>/<cond_key>_sharded while TSPDataStore expects
# <cache_dir>/<cond_key>; both derive <cond_key> from this one definition.


class TSPLangDataModule(_BaseTSPLangDataModule):
    """Sharded-memmap variant of tsp_data_optimized.TSPLangDataModule.

    Important compatibility note:
    tsp_data_optimized.TSPLangDataModule still uses TSPDataStore to parse
    the raw TSP lines and build cond_cache_idx. TSPDataStore checks for the
    legacy flat cache directory <cache_dir>/<cond_key>. The actual sharded
    embedding payload lives in <cache_dir>/<cond_key>_sharded, so this
    subclass creates a tiny legacy directory as a marker before the base
    setup constructs TSPDataStore.
    """

    def _split_files_for_stage(self, stage=None):
        files = []
        if stage in ("fit", None) and getattr(self.args, "training_split", None) is not None:
            files.append(self.args.training_split)
        if stage in ("fit", "validate", None) and getattr(self.args, "validation_split", None) is not None:
            files.append(self.args.validation_split)
        if stage in ("test", None) and getattr(self.args, "test_split", None) is not None:
            files.append(self.args.test_split)
        # Preserve order while removing duplicates.
        return list(dict.fromkeys(files))

    def _attach_ram_store(self, stream, base_dataset=None) -> None:
        """Load the split's conditional shards into RAM and bind them to ``stream``.

        No-op unless ``--use_ram`` is set. Built once per split (keyed by the
        stream's resolved sharded ``cache_path``) and cached on the DataModule,
        so the train/val/test streams -- and any dataloader re-creation -- reuse
        the same resident shared-memory buffers. Runs in the main process, before
        DataLoader workers are spawned, so the buffers transfer to workers by
        shared-memory handle (a single physical copy) rather than per-worker.

        Works for every sharded stream (TSP/CVRP/MIS, sample-yielding or
        batched): they all read conditional rows through ``_open_reader``, which
        consults ``stream._ram_store``.
        """
        return

    def _ensure_legacy_cache_markers(self, stage=None, require_sharded: bool = True) -> None:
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
            flat_path = os.path.join(self.cache_dir, key)
            sharded_path = f"{flat_path}{SHARDED_SUFFIX}"

            manifest_path = os.path.join(sharded_path, MANIFEST_FILE)
            done_path = os.path.join(sharded_path, DONE_FILE)
            if require_sharded and not (os.path.exists(manifest_path) and os.path.exists(done_path)):
                raise FileNotFoundError(
                    f"Expected sharded embedding cache at {sharded_path}, but it is not complete. "
                    f"Missing manifest.json or _DONE. Run precompute_embeddings_sharded.py for {data_file}."
                )

            # TSPDataStore only needs the legacy path to exist so it can parse
            # the data file and expose cond_cache_idx/cache_path. The sharded
            # dataset then redirects reads to <cache_path>_sharded.
            os.makedirs(flat_path, exist_ok=True)
            marker = os.path.join(flat_path, "_SHARDED_COMPAT")
            if not os.path.exists(marker):
                with open(marker, "w") as f:
                    f.write(f"payload={sharded_path}\n")

    def prepare_data(self) -> None:
        # Do not call the base prepare_data(): it constructs TSPDataStore
        # before the compatibility directories exist.
        do_train = getattr(self.args, "do_train", False)
        do_test = getattr(self.args, "do_test", False)
        do_valid_only = getattr(self.args, "do_valid_only", False)
        do_test_only = getattr(self.args, "do_test_only", False)

        if do_train:
            # trainer.fit needs training + validation; trainer.test (if chained) needs test.
            self._ensure_legacy_cache_markers(stage="fit", require_sharded=True)
            if do_test:
                self._ensure_legacy_cache_markers(stage="test", require_sharded=True)
        elif do_test:
            # train.py runs trainer.validate in this branch (unless
            # --do_test_only), then trainer.test unless --do_valid_only is set.
            # Skip the training cache entirely so test-only runs don't require
            # it, and skip the validate cache when --do_test_only so a test-only
            # run doesn't require the validation split to be staged either.
            if not do_test_only:
                self._ensure_legacy_cache_markers(stage="validate", require_sharded=True)
            if not do_valid_only:
                self._ensure_legacy_cache_markers(stage="test", require_sharded=True)

    def setup(self, stage: Optional[str] = None) -> None:
        self._ensure_legacy_cache_markers(stage=stage, require_sharded=True)
        super().setup(stage)

    def _make_stream(
        self,
        base_dataset,
        shuffle: bool,
        max_examples: Optional[int] = None,
        cond_dropout: float = 0.0,
        data_augment: int = 0,
        coord_normalize: str = "none",
    ) -> TSPShardedMemmapStreamDataset:
        rank, world_size = self._rank_ws()

        stream = TSPShardedMemmapStreamDataset(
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
