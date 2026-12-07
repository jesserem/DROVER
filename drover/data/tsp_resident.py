"""
Resident sharded double-buffer dataset for language-conditioned TSP diffusion.

v2 — optimised for local NVMe (Snellius `/scratch-node`) with stable batch latency.

Improvements over v1
--------------------
1. Shard-disjoint worker partitioning. Workers no longer share shards; each
   (rank, worker) owns a stride-N slice of the shard list. Read amplification
   per epoch drops from `num_workers x` to `1x` (4 x reduction at
   num_workers=4). This is the single biggest win for tail latency, because
   it directly reduces both bytes-on-disk-read and page-cache pressure.

2. Parallel shard load. The big per-shard tokens.bin is read by several
   concurrent range readers (`_parallel_read_bytes`; portable seek+readinto,
   GIL released during the read) instead of one `np.fromfile` syscall, so the
   read saturates NVMe instead of topping out single-threaded (~0.4-0.75 GB/s
   -> several GB/s). This is what lets the single background prefetch thread
   actually hide a shard load behind GPU compute, removing the per-shard-
   boundary stall in GPU utilisation. Tunable via RESIDENT_READ_THREADS
   (default 4); small pooled/mask blobs still take one np.fromfile.

3. Async first-shard load. The first shard begins loading in a background
   thread while the worker builds its yield plan, so cold-start latency
   overlaps with Python-side setup instead of stalling the first batch.

4. Vectorised metadata assembly. The per-batch Python loop over 1024
   descriptors is replaced with numpy fancy-indexing into pre_points /
   pre_tours / pre_cond_types. Per-batch CPU cost drops from ~5-15 ms to
   ~1-2 ms at batch_size=1024.

5. Configurable prefetch depth. Default keeps current+next resident (depth=1
   in flight). Setting `prefetch_depth=2` keeps current+next+next-next
   resident, useful when GPU step time is shorter than shard load time.

What's preserved
----------------
- The yielded 9-tuple shape consumed by training.
- bf16-as-uint16 on-disk encoding stays bit-exact.
- DataLoader(batch_size=None) + identity collate.
- StreamPrefetchLoader for H2D overlap.
- Validation/test path inherits the sample-yielding sharded memmap loader.

Snellius tuning
---------------
Stage embeddings to `$TMPDIR` (local NVMe under `/scratch-node`) before the
training step. With 700 GB of embeddings and `num_workers=4` on an A100 or
H100 node:

  rows_per_shard:  1024-2048 (precompute setting; ~512 MB - 1 GB per shard)
  num_workers:     4
  prefetch_factor: 4 (DataLoader-level batch buffer; absorbs 1s spikes)
  prefetch_depth:  1 (in-worker shard prefetch; raise to 2 for fast GPUs)
  persistent_workers: True
  pin_memory:      True

Memory budget per worker: ~(1 + prefetch_depth) shards resident.
At 1 GB/shard and prefetch_depth=1, that's ~2 GB resident per worker x
num_workers = ~8 GB on the node. Negligible vs 128-192 GiB available.
"""

from __future__ import annotations

import os
import threading
import time
import warnings
from collections import deque
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from drover.data.tsp_data_optimized import StreamPrefetchLoader
from drover.data.coord_augment import (
    augment_coords, normalize_coords, relabel_unmentioned_list,
)
from drover.data.sharded_memmap import (
    TSPLangDataModule as _SampleShardedDataModule,
    SHARDED_SUFFIX,
    MANIFEST_FILE,
)
from drover.data.sharded_memmap_batched import (
    TSPShardedMemmapBatchStreamDataset,
    _build_adjacency_batch,
    _identity_collate,
)
from drover.data.tsp_data_optimized import _stack_node_idx
from drover.data.collate import LengthBucketedBatcher, per_batch_cond_uncond_split
from drover.data.worker_init import (
    set_sharing_strategy_from_env as _worker_init_shm,
)


# ======================================================================
# Helpers
# ======================================================================

from drover.utils.cache_keys import get_cond_cache_key as _cond_cache_key  # noqa: E402
# Shared file-contents+encoder hash; single definition so this backend, the
# other backends, and the precompute scripts can never disagree.


# Parallel-read tuning (env-overridable):
#   RESIDENT_READ_THREADS         per-worker CEILING on concurrent read threads
#                                 (1 disables the parallel path -> np.fromfile).
#                                 The effective count is bounded down by the
#                                 worker count (see _effective_read_threads).
#   RESIDENT_PARALLEL_READ_MIN_MB only files at least this large are split across
#                                 threads; small pooled/mask blobs stay serial.
_READ_THREADS = max(1, int(os.environ.get("RESIDENT_READ_THREADS", "4")))
_PARALLEL_READ_MIN_BYTES = int(
    float(os.environ.get("RESIDENT_PARALLEL_READ_MIN_MB", "64")) * (1 << 20)
)


def _available_cores() -> int:
    """CPU cores actually usable by THIS process.

    Uses the scheduler affinity mask on Linux (which reflects a cgroup cpuset /
    `taskset`), falling back to os.cpu_count() elsewhere. os.cpu_count() alone
    reports host cores and would over-count inside a container.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:                       # not Linux
        return max(1, os.cpu_count() or 1)


def _effective_read_threads(num_workers: int) -> int:
    """Per-worker parallel-read thread count, bounded to the core budget.

    The research takeaway (DALI / TensorStore / KvikIO all bound local-read
    concurrency to ~core count, none use lone-thread kernel-async): a single
    blocking read is latency-bound and needs concurrency to saturate NVMe, but
    that concurrency must be CAPPED, not left at NUM_WORKERS x ceiling. At epoch
    start every DataLoader worker loads its first shard simultaneously, so the
    peak is `num_workers x per_worker_threads`; dividing the RESIDENT_READ_THREADS
    ceiling down by the worker count keeps that peak near the usable cores
    instead of oversubscribing them. Returns >= 1 (parallel disabled at 1).
    """
    ceiling = _READ_THREADS
    if ceiling <= 1:
        return 1
    return max(1, min(ceiling, _available_cores() // max(1, int(num_workers))))


def _fadvise_dontneed(path: str) -> None:
    """Best-effort: tell the kernel to drop this file's page-cache pages.

    We have already copied every byte into an owned numpy buffer (anonymous RAM,
    charged to the pod's memory cgroup); the identical bytes left behind in the
    page cache are pure duplication. On a cache larger than RAM (and a pod whose
    cgroup limit is below node RAM) that duplicate page cache accumulates
    shard-by-shard until it hits the ceiling, after which every subsequent 1 GB
    read must first run synchronous reclaim -- the 1.8s -> 100s load spikes. The
    resident window never re-reads a file in its lifetime, so dropping the pages
    costs nothing. No-op off Linux / on FSes that ignore the hint.
    """
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def _parallel_read_bytes(path: str, nbytes: int, num_threads: int) -> np.ndarray:
    """Read the first ``nbytes`` of ``path`` into a fresh uint8 buffer using
    ``num_threads`` independent file handles reading DISJOINT byte ranges
    concurrently.

    A single ``np.fromfile`` of a ~1 GB tokens.bin is one thread issuing
    read()s, which on local NVMe tops out well below the device bandwidth
    (measured ~0.4-0.75 GB/s -> 1.4-2.6 s per shard). Splitting the file into
    contiguous ranges and reading them from separate file objects keeps several
    requests in the device queue at once, saturating NVMe and cutting the
    per-shard load time several-fold -- which is what lets the single background
    prefetch thread actually hide the load behind GPU compute (stable 100% util
    instead of a stall every shard boundary).

    Portable: each thread uses its own ``open(..., buffering=0)`` + ``seek`` +
    ``readinto`` (Python releases the GIL around the underlying read), so the
    reads overlap on Linux (the training container) and on the Windows dev box
    alike -- no os.preadv / pwrite required. Writes target disjoint slices of
    one preallocated buffer, so there is no locking and no extra copy.
    """
    size = os.path.getsize(path)
    if size < nbytes:
        raise IOError(
            f"Short file {path}: {size} bytes < {nbytes} expected. "
            f"Shard may be corrupt or truncated."
        )
    buf = np.empty(nbytes, dtype=np.uint8)
    mv = memoryview(buf)
    chunk = -(-nbytes // num_threads)            # ceil division
    ranges = []
    start = 0
    while start < nbytes:
        ranges.append((start, min(start + chunk, nbytes)))
        start += chunk
    errors: list[BaseException] = []

    def _worker(s: int, e: int) -> None:
        try:
            with open(path, "rb", buffering=0) as f:
                # Tell the kernel this fd reads its range sequentially so it ramps
                # readahead (POSIX_FADV_SEQUENTIAL doubles the window). Free, and
                # the correct hint for a contiguous range; best-effort / Linux.
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(f.fileno(), s, e - s, os.POSIX_FADV_SEQUENTIAL)
                    except OSError:
                        pass
                f.seek(s)
                off = s
                while off < e:
                    n = f.readinto(mv[off:e])
                    if not n:
                        raise IOError(f"unexpected EOF in {path} at offset {off}")
                    off += n
        except BaseException as exc:  # noqa: BLE001 - surfaced to caller below
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=r) for r in ranges]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return buf


def _read_into_array(
    path: str, dtype: np.dtype, count: int, shape: tuple, num_threads: Optional[int] = None
) -> np.ndarray:
    """Read an on-disk binary blob into an owned numpy array of ``shape``.

    Large blobs (>= RESIDENT_PARALLEL_READ_MIN_MB, i.e. the per-shard
    tokens.bin) are read by ``num_threads`` concurrent range readers
    (``_parallel_read_bytes``); small blobs (pooled/mask) take the single
    ``np.fromfile`` syscall, which the kernel readahead handles fine and which
    isn't worth the thread setup. Either way we then drop the file's page-cache
    pages (``_fadvise_dontneed``).

    Throws IOError if the file is shorter than expected, catching truncated
    shard writes from a crashed precompute.
    """
    dtype = np.dtype(dtype)
    nbytes = int(count) * dtype.itemsize
    nthreads = _READ_THREADS if num_threads is None else int(num_threads)

    if nthreads > 1 and nbytes >= _PARALLEL_READ_MIN_BYTES:
        arr = _parallel_read_bytes(path, nbytes, nthreads).view(dtype)
    else:
        arr = np.fromfile(path, dtype=dtype, count=count)
        if arr.size != count:
            raise IOError(
                f"Short read from {path}: got {arr.size} elements, expected {count}. "
                f"Shard may be corrupt or truncated."
            )
    _fadvise_dontneed(path)
    return arr.reshape(shape)


# ======================================================================
# Resident shard storage
# ======================================================================

class _ResidentShard:
    """One shard fully materialised into ordinary CPU tensors.

    On-disk format: bf16 bit patterns stored as uint16 (pooled, tokens) and
    bool stored as uint8 (mask). Loading uses one np.fromfile per file, then
    torch.from_numpy(...).view(torch.bfloat16) reinterprets the bits with
    no numeric conversion.
    """

    __slots__ = ("shard_id", "pooled", "tokens", "mask", "num_rows", "load_time_s")

    def __init__(
        self,
        *,
        shard_id: int,
        shard_dir: str,
        pooled_d: int,
        tokens_d: int,
        max_length: int,
        num_rows: int,
        read_threads: Optional[int] = None,
    ) -> None:
        self.shard_id = int(shard_id)
        self.num_rows = int(num_rows)

        t0 = time.perf_counter()

        pooled_np = _read_into_array(
            os.path.join(shard_dir, "pooled.bin"),
            dtype=np.uint16,
            count=num_rows * pooled_d,
            shape=(num_rows, pooled_d),
            num_threads=read_threads,
        )
        tokens_np = _read_into_array(
            os.path.join(shard_dir, "tokens.bin"),
            dtype=np.uint16,
            count=num_rows * max_length * tokens_d,
            shape=(num_rows, max_length, tokens_d),
            num_threads=read_threads,
        )
        mask_np = _read_into_array(
            os.path.join(shard_dir, "mask.bin"),
            dtype=np.uint8,
            count=num_rows * max_length,
            shape=(num_rows, max_length),
            num_threads=read_threads,
        )

        self.pooled = torch.from_numpy(pooled_np).view(torch.bfloat16)
        self.tokens = torch.from_numpy(tokens_np).view(torch.bfloat16)
        self.mask = torch.from_numpy(mask_np).bool()

        self.load_time_s = time.perf_counter() - t0

    def gather_rows(self, local_indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Index into the resident tensors at the given local row indices.

        Returns owned (non-view) tensors so the caller can freely scatter
        into a batch buffer without aliasing the shard storage.
        """
        idx = torch.from_numpy(np.ascontiguousarray(local_indices, dtype=np.int64))
        return self.pooled[idx], self.tokens[idx], self.mask[idx]


# ======================================================================
# Background prefetcher
# ======================================================================

class _ShardPrefetcher:
    """Single-thread prefetcher that loads one shard at a time.

    Threads are correct here: the GIL is released for the duration of the
    np.fromfile read syscalls (which is the dominant cost), so the thread
    can load a 1-2 GB shard concurrently with Python work in the foreground.
    """

    def __init__(self, loader_fn) -> None:
        self.loader_fn = loader_fn
        self._thread: Optional[threading.Thread] = None
        self._event = threading.Event()
        self._result: Optional[_ResidentShard] = None
        self._error: Optional[BaseException] = None
        self._submitted_sid: Optional[int] = None

    @property
    def submitted_sid(self) -> Optional[int]:
        return self._submitted_sid

    def submit(self, shard_id: int) -> None:
        if self._thread is not None:
            raise RuntimeError("submit() called while another shard is still loading")
        self._result = None
        self._error = None
        self._submitted_sid = int(shard_id)
        self._event.clear()

        def _target():
            try:
                self._result = self.loader_fn(shard_id)
            except BaseException as exc:
                self._error = exc
            finally:
                self._event.set()

        self._thread = threading.Thread(target=_target, daemon=True)
        self._thread.start()

    def wait(self) -> Optional[_ResidentShard]:
        if self._thread is None:
            return None
        self._event.wait()
        self._thread = None
        self._submitted_sid = None
        if self._error is not None:
            raise self._error
        return self._result

    def cancel(self) -> None:
        """Wait for any in-flight load and discard the result."""
        if self._thread is not None:
            self._event.wait()
            self._thread = None
            self._submitted_sid = None
            self._result = None
            self._error = None


class _ShardManager:
    """Prefetch-pipelined shard residency.

    Maintains a queue of resident shards. The next-shard prefetcher fires
    automatically after each `wait()` so that disk I/O overlaps with batch
    materialisation.

    The contract: callers fetch shards in the order given by `shard_order`.
    Out-of-order access falls back to a synchronous load (correctness over
    speed); this should not happen in practice because the dataset orders
    cond rows by shard before assembling batches.
    """

    def __init__(
        self,
        *,
        shard_order: list[int],
        loader_fn,
        prefetch_depth: int = 1,
    ) -> None:
        self.shard_order = list(shard_order)
        self.pos_by_sid = {int(sid): i for i, sid in enumerate(self.shard_order)}
        self.loader_fn = loader_fn
        self.prefetch_depth = max(1, int(prefetch_depth))

        # Single-prefetcher-thread implementation. The "depth" parameter
        # controls how far ahead we keep resident shards in the residency
        # deque, but only one shard loads at a time to keep memory bounded.
        self.prefetcher = _ShardPrefetcher(self.loader_fn)
        self.residency: deque[_ResidentShard] = deque()  # ordered by shard_order
        self.next_to_submit_pos: int = 0
        self.started = False

    def start(self) -> None:
        """Prime the pipeline.

        Submits the first shard load asynchronously and queues prefetches up
        to `prefetch_depth`. Returns immediately; the foreground thread can
        do other work (build the yield plan, etc.) while the disk I/O runs.
        """
        if self.started or not self.shard_order:
            return
        self.started = True
        # Submit first shard load asynchronously. Subsequent prefetches
        # happen lazily as we consume each shard.
        self.prefetcher.submit(self.shard_order[0])
        self.next_to_submit_pos = 1

    def _ensure_prefetch_running(self) -> None:
        """Submit the next-not-yet-submitted shard if the prefetcher is idle."""
        if self.prefetcher.submitted_sid is not None:
            return
        # Don't submit beyond prefetch_depth past the front of residency.
        residency_pos = (
            self.pos_by_sid[self.residency[0].shard_id]
            if self.residency else self.next_to_submit_pos
        )
        max_pos = residency_pos + self.prefetch_depth
        if self.next_to_submit_pos > max_pos:
            return
        if self.next_to_submit_pos >= len(self.shard_order):
            return
        self.prefetcher.submit(self.shard_order[self.next_to_submit_pos])
        self.next_to_submit_pos += 1

    def get(self, shard_id: int) -> _ResidentShard:
        """Return the resident shard with the given id, blocking if needed."""
        shard_id = int(shard_id)
        self.start()

        # Fast path: shard is already resident.
        for s in self.residency:
            if s.shard_id == shard_id:
                self._ensure_prefetch_running()
                return s

        if shard_id not in self.pos_by_sid:
            # Out-of-plan request — load synchronously, do not cache.
            return self.loader_fn(shard_id)

        target_pos = self.pos_by_sid[shard_id]

        # Backward access — the pad-tail in `_iter_mixed_bucketed` recycles
        # earlier cond rows when this worker runs out before peers (uneven
        # shard ownership). The prefetcher only walks forward, so those
        # shards have already been evicted; load synchronously without
        # touching the residency deque. One-time disk hit, rare. The
        # pad-tail walks `worker_cond` in reverse to keep this slow path
        # cold in the common case.
        if self.residency:
            min_resident_pos = self.pos_by_sid[self.residency[0].shard_id]
            if target_pos < min_resident_pos:
                return self.loader_fn(shard_id)

        # Advance the residency queue until we have target_pos.
        while True:
            front_pos = (
                self.pos_by_sid[self.residency[-1].shard_id]
                if self.residency else -1
            )
            if front_pos >= target_pos:
                break

            # Wait for the in-flight load.
            nxt = self.prefetcher.wait()
            if nxt is None:
                # Nothing pending — submit synchronously.
                pos = front_pos + 1
                if pos >= len(self.shard_order):
                    raise RuntimeError(
                        f"Shard {shard_id} requested but pipeline exhausted"
                    )
                nxt = self.loader_fn(self.shard_order[pos])
                self.next_to_submit_pos = max(self.next_to_submit_pos, pos + 1)

            # Out-of-order load — discard old shards before appending.
            self.residency.append(nxt)
            while len(self.residency) > self.prefetch_depth + 1:
                self.residency.popleft()

            self._ensure_prefetch_running()

        # Drop any shards in residency that are strictly before target_pos.
        # After dropping, the prefetch-depth window slides forward, so we
        # may now be allowed to submit another prefetch.
        while self.residency and self.pos_by_sid[self.residency[0].shard_id] < target_pos:
            self.residency.popleft()
        self._ensure_prefetch_running()

        for s in self.residency:
            if s.shard_id == shard_id:
                return s

        # Unreachable in normal operation.
        raise RuntimeError(f"Shard {shard_id} not in residency after advance")

    def close(self) -> None:
        self.prefetcher.cancel()
        self.residency.clear()


# ======================================================================
# Main IterableDataset
# ======================================================================

class TSPResidentShardedBatchStreamDataset(TSPShardedMemmapBatchStreamDataset):
    """Resident-shard, full-batch IterableDataset with shard-disjoint workers.

    Yields the same 9-tuple as TSPShardedMemmapBatchStreamDataset:
        (idxs, points, adjs, tours, token_batch, cond_types,
         commands, extra_strs, dropout_mask)
    """

    def __init__(self, *args, prefetch_depth: int = 1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self._warn_if_shard_too_large()

    def _warn_if_shard_too_large(self) -> None:
        """Fail fast when the resident backend would load an unreasonably large
        shard into RAM.

        The resident loader materialises whole shards (np.fromfile), keeping up
        to (prefetch_depth + 1) of them resident PER worker. That is fine for
        the design's intended many-small-shards layout, but a cache written as a
        single giant shard (e.g. the flat/GDS stub manifest, where
        rows_per_shard == num_samples) makes every worker try to load the ENTIRE
        conditional tensor — tens to hundreds of GB — which OOMs. Detect that
        here and tell the user how to fix it, instead of dying with an opaque
        allocator error mid-epoch.
        """
        rows = int(self._rows_per_shard)
        # bytes for one resident shard (tokens dominate): pooled + tokens + mask.
        bytes_per_row = self._pooled_D * 2 + self._L * self._tokens_D * 2 + self._L
        shard_gb = rows * bytes_per_row / 1e9
        n_shards = len(self._shards)
        per_worker_gb = min(self.prefetch_depth + 1, n_shards) * shard_gb
        n_workers = max(1, int(self.num_workers_cfg))

        # Threshold is deliberately generous; the failure mode we care about is
        # the single-giant-shard cache (tens-hundreds of GB), not a few GB.
        limit_gb = float(os.environ.get("RESIDENT_SHARD_GB_LIMIT", "24"))
        if shard_gb > limit_gb:
            raise RuntimeError(
                f"[resident] Each shard is ~{shard_gb:.1f} GB "
                f"(num_shards={n_shards}, rows_per_shard={rows}, L={self._L}, "
                f"tokens_D={self._tokens_D}). The resident backend loads whole "
                f"shards into RAM, so this needs ~{per_worker_gb:.0f} GB per "
                f"worker (~{per_worker_gb * n_workers:.0f} GB across "
                f"{n_workers} workers) and will OOM.\n"
                f"This usually means the conditional cache was written as ONE "
                f"giant shard (a flat/GDS layout: rows_per_shard == num_samples).\n"
                f"Fix one of:\n"
                f"  - use --use_sharded_memmap instead of --resident_shared_memmap "
                f"(memmaps shards lazily via the OS page cache, shared across "
                f"workers; no full load), or\n"
                f"  - use --use_gds if this is a flat/GDS cache, or\n"
                f"  - re-precompute with a small --rows_per_shard (e.g. 2048) so "
                f"the resident sliding window stays small.\n"
                f"(Override this guard with RESIDENT_SHARD_GB_LIMIT if you really "
                f"have the RAM.)"
            )

    # ----- shard-disjoint worker partitioning ------------------------------

    def _worker_cond_pairs(
        self,
        worker_id: int,
        num_workers: int,
        rng: np.random.Generator,
    ) -> tuple[list[tuple[int, int]], list[int]]:
        """Partition cond_pairs across (rank, worker) by shard ownership.

        Each (rank, worker) pair gets a stride-N slice of the global shard
        list. This eliminates the read amplification we'd see with row-stride
        sharding (where every worker has to load every shard).

        Returns (worker_cond, owned_shards) where owned_shards is the
        subset of shards this worker is responsible for, in shuffle order.

        Shard-disjoint ownership is only safe when there are at least as many
        conditional shards as total workers: otherwise the workers that own no
        conditional shard emit pure-unconditional batches and the conditional
        population is diluted (or, in the limit, collapses).

        When the conditional set spans FEWER shards than there are workers we
        assign each worker exactly ONE shard, round-robin with wraparound (so
        some shards are shared by >1 worker). This keeps every worker fed with
        conditional rows (correct ratio, no starvation) while holding only ONE
        resident shard per worker — the same memory footprint as the
        many-shard case. (Row-striding the rows instead would make every worker
        cycle through ALL shards, so the resident ShardManager would keep
        prefetch_depth+1 large shards in RAM *per worker* → ~num_workers× the
        resident set → OOM on big embeddings.)
        """
        rps = self._rows_per_shard

        # Global list of shards that contain at least one cond row.
        all_shards = sorted({c // rps for _, c in self._cond_pairs})

        total_workers = self.world_size * num_workers
        my_index = self.rank * num_workers + worker_id

        if not all_shards:
            return [], []

        if len(all_shards) >= total_workers:
            # Enough shards to keep ownership disjoint AND balanced.
            owned = all_shards[my_index::total_workers]
        else:
            # Few conditional shards: one shard per worker, wrapping around.
            # Every worker owns exactly one shard -> no starved workers, and
            # each holds a single resident shard (memory-safe).
            owned = [all_shards[my_index % len(all_shards)]]

        owned_set = set(owned)
        worker_cond = [
            (g, c) for (g, c) in self._cond_pairs
            if (c // rps) in owned_set
        ]
        return worker_cond, owned

    def _order_within_owned_shards(
        self,
        worker_cond: list[tuple[int, int]],
        owned_shards: list[int],
        rng: np.random.Generator,
    ) -> tuple[list[tuple[int, int]], list[int]]:
        """Group cond rows by shard, optionally shuffle shard order, then sort
        local indices within each shard for sequential reads.
        """
        rps = self._rows_per_shard
        buckets: dict[int, list[tuple[int, int]]] = {sid: [] for sid in owned_shards}
        for g_idx, c_idx in worker_cond:
            buckets[c_idx // rps].append((g_idx, c_idx))

        shard_order = list(owned_shards)
        if self.shuffle:
            rng.shuffle(shard_order)
        # Note: not sorting otherwise — owned is already in numeric order.

        ordered: list[tuple[int, int]] = []
        for sid in shard_order:
            rows = buckets[sid]
            if self.shuffle and self.local_shuffle:
                rng.shuffle(rows)
            if self.sort_within_shard:
                rows.sort(key=lambda x: x[1])
            ordered.extend(rows)
        return ordered, shard_order

    # ----- vectorised batch metadata assembly ------------------------------

    def _materialize_batch_vectorised(self, batch_descs):
        """Build a full collated batch with minimal Python overhead.

        Replaces the per-descriptor Python loop in the parent class with
        numpy fancy indexing into the pre-computed metadata arrays. At
        batch_size=1024 this saves several ms per batch and reduces GC
        pressure (no per-batch list of 1024 small tuples).
        """
        B = len(batch_descs)
        base = self.base

        # Convert descriptors to flat numpy arrays.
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

        # Vectorised lookup of points / tours / cond_types from the pre-arrays.
        if base.pre_points is not None:
            points = base.pre_points[g_idxs]                    # (B, V, 2)
            tours = base.pre_tours[g_idxs]                      # (B, V+1)
            cond_types = base.pre_cond_types[g_idxs].astype(np.int64, copy=False)
            # Object arrays of strings — list comprehension is fastest.
            commands = tuple(base.pre_commands[i] for i in g_idxs)
            extra_strs = tuple(base.pre_extra_strs[i] for i in g_idxs)
            pre_ni = getattr(base, "pre_node_idx", None)
            node_idx_list = (
                [None] * B if pre_ni is None
                else [pre_ni[int(i)] for i in g_idxs]
            )
        else:
            # Fallback to the parent's per-sample path. Slow but rarely used.
            points_list, tours_list, commands_l, ct_list, extras_l = [], [], [], [], []
            node_idx_list = []
            for g in g_idxs:
                p, t, cmd, ct, ex, ni = base.get_example(int(g))
                points_list.append(p)
                tours_list.append(t)
                commands_l.append(cmd)
                ct_list.append(ct)
                extras_l.append(ex)
                node_idx_list.append(ni)
            points = np.stack(points_list)
            tours = np.stack(tours_list)
            cond_types = np.asarray(ct_list, dtype=np.int64)
            commands = tuple(commands_l)
            extra_strs = tuple(extras_l)

        tours = tours.astype(np.int64, copy=False)

        if self._aug_rng is not None:
            points = augment_coords(points, self.data_augment, self._aug_rng)
            if self.data_augment == 4:
                # Level 4: per-sample relabel of the unmentioned nodes.
                node_idx_list = relabel_unmentioned_list(
                    node_idx_list, commands, extra_strs,
                    points.shape[1], self._aug_rng,
                )
        if self.coord_normalize != "none":
            points = normalize_coords(points, self.coord_normalize)

        # Pre-compute L_alloc so we allocate (and copy) only the columns
        # that will survive trimming. For D_t=3000 and Lmax≈L/2 this halves
        # the per-batch CPU memory bandwidth on the cond-fill path AND skips
        # the post-fill trim_token_batch copy entirely. When variable_length
        # is off (or cond lengths are unavailable for an in-batch cond row)
        # we fall back to the full L.
        is_null = kinds == 1
        is_uncond = kinds == 2
        is_cond = kinds == 0
        L_alloc = self._compute_alloc_L(
            kinds, c_idxs_or_neg,
            has_cond=bool(is_cond.any()),
            has_null=bool(is_null.any()),
            has_uncond=bool(is_uncond.any()),
        )

        pooled_out = torch.empty((B, self._pooled_D), dtype=torch.bfloat16)
        tokens_out = torch.empty((B, L_alloc, self._tokens_D), dtype=torch.bfloat16)
        mask_out = torch.empty((B, L_alloc), dtype=torch.bool)

        # Fill uncond / null slots first via broadcast copy. Constants are
        # already bf16 (see parent __init__); the to(bfloat16) call is a
        # no-op for matching dtype but we leave it for defence-in-depth.
        if is_null.any():
            null_pos = torch.from_numpy(np.flatnonzero(is_null))
            pooled_out[null_pos] = self.null_pooled.to(torch.bfloat16)
            tokens_out[null_pos] = self.null_tokens[:L_alloc].to(torch.bfloat16)
            mask_out[null_pos] = self.null_mask[:L_alloc]
        if is_uncond.any():
            uncond_pos = torch.from_numpy(np.flatnonzero(is_uncond))
            pooled_out[uncond_pos] = self.uncond_pooled.to(torch.bfloat16)
            tokens_out[uncond_pos] = self.uncond_tokens[:L_alloc].to(torch.bfloat16)
            mask_out[uncond_pos] = self.uncond_mask[:L_alloc]

        # Cond entries grouped by shard for sequential resident-shard access.
        if is_cond.any():
            cond_positions = np.flatnonzero(is_cond)
            cond_ci = c_idxs_or_neg[cond_positions]
            self._fill_cond_from_residency(
                pooled_out, tokens_out, mask_out, cond_positions, cond_ci,
                L_alloc=L_alloc,
            )

        token_batch = (pooled_out, tokens_out, mask_out)

        result = (
            torch.from_numpy(g_idxs),
            torch.from_numpy(points).float(),
            _build_adjacency_batch(tours),
            torch.from_numpy(tours),
            token_batch,
            torch.from_numpy(cond_types),
            commands,
            extra_strs,
            torch.from_numpy(dropped),
            _stack_node_idx(node_idx_list),
        )
        return result

    def _fill_cond_from_residency(
        self,
        pooled_out: torch.Tensor,
        tokens_out: torch.Tensor,
        mask_out: torch.Tensor,
        positions: np.ndarray,
        c_idxs: np.ndarray,
        L_alloc: Optional[int] = None,
    ) -> None:
        """Group cond rows by shard, fetch resident shard for each group,
        scatter rows into the preallocated batch buffers.

        When ``L_alloc`` is provided and smaller than the shard's full L,
        the shard's tokens/mask are sliced to ``[:, :L_alloc]`` *before*
        the fancy-index gather. This makes the per-row read width equal to
        ``L_alloc * D_t * 2`` bytes instead of ``L * D_t * 2`` — for large
        ``D_t`` and short Lmax this is the dominant savings.
        """
        rps = self._rows_per_shard
        shard_ids = c_idxs // rps
        local_idxs = c_idxs - shard_ids * rps

        # Group while preserving first-seen shard order so we walk the
        # prefetch pipeline forward, never backward.
        order: list[int] = []
        seen: set[int] = set()
        for sid in shard_ids:
            sid = int(sid)
            if sid not in seen:
                seen.add(sid)
                order.append(sid)

        manager = self._resident_manager
        if manager is None:
            raise RuntimeError("Resident shard manager not initialised")


        for sid in order:
            mask = shard_ids == sid
            sub_positions = positions[mask]
            sub_locals = local_idxs[mask]

            # Sort by local index for sequential access into the resident
            # tensor. This is friendlier to CPU caches at large batch sizes
            # (1024+ rows, each ~512 KB).
            order_sub = np.argsort(sub_locals, kind="stable")
            sub_positions = sub_positions[order_sub]
            sub_locals = sub_locals[order_sub]

            shard = manager.get(sid)
            if L_alloc is None or L_alloc >= self._L:
                p, t, m = shard.gather_rows(sub_locals)
            else:
                idx_t = torch.from_numpy(
                    np.ascontiguousarray(sub_locals, dtype=np.int64)
                )
                p = shard.pooled.index_select(0, idx_t)
                # Slice L-dim BEFORE the row gather so the copy reads only
                # the live columns out of the resident shard.
                t = shard.tokens[:, :L_alloc].index_select(0, idx_t)
                m = shard.mask[:, :L_alloc].index_select(0, idx_t)

            pos_t = torch.from_numpy(sub_positions.astype(np.int64))
            pooled_out[pos_t] = p
            tokens_out[pos_t] = t
            mask_out[pos_t] = m

    def _compute_alloc_L(
        self,
        kinds: np.ndarray,
        c_idxs_or_neg: np.ndarray,
        *,
        has_cond: bool,
        has_null: bool,
        has_uncond: bool,
    ) -> int:
        """Compute the L extent we actually need to allocate this batch.

        Mirrors ``trim_token_batch``'s "last-True column + 1, rounded up to
        multiple_of" logic, but works from per-row metadata (cond_lengths
        for cond rows, cached trim points for uncond/null) so we know L_alloc
        BEFORE allocation rather than after filling the full-width buffer.

        Falls back to the full ``self._L`` when:
          * ``variable_length`` is off, or
          * the batch has a cond row but ``self._cond_lengths`` is missing
            (legacy cache with no lengths.bin).

        Cached trim points for the constants live on ``self`` so the costly
        ``.item()`` sync only fires once per dataset.
        """
        L_full = int(self._L)
        if not self.variable_length:
            return L_full

        if has_cond and self._cond_lengths is None:
            return L_full

        max_len = 1
        if has_cond:
            cl = self._cond_lengths[c_idxs_or_neg[kinds == 0]]
            if cl.size:
                max_len = max(max_len, int(np.max(cl)))
        if has_null:
            max_len = max(max_len, self._cached_null_trim_len())
        if has_uncond:
            max_len = max(max_len, self._cached_uncond_trim_len())

        mult = int(self.length_multiple_of)
        if mult > 1:
            max_len = ((max_len + mult - 1) // mult) * mult
        return max(1, min(max_len, L_full))

    @staticmethod
    def _last_true_plus_one(mask_t: torch.Tensor) -> int:
        """Return ``trim_token_batch``'s notion of true length for a (L,) mask."""
        if not torch.is_tensor(mask_t):
            mask_t = torch.as_tensor(mask_t, dtype=torch.bool)
        if not mask_t.any():
            return 1
        return int(mask_t.nonzero().max().item()) + 1


    def _cached_null_trim_len(self) -> int:
        cached = getattr(self, "_null_trim_len_cache", None)
        if cached is None:
            cached = self._last_true_plus_one(self.null_mask)
            self._null_trim_len_cache = cached
        return cached

    def _cached_uncond_trim_len(self) -> int:
        cached = getattr(self, "_uncond_trim_len_cache", None)
        if cached is None:
            cached = self._last_true_plus_one(self.uncond_mask)
            self._uncond_trim_len_cache = cached
        return cached

    # ----- iteration -------------------------------------------------------

    def _build_resident_loader_fn(self):
        """Closure that loads one resident shard from the manifest data.

        Captures the shard map and dimensions so the prefetcher thread doesn't
        need to reach back into self for any mutable state.
        """
        shards = self._shards
        cache_path = self.cache_path
        pooled_D = self._pooled_D
        tokens_D = self._tokens_D
        max_length = self._L
        rank = self.rank
        # Per-worker read-thread count, bounded so num_workers x threads stays
        # near the usable cores (computed once; the loader runs in the worker).
        read_threads = _effective_read_threads(getattr(self, "num_workers_cfg", 1))
        # Log shard loads so "stuck gathering batches" is diagnosable: the
        # resident backend reads WHOLE shards (np.fromfile) eagerly, so a slow
        # network volume shows up here as long per-shard load times (vs the
        # lazy memmap backend, which starts immediately). The first load per
        # worker is always logged (so you can see progress at startup);
        # RESIDENT_DEBUG_LOAD=1 logs every load.
        debug_all = bool(os.environ.get("RESIDENT_DEBUG_LOAD"))
        state = {"logged_first": False}

        def _load(shard_id: int) -> _ResidentShard:
            entry = shards[int(shard_id)]
            shard_dir = os.path.join(cache_path, entry["name"])
            t0 = time.perf_counter()
            shard = _ResidentShard(
                shard_id=shard_id,
                shard_dir=shard_dir,
                pooled_d=pooled_D,
                tokens_d=tokens_D,
                max_length=max_length,
                num_rows=int(entry["num_rows"]),
                read_threads=read_threads,
            )
            if rank == 0 and (debug_all or not state["logged_first"]):
                state["logged_first"] = True
                gb = (
                    shard.pooled.nbytes + shard.tokens.nbytes + shard.mask.nbytes
                ) / 1e9
                dt = time.perf_counter() - t0
                print(
                    f"[resident] loaded shard {shard_id} "
                    f"({int(entry['num_rows'])} rows, {gb:.2f} GB) in "
                    f"{dt:.1f}s ({gb / dt if dt > 0 else 0.0:.2f} GB/s, "
                    f"{read_threads} read-threads/worker, "
                    f"ceiling={_READ_THREADS}, cores={_available_cores()}) "
                    f"[{'all' if debug_all else 'first-per-worker'}]",
                    flush=True,
                )
            return shard
        return _load

    # ----- emission helpers ------------------------------------------------

    def _iter_mixed_bucketed(self, worker_cond, worker_uncond, worker_limit, rng):
        """Cond-only length-bucketed emission with per-batch uncond mixing.

        Population cond/uncond ratio is converted into a fixed per-batch split
        (computed from the *global* counts in ``self._cond_pairs`` /
        ``self._uncond_indices`` so every worker on every rank uses the same
        split — otherwise stride-partitioned per-worker counts could differ
        by ±1 and yield different per-batch sizes across ranks, hanging DDP).

        Cond descriptors flow through a ``LengthBucketedBatcher`` whose
        ``batch_size`` is ``cond_per_batch`` rather than the full
        ``self.batch_size``. Each emitted cond run is then stitched together
        with ``unc_per_batch`` uncond descriptors and the positions inside the
        batch are shuffled, so cond and uncond rows are not spatially
        correlated (the model's collate pre-allocates ``[B, L, D]`` and writes
        to indexed positions; the consuming model is position-agnostic).

        Shard-forward contract: the bucketer's buffer is drained at every
        cond-shard boundary so it never holds rows from two shards at once.
        The resident ShardManager therefore continues to see strictly
        forward shard ids. Partial runs at shard boundaries are emitted as
        slightly smaller batches (matches the legacy behaviour — Lightning
        accepts variable batch counts).
        """
        # Per-batch cond/uncond split from the GLOBAL population ratio. This is
        # correct because _worker_cond_pairs guarantees every worker holds a
        # proportional conditional slice: when there are >= as many conditional
        # shards as workers each worker owns >=1 shard, and when there are fewer
        # it falls back to row-stride — so there are never conditional-less
        # workers to dilute the ratio. (The earlier per-worker-count split was
        # an attempt to fix that dilution without the row-stride fallback, but
        # it saturated to all-conditional when worker_limit rounded below a
        # worker's owned conditional count.)
        total_n_cond = len(self._cond_pairs)
        total_n_uncond = len(self._uncond_indices)
        cond_per_batch, unc_per_batch = per_batch_cond_uncond_split(
            total_n_cond, total_n_uncond, self.batch_size
        )
        # Never floor a present-but-sparse conditional set to zero: with a huge
        # unconditional set the global ratio can be < 1/(2*batch_size) and
        # round() yields 0, silently dropping ALL conditional examples even
        # though they exist. Keep at least one per batch.
        if total_n_cond > 0 and len(worker_cond) > 0 and cond_per_batch == 0:
            cond_per_batch = 1
            unc_per_batch = self.batch_size - 1

        p_drop = self.cond_dropout if self.shuffle else 0.0

        uncond_pool = worker_uncond if worker_uncond else list(self._uncond_indices)
        uncond_n = len(uncond_pool)
        uncond_ptr = 0

        def _take_uncond(k):
            nonlocal uncond_ptr
            out = []
            if k <= 0 or uncond_n == 0:
                return out
            coins = rng.random(k) if p_drop > 0 else None
            for i in range(k):
                g_idx = uncond_pool[uncond_ptr % uncond_n]
                uncond_ptr += 1
                is_dropped = bool(coins[i] < p_drop) if coins is not None else False
                out.append({
                    "kind": "null" if is_dropped else "uncond",
                    "g_idx": int(g_idx),
                    "is_dropped": is_dropped,
                })
            return out

        # All-uncond degenerate case: no cond rows in this dataset (or
        # cond_per_batch rounded to 0 because n_cond << n_uncond). Emit pure-
        # uncond batches sized to the full self.batch_size.
        if cond_per_batch == 0 or not worker_cond:
            n_batches = worker_limit // self.batch_size
            for _ in range(n_batches):
                batch = _take_uncond(self.batch_size)
                if not batch:
                    return
                yield self._materialize_batch_vectorised(batch)
            return

        # drop_last=True so partial cond runs at shard boundaries are dropped
        # instead of emitted as variable-size batches. The per-shard flush is
        # retained to honour the ShardManager's forward-only contract. The
        # DDP-critical invariant — every rank emits exactly the same number
        # of batches — is enforced by the explicit batch-count cap and
        # uncond padding below; cond imbalance from the stride-partitioned
        # shard ownership is absorbed there rather than leaking into the
        # gradient all-reduce schedule.
        batcher = LengthBucketedBatcher(
            cond_per_batch, self.length_bucket_factor, rng, drop_last=True
        )

        rps = self._rows_per_shard
        target_batches = worker_limit // self.batch_size

        def _cond_runs():
            last_cond_shard = None
            for g_idx, c_idx in worker_cond:
                cur_shard = int(c_idx) // rps
                if last_cond_shard is not None and cur_shard != last_cond_shard:
                    for run in batcher.flush():
                        yield run
                last_cond_shard = cur_shard

                desc = {
                    "kind": "cond",
                    "g_idx": int(g_idx),
                    "c_idx": int(c_idx),
                    "is_dropped": False,
                }
                for run in batcher.add(desc, self._desc_length(desc)):
                    yield run
            for run in batcher.flush():
                yield run

        emitted = 0
        for cond_part in _cond_runs():
            if emitted >= target_batches:
                break
            if not cond_part:
                continue
            if p_drop > 0:
                coins = rng.random(len(cond_part))
                for i in range(len(cond_part)):
                    if coins[i] < p_drop:
                        desc = cond_part[i]
                        cond_part[i] = {
                            "kind": "null",
                            "g_idx": desc["g_idx"],
                            "is_dropped": True,
                        }
            unc_part = _take_uncond(unc_per_batch)
            batch_descs = cond_part + unc_part
            rng.shuffle(batch_descs)
            yield self._materialize_batch_vectorised(batch_descs)
            emitted += 1

        # Pad to target_batches with mixed (cond + uncond) batches when
        # this worker's cond rows ran out early due to uneven shard
        # ownership. Cond rows are drawn cyclically from worker_cond so
        # they stay shard-local; with prefetch_depth=1 the ShardManager
        # may reload earlier shards once during the pad tail, which is a
        # tolerable I/O cost for keeping (a) DDP ranks in lockstep and
        # (b) every batch on the same cond/uncond population mix as the
        # natural batches above.
        if emitted < target_batches and worker_cond and cond_per_batch > 0:
            # Walk worker_cond from the END toward the START. worker_cond
            # is ordered by shard_order then by local index, so the tail
            # entries are from the LAST shard the natural loop just
            # finished — those are still in the manager's residency window
            # (along with up to `prefetch_depth` more). Stepping backward
            # keeps the pad-tail on resident shards, avoiding the
            # synchronous fallback in `_ShardManager.get`.
            n_worker_cond = len(worker_cond)
            pad_ptr = n_worker_cond - 1
            while emitted < target_batches:
                cond_part: list[dict] = []
                for _ in range(cond_per_batch):
                    g_idx, c_idx = worker_cond[pad_ptr % n_worker_cond]
                    pad_ptr -= 1
                    cond_part.append({
                        "kind": "cond",
                        "g_idx": int(g_idx),
                        "c_idx": int(c_idx),
                        "is_dropped": False,
                    })
                if p_drop > 0:
                    coins = rng.random(len(cond_part))
                    for i in range(len(cond_part)):
                        if coins[i] < p_drop:
                            desc = cond_part[i]
                            cond_part[i] = {
                                "kind": "null",
                                "g_idx": desc["g_idx"],
                                "is_dropped": True,
                            }
                unc_part = _take_uncond(unc_per_batch)
                if len(unc_part) < unc_per_batch:
                    # No uncond left to mix in — yielding a pure-cond batch
                    # would violate the mix invariant, so stop early and
                    # accept a small DDP step-count gap rather than emit a
                    # malformed batch. In practice uncond_pool wraps cyclically
                    # in _take_uncond so this branch is only hit when the
                    # global uncond pool is empty.
                    break
                batch_descs = cond_part + unc_part
                rng.shuffle(batch_descs)
                yield self._materialize_batch_vectorised(batch_descs)
                emitted += 1


    def _iter_legacy_plan(self, worker_cond, worker_uncond, worker_limit, rng):
        """Slot-by-slot shuffled cond/uncond plan (no length bucketing).

        Walks a shuffled plan of exactly ``worker_limit`` slots whose
        conditional count matches the GLOBAL population ratio (capped by the
        worker's available cond rows).

        The old ``[True]*n_cond + [False]*n_uncond`` cycled-by-``% len`` plan
        under-emitted conditional rows whenever ``n_cond + n_uncond >
        worker_limit`` (cond_ptr never reached n_cond). Targeting
        ``round(worker_limit * global_cond_frac)`` instead keeps the global
        ratio without saturating to all-conditional when worker_limit rounds
        below the worker's owned cond count. (See _iter_mixed_bucketed; relies
        on _worker_cond_pairs giving every worker a proportional cond slice.)
        """
        n_cond = len(worker_cond)
        n_uncond = len(worker_uncond)
        if self.shuffle:
            total_n_cond = len(self._cond_pairs)
            total = total_n_cond + len(self._uncond_indices)
            frac = (total_n_cond / total) if total else 0.0
            target_cond = int(round(worker_limit * frac))
            if total_n_cond > 0 and n_cond > 0 and target_cond == 0:
                target_cond = 1                      # keep sparse cond present
            n_cond_emit = min(n_cond, target_cond)
            yield_plan = [True] * n_cond_emit + [False] * max(0, worker_limit - n_cond_emit)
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
        drop_coins = (
            rng.random(worker_limit) < p_drop if p_drop > 0 else None
        )

        cond_ptr = 0
        uncond_ptr = 0
        batch_descs: list[dict] = []
        for step_idx in range(worker_limit):
            pick_cond = yield_plan[step_idx % len(yield_plan)]
            is_dropped = (
                bool(drop_coins[step_idx]) if drop_coins is not None else False
            )

            if pick_cond and cond_ptr < n_cond:
                g_idx, c_idx = worker_cond[cond_ptr]
                cond_ptr += 1
                if is_dropped:
                    batch_descs.append(
                        {"kind": "null", "g_idx": g_idx, "is_dropped": True}
                    )
                else:
                    batch_descs.append({
                        "kind": "cond",
                        "g_idx": g_idx,
                        "c_idx": c_idx,
                        "is_dropped": False,
                    })
            else:
                if uncond_ptr < n_uncond:
                    g_idx = worker_uncond[uncond_ptr]
                    uncond_ptr += 1
                elif self._uncond_indices:
                    g_idx = self._uncond_indices[step_idx % len(self._uncond_indices)]
                else:
                    break

                if is_dropped:
                    batch_descs.append(
                        {"kind": "null", "g_idx": g_idx, "is_dropped": True}
                    )
                else:
                    batch_descs.append(
                        {"kind": "uncond", "g_idx": g_idx, "is_dropped": False}
                    )

            if len(batch_descs) == self.batch_size:
                yield self._materialize_batch_vectorised(batch_descs)
                batch_descs = []

        if batch_descs and not self.shuffle:
            yield self._materialize_batch_vectorised(batch_descs)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        num_workers = worker_info.num_workers if worker_info is not None else 1
        worker_id = worker_info.id if worker_info is not None else 0

        rng = np.random.default_rng(
            self.seed + self._epoch + (self.rank * 1_000) + worker_id * 7
        )
        self._aug_rng = np.random.default_rng(
            self.seed + self._epoch * 9_973 + (self.rank * 1_009) + worker_id * 11 + 1
        ) if self.data_augment > 0 else None

        # ---- shard-disjoint partition ----
        worker_cond_unsorted, owned_shards = self._worker_cond_pairs(
            worker_id, num_workers, rng
        )
        worker_cond, shard_order = self._order_within_owned_shards(
            worker_cond_unsorted, owned_shards, rng
        )

        # Uncond rows still use stride-by-row sharding (no shard locality
        # to exploit, so the simpler scheme is fine).
        stride = self.world_size * num_workers
        offset = self.rank * num_workers + worker_id
        worker_uncond = [
            g for i, g in enumerate(self._uncond_indices) if i % stride == offset
        ]
        if self.shuffle:
            rng.shuffle(worker_uncond)

        # One-time cond/uncond accounting so a collapsed conditional ratio is
        # diagnosable from the logs (rank0/worker0, first epoch only). If
        # total_cond == 0 the conditional cache for this split is empty (an
        # upstream cache/parse issue, not the sampler); otherwise this shows how
        # the conditional rows spread over workers and the resulting per-batch
        # split.
        if self.rank == 0 and worker_id == 0 and self._epoch == 0:
            total_cond = len(self._cond_pairs)
            total_unc = len(self._uncond_indices)
            n_cond_shards = len({c // self._rows_per_shard for _, c in self._cond_pairs})
            print(
                f"[resident-sampler] total_cond={total_cond} total_uncond={total_unc} "
                f"(global cond%={100.0 * total_cond / max(1, total_cond + total_unc):.2f}) "
                f"cond_shards={n_cond_shards} world_size={self.world_size} "
                f"num_workers={num_workers} | worker0 owns local_cond={len(worker_cond)}",
                flush=True,
            )

        # ---- start shard prefetch BEFORE building yield plan ----
        # Disk I/O overlaps with the Python-side plan construction below.
        self._resident_manager = _ShardManager(
            shard_order=shard_order,
            loader_fn=self._build_resident_loader_fn(),
            prefetch_depth=self.prefetch_depth,
        )
        try:
            self._resident_manager.start()

            # ---- per-worker emission budget ----
            rank_items = self._global_total // self.world_size
            if self.shuffle:
                worker_limit = rank_items // num_workers
                worker_limit = (worker_limit // self.batch_size) * self.batch_size
            else:
                worker_limit = rank_items // num_workers
                leftover = rank_items - worker_limit * num_workers
                if worker_id < leftover:
                    worker_limit += 1

            if worker_limit <= 0:
                return

            # ---- yield plan / emission ----
            # Two code paths:
            #   bucket_on  -> _iter_mixed_bucketed: cond rows flow through a
            #                cond-only LengthBucketedBatcher; each emitted batch
            #                stitches in a fixed number of uncond rows so the
            #                population cond/uncond ratio is preserved batch-
            #                by-batch. Uniform-length uncond rows no longer
            #                collapse into a single bucket and produce all-
            #                uncond batches.
            #   bucket_off -> legacy slot-by-slot yield_plan that walks a
            #                shuffled True*n_cond + False*n_uncond plan. Without
            #                a sort step this already mixes correctly.
            bucket_on = (
                self.variable_length
                and self._cond_lengths is not None
                and self.length_bucket_factor > 1
            )

            if bucket_on:
                yield from self._iter_mixed_bucketed(
                    worker_cond=worker_cond,
                    worker_uncond=worker_uncond,
                    worker_limit=worker_limit,
                    rng=rng,
                )
            else:
                yield from self._iter_legacy_plan(
                    worker_cond=worker_cond,
                    worker_uncond=worker_uncond,
                    worker_limit=worker_limit,
                    rng=rng,
                )
        finally:
            self._resident_manager.close()
            self._resident_manager = None


# ======================================================================
# LightningDataModule
# ======================================================================

class TSPLangDataModule(_SampleShardedDataModule):
    """Resident-sharded training DataModule.

    Validation and test paths are inherited from the sample-yielding sharded
    memmap DataModule. Training uses the resident-shard, full-batch dataset
    above.
    """

    def _ensure_one_legacy_cache_marker(self, data_file: Optional[str]) -> None:
        if data_file is None or self.cache_dir is None:
            return
        key = _cond_cache_key(
            data_file, self.args.t5_model, self.args.max_length, self.args.use_eos
        )
        flat_dir = os.path.join(self.cache_dir, key)
        sharded_dir = f"{flat_dir}{SHARDED_SUFFIX}"
        if os.path.exists(os.path.join(sharded_dir, MANIFEST_FILE)):
            os.makedirs(flat_dir, exist_ok=True)
            marker = os.path.join(flat_dir, "_SHARDED_COMPAT")
            if not os.path.exists(marker):
                with open(marker, "w") as f:
                    f.write(sharded_dir + "\n")

    def prepare_data(self) -> None:
        splits = [self.args.validation_split, self.args.test_split]
        if getattr(self.args, "do_train", False):
            splits.insert(0, self.args.training_split)
        for split in splits:
            self._ensure_one_legacy_cache_marker(split)
        super().prepare_data()

    def setup(self, stage: Optional[str] = None) -> None:
        for split in (self.args.training_split, self.args.validation_split, self.args.test_split):
            self._ensure_one_legacy_cache_marker(split)
        super().setup(stage)

    def train_dataloader(self) -> DataLoader:
        warnings.filterwarnings(
            "ignore",
            message=r"Your `IterableDataset` has `__len__` defined",
            category=UserWarning,
            module=r"pytorch_lightning\.utilities\.data",
        )
        # Shard-boundary flushes in _iter_mixed_bucketed emit partial batches,
        # so actual batch count slightly exceeds __len__. By design — see the
        # _iter_mixed_bucketed docstring.
        warnings.filterwarnings(
            "ignore",
            message=r"Length of IterableDataset .* was reported to be",
            category=UserWarning,
        )

        p_drop = float(self.args.cond_dropout) if getattr(self.args, "cond_dropout", None) is not None else (0.0)
        rank, world_size = self._rank_ws()

        stream = TSPResidentShardedBatchStreamDataset(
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

        # Apply the configured tensor-sharing strategy inside every worker.
        # The main-process call in train.py doesn't propagate to spawned
        # workers, so we re-apply it here from PYTORCH_MULTIPROCESSING_SHARING_
        # STRATEGY (default file_system). With file_system, omitting this lets
        # workers fall back to file_descriptor and overflow container-limited
        # /dev/shm ("Unexpected bus error encountered in worker"); with
        # file_descriptor it keeps producer/consumer strategies consistent.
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
            # persistent_workers=False forces a full worker tear-down and
            # respawn at the end of each epoch. That releases any mmap'd
            # shared-tensor files PyTorch's file_system strategy left in
            # $TMPDIR and any page-cache they were pinning — the lifeline
            # for very large hidden sizes where mid-epoch RAM grows past
            # the cgroup budget. Worth ~5-10s startup per epoch.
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
