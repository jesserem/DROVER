import os
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Variable-length language tokens: per-batch trimming + length metadata.
#
# The model consumes the language mask as an additive attention bias and
# derives the token sequence length L from tensor shapes at runtime (see
# TSPnet.py encoder/decoder + the SDPA calls in modules/encoder_decoder.py).
# So slicing the padded token sequence down to the longest *real* sequence
# in a batch is numerically a no-op, provided tokens and mask are sliced
# with the same Lmax. These helpers are the single source of truth for that
# trim and for reading the optional per-row ``lengths.bin`` written by the
# v2 precompute scripts.
# ---------------------------------------------------------------------------

LENGTHS_FILE = "lengths.bin"
STORAGE_SCHEME_VERSION = 2


def trim_token_batch(pooled, tokens, mask, lengths=None,
                     multiple_of: int = 8, min_len: int = 1):
    """Slice a ``(pooled, tokens, mask)`` batch to its longest real sequence.

    ``tokens`` is ``(B, L, D)``, ``mask`` is ``(B, L)`` (True = real token).
    ``lengths`` (optional ``(B,)`` int tensor/array) gives each row's true
    token count; when absent the trim point is derived from ``mask``.

    ``multiple_of`` rounds Lmax up so SDPA/Flash stay on aligned tile sizes
    (rounding up never drops a real token because Lmax >= max true length).
    Returns the inputs unchanged when already at full width, so it is safe
    to call unconditionally (legacy / uncond-heavy batches are a no-op).
    Device-agnostic: works for CPU and CUDA (GDS) tensors.
    """
    L = mask.shape[1]
    if lengths is not None:
        if torch.is_tensor(lengths):
            Lmax = int(lengths.max().item()) if lengths.numel() else min_len
        else:
            Lmax = int(np.max(lengths)) if len(lengths) else min_len
    else:
        if bool(mask.any()):
            # last column index that is True anywhere in the batch, + 1
            col_any = mask.any(dim=0)
            Lmax = int(col_any.nonzero().max().item()) + 1
        else:
            Lmax = min_len

    if multiple_of > 1:
        Lmax = ((Lmax + multiple_of - 1) // multiple_of) * multiple_of
    Lmax = max(min_len, min(Lmax, L))

    if Lmax >= L:
        return pooled, tokens, mask
    return pooled, tokens[:, :Lmax].contiguous(), mask[:, :Lmax].contiguous()


def per_batch_cond_uncond_split(n_cond: int, n_uncond: int,
                                batch_size: int) -> tuple[int, int]:
    """Decide a per-batch (cond, uncond) split that mirrors the population ratio.

    Returns ``(cond_per_batch, uncond_per_batch)`` with
    ``cond_per_batch + uncond_per_batch == batch_size`` (clamped to non-negative).

    Caller should pass the *global* cond/uncond counts (e.g. ``len(self._cond_pairs)``
    and ``len(self._uncond_indices)``) rather than per-worker counts: stride
    partitioning leaves per-worker counts differing by ±1, and we want every
    worker on every rank to use the same split so DDP step counts agree.

    The split is deterministic: each batch carries the same cond/uncond mix
    instead of relying on within-batch Bernoulli sampling. This is what fixes
    the LengthBucketedBatcher cross-talk where uncond rows — all reporting the
    same prompt length — would sort into a single bucket and be emitted as a
    homogeneous batch.
    """
    if batch_size <= 0:
        return 0, 0
    total = n_cond + n_uncond
    if total <= 0:
        return batch_size, 0
    unc = int(round(batch_size * n_uncond / total))
    unc = max(0, min(batch_size, unc))
    return batch_size - unc, unc


class LengthBucketedBatcher:
    """Bounded length-bucketed shuffle buffer over a stream of items.

    Feed ``(item, length)`` pairs; the batcher buffers up to
    ``bucket_factor * batch_size`` items, sorts the buffer by length,
    cuts it into ``batch_size`` runs, shuffles the run order, and yields
    the runs (each a list of ``item``). A remainder ``< batch_size`` is
    carried to the next fill. ``flush()`` drains what's left.

    This makes every emitted batch length-homogeneous (so per-batch Lmax
    tracks the *local* mean instead of the global tail) while keeping SGD
    stochasticity: a sample's batch-mates vary epoch-to-epoch within a
    ``±bucket_factor*batch_size`` window and run emission order is random.

    DDP/worker safety: this only *reorders* a worker's item stream within
    a bounded window and drops the same trailing partial that the callers'
    existing exact-drop-last logic drops. It never changes the number of
    batches a worker emits, so per-rank batch counts (and the DDP
    allreduce) are unaffected — provided the caller feeds it the same
    number of items it would otherwise have batched.
    """

    def __init__(self, batch_size: int, bucket_factor: int,
                 rng: np.random.Generator, drop_last: bool = True):
        self.batch_size = int(batch_size)
        self.capacity = max(1, int(bucket_factor)) * self.batch_size
        self.rng = rng
        self.drop_last = drop_last
        self._buf: list = []  # list of (length, seq, item); seq breaks ties stably

    def _emit_full_runs(self, keep_remainder: bool):
        bs = self.batch_size
        self._buf.sort(key=lambda t: (t[0], t[1]))
        n = len(self._buf)
        n_full = n // bs
        runs = [
            [self._buf[i * bs + j][2] for j in range(bs)]
            for i in range(n_full)
        ]
        remainder = self._buf[n_full * bs:]
        order = list(range(len(runs)))
        self.rng.shuffle(order)
        for oi in order:
            yield runs[oi]
        self._buf = remainder if keep_remainder else []

    def add(self, item, length: int):
        self._buf.append((int(length), len(self._buf), item))
        if len(self._buf) >= self.capacity:
            yield from self._emit_full_runs(keep_remainder=True)

    def flush(self):
        if not self._buf:
            return
        if self.drop_last:
            yield from self._emit_full_runs(keep_remainder=False)
        else:
            # Emit everything, last run possibly short.
            self._buf.sort(key=lambda t: (t[0], t[1]))
            bs = self.batch_size
            runs = [
                [it for (_, _, it) in self._buf[i:i + bs]]
                for i in range(0, len(self._buf), bs)
            ]
            order = list(range(len(runs)))
            self.rng.shuffle(order)
            for oi in order:
                yield runs[oi]
            self._buf = []


def load_sharded_lengths(cache_path: str, shards, rows_per_shard: int,
                         max_cond: int):
    """Concatenate every shard's ``lengths.bin`` into one ``(max_cond+1,)``
    uint16 array indexed by global conditional row. Returns ``None`` if any
    shard predates v2 (no ``lengths.bin``) so callers fall back to disabling
    bucketing for legacy caches.
    """
    out = np.zeros(max_cond + 1, dtype=np.uint16)
    for sid, s in (shards.items() if isinstance(shards, dict)
                   else enumerate(shards)):
        name = s["name"] if isinstance(s, dict) else f"shard_{int(sid):06d}"
        gstart = int(s["global_start"]) if isinstance(s, dict) else int(sid) * rows_per_shard
        shard_dir = os.path.join(cache_path, name)
        lp = os.path.join(shard_dir, LENGTHS_FILE)
        if not os.path.exists(lp):
            return None
        rows = os.path.getsize(lp) // 2
        arr = np.memmap(lp, dtype=np.uint16, mode="r", shape=(rows,))
        end = min(gstart + rows, max_cond + 1)
        if end > gstart:
            out[gstart:end] = arr[: end - gstart]
    return out


def pad_or_crop_token_embedding(pooled, tokens, mask, target_L: int):
    """Right-pad / crop a single uncond/null embedding to ``target_L``.

    Why this is needed: the v2 precompute sizes each split's conditional
    cache to that split's *own* max real token length (no truncation), so
    different splits — and the globally-shared ``uncond_<key>.pt`` file
    (still padded to ``--max_length``) — no
    longer share one L. A batch mixing conditional rows with uncond/null
    rows would then be ragged and ``torch.stack`` (or the preallocated
    ``(B, L, D)`` copy in the sharded/GDS materialisers) fails.

    Normalising the shared embeddings to the consuming dataset's cache L
    restores the "every sample in a split has the same L" invariant that
    the whole pipeline relies on. Padding adds zero token vectors with a
    False mask (inert under the attention bias); cropping only ever
    removes padding because the uncond ("") prompt is
    far shorter than any split's command max.

    ``tokens`` is ``(L, D)``, ``mask`` is ``(L,)``, ``pooled`` is ``(D,)``
    (returned unchanged). No-op when already at ``target_L``.
    """
    L = tokens.shape[0]
    if L == target_L:
        return pooled, tokens, mask
    if L > target_L:
        return pooled, tokens[:target_L].contiguous(), mask[:target_L].contiguous()
    pad = target_L - L
    tok = torch.cat(
        [tokens, tokens.new_zeros((pad,) + tuple(tokens.shape[1:]))], dim=0
    ).contiguous()
    msk = torch.cat(
        [mask, torch.zeros(pad, dtype=mask.dtype, device=mask.device)], dim=0
    ).contiguous()
    return pooled, tok, msk


_SF_DTYPE_MAP = {
    "F64":  (np.float64, torch.float64),
    "F32":  (np.float32, torch.float32),
    "F16":  (np.float16, torch.float16),
    "BF16": (np.uint16,  torch.bfloat16),
    "I64":  (np.int64,   torch.int64),
    "I32":  (np.int32,   torch.int32),
    "I16":  (np.int16,   torch.int16),
    "I8":   (np.int8,    torch.int8),
    "U8":   (np.uint8,   torch.uint8),
    "BOOL": (np.bool_,   torch.bool),
}
