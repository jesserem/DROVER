"""
MIS analogue of ``tsp_data_language`` / ``cvrp_data_language``.

An MIS data line is (square brackets denote optional fields)::

    [NodeIdx <id_0> ... <id_{n-1}>] <edge tokens> label <l_0> ... <l_{n-1}>
        [command <text> CondType <int> Extra <str>]

where

  * ``NodeIdx`` (optional) maps position ``i`` to its external id; the first
    ``n`` tokens after the keyword are the labels (``n`` == number of label
    tokens). The graph + label vector are ALWAYS positional 0..n-1.
  * ``<edge tokens>`` is a flat ``u v u v ...`` list of integer pairs over
    positions 0..n-1. The generator writes forward edges, reverse edges AND
    self-loops; we canonicalize to an undirected edge set and DROP self-loops.
  * ``label`` is followed by exactly ``n`` binary digits; ``1`` means the node
    is in the (reference) maximum independent set.

This module reuses the conditional/unconditional embedding-cache machinery of
``TSPDataStore`` / ``TSPIterableDataset`` verbatim — only the per-line parsing,
the per-sample tensors (a symmetric graph adjacency + a per-node 0/1 label +
a node-validity mask), and the padding collate differ.

Per-sample tuple produced by the iterable dataset / collate mirrors the TSP
layout positionally, so the MIS LightningModule can reuse the shared helpers
(``_substitute_learned_in_cond_input``, ``_set_net_node_idx``):

    (idx, graph_adj, node_labels, node_mask, (pooled, tokens, mask),
     cond_type, command, extra_str, [cond_dropout_mask,] node_idx)

``graph_adj`` (B, N, N) is the symmetric graph (zero diagonal); ``node_labels``
(B, N) is the GT independent-set indicator; ``node_mask`` (B, N) bool marks the
real (non-padded) nodes. Variable instance sizes are zero-padded to the batch
max.
"""

from __future__ import annotations

import os
import re

import numpy as np
from tqdm import tqdm

from drover.data.tsp_data import TSPDataStore
from drover.data.coord_augment import relabel_unmentioned
from drover.conditions.condition_type import ConditionType


# Bump when get_example / _preparse_all change what the pre-parsed arrays
# contain — the on-disk preparse cache (see MISDataStore._save_preparse_cache)
# embeds this in its filename, so stale caches are simply never matched.
_MIS_PREPARSE_CACHE_VERSION = 1


def _parse_ascii_uints(buf: bytes) -> np.ndarray:
    """Vectorised parse of whitespace-separated non-negative ASCII ints.

    ``str.split()`` materialises one Python str object per token; on an
    ER-700-800 MIS line that is ~170k allocations, and it caps the whole
    preparse at ~50 MB/s (tens of minutes on a 40 GB split). This parser
    finds token boundaries with numpy mask ops and evaluates digits
    Horner-style per token *length* class (node ids span only a handful of
    widths), allocating nothing per token. Measured ~2x faster than
    split+np.array on generator lines (tests/bench in scratch; 103 vs
    50 MB/s).

    Raises ValueError on anything but digits and whitespace (signs, dots,
    alphabetic junk) or on tokens longer than 18 digits — callers fall back
    to the exact legacy tokenizer so error behaviour is unchanged.
    """
    a = np.frombuffer(buf, dtype=np.uint8)
    if a.size == 0:
        return np.empty(0, dtype=np.int64)
    digit = (a >= 48) & (a <= 57)
    ws = (a == 32) | (a == 9) | (a == 10) | (a == 13) | (a == 11) | (a == 12)
    if not np.logical_or(digit, ws).all():
        raise ValueError("non-integer byte in numeric block")
    d8 = digit.view(np.int8)
    bounds = np.diff(d8)
    starts = np.flatnonzero(bounds == 1) + 1
    ends = np.flatnonzero(bounds == -1) + 1
    if digit[0]:
        starts = np.concatenate((np.zeros(1, dtype=starts.dtype), starts))
    if digit[-1]:
        ends = np.concatenate((ends, np.asarray([a.size], dtype=ends.dtype)))
    lens = ends - starts
    vals = np.zeros(starts.size, dtype=np.int64)
    for k in np.unique(lens):
        k = int(k)
        if k > 18:                       # would overflow int64
            raise ValueError("integer token too long")
        sel = np.flatnonzero(lens == k)
        s = starts[sel]
        v = a[s].astype(np.int64) - 48
        for j in range(1, k):
            v *= 10
            v += a[s + j]
            v -= 48
        vals[sel] = v
    return vals


def _pack_str_list(strs) -> tuple[np.ndarray, np.ndarray]:
    """(list of str) -> (utf-8 blob uint8, offsets int64 of len n+1)."""
    enc = [s.encode("utf-8") for s in strs]
    offsets = np.zeros(len(enc) + 1, dtype=np.int64)
    if enc:
        np.cumsum([len(b) for b in enc], out=offsets[1:])
    joined = b"".join(enc)
    blob = np.frombuffer(joined, dtype=np.uint8) if joined else np.zeros(0, np.uint8)
    return blob, offsets


def _unpack_str_list(blob: np.ndarray, offsets: np.ndarray) -> list:
    raw = blob.tobytes()
    return [
        raw[offsets[i]:offsets[i + 1]].decode("utf-8")
        for i in range(offsets.shape[0] - 1)
    ]


# ======================================================================
# Train-time NodeIdx augmentation (relabel the unmentioned nodes)
# ======================================================================
# MIS analogue of the TSP ``data_augment`` level-4 relabel
# (``coord_augment.relabel_unmentioned``, train.py ``--mis_relabel_unmentioned``):
# every training instance gets BRAND-NEW external ids (``NodeIdx``) for the
# nodes the language does NOT mention, while every mentioned id stays exactly
# where it is. The graph, labels and language are untouched, so nothing the
# model can ground against changes — but the free id->node binding is
# re-rolled, denying the model a fixed id->node shortcut and pushing it to
# generalize over the id vocabulary.
#
# "Mentioned" is the conservative integer-token parse of command + Extra
# shared with TSP (``coord_augment.mentioned_label_values``). It covers every
# MIS Extra format — 101/102 flat id lists, 103/107 nested groups, and the
# 104-106 ``"['>=', k, [ids]]"`` k-of-m spec (the quota ``k`` is pinned too;
# pinning a non-node parameter merely skips an optional relabel, it can never
# move an id the language really references).
#
# Two MIS-specific deltas from the TSP core:
#   * When ``node_idx is None`` the MIS Extra holds RAW 0-based positional ids
#     (see mis_eval_util), not TSP's 1-indexed canonical ids — so we synthesise
#     the 0-based identity labelling HERE (making the core match tokens raw)
#     instead of letting the core apply its -1 shift, which would pin the
#     wrong nodes.
#   * The id range defaults to the MIS generator's NodeIdx range
#     ``[0, 1199]`` (data_generation_mis/mis_common.py) rather than TSP's
#     ``[0, 999]`` encoding ceiling.
#
# The CLI knobs reach (possibly spawned) DataLoader workers via env vars set
# by train.py, mirroring TSP_RELABEL_*; tests pass explicit values instead.

_MIS_RELABEL_DEFAULT_A = 0
_MIS_RELABEL_DEFAULT_B = 1199   # generator default node_idx_max
_MIS_RELABEL_DEFAULT_CLOSE_FRACTION = 0.3

_ENV_MIS_RELABEL_A = "MIS_RELABEL_A"
_ENV_MIS_RELABEL_B = "MIS_RELABEL_B"
_ENV_MIS_RELABEL_CLOSE_FRAC = "MIS_RELABEL_CLOSE_FRAC"


def _resolve_mis_relabel_config(range_a, range_b, close_fraction):
    """Fill unset relabel parameters from the environment (set by train.py),
    else the MIS module defaults. Spawn-safe: env vars propagate to workers
    where module globals would not."""
    if range_a is None:
        range_a = int(os.environ.get(_ENV_MIS_RELABEL_A, _MIS_RELABEL_DEFAULT_A))
    if range_b is None:
        range_b = int(os.environ.get(_ENV_MIS_RELABEL_B, _MIS_RELABEL_DEFAULT_B))
    if close_fraction is None:
        close_fraction = float(os.environ.get(
            _ENV_MIS_RELABEL_CLOSE_FRAC, _MIS_RELABEL_DEFAULT_CLOSE_FRACTION
        ))
    return int(range_a), int(range_b), float(close_fraction)


def mis_relabel_unmentioned(node_idx, n_nodes, command, extra_str, rng, *,
                            range_a=None, range_b=None, close_fraction=None):
    """Relabel the unmentioned nodes of ONE MIS instance (train-time only).

    Args:
        node_idx: ``(n_nodes,)`` external-id array, or ``None`` for a
            ``--no-node_idx`` dataset — in which case the 0-based positional
            identity is synthesised first, so the raw positional ids the Extra
            references are pinned correctly (never the TSP -1 shift).
        n_nodes: node count of THIS instance (MIS sizes vary per line).
        command, extra_str: the language strings whose integer tokens pin the
            mentioned ids.
        rng: ``numpy.random.Generator``.
        range_a, range_b: inclusive uniform draw range for the "far" free
            nodes; ``None`` resolves MIS_RELABEL_A/B (default ``[0, 1199]``).
        close_fraction: share of free nodes drawn CLOSE to a mentioned id
            (exercises the Fourier id encoding's fine frequencies); ``None``
            resolves MIS_RELABEL_CLOSE_FRAC (default 0.3).

    Returns a fresh ``(n_nodes,)`` int64 array: mentioned ids bit-identical,
    free ids new, globally unique, within ``[0, range_b]`` (degenerate ranges
    fall back to a safe within-set shuffle — see the TSP core).
    """
    range_a, range_b, close_fraction = _resolve_mis_relabel_config(
        range_a, range_b, close_fraction
    )
    if node_idx is None:
        node_idx = np.arange(int(n_nodes), dtype=np.int64)
    return relabel_unmentioned(
        node_idx, n_nodes, command, extra_str, rng,
        range_a=range_a, range_b=range_b, close_fraction=close_fraction,
        max_id=range_b + 1,
    )


def mis_relabel_unmentioned_list(node_idx_list, commands, extra_strs,
                                 n_nodes_list, rng, *,
                                 range_a=None, range_b=None,
                                 close_fraction=None):
    """Per-row :func:`mis_relabel_unmentioned` for the batched MIS backends.

    Unlike the TSP list helper, MIS instances have VARIABLE node counts, so
    ``n_nodes_list`` carries the per-row count. Any ``node_idx_list`` entry may
    be ``None`` (identity is synthesised); the result rows are always
    materialised int64 arrays. Draws from ``rng`` in row order, so the output
    is deterministic given the generator state. Config is resolved once and
    shared across rows.
    """
    range_a, range_b, close_fraction = _resolve_mis_relabel_config(
        range_a, range_b, close_fraction
    )
    return [
        mis_relabel_unmentioned(
            ni, int(n), cmd, ex, rng,
            range_a=range_a, range_b=range_b, close_fraction=close_fraction,
        )
        for ni, n, cmd, ex in zip(node_idx_list, n_nodes_list, commands, extra_strs)
    ]


# ======================================================================
# Data store — parses MIS lines; reuses TSPDataStore's caching.
# ======================================================================
class MISDataStore(TSPDataStore):
    """Single-file MIS dataset. Inherits the embedding-cache pipeline from
    ``TSPDataStore`` and overrides only the per-line parse / pre-parse.
    """

    # ------------------------------------------------------------------
    # Per-line parsing
    # ------------------------------------------------------------------
    def get_example(self, idx):
        """Parse one MIS data line.

        Returns ``(edges, labels, command, cond_type, extra_str, node_idx)``:
            edges:     (E, 2) int32 positional undirected edges. For generator
                       files (fwd + rev + self-loops) this is the canonical
                       u < v subset (each edge once, no self-loops); otherwise
                       the raw edge list is kept. Either form yields the same
                       adjacency (every consumer symmetrizes + zeroes the
                       diagonal).
            labels:    (n,)   float32 in {0, 1}
            command:   str
            cond_type: int
            extra_str: str
            node_idx:  (n,) int64 external ids, or None
        Element [2] is the command, matching ``TSPDataStore``'s precompute path
        (``self.get_example(i)[2]``).
        """
        line = self.file_lines[idx].strip()

        # --- split conditioning tail (split on the FIRST ' command ') ---
        if " command " in line:
            graph_part, tail = line.split(" command ", 1)
        else:
            graph_part, tail = line, ""

        command = ""
        cond_type = ConditionType.STANDARD.value
        extra_str = ""
        tail = tail.strip()
        if tail:
            parts = re.split(r"\bCondType\s+", tail, maxsplit=1)
            command = parts[0].strip()
            if len(parts) == 2:
                ct_rest = parts[1].strip()
                m = re.match(r"^(\d+)\s+Extra\s*(.*)", ct_rest, flags=re.DOTALL)
                if m:
                    cond_type = int(m.group(1))
                    extra_str = m.group(2).strip()
                else:
                    try:
                        cond_type = int(ct_rest.split()[0])
                    except (IndexError, ValueError):
                        pass

        # --- split the label vector (' label ' is unambiguous) ---
        if " label " not in graph_part:
            raise ValueError(
                f"MIS line {idx} missing ' label ' separator: {graph_part[:80]!r}"
            )
        left, label_str = graph_part.split(" label ", 1)
        # Labels stay on the split+np.array path: at ~n tokens per line they
        # are a rounding error next to the edge block, and float32 parsing
        # also tolerates "1.0"-style labels from older files. (The edge block
        # goes through _parse_ascii_uints below — see that docstring for the
        # tokenization-cost story.)
        labels = np.array(label_str.split(), dtype=np.float32)
        n = labels.shape[0]

        # --- optional NodeIdx prefix + edge tokens ---
        left = left.strip()
        node_idx = None
        if left.startswith("NodeIdx "):
            num_part = left[len("NodeIdx "):]
            n_prefix = n
        else:
            num_part = left
            n_prefix = 0

        # Vectorised ASCII parse of the whole numeric block (NodeIdx ids +
        # edge endpoints). str.split() materialises one Python str PER TOKEN
        # (~170k on an ER-700-800 line) and dominated the preparse wall time;
        # _parse_ascii_uints allocates nothing per token. Fall back to the
        # legacy tokenizer for content the fast parser rejects (non-ASCII,
        # signs, floats) so non-generator files keep their exact behaviour.
        try:
            vals = _parse_ascii_uints(num_part.encode("ascii"))
        except (ValueError, UnicodeEncodeError):
            vals = np.array(num_part.split(), dtype=np.int64)

        if n_prefix:
            if vals.size < n_prefix:
                raise ValueError(
                    f"MIS line {idx}: NodeIdx prefix shorter than label vector."
                )
            node_idx = vals[:n_prefix].copy()   # own the buffer; vals dies here
            edge_vals = vals[n_prefix:]
        else:
            edge_vals = vals

        if edge_vals.size % 2 != 0:
            raise ValueError(f"MIS line {idx}: edge block has an odd token count.")
        if edge_vals.size:
            edges = edge_vals.reshape(-1, 2)
            # Generator lines (mis_common.write_*) store every undirected edge
            # THREE ways: forward (u < v), mirrored reverse (v > u), and
            # per-node self-loops. All consumers build a symmetric adjacency
            # (adj[u,v] = adj[v,u] = 1, diagonal zeroed afterwards), so the
            # u < v subset carries the identical graph at less than half the
            # rows — on a 40 GB ER-700-800 split that is tens of GB of
            # preparse RAM. Only take the subset when the cheap mirror
            # checksum confirms the fwd+rev layout; otherwise dropping u > v
            # rows could lose edges that appear in one orientation only.
            fwd = edges[:, 0] < edges[:, 1]
            rev = edges[:, 1] < edges[:, 0]
            if fwd.sum() == rev.sum() and edges[fwd].sum() == edges[rev].sum():
                edges = edges[fwd]
            # Edges are POSITIONAL (0..n-1). Fail loudly here if an endpoint is
            # out of range — otherwise `adj[edges[:, 0], edges[:, 1]] = 1`
            # raises IndexError inside a DataLoader worker, which with
            # persistent_workers surfaces as a hang instead of a clean error.
            # A stray external NodeIdx leaking into the edge block is the usual
            # cause. Checked while still int64 so a huge junk id cannot wrap
            # through the int32 cast below.
            if edges.shape[0] > 0 and int(edges.max()) >= n:
                raise ValueError(
                    f"MIS line {idx}: edge endpoint {int(edges.max())} >= node "
                    f"count {n}; edges must be positional 0..n-1 (got a likely "
                    f"external id)."
                )
            # int32 halves storage again; endpoints are < n, far below 2**31.
            edges = edges.astype(np.int32, copy=False)
        else:
            edges = np.zeros((0, 2), dtype=np.int32)

        return edges, labels, command, cond_type, extra_str, node_idx

    # ------------------------------------------------------------------
    # Pre-parsing (variable N → keep lists, not stacked arrays)
    # ------------------------------------------------------------------
    def _preparse_all(self):
        lines = self.file_lines
        n = len(lines)
        print(f"[MISDataStore] Pre-parsing {n} examples from {self.data_file} ...")

        pre_edges, pre_labels, pre_node_idx = [], [], []
        pre_commands, pre_extra_strs = [], []
        pre_cond_types = np.empty(n, dtype=np.int32)

        for i in tqdm(range(n), desc="Pre-parsing MIS", leave=False):
            edges, labels, cmd, ct, extra, nidx = self.get_example(i)
            # Compact per-line storage. edges arrive canonical int32 from
            # get_example; labels are 0/1 so uint8 (4x smaller than float32,
            # consumers already np.asarray(..., float32) per batch); node_idx
            # int32. Together with the u<v edge dedup this keeps the resident
            # preparse at roughly HALF the on-disk text size (measured 0.51x
            # on ER-700-800) instead of ~1.7x (int64 fwd+rev+loops).
            pre_edges.append(edges)
            pre_labels.append(np.asarray(labels, dtype=np.uint8))
            pre_commands.append(cmd)
            pre_cond_types[i] = ct
            pre_extra_strs.append(extra)
            pre_node_idx.append(None if nidx is None else np.asarray(nidx, dtype=np.int32))
            # Free the raw text as we go: otherwise the whole file's strings
            # coexist with the parsed arrays until the end of this loop.
            lines[i] = None

        self.pre_edges = pre_edges
        self.pre_labels = pre_labels
        self.pre_commands = pre_commands
        self.pre_cond_types = pre_cond_types
        self.pre_extra_strs = pre_extra_strs
        self.pre_node_idx = pre_node_idx
        # `pre_points` is consulted by TSPIterableDataset.__len__ / the
        # streaming path as a "pre-parsed" sentinel; point it at the label
        # list so len() works and the not-None check passes.
        self.pre_points = pre_labels

        rss = ""
        try:
            import resource
            peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            rss = f" (peak RSS {peak_gb:.1f} GB)"
        except Exception:
            pass
        print(f"[MISDataStore] Pre-parsed {n} examples (variable sizes); file_lines freed.{rss}")
        self.file_lines = None

    def compute_pre_coord_scales(self, method: str) -> np.ndarray:
        """MIS has no coordinates; costs are set sizes, so the scale is 1."""
        n = len(self.pre_labels) if self.pre_labels is not None else 0
        return np.ones(n, dtype=np.float32)

    # ------------------------------------------------------------------
    # Preparse disk cache (datasets are immutable, so parse each ONCE)
    # ------------------------------------------------------------------
    # On a hit the raw text file is never read at all (TSPDataStore.__init__
    # short-circuits): a ~30-minute 40 GB text parse becomes a seconds-scale
    # binary load. The cache is keyed by the same file-CONTENT hash as the
    # embedding cache, so staged copies of the same split always match and a
    # changed dataset can never match a stale cache.
    #
    # Location: $MIS_PREPARSE_CACHE_DIR when set (the cluster scripts point it
    # at the project FS so it survives jobs), else next to the data file.
    # Failures in either direction are warnings, never fatal — the store just
    # falls back to a normal parse.

    def _preparse_cache_file(self) -> str:
        base_dir = os.environ.get("MIS_PREPARSE_CACHE_DIR") or os.path.dirname(
            os.path.abspath(self.data_file)
        )
        # cache_path's basename IS the content key when a cache_dir was given
        # (computed once in __init__); only keyless ad-hoc stores re-hash.
        key = (
            os.path.basename(self.cache_path)
            if self.cache_path
            else self._get_cache_key()
        )
        return os.path.join(
            base_dir, f"mis_preparse_v{_MIS_PREPARSE_CACHE_VERSION}_{key}.npz"
        )

    def _try_load_preparse_cache(self) -> bool:
        path = self._preparse_cache_file()
        if not os.path.exists(path):
            return False
        try:
            with np.load(path, allow_pickle=False) as z:
                edge_counts = z["edge_counts"]
                edges_flat = z["edges_flat"]
                node_counts = z["node_counts"]
                labels_flat = z["labels_flat"]
                cond_types = z["cond_types"]
                has_ni = z["has_node_idx"]
                node_idx_flat = z["node_idx_flat"]
                commands = _unpack_str_list(z["commands_blob"], z["commands_offsets"])
                extras = _unpack_str_list(z["extras_blob"], z["extras_offsets"])
        except Exception as exc:
            print(
                f"[MISDataStore] WARNING: ignoring unreadable preparse cache "
                f"{path}: {exc!r}"
            )
            try:
                os.remove(path)          # let the fresh parse rewrite it
            except OSError:
                pass
            return False

        n = int(cond_types.shape[0])
        ni_counts = node_counts[has_ni]
        consistent = (
            edge_counts.shape[0] == node_counts.shape[0] == has_ni.shape[0] == n
            and len(commands) == len(extras) == n
            and int(edge_counts.sum()) == edges_flat.shape[0]
            and int(node_counts.sum()) == labels_flat.shape[0]
            and int(ni_counts.sum()) == node_idx_flat.shape[0]
        )
        if not consistent:
            print(
                f"[MISDataStore] WARNING: inconsistent preparse cache {path}; "
                f"re-parsing."
            )
            return False

        # np.split returns VIEWS into the flat buffers: the per-line list API
        # is preserved with one backing allocation per field (also nicer for
        # fork-COW sharing than tens of thousands of separate arrays).
        self.pre_edges = np.split(edges_flat, np.cumsum(edge_counts[:-1])) if n else []
        self.pre_labels = (
            np.split(labels_flat, np.cumsum(node_counts[:-1])) if n else []
        )
        if has_ni.any():
            chunks = np.split(node_idx_flat, np.cumsum(ni_counts[:-1]))
            it = iter(chunks)
            self.pre_node_idx = [next(it) if h else None for h in has_ni]
        else:
            self.pre_node_idx = [None] * n
        self.pre_commands = commands
        self.pre_extra_strs = extras
        self.pre_cond_types = cond_types.astype(np.int32, copy=False)
        self.pre_points = self.pre_labels
        print(f"[MISDataStore] Loaded preparse cache ({n} examples) from {path}")
        return True

    def _save_preparse_cache(self) -> None:
        tmp = None
        try:
            path = self._preparse_cache_file()
            if os.path.exists(path):
                return
            n = len(self.pre_labels)
            edge_counts = np.fromiter(
                (e.shape[0] for e in self.pre_edges), dtype=np.int64, count=n
            )
            node_counts = np.fromiter(
                (l.shape[0] for l in self.pre_labels), dtype=np.int64, count=n
            )
            has_ni = np.fromiter(
                (x is not None for x in self.pre_node_idx), dtype=np.bool_, count=n
            )
            ni_present = [x for x in self.pre_node_idx if x is not None]
            # The loader reconstructs node_idx splits from node_counts, which
            # assumes len(node_idx) == n per line (get_example guarantees it).
            if any(
                x.shape[0] != int(c)
                for x, c in zip(ni_present, node_counts[has_ni])
            ):
                print(
                    "[MISDataStore] WARNING: node_idx/label length mismatch; "
                    "skipping preparse cache save."
                )
                return
            cmd_blob, cmd_off = _pack_str_list(self.pre_commands)
            ex_blob, ex_off = _pack_str_list(self.pre_extra_strs)
            payload = {
                "edge_counts": edge_counts,
                "edges_flat": (
                    np.concatenate(self.pre_edges)
                    if n and int(edge_counts.sum())
                    else np.zeros((0, 2), np.int32)
                ),
                "node_counts": node_counts,
                "labels_flat": (
                    np.concatenate(self.pre_labels) if n else np.zeros(0, np.uint8)
                ),
                "cond_types": np.asarray(self.pre_cond_types, dtype=np.int32),
                "has_node_idx": has_ni,
                "node_idx_flat": (
                    np.concatenate(ni_present)
                    if ni_present
                    else np.zeros(0, np.int32)
                ),
                "commands_blob": cmd_blob,
                "commands_offsets": cmd_off,
                "extras_blob": ex_blob,
                "extras_offsets": ex_off,
            }
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Unique tmp + atomic rename: concurrent writers (DDP ranks, two
            # jobs on the same dataset) can never expose a torn file.
            tmp = f"{path}.tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                np.savez(f, **payload)
            os.replace(tmp, path)
            print(f"[MISDataStore] Saved preparse cache to {path}")
        except Exception as exc:
            print(f"[MISDataStore] WARNING: failed to save preparse cache: {exc!r}")
            if tmp is not None:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
