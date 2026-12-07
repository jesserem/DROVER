"""Coordinate augmentation for TSP training data.

Pure-numpy port of the four `data_augment` levels from
`MaskCO/data/TSPDataloader.py`. All transforms are rigid motions of the 2D
coordinate plane (rotations + reflections), so they preserve pairwise
distances and the optimal tour permutation is invariant — adjacency
matrices and tour indices stay valid without re-indexing.

Levels:
    0: identity
    1: random reflect-x (50%) + random 90 deg rotation (4-way)
    2: random continuous rotation theta in [0, 2pi)
    3: random continuous rotation + random reflect-x (50%)  [default]
    4: same coordinate transform as level 3, PLUS a node-index relabel of the
       nodes the language command does NOT reference (TSP only; the relabel is
       applied to ``node_idx`` by the dataset via :func:`relabel_unmentioned`,
       not to the coordinates here, so ``augment_coords`` treats level 4 as
       level 3).

Accepts (V, 2) for per-instance use and (B, V, 2) for batched lookups.
In the batched form each row gets an independent random draw.
"""

from __future__ import annotations

import os
import re

import numpy as np


def _rotate(points: np.ndarray, theta: np.ndarray) -> np.ndarray:
    cos = np.cos(theta).astype(np.float32)
    sin = np.sin(theta).astype(np.float32)
    if points.ndim == 2:
        rot = np.array([[cos, -sin], [sin, cos]], dtype=np.float32)
        return points.astype(np.float32) @ rot
    # batched: theta has shape (B,)
    rot = np.empty((points.shape[0], 2, 2), dtype=np.float32)
    rot[:, 0, 0] = cos
    rot[:, 0, 1] = -sin
    rot[:, 1, 0] = sin
    rot[:, 1, 1] = cos
    return np.einsum("bvd,bde->bve", points.astype(np.float32), rot)


def _reflect_x(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = points.astype(np.float32, copy=True)
    if out.ndim == 2:
        if bool(mask):
            out[..., 0] = -out[..., 0]
        return out
    flip = mask.astype(bool)
    out[flip, ..., 0] = -out[flip, ..., 0]
    return out


def _rot90_pick(points: np.ndarray, choice: np.ndarray) -> np.ndarray:
    # 0: identity, 1: (x,y)->(-y,x), 2: (x,y)->(-x,-y), 3: (x,y)->(y,-x)
    out = points.astype(np.float32, copy=True)
    if out.ndim == 2:
        c = int(choice)
        x, y = out[..., 0].copy(), out[..., 1].copy()
        if c == 1:
            out[..., 0], out[..., 1] = -y, x
        elif c == 2:
            out[..., 0], out[..., 1] = -x, -y
        elif c == 3:
            out[..., 0], out[..., 1] = y, -x
        return out
    for c in (1, 2, 3):
        sel = choice == c
        if not np.any(sel):
            continue
        x = out[sel, ..., 0].copy()
        y = out[sel, ..., 1].copy()
        if c == 1:
            out[sel, ..., 0], out[sel, ..., 1] = -y, x
        elif c == 2:
            out[sel, ..., 0], out[sel, ..., 1] = -x, -y
        else:
            out[sel, ..., 0], out[sel, ..., 1] = y, -x
    return out


def augment_coords(
    points: np.ndarray,
    level: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply MaskCO `data_augment` level to coords.

    Args:
        points: (V, 2) per-instance or (B, V, 2) batched, any float dtype.
        level: 0..3 (see module docstring).
        rng: numpy Generator for randomness. Per-instance for ndim==2;
            independent draws per batch row for ndim==3.

    Returns:
        Float32 array with the same shape as input.
    """
    if level == 0:
        return points.astype(np.float32, copy=False)

    if points.ndim not in (2, 3):
        raise ValueError(f"augment_coords expects (V,2) or (B,V,2); got {points.shape}")

    batch_shape = () if points.ndim == 2 else (points.shape[0],)

    if level == 1:
        flip_mask = rng.integers(0, 2, size=batch_shape, dtype=np.int8)
        rot_choice = rng.integers(0, 4, size=batch_shape, dtype=np.int8)
        out = _reflect_x(points, flip_mask)
        out = _rot90_pick(out, rot_choice)
        return out.astype(np.float32, copy=False)

    if level == 2:
        theta = rng.uniform(0.0, 2 * np.pi, size=batch_shape).astype(np.float32)
        return _rotate(points, theta)

    if level in (3, 4):
        # Level 4 reuses the level-3 coordinate transform verbatim. Its extra
        # behaviour (relabel the unmentioned nodes) lives in node_idx space and
        # is applied separately by the dataset via ``relabel_unmentioned``, so
        # the geometry — and the RNG draws consumed here — are identical to
        # level 3.
        theta = rng.uniform(0.0, 2 * np.pi, size=batch_shape).astype(np.float32)
        out = _rotate(points, theta)
        flip_mask = rng.integers(0, 2, size=batch_shape, dtype=np.int8)
        return _reflect_x(out, flip_mask)

    raise ValueError(f"Invalid data_augment level: {level}. Expected 0..4.")


# ----------------------------------------------------------------------------
# Level-4 node-index relabelling (TSP)
# ----------------------------------------------------------------------------
# Level 4 keeps the level-3 coordinate transform and, on top of it, randomly
# reassigns the per-node identity labels (``node_idx``) of the nodes that the
# language does NOT mention, leaving every mentioned label exactly where it is.
#
# Why this is well defined: relabel.py decouples the language label space from
# the canonical graph — coords/tour stay canonical and only ``command`` /
# ``Extra`` / ``node_idx`` carry the random labels. So changing the *free*
# labels changes nothing the model can ground against (no command references
# them) while denying it a fixed label->node shortcut for the unmentioned
# nodes. The mentioned labels are pinned, so text->node grounding is preserved
# bit-for-bit.
#
# Each free node is assigned a BRAND-NEW label (not just a permutation of the
# existing free labels). The free nodes are split two ways:
#   * a ``close_fraction`` share (~30% by default) get a label drawn *close to*
#     the mentioned labels. The node-id encoding is a Fourier / sinusoidal map
#     (TSPnet builds it with ``max_id=1000``): numerically close indices share
#     their low-frequency components and differ only in the high-frequency ones,
#     so packing some unmentioned indices next to the mentioned ones forces the
#     model to resolve the fine-frequency structure of the encoding.
#   * the rest get a uniform-random label in ``[range_a, range_b]`` (the CLI
#     ``--node_idx_relabel_a/_b`` range) so the model also sees unmentioned ids
#     scattered across the full label vocabulary.
# All new labels stay unique, never equal a mentioned value, and stay within
# ``[0, max_id)``.
#
# The CLI knobs (range + fraction) reach the dataloader workers — which may be
# spawned, so module globals would NOT propagate — via environment variables set
# by train.py (same pattern as PYTORCH_MULTIPROCESSING_SHARING_STRATEGY). Tests
# pass them explicitly instead.

# "close" draw window softness, encoding id ceiling, default uniform range, and
# default fraction placed close. Tunable here without touching the backends.
_DEFAULT_RELABEL_SPREAD = 5
_DEFAULT_MAX_ID = 1000  # must match TSPnet build_node_id_encoding(max_id=...)
_DEFAULT_RANGE_A = 1
_DEFAULT_RANGE_B = 999
_DEFAULT_CLOSE_FRACTION = 0.3

_ENV_RANGE_A = "TSP_RELABEL_A"
_ENV_RANGE_B = "TSP_RELABEL_B"
_ENV_CLOSE_FRACTION = "TSP_RELABEL_CLOSE_FRAC"

_INT_RE = re.compile(r"\d+")


def _resolve_relabel_config(range_a, range_b, close_fraction):
    """Fill any unset level-4 relabel parameter from the environment (set by
    train.py from argparse), else the module defaults. Lets the dataset backends
    call the relabel helpers with no extra arguments while staying CLI-driven and
    spawn-safe; tests pass explicit values and never touch the environment."""
    if range_a is None:
        range_a = int(os.environ.get(_ENV_RANGE_A, _DEFAULT_RANGE_A))
    if range_b is None:
        range_b = int(os.environ.get(_ENV_RANGE_B, _DEFAULT_RANGE_B))
    if close_fraction is None:
        close_fraction = float(
            os.environ.get(_ENV_CLOSE_FRACTION, _DEFAULT_CLOSE_FRACTION)
        )
    return int(range_a), int(range_b), float(close_fraction)


def _int_tokens(*texts) -> set:
    """Every non-negative integer appearing in ``texts`` (command / Extra)."""
    vals: set = set()
    for s in texts:
        if not s:
            continue
        for m in _INT_RE.finditer(str(s)):
            vals.add(int(m.group(0)))
    return vals


def mentioned_label_values(command, extra_str, *, relabeled: bool) -> set:
    """Label values that level-4 relabelling must keep fixed.

    A node is "mentioned" if any integer in the command or the Extra field
    refers to it. relabel.py rewrites BOTH command and Extra into label space,
    so for relabelled data the integer tokens already ARE label values and we
    match them raw. For non-relabelled data the tokens are 1-indexed canonical
    node ids while the synthesised identity labels are 0-indexed, so we shift
    by one.

    Parsing every integer token (rather than only the structured node lists
    that ``relabel.py`` knows about) is deliberately conservative: pinning a
    value that is actually a non-node parameter merely skips an optional
    relabel — it can never reassign a value the language really references.
    """
    ints = _int_tokens(command, extra_str)
    if relabeled:
        return ints
    return {v - 1 for v in ints}


def _sample_close_labels(anchors, k, forbidden, rng, spread, max_id):
    """Draw ``k`` DISTINCT integer labels in ``[0, max_id)`` that avoid every
    value in ``forbidden`` and cluster near ``anchors``.

    The candidate window grows until it can hold ``k`` usable integers (or
    spans the whole valid range); the *closeness* itself comes from a soft
    weight ``exp(-d / spread)`` on each candidate's distance ``d`` to its
    nearest anchor, so labels near a mentioned id are far more likely than
    distant ones while the window only guarantees feasibility. Returns an
    int64 array of length ``k``, or ``None`` if the valid range cannot supply
    ``k`` distinct labels (caller falls back).
    """
    anchors = np.unique(np.asarray(anchors, dtype=np.int64))
    forbidden_arr = (np.fromiter(forbidden, dtype=np.int64)
                     if forbidden else np.empty(0, dtype=np.int64))
    lo_a, hi_a = int(anchors.min()), int(anchors.max())

    half = max(int(spread) * 4, k)
    while True:
        lo = max(0, lo_a - half)
        hi = min(int(max_id) - 1, hi_a + half)
        pool = np.arange(lo, hi + 1, dtype=np.int64)
        if forbidden_arr.size:
            pool = pool[~np.isin(pool, forbidden_arr)]
        if pool.size >= k or (lo == 0 and hi == int(max_id) - 1):
            break
        half *= 2

    if pool.size < k:
        return None

    dist = np.min(np.abs(pool[:, None] - anchors[None, :]), axis=1)
    weights = np.exp(-dist.astype(np.float64) / max(float(spread), 1.0))
    weights /= weights.sum()
    return rng.choice(pool, size=k, replace=False, p=weights).astype(np.int64)


def _sample_uniform_labels(lo, hi, k, forbidden, rng, max_id):
    """Draw ``k`` DISTINCT integer labels uniformly from ``[lo, hi]`` excluding
    every value in ``forbidden``. If that interval can't supply ``k`` usable
    labels (range too small for this problem size), widen to the full valid
    ``[0, max_id)`` so the result is still unique. Returns an int64 array of
    length ``k``, or ``None`` only when even the full range is too small
    (``n_nodes`` approaching ``max_id`` — degenerate)."""
    forbidden_arr = (np.fromiter(forbidden, dtype=np.int64)
                     if forbidden else np.empty(0, dtype=np.int64))
    lo = max(0, int(lo))
    hi = min(int(max_id) - 1, int(hi))
    pool = np.arange(lo, hi + 1, dtype=np.int64) if lo <= hi else np.empty(0, np.int64)
    if forbidden_arr.size:
        pool = pool[~np.isin(pool, forbidden_arr)]
    if pool.size < k:
        pool = np.arange(0, int(max_id), dtype=np.int64)
        if forbidden_arr.size:
            pool = pool[~np.isin(pool, forbidden_arr)]
    if pool.size < k:
        return None
    return rng.choice(pool, size=k, replace=False).astype(np.int64)


def relabel_unmentioned(node_idx, n_nodes, command, extra_str, rng,
                        *, range_a=None, range_b=None, close_fraction=None,
                        spread=_DEFAULT_RELABEL_SPREAD,
                        max_id=_DEFAULT_MAX_ID):
    """data_augment level 4: assign BRAND-NEW node-index labels to the nodes the
    language does NOT mention, while leaving every mentioned label exactly where
    it is. The unmentioned nodes are split: a ``close_fraction`` share get a
    label drawn CLOSE to a mentioned label (to exercise the Fourier node-id
    encoding's fine-frequency structure); the rest get a uniform-random label in
    ``[range_a, range_b]``.

    Args:
        node_idx: per-node label array (relabel.py ``NodeIdx`` prefix) of shape
            ``(n_nodes,)``, or ``None`` for non-relabelled data — in which case
            the canonical ``0..n_nodes-1`` identity is synthesised (identical to
            the network's ``node_idx=None`` fallback, so mentioned/identity
            nodes are unchanged and only free nodes move).
        n_nodes: number of nodes ``V`` (used to synthesise identity when
            ``node_idx is None``).
        command, extra_str: the language strings; their integer tokens pin the
            mentioned labels (see :func:`mentioned_label_values`).
        rng: ``numpy.random.Generator``.
        range_a, range_b: inclusive uniform range for the unmentioned nodes NOT
            placed close to a mentioned label. ``None`` => resolve from the
            environment / module defaults (see :func:`_resolve_relabel_config`).
        close_fraction: probability each unmentioned node is placed close to a
            mentioned label instead of in ``[range_a, range_b]``. ``None`` =>
            resolved like the range.
        spread: closeness softness of the "close" labels. See
            :func:`_sample_close_labels`.
        max_id: exclusive upper bound for any label (the node-id encoding's id
            ceiling). All new labels stay within ``[0, max_id)``.

    All new free labels are unique and never equal a mentioned value. When there
    is no mentioned label to cluster around (uncond / STANDARD samples) every
    free node is treated as "far" (uniform ``[range_a, range_b]``). Returns a
    fresh ``(n_nodes,)`` int64 array (never mutates ``node_idx``).
    """
    range_a, range_b, close_fraction = _resolve_relabel_config(
        range_a, range_b, close_fraction
    )

    relabeled = node_idx is not None
    if relabeled:
        labels = np.asarray(node_idx, dtype=np.int64).copy()
    else:
        # Synthesised 0-based identity for non-relabelled data. This is a
        # TRAIN-ONLY internal labelling (augmentation runs only when _aug_rng is
        # set, i.e. never on val/test, and non-relabelled files carry
        # node_idx=None at eval). It must NOT be forwarded to eval_cond, which
        # expects relabel.py's 1-based NodeIdx labels.
        labels = np.arange(int(n_nodes), dtype=np.int64)

    fixed = mentioned_label_values(command, extra_str, relabeled=relabeled)
    if fixed:
        keep = np.isin(labels, np.fromiter(fixed, dtype=np.int64))
        free = np.flatnonzero(~keep)
        anchors = labels[keep]
    else:
        free = np.arange(labels.shape[0], dtype=np.int64)
        anchors = np.empty(0, dtype=np.int64)

    if free.size == 0:
        return labels

    # Split free nodes into "close" (cluster near a mentioned label) and "far"
    # (uniform in [range_a, range_b]). With no anchor, everything is "far".
    if anchors.size:
        is_close = rng.random(free.size) < close_fraction
    else:
        is_close = np.zeros(free.size, dtype=bool)
    close_pos = free[is_close]
    far_pos = free[~is_close]

    # Draw both groups into a copy, sharing a running ``forbidden`` set so the
    # final labelling (mentioned + close + far) is globally unique. Commit only
    # if both draws succeed; otherwise fall back to a safe within-set shuffle.
    forbidden = {int(v) for v in fixed}
    new_labels = labels.copy()
    ok = True

    if close_pos.size:
        new_close = _sample_close_labels(
            anchors, int(close_pos.size), forbidden, rng, spread, max_id,
        )
        if new_close is None:
            ok = False
        else:
            new_labels[close_pos] = new_close
            forbidden.update(int(v) for v in new_close)

    if ok and far_pos.size:
        new_far = _sample_uniform_labels(
            range_a, range_b, int(far_pos.size), forbidden, rng, max_id,
        )
        if new_far is None:
            ok = False
        else:
            new_labels[far_pos] = new_far

    if ok:
        return new_labels

    # Degenerate (V approaching max_id): keep mentioned labels pinned and just
    # shuffle the original free labels among themselves — still unique.
    if free.size > 1:
        labels[free] = rng.permutation(labels[free])
    return labels


def relabel_unmentioned_list(node_idx_list, commands, extra_strs, n_nodes, rng,
                             *, range_a=None, range_b=None, close_fraction=None,
                             spread=_DEFAULT_RELABEL_SPREAD,
                             max_id=_DEFAULT_MAX_ID):
    """Per-sample :func:`relabel_unmentioned` for the batched backends.

    ``node_idx_list`` is a length-B sequence of per-node label arrays (any
    entry may be ``None``); ``commands`` / ``extra_strs`` are the aligned
    length-B language sequences. Returns a NEW list of ``(n_nodes,)`` int64
    arrays, drawing from ``rng`` in row order so the result is deterministic.
    The range / fraction config is resolved once and shared across rows.
    """
    range_a, range_b, close_fraction = _resolve_relabel_config(
        range_a, range_b, close_fraction
    )
    return [
        relabel_unmentioned(ni, n_nodes, cmd, ex, rng,
                            range_a=range_a, range_b=range_b,
                            close_fraction=close_fraction,
                            spread=spread, max_id=max_id)
        for ni, cmd, ex in zip(node_idx_list, commands, extra_strs)
    ]


def normalize_coords(
    points: np.ndarray,
    method: str = "none",
) -> np.ndarray:
    """MaskCO `normalize()` port: center then scale by mean L2 norm.

    Applied uniformly at train and eval (no randomness), so safe to call on
    val/test batches. The MaskCO reference is at
    `MaskCO/data/TSPDataloader.py:240-254`.

    Args:
        points: (V, 2) or (B, V, 2) coords.
        method: 'none' (identity), 'mean' (subtract per-instance mean),
            or 'median' (subtract per-instance per-coord median).

    Returns:
        Float32 array, same shape.
    """
    if method == "none":
        return points.astype(np.float32, copy=False)

    if points.ndim not in (2, 3):
        raise ValueError(
            f"normalize_coords expects (V,2) or (B,V,2); got {points.shape}"
        )

    out = points.astype(np.float32, copy=False)

    if method == "mean":
        center = out.mean(axis=-2, keepdims=True)
    elif method == "median":
        center = np.median(out, axis=-2, keepdims=True)
    else:
        raise ValueError(f"Invalid normalize method: {method!r}")

    out = out - center
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    scale = norms.mean(axis=-2, keepdims=True)
    scale = np.where(scale > 0, scale, np.float32(1.0))
    return (out / scale).astype(np.float32, copy=False)


def coord_scale_factors(
    points: np.ndarray,
    method: str = "none",
) -> np.ndarray:
    """Return the per-instance scale used by `normalize_coords`.

    `normalize_coords` divides centered coords by `scale = mean(||p_i - c||)`.
    Pairwise distances scale linearly, so the unnormalized cost recovers as
    `original_cost = scale * normalized_cost`. Rotation/reflection augmentation
    preserves these norms, so the scale is invariant under `augment_coords` and
    can be computed once from the raw `pre_points`.

    Accepts `(V, 2|3+)` or `(B, V, 2|3+)`; only the first 2 channels are used
    so the CVRP `(coords_x, coords_y, demand)` layout works unchanged.

    Returns a float32 array of shape `()` for a single instance, `(B,)` for a
    batch. For `method == "none"` returns ones (no-op).
    """
    if points.ndim not in (2, 3):
        raise ValueError(
            f"coord_scale_factors expects (V,*) or (B,V,*); got {points.shape}"
        )

    batch_shape = () if points.ndim == 2 else (points.shape[0],)

    if method == "none":
        if not batch_shape:
            return np.float32(1.0)
        return np.ones(batch_shape, dtype=np.float32)

    coords = points[..., :2].astype(np.float32, copy=False)
    if method == "mean":
        center = coords.mean(axis=-2, keepdims=True)
    elif method == "median":
        center = np.median(coords, axis=-2, keepdims=True)
    else:
        raise ValueError(f"Invalid normalize method: {method!r}")

    centered = coords - center
    norms = np.linalg.norm(centered, axis=-1)
    scale = norms.mean(axis=-1)
    scale = np.where(scale > 0, scale, np.float32(1.0)).astype(np.float32)
    return scale
