"""
CVRP data primitives: parser + helpers shared by every CVRP DataModule backend.

Mirrors the role of `tsp_data_language.py` for CVRP. The only things that
differ from TSP are the parser (new file format with depots/points/demands/
capacity), the feature shape (V x 3 instead of V x 2), and the route shape
(variable-length, depot-padded). The chunk safetensors caching, conditional
index mapping, and embedding precomputation logic are all inherited from
`TSPDataStore` unchanged — so existing `precompute_embeddings_*.py` scripts
work without modification.

File format (per line):
    Conditional:
        depots <2 floats> points <2*N floats> demands <N ints>
        capacity <int|float> output <variable-length route>
        command <text> CondType <id> Extra <extra>
    Unconditional (CondType == STANDARD == 1):
        ... output <route> command CondType 1 Extra[.]

Route values use 0 = depot and 1..N = customers (1-indexed in the file).
Routes always start and end with 0 and may contain multiple 0s (one per
trip). The number of trips varies row-by-row, so routes have variable
length. We depot-pad every route to a fixed `max_route_len` per dataset:

    [0, a, b, 0, c, d, e, 0, 0, 0]   # 3 trailing zero pads

Padding-induced (0,0) self-loops in the adjacency are cleared by zeroing
the diagonal (the network masks the diagonal anyway in `feature2logit`).
This matches MaskCO/data/CVRPDataloader.py, which assumes rectangular
opt_routes by construction (its generator pre-pads each route to a fixed
number of depot visits).
"""

from __future__ import annotations

import re

import numpy as np
import torch
from tqdm import tqdm

from drover.data.tsp_data import TSPDataStore
from drover.data.tsp_data_optimized import _stack_node_idx
from drover.conditions.condition_type import ConditionType
from drover.utils.instance_name import split_instance_name


# ============================================================================
# Parser
# ============================================================================

class CVRPDataStore(TSPDataStore):
    """
    CVRP analogue of TSPDataStore.

    Pre-parsed contract (compatible with the streaming iterables in
    tsp_data_optimized / tsp_data_memmap / tsp_data_sharded_memmap*):

      pre_points : (N, V, 3)  float32  — [coords_x, coords_y, demand_norm]
                                          row 0 of axis 1 is the depot
                                          (demand=0); rows 1..V-1 are
                                          customers.
      pre_tours  : (N, max_L) int64    — depot-padded routes; values are
                                          direct indices into pre_points
                                          (0 = depot, 1..V-1 = customers).
      Files that MIX instance sizes (benchmark sets such as CVRPLIB) keep
      per-line arrays instead, like TSPDataStore: pre_points is a list of
      (V_i, 3) arrays and pre_tours a list of UNPADDED int64 routes; the
      streaming collate depot-pads each batch to its own max length.
      Batches must then be size-homogeneous (eval_batch_size=1, the
      default, always is).
      pre_route_lens : (N,)   int32    — true (unpadded) route length per
                                          row. Useful for diagnostics; the
                                          collate doesn't need it.

    The empty-string ("uncond") embedding cache and per-line conditional
    cache (chunk_*.safetensors / pooled.bin / etc.) are written and read
    by the same code paths as TSPDataStore.
    """

    # ------------------------------------------------------------------
    # Line parser
    # ------------------------------------------------------------------

    def get_example(self, idx):
        """
        Parse one CVRP line. Returns:
            (features (V, 3) float64,
             route   (L_i,)  int64,
             command  str,
             cond_type int,
             extra_str str)
        """
        line = self.file_lines[idx].strip()

        # --- optional trailing instance tag (" NAME <stem>") ---
        # Lines generated from CVRPLIB instances (data_generation_cvrp/
        # cvrplib_source.py) end with " NAME <stem>". Removed before anything
        # else is parsed so the Extra payload never sees the digits inside a
        # stem such as "X-n101-k25". Read the stem with get_instance_name /
        # pre_instance_names (both inherited from TSPDataStore).
        line, _instance_name = split_instance_name(line)

        # --- optional NodeIdx prefix (relabel.py) ---
        # Relabelled CVRP lines: "NodeIdx m1 ... mN depots <...> points ...".
        # m_j is the random label of canonical customer j (1-based); the
        # depot is never relabelled. Graph stays canonical; only the parsed
        # command/Extra are in label space. Non-relabelled lines are
        # unaffected (they still start with "depots ").
        node_idx = None
        if line.startswith("NodeIdx "):
            label_str, line = line[len("NodeIdx "):].split(" depots ", 1)
            node_idx = np.asarray(label_str.split(), dtype=np.int64)
            line = "depots " + line

        # --- depots (1 depot in this format: 2 floats after 'depots') ---
        if not line.startswith("depots "):
            raise ValueError(
                f"Expected line to start with 'depots '; got '{line[:40]}...' "
                f"at idx={idx}"
            )
        rest = line[len("depots "):]

        depot_str, rest = rest.split(" points ", 1)
        depot_vals = depot_str.split()
        if len(depot_vals) % 2 != 0:
            raise ValueError(f"depots block has odd float count at idx={idx}")
        depot_coords = np.asarray(
            [[float(depot_vals[i]), float(depot_vals[i + 1])]
             for i in range(0, len(depot_vals), 2)],
            dtype=np.float64,
        )  # (D, 2) — D=1 in cvrp50_*

        # --- points ---
        pts_str, rest = rest.split(" demands ", 1)
        pts_vals = pts_str.split()
        if len(pts_vals) % 2 != 0:
            raise ValueError(f"points block has odd float count at idx={idx}")
        cust_coords = np.asarray(
            [[float(pts_vals[i]), float(pts_vals[i + 1])]
             for i in range(0, len(pts_vals), 2)],
            dtype=np.float64,
        )  # (N, 2)

        # --- demands ---
        dem_str, rest = rest.split(" capacity ", 1)
        demands = np.asarray(
            [int(round(float(t))) for t in dem_str.split() if t],
            dtype=np.float64,
        )
        if demands.shape[0] != cust_coords.shape[0]:
            raise ValueError(
                f"demands ({demands.shape[0]}) != n_customers "
                f"({cust_coords.shape[0]}) at idx={idx}"
            )

        # --- capacity ---
        cap_str, rest = rest.split(" output ", 1)
        capacity = float(cap_str.strip().split()[0])

        # --- route (variable length) ---
        if " command " in rest:
            tour_str, rest = rest.split(" command ", 1)
        else:
            tour_str, rest = rest, ""
        # Strip -1 tokens: upstream ML4CO files trail routes with "-1 -1" as
        # a fixed-width pad. Left in, numpy fancy-indexing would wrap -1 → V-1
        # in build_cvrp_adjacency_batch and inject a fake depot ↔ node-(V-1)
        # edge into the GT adjacency.
        route = np.asarray(
            [int(t) for t in tour_str.split() if t and t != "-1"],
            dtype=np.int64,
        )

        # --- features: stack [depot, customers], append normalised demand ---
        coords = np.concatenate([depot_coords, cust_coords], axis=0)  # (V, 2)
        demand_norm = np.concatenate(
            [np.zeros(depot_coords.shape[0], dtype=np.float64),
             demands / max(capacity, 1.0)],
            axis=0,
        )  # (V,)
        features = np.concatenate(
            [coords, demand_norm[:, None]], axis=-1
        ).astype(np.float64)  # (V, 3)

        # --- command + CondType + Extra (identical logic to TSP parser) ---
        command = ""
        cond_type = ConditionType.STANDARD.value
        extra_str = ""
        rest = rest.strip()
        if rest:
            parts = re.split(r"\bCondType\s+", rest, maxsplit=1)
            if len(parts) == 2:
                command = parts[0].strip()
                ct_rest = parts[1].strip()
            else:
                command = rest
                ct_rest = ""
            if ct_rest:
                m = re.match(r"^(\d+)\s+Extra\s*(.*)", ct_rest)
                if m:
                    cond_type = int(m.group(1))
                    extra_str = m.group(2).strip().rstrip(".")
                else:
                    try:
                        cond_type = int(ct_rest.split()[0])
                    except ValueError:
                        pass
        else:
            print(f"[CVRPDataStore] Warning: no command/CondType in line {idx}")

        return features, route, command, cond_type, extra_str, node_idx

    # ------------------------------------------------------------------
    # Pre-parse: variable-length routes get depot-padded to a uniform max_L
    # ------------------------------------------------------------------

    def _preparse_all(self):
        n = len(self.file_lines)
        print(f"[CVRPDataStore] Pre-parsing {n} CVRP examples from {self.data_file} ...")

        feats_list, routes_list, commands, extras = [], [], [], []
        node_idx_list = []
        instance_names = []
        cond_types = np.empty(n, dtype=np.int32)
        route_lens = np.empty(n, dtype=np.int32)

        max_L = 0
        V = None
        variable_v = False  # set when the file mixes instance sizes
        for i in tqdm(range(n), desc="Pre-parsing CVRP", leave=False):
            f, r, cmd, ct, ex, ni = self.get_example(i)
            instance_names.append(split_instance_name(self.file_lines[i])[1])
            feats_list.append(f.astype(np.float32))
            routes_list.append(r)
            commands.append(cmd)
            cond_types[i] = ct
            extras.append(ex)
            node_idx_list.append(
                None if ni is None else ni.astype(np.int64)
            )
            route_lens[i] = r.shape[0]
            max_L = max(max_L, r.shape[0])
            if V is None:
                V = f.shape[0]
            elif V != f.shape[0]:
                variable_v = True

        if not variable_v:
            # Fixed size (the common case): contiguous arrays -- unchanged.
            # Stack features (fixed shape across the dataset).
            try:
                self.pre_points = np.stack(feats_list)  # (N, V, 3)
            except ValueError as e:
                raise ValueError(
                    f"Could not stack CVRP features into (N, V, 3); the dataset "
                    f"appears to mix problem sizes. {e}"
                )

            # Depot-pad routes to (N, max_L). Pad value 0 = depot — induces
            # (0,0) self-loops in adjacency that the diagonal-zero step kills.
            padded = np.zeros((n, max_L), dtype=np.int64)
            for i, r in enumerate(routes_list):
                padded[i, : r.shape[0]] = r
                # Trailing entries already 0 (depot).
            self.pre_tours = padded
            first_route = padded[0]
            shape_msg = (f"pre_points {self.pre_points.shape}, "
                         f"pre_tours {self.pre_tours.shape} (max_route_len={max_L}, "
                         f"V={V})")
        else:
            # Mixed instance sizes (benchmark files such as CVRPLIB): keep the
            # per-line arrays, like TSPDataStore. Routes stay UNPADDED; the
            # streaming collate depot-pads each batch to its own max length,
            # so batches must be size-homogeneous (eval_batch_size=1 is).
            self.pre_points = feats_list
            self.pre_tours = [r.astype(np.int64, copy=False) for r in routes_list]
            first_route = self.pre_tours[0]
            sizes = sorted({f.shape[0] for f in feats_list})
            shape_msg = (f"{n} examples with VARIABLE sizes (V from {sizes[0]} to "
                         f"{sizes[-1]}, {len(sizes)} distinct; max_route_len={max_L}); "
                         f"batches must be size-homogeneous")
        self.pre_max_route_len = int(max_L)

        self.pre_commands = commands
        self.pre_cond_types = cond_types
        self.pre_extra_strs = extras
        self.pre_route_lens = route_lens
        # None per entry when the dataset has no NodeIdx (backward compatible).
        self.pre_node_idx = node_idx_list
        # CVRPLIB stem per line (" NAME <stem>" tag); None for ordinary lines.
        self.pre_instance_names = instance_names
        # Bookkeeping: number of depot visits in the first padded row.
        # Mirrors MaskCO/data/CVRPDataloader.py:28 — varies row-to-row in
        # our dataset, so this is informational only (not used as an
        # invariant). Equals (padding_len + true_depot_visits_in_row_0).
        self.pre_num_depots = int(np.equal(first_route, 0).sum())

        print(f"[CVRPDataStore] Pre-parsed into {shape_msg}; file_lines freed.")

        self.file_lines = None


# ============================================================================
# Adjacency
# ============================================================================

def build_cvrp_adjacency_batch(routes_np: np.ndarray, V: int) -> torch.Tensor:
    """
    Vectorised CVRP adjacency from depot-padded routes.

    Args:
        routes_np: (B, max_L) int64 — depot-padded.
        V: number of nodes including depot (depot pos 0).

    Returns:
        adjs : (B, V, V) float32 symmetric, diagonal forced to 0 to clear
        the (0,0) self-loops introduced by depot padding.
    """
    if routes_np.ndim != 2:
        raise ValueError(f"routes_np must be (B, L); got shape {routes_np.shape}")
    B, L = routes_np.shape
    if L < 2:
        return torch.zeros((B, V, V), dtype=torch.float32)

    # Defense in depth against "-1" pad sentinels (ML4CO fixed-width route
    # padding): the parser strips them, but any route that still carries one
    # would wrap to index V-1 in the advanced-index scatter below and inject a
    # phantom depot <-> node-(V-1) edge. Remap negatives to 0 = depot padding.
    if (routes_np < 0).any():
        routes_np = np.where(routes_np < 0, 0, routes_np)

    # Scatter in torch, not numpy: torch's advanced-index assignment into the
    # (B, V, V) buffer is ~10x faster than numpy's fancy-index assignment
    # (numpy's 3-D scatter into a multi-MB array is cache-unfriendly). Output
    # is bit-identical (idempotent 0/1 writes).
    adjs = torch.zeros(B, V, V)
    src = torch.from_numpy(np.ascontiguousarray(routes_np[:, :-1]))
    dst = torch.from_numpy(np.ascontiguousarray(routes_np[:, 1:]))
    bidx = torch.arange(B).unsqueeze(1).expand_as(src)
    adjs[bidx, src, dst] = 1.0
    adjs[bidx, dst, src] = 1.0

    # Kill all self-loops; (0,0) padding edges are the main offender, but
    # any other padding scheme would be cleaned by the same op.
    adjs.diagonal(dim1=1, dim2=2).zero_()
    return adjs


# ============================================================================
# Augmentation / normalisation that respect the demand column
# ============================================================================

def _rotate_xy(coords: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """coords: (V, 2) or (B, V, 2). theta: scalar or (B,)."""
    cos = np.cos(theta).astype(np.float32)
    sin = np.sin(theta).astype(np.float32)
    if coords.ndim == 2:
        rot = np.array([[cos, -sin], [sin, cos]], dtype=np.float32)
        return coords.astype(np.float32) @ rot
    rot = np.empty((coords.shape[0], 2, 2), dtype=np.float32)
    rot[:, 0, 0] = cos
    rot[:, 0, 1] = -sin
    rot[:, 1, 0] = sin
    rot[:, 1, 1] = cos
    # matmul (not einsum): batched matmul is bit-identical to the per-item
    # ``coords @ rot`` above, so the batched augmentation path can be byte-for-byte
    # equal to the per-sample path (verified in tests). einsum differs by ~1 ulp.
    return np.matmul(coords.astype(np.float32), rot)


def _reflect_x_xy(coords: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = coords.astype(np.float32, copy=True)
    if out.ndim == 2:
        if bool(mask):
            out[..., 0] = -out[..., 0]
        return out
    flip = mask.astype(bool)
    out[flip, ..., 0] = -out[flip, ..., 0]
    return out


def _rot90_pick_xy(coords: np.ndarray, choice: np.ndarray) -> np.ndarray:
    out = coords.astype(np.float32, copy=True)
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


def draw_augment_params(level: int, batch_shape, rng: np.random.Generator) -> dict:
    """Draw the random augmentation parameters for ``level`` from ``rng``, in the
    EXACT order ``augment_cvrp_features`` consumes them. Split out so the batched
    cache path can draw per-sample params (``batch_shape=()``) and then apply them
    to a whole stacked batch — producing byte-identical results to the per-sample
    path. ``batch_shape`` is ``()`` for one sample or ``(B,)`` for a batch."""
    if level == 0:
        return {}
    if level == 1:
        flip = rng.integers(0, 2, size=batch_shape, dtype=np.int8)
        rot = rng.integers(0, 4, size=batch_shape, dtype=np.int8)
        return {"flip": flip, "rot": rot}
    if level == 2:
        return {"theta": rng.uniform(0.0, 2 * np.pi, size=batch_shape).astype(np.float32)}
    if level == 3:
        theta = rng.uniform(0.0, 2 * np.pi, size=batch_shape).astype(np.float32)
        flip = rng.integers(0, 2, size=batch_shape, dtype=np.int8)
        return {"theta": theta, "flip": flip}
    raise ValueError(f"Invalid data_augment level: {level}. Expected 0..3.")


def apply_augment(features: np.ndarray, level: int, params: dict) -> np.ndarray:
    """Apply the geometric augmentation described by ``params`` (from
    :func:`draw_augment_params`) to ``features`` ((V,3) or (B,V,3); last column is
    demand and is left untouched). Pure function of (features, params) — no RNG —
    so the per-sample and batched paths share it bit-for-bit."""
    if level == 0:
        return features.astype(np.float32, copy=False)
    if features.ndim not in (2, 3):
        raise ValueError(
            f"apply_augment expects (V,3) or (B,V,3); got {features.shape}")
    if features.shape[-1] != 3:
        raise ValueError(
            f"apply_augment expects feature dim 3 (xy + demand); "
            f"got last-dim={features.shape[-1]}")

    coords = features[..., :2]
    demand = features[..., 2:3]
    if level == 1:
        coords = _reflect_x_xy(coords, params["flip"])
        coords = _rot90_pick_xy(coords, params["rot"])
    elif level == 2:
        coords = _rotate_xy(coords, params["theta"])
    elif level == 3:
        coords = _rotate_xy(coords, params["theta"])
        coords = _reflect_x_xy(coords, params["flip"])
    else:
        raise ValueError(f"Invalid data_augment level: {level}. Expected 0..3.")

    return np.concatenate(
        [coords.astype(np.float32, copy=False),
         demand.astype(np.float32, copy=False)],
        axis=-1,
    )


def augment_cvrp_features(
    features: np.ndarray,
    level: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """MaskCO-style coord augmentation, leaving the demand column untouched.
    Thin wrapper: draw params then apply (single source of truth shared with the
    batched cache path).

    Args:
        features: (V, 3) or (B, V, 3) — last column is demand.
        level: 0..3 (see coord_augment.augment_coords).
        rng: numpy Generator.

    Returns:
        float32 array, same shape as input.
    """
    if level == 0:
        return features.astype(np.float32, copy=False)
    batch_shape = () if features.ndim == 2 else (features.shape[0],)
    return apply_augment(features, level, draw_augment_params(level, batch_shape, rng))


def normalize_cvrp_features(
    features: np.ndarray,
    method: str = "none",
) -> np.ndarray:
    """
    Centering + scale-by-mean-L2-norm on the coord part only. Demand is
    unchanged. Mirrors `coord_augment.normalize_coords` for TSP.
    """
    if method == "none":
        return features.astype(np.float32, copy=False)
    if features.ndim not in (2, 3):
        raise ValueError(
            f"normalize_cvrp_features expects (V,3) or (B,V,3); got {features.shape}"
        )

    out = features.astype(np.float32, copy=False)
    coords = out[..., :2]
    demand = out[..., 2:3]

    if method == "mean":
        center = coords.mean(axis=-2, keepdims=True)
    elif method == "median":
        center = np.median(coords, axis=-2, keepdims=True)
    else:
        raise ValueError(f"Invalid normalize method: {method!r}")
    coords = coords - center

    norms = np.linalg.norm(coords, axis=-1, keepdims=True)
    scale = norms.mean(axis=-2, keepdims=True)
    scale = np.where(scale > 0, scale, np.float32(1.0))
    coords = (coords / scale).astype(np.float32, copy=False)

    return np.concatenate(
        [coords, demand.astype(np.float32, copy=False)], axis=-1
    )


# ============================================================================
# Sample-build mixin: replaces TSP coord ops with CVRP-aware ones
# ============================================================================
# Add at top — re is already imported in your file
_INT_RE = re.compile(r"\d+")


def extract_referenced_customers(command, extra, V):
    refs = set()
    for s in (command or "", extra or ""):
        for m in _INT_RE.finditer(s):
            n = int(m.group(0))
            if 1 <= n <= V - 1:
                refs.add(n)
    return refs


def draw_customer_perm(V, fixed_indices, rng):
    """Return the customer permutation as a full (V,) index array (depot fixed at
    0). Identity when <=1 customer is free to move — and in that case NO draw is
    taken from ``rng`` (matches the original early-return), so the rng stream is
    preserved exactly for whatever is drawn next."""
    free = np.array([i for i in range(1, V) if i not in fixed_indices], dtype=np.int64)
    full_perm = np.arange(V, dtype=np.int64)
    if free.size > 1:
        full_perm[free] = rng.permutation(free)
    return full_perm


def permute_cvrp_customers(features, route, fixed_indices, rng):
    V = features.shape[0]
    full_perm = draw_customer_perm(V, fixed_indices, rng)
    if full_perm[1:].size and np.array_equal(full_perm, np.arange(V, dtype=np.int64)):
        return features, route   # nothing moved (preserves identity early-return)
    features_perm = features[full_perm]
    inv_perm = np.empty(V, dtype=np.int64)
    inv_perm[full_perm] = np.arange(V, dtype=np.int64)
    route_remapped = inv_perm[route].astype(route.dtype, copy=False)
    return features_perm, route_remapped


class CvrpStreamSampleMixin:
    """
    Mixin for any IterableDataset whose `_build_sample(global_idx, pooled,
    tokens, mask, is_dropped)` builds the per-sample tuple using
    `base.pre_points` / `base.pre_tours`. Drop this in front of the TSP
    base class to make it CVRP-aware:

        class CvrpChunkStreamDataset(CvrpStreamSampleMixin, TSPChunkStreamDataset): ...

    The only change vs. the parent's `_build_sample` is that augmentation
    and normalisation use the CVRP variants, which respect the demand
    column (last channel) and skip rotating/reflecting it.
    """

    def _build_sample(self, global_idx, pooled, tokens, mask, is_dropped):
        if not getattr(self, "_logged_da", False):
            print(f"[{type(self).__name__}] data_augment={self.data_augment}, "
                    f"_aug_rng={'set' if self._aug_rng is not None else 'None'}")
            self._logged_da = True
        base = self.base
        if base.pre_points is not None:
            features = base.pre_points[global_idx]
            tour = base.pre_tours[global_idx]
            command = base.pre_commands[global_idx]
            cond_type = int(base.pre_cond_types[global_idx])
            extra_str = base.pre_extra_strs[global_idx]
            pre_ni = getattr(base, "pre_node_idx", None)
            node_idx = None if pre_ni is None else pre_ni[global_idx]
        else:
            features, tour, command, cond_type, extra_str, node_idx = \
                base.get_example(global_idx)

        if getattr(self, "_aug_rng", None) is not None:
            print(f"[{type(self).__name__}] Applying data augmentation to idx={global_idx} "
                    f"with command={command!r} and extra_str={extra_str!r}")
            if self.data_augment > 0:
                # Customer permutation reorders the canonical customers, which
                # would desync the relabel.py NodeIdx labels (they are tied to
                # canonical order). Skip it when NodeIdx is present; coord
                # augmentation below is order-preserving and stays on.
                if node_idx is None:
                    V = features.shape[0]
                    fixed_idx = extract_referenced_customers(command, extra_str, V)
                    features, tour = permute_cvrp_customers(
                        features, tour, fixed_idx, self._aug_rng
                    )

                features = augment_cvrp_features(features, self.data_augment, self._aug_rng)


        if getattr(self, "coord_normalize", "none") != "none":
            features = normalize_cvrp_features(features, self.coord_normalize)

        # NOTE: NodeIdx labels are tied to the canonical customer order, so the
        # customer-permutation augmentation is skipped above when NodeIdx is
        # present (coord augmentation is order-preserving and stays on). Labels
        # therefore remain aligned with the canonical features/tour.
        return (
            int(global_idx),
            features,
            tour,
            (pooled, tokens, mask),
            int(cond_type),
            command,
            extra_str,
            bool(is_dropped),
            node_idx,
        )


# ============================================================================
# Collate functions (CVRP variants of make_streaming_collate_fn / iterable_collate_fn)
# ============================================================================


def _mixed_size_error(sizes, idxs=None) -> ValueError:
    where = f" (sample idxs {list(idxs)})" if idxs is not None else ""
    return ValueError(
        f"CVRP batch mixes instance sizes {sorted(set(int(s) for s in sizes))}{where}; "
        "batches must be size-homogeneous -- evaluate variable-size files with "
        "--eval_batch_size 1 (the default) or size-homogeneous batches."
    )


def stack_routes(tour_list) -> np.ndarray:
    """(B, max_L) int64 routes. Equal lengths (fixed-size stores keep routes
    padded to a dataset-wide max_L) take the plain np.stack path; unequal
    lengths (variable-size stores keep routes unpadded) are depot-padded
    with 0 to the batch's own max length."""
    lens = [len(t) for t in tour_list]
    if min(lens) == max(lens):
        return np.stack(tour_list).astype(np.int64, copy=False)
    out = np.zeros((len(tour_list), max(lens)), dtype=np.int64)
    for i, t in enumerate(tour_list):
        out[i, : lens[i]] = t
    return out


def gather_pre_rows(pre_points, pre_tours, idxs):
    """``(features (B, V, 3) float32, routes (B, L) int64)`` for global
    indices ``idxs`` of a VARIABLE-size store (list-typed pre_points /
    pre_tours). The rows must share one instance size. Fixed-size stores
    are ndarrays and keep fancy-indexing them directly (unchanged paths)."""
    feats = [np.asarray(pre_points[int(i)], dtype=np.float32) for i in idxs]
    sizes = [f.shape[0] for f in feats]
    if len(set(sizes)) != 1:
        raise _mixed_size_error(sizes, idxs)
    routes = stack_routes([np.asarray(pre_tours[int(i)]) for i in idxs])
    return np.stack(feats), routes


def make_cvrp_streaming_collate_fn(return_dropout_mask: bool = True):
    """
    CVRP analogue of tsp_data_optimized.make_streaming_collate_fn.

    Differences vs. the TSP version:
      - V is taken from features.shape[1] (= depot + customers), not from
        max(tour) + 1, so the depot-pad zeros in the route do not collapse
        the inferred V.
      - Adjacency is built with `build_cvrp_adjacency_batch`, which clears
        the diagonal so depot-pad self-loops disappear.
    """
    def collate(batch):
        (idxs, features_list, tour_list, embeddings,
         cond_types, commands, extra_strs, dropped,
         node_idx_list) = zip(*batch)

        idxs_t = torch.as_tensor(idxs, dtype=torch.long)

        try:
            features_t = torch.from_numpy(np.stack(features_list)).float()  # (B, V, 3)
        except ValueError:
            raise _mixed_size_error([f.shape[0] for f in features_list], idxs) from None
        # Fixed-size stores: routes already share max_L (plain stack); variable-
        # size stores: unpadded routes are depot-padded to the batch max here.
        tours_np = stack_routes(tour_list)                               # (B, max_L)
        tours_t = torch.from_numpy(tours_np)

        V = int(features_t.shape[1])
        adjs_t = build_cvrp_adjacency_batch(tours_np, V)

        pooled_list, tokens_list, mask_list = zip(*embeddings)
        pooled_t = torch.stack(pooled_list)
        tokens_t = torch.stack(tokens_list)
        mask_t = torch.stack(mask_list)
        token_batch = (pooled_t, tokens_t, mask_t)

        cond_types_t = torch.as_tensor(cond_types, dtype=torch.long)
        dropout_mask = torch.as_tensor(dropped, dtype=torch.bool)
        node_idx_t = _stack_node_idx(node_idx_list)

        if return_dropout_mask:
            return (
                idxs_t, features_t, adjs_t, tours_t,
                token_batch, cond_types_t,
                commands, extra_strs, dropout_mask, node_idx_t,
            )
        return (
            idxs_t, features_t, adjs_t, tours_t,
            token_batch, cond_types_t,
            commands, extra_strs, node_idx_t,
        )

    return collate
