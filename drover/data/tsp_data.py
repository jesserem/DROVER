import json
import os
import re

import numpy as np
import torch
from tqdm import tqdm

from drover.conditions.condition_type import ConditionType
from drover.utils.instance_name import split_instance_name
from drover.utils.cache_keys import get_cond_cache_key


class TSPDataStore:
    """
    Single-file TSP dataset supporting mixed conditional and unconditional examples.

    File format:
      Conditional:
        <coords> output <tour> command <text> CondType <N> Extra <extra>
      Unconditional (CondType == STANDARD == 1):
        <coords> output <tour> command CondType 1 Extra.

    At init, all lines are quick-parsed to build a mapping
        global_idx  →  conditional_cache_idx   (or -1 for unconditional)

    Precomputation writes safetensors chunks only for the conditional subset
    (n_cond examples), so the cache is compact.  Unconditional examples always
    use a single cached empty-string embedding.

    __getitem__ returns:
        (idx_tensor, points, adj_matrix, tour,
         cond_cache_idx,      # int: index into conditional cache, or -1
         cond_type_tensor,
         command,             # str
         is_uncond,           # bool
         extra_str)           # str
    """
    def __init__(
        self,
        data_file,
        precompute_cache=False,
        cache_dir=None,
        encoder_name="t5-base",
        use_eos=False,
        max_length=64,
        reload_cache=False,
        chunk_size=20_000,
        batch_size=256,
        preparse=True,
    ):
        self.data_file = data_file
        self.use_eos = use_eos
        self.batch_size = batch_size
        self.precompute_cache = precompute_cache
        self.cache_dir = cache_dir
        self.encoder_name = encoder_name
        self.max_length = max_length
        self.reload_cache = reload_cache
        self.chunk_size = chunk_size
        self.storage_dtype = torch.bfloat16
        self.preparse = preparse

        # 1. ALWAYS define the cache paths, regardless of precompute_cache
        self.cache_path = os.path.join(self.cache_dir, self._get_cache_key()) if self.cache_dir else None
        self.metadata_path = os.path.join(self.cache_path, "metadata.json") if self.cache_path else None
        self.pre_points = None
        # Per-sample NodeIdx labels (relabel.py). None until _preparse_all;
        # entries stay None for non-relabelled datasets (backward compatible).
        self.pre_node_idx = None

        # Preparse-cache short-circuit (subclasses may implement the hooks;
        # the base store always misses). On a hit the raw text is never read
        # or tokenized at all — for a 40 GB MIS split that turns a ~30-minute
        # parse into a seconds-scale binary load. Disabled for the precompute
        # path, which reads raw lines/commands from file_lines.
        self._preparse_loaded_from_cache = (
            self.preparse
            and not self.precompute_cache
            and self._try_load_preparse_cache()
        )

        if self._preparse_loaded_from_cache:
            self.file_lines = None
            n_lines = len(self.pre_cond_types)
            print(f'Loaded "{data_file}" from preparse cache ({n_lines} lines)')
            self._build_index_mapping_from_cond_types()
        else:
            # Read line-by-line. `.read().splitlines()` briefly holds BOTH the
            # whole file as one str AND all the per-line copies — a
            # ~2x-file-size RSS transient that alone is ~80 GB on a 40 GB MIS
            # split.
            with open(data_file) as _fh:
                self.file_lines = [ln.rstrip("\r\n") for ln in _fh]
            n_lines = len(self.file_lines)
            print(f'Loaded "{data_file}" with {n_lines} lines')
            # Build conditional/unconditional index mapping (lightweight pass)
            self._build_index_mapping()
        print(
            f"  → {self.n_cond} conditional, "
            f"{n_lines - self.n_cond} unconditional examples"
        )

        # 2. Safety check & Dynamic Chunk Size Loading
        if self.n_cond > 0:
            if not self.cache_path or not os.path.exists(self.cache_path):
                raise FileNotFoundError(
                    f"Expected precomputed cache at {self.cache_path}, but it doesn't exist. "
                    f"Did you run the precompute_embeddings.py script?"
                )
            # Load the chunk size from metadata to guarantee perfect mapping
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, "r") as f:
                    meta = json.load(f)
                    self.chunk_size = meta.get("chunk_size", self.chunk_size)
                    print(f"[TSPDataStore] Synced chunk_size to {self.chunk_size} from metadata.")

        # Pre-parse all lines into arrays once so __getitem__ is a cheap array lookup.
        if self.preparse and not self._preparse_loaded_from_cache:
            self._preparse_all()
            self._save_preparse_cache()


    # ------------------------------------------------------------------
    # Index mapping
    # ------------------------------------------------------------------

    def _quick_parse_cond_type(self, line: str) -> int:
        """Extract CondType integer from a raw data line without full parsing."""
        pos = line.find("CondType")
        if pos != -1:
            try:
                # Slice only the (short) suffix after the keyword. The legacy
                # line.split("CondType") also copied the entire prefix — on
                # ~MB-scale MIS lines that was a full-line copy per line just
                # to read one small int.
                return int(line[pos + len("CondType"):].split(None, 1)[0])
            except (IndexError, ValueError):
                pass
        return ConditionType.STANDARD.value

    # ------------------------------------------------------------------
    # Preparse disk-cache hooks (implemented by subclasses; MISDataStore
    # overrides both — see mis_data_language.py). The base store has no
    # persistent preparse cache, so these are a guaranteed miss / no-op.
    # ------------------------------------------------------------------

    def _try_load_preparse_cache(self) -> bool:
        """Populate the pre_* arrays from a persistent cache; True on hit."""
        return False


    def _save_preparse_cache(self) -> None:
        """Persist the pre_* arrays after a cold parse."""

    def _build_index_mapping_from_cond_types(self):
        """cond/uncond index mapping derived from ``pre_cond_types``.

        Used on preparse-cache hits, where ``file_lines`` was never read so
        ``_build_index_mapping``'s quick line scan is impossible. The full
        parse and ``_quick_parse_cond_type`` must classify lines identically
        for the mapping to be interchangeable — that agreement is what
        check_mis_cond_parse_agreement.py audits (and training would already
        be broken if it did not hold).
        """
        flags = np.asarray(self.pre_cond_types) != ConditionType.STANDARD.value
        csum = np.cumsum(flags, dtype=np.int64)
        self.cond_cache_idx = np.where(flags, csum - 1, -1).tolist()
        self.n_cond = int(csum[-1]) if flags.size else 0
        self.cond_global_indices = np.flatnonzero(flags).tolist()

    def _build_index_mapping(self):
        """
        For each line build cond_cache_idx:
          - conditional (CondType != STANDARD): monotonically increasing 0-based index
          - unconditional (CondType == STANDARD): -1
        """
        self.cond_cache_idx = []
        cond_count = 0
        for line in self.file_lines:
            ct = self._quick_parse_cond_type(line)
            if ct != ConditionType.STANDARD.value:
                self.cond_cache_idx.append(cond_count)
                cond_count += 1
            else:
                self.cond_cache_idx.append(-1)
        self.n_cond = cond_count
        # Ordered list of global indices for conditional examples
        self.cond_global_indices = [
            i for i, ci in enumerate(self.cond_cache_idx) if ci >= 0
        ]

    # ------------------------------------------------------------------
    # Cache key helpers
    # ------------------------------------------------------------------

    def _get_cache_key(self) -> str:
        """Unique key for the conditional-embedding cache.

        Hashes the split file's contents (not its name) plus the encoder so
        two different splits sharing a basename no longer collide. Shared with
        the precompute scripts via drover.utils.cache_keys.
        """
        return get_cond_cache_key(
            self.data_file, self.encoder_name, self.max_length, self.use_eos
        )


    # ------------------------------------------------------------------
    # Pre-parsing (eliminates repeated string-parsing in __getitem__)
    # ------------------------------------------------------------------

    def _preparse_all(self):
        """
        Parse every line once at startup and store results as (contiguous) numpy
        arrays.  After this call file_lines is set to None to free RAM.

        __getitem__ then becomes a direct array lookup — ~10-50x faster than
        string splitting, especially important with large datasets.
        """
        n = len(self.file_lines)
        print(f"[TSPDataStore] Pre-parsing {n} examples from {self.data_file} ...")

        pre_points, pre_tours, pre_commands, pre_extra_strs = [], [], [], []
        pre_node_idx = []
        pre_instance_names = []
        pre_cond_types = np.empty(n, dtype=np.int32)

        for i in tqdm(range(n), desc="Pre-parsing", leave=False):
            pts, tour, cmd, ct, extra, nidx = self.get_example(i)
            pre_instance_names.append(split_instance_name(self.file_lines[i])[1])
            pre_points.append(pts.astype(np.float32))
            pre_tours.append(tour.astype(np.int64))
            pre_commands.append(cmd)
            pre_cond_types[i] = ct
            pre_extra_strs.append(extra)
            pre_node_idx.append(
                None if nidx is None else nidx.astype(np.int64)
            )

        self.pre_commands = pre_commands
        self.pre_cond_types = pre_cond_types
        self.pre_extra_strs = pre_extra_strs
        # TSPLIB stem per line (" NAME <stem>" tag); None for ordinary lines.
        self.pre_instance_names = pre_instance_names
        # None when the dataset has no NodeIdx prefix (backward compatible).
        self.pre_node_idx = pre_node_idx

        # Stack into contiguous arrays when all examples have the same node count
        # (the common case for fixed-N datasets like tsp50).
        try:
            self.pre_points = np.stack(pre_points)   # [N, n_nodes, 2]
            self.pre_tours  = np.stack(pre_tours)    # [N, n_nodes+1] or similar
            print(f"[TSPDataStore] Pre-parsed into contiguous arrays "
                  f"(points {self.pre_points.shape}, tours {self.pre_tours.shape}); "
                  f"file_lines freed.")
        except ValueError:
            # Variable node counts: keep as lists
            self.pre_points = pre_points
            self.pre_tours  = pre_tours
            print(f"[TSPDataStore] Pre-parsed {n} examples (variable sizes); file_lines freed.")

        # Free the raw string data — no longer needed.
        self.file_lines = None

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------


    def compute_pre_coord_scales(self, method: str) -> np.ndarray:
        """Per-instance scale (N,) matching `coord_augment.normalize_coords`.

        Costs reported in test/val are computed on the normalized coords, so
        multiplying by this scale recovers costs in the file's original
        coordinate units. Augmentation is rigid-motion only, so the scale is
        a function of `pre_points` alone.
        """
        from drover.data.coord_augment import (
            coord_scale_factors,
        )
        if self.pre_points is None:
            raise RuntimeError(
                "pre_points not populated; call _preparse_all first."
            )
        if isinstance(self.pre_points, np.ndarray):
            return coord_scale_factors(self.pre_points, method)
        return np.array(
            [float(coord_scale_factors(p, method)) for p in self.pre_points],
            dtype=np.float32,
        )

    def get_example(self, idx):
        """
        Parse one data line.  Handles both:
          - Conditional:    <coords> output <tour> command <text> CondType N Extra <extra>
          - Unconditional:  <coords> output <tour> command CondType 1 Extra.
        """
        line = self.file_lines[idx].strip()

        # --- optional trailing instance tag (" NAME <stem>") ---
        # Lines generated from TSPLIB instances (data_generation_code/
        # tsplib_source.py) end with " NAME <stem>". It is removed before
        # anything else is parsed so the Extra payload and the node-mention
        # mask never see the digits inside a stem such as "kroA100". Read
        # the stem with get_instance_name / pre_instance_names.
        line, _instance_name = split_instance_name(line)

        # --- optional NodeIdx prefix (relabel.py) ---
        # Relabelled lines start with
        #   "NodeIdx m1 ... mN points <coords> output ..."
        # (a 'points' marker separates labels from coords; older files have
        # no marker and are handled by the // 3 fallback below). The graph
        # (coords/tour) stays canonical; only command/Extra are in label
        # space. We capture the per-node labels and leave the rest of the
        # parse untouched so non-relabelled datasets are unaffected.
        node_idx = None
        if line.startswith("NodeIdx "):
            line = line[len("NodeIdx "):]
            head, _rest_after = line.split(" output ", 1)
            if " points " in head:
                # Current relabel.py format: the `points` keyword separates
                # the N int labels from the 2N coord floats, so the split is
                # unambiguous (integers/floats never contain "points").
                label_str, coord_str = head.split(" points ", 1)
                node_idx = np.array(label_str.split(), dtype=np.int64)
                head_rest = coord_str
            else:
                # Legacy relabelled files (no `points` marker): head = N int
                # labels followed by 2N coord floats -> N = len // 3.
                head_tokens = head.split()
                n_nodes = len(head_tokens) // 3
                node_idx = np.array(head_tokens[:n_nodes], dtype=np.int64)
                head_rest = " ".join(head_tokens[n_nodes:])
            # Rebuild the line without the label field so the rest of the
            # parser (coords/output/command/CondType/Extra) is unchanged.
            line = head_rest + " output " + _rest_after

        # --- coordinates ---
        # maxsplit=1 is required: command text can contain " output " (e.g.
        # "The output must route through..."), so splitting without a limit
        # would leave parts[1] truncated before the CondType token.
        parts = line.split(" output ", 1)
        points_str, rest = parts[0], parts[1]
        pts = points_str.split(" ")
        points = np.array(
            [[float(pts[i]), float(pts[i + 1])] for i in range(0, len(pts), 2)]
        )

        # --- tour ---
        if " command " in rest:
            tour_str, rest = rest.split(" command ", 1)
        else:
            tour_str, rest = rest, ""
        # Strip "-1" pad tokens before the 1→0-indexed shift. Some upstream
        # files trail tours with "-1" as a fixed-width pad; left in, the -1
        # would become -2 after the subtract and silently corrupt adjacency
        # construction via numpy negative-index wraparound.
        tour = np.array(
            [int(t) for t in tour_str.split() if t and t != "-1"]
        ) - 1

        # --- command + CondType + Extra ---
        command = ""
        cond_type = ConditionType.STANDARD.value
        extra_str = ""

        rest = rest.strip()
        if rest:
            # Use word-boundary split so any whitespace (space, tab, period-adjacent)
            # before CondType is handled — consistent with _quick_parse_cond_type.
            parts = re.split(r'\bCondType\s+', rest, maxsplit=1)
            if len(parts) == 2:
                command = parts[0].strip()
                ct_rest = parts[1].strip()
            else:
                # No CondType token — treat whole string as command
                command = rest
                ct_rest = ""

            if ct_rest:
                m = re.match(r"^(\d+)\s+Extra\s*(.*)", ct_rest)
                if m:
                    cond_type = int(m.group(1))
                    extra_str = m.group(2).strip()
                else:
                    try:
                        cond_type = int(ct_rest.split()[0])
                    except ValueError:
                        pass
        else:
            print(f"[TSPDataStore] Warning: No command/CondType found in line {idx}: '{line}'")

        return points, tour, command, cond_type, extra_str, node_idx
