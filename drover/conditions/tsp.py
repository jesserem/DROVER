import ast
import re
from typing import Any, List, Sequence, Tuple, Union

import numpy as np
from drover.conditions.condition_type import ConditionType

# Compiled once and reused
_integer_pattern = re.compile(
	r"""
	(?<!\w)      # no letter directly before
	-?           # optional minus sign
	\d+          # one or more digits
	(?!\w)       # no letter directly after
	""",
	re.VERBOSE,
)

def _validate_numbers(obj, path="root"):
    """
    Recursively validates that all values in a list/tuple are ints or floats.
    Raises ValueError with a descriptive message if not.
    """
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _validate_numbers(item, path=f"{path}[{i}]")
    elif not isinstance(obj, (int, float)):
        raise ValueError(f"Expected int or float at {path}, got {type(obj).__name__}: {obj!r}")


def extract_list(s: str) -> list:
    """
    Extracts a list from various string formats:
      - List of tuples : "[(1, 11), (6, 17), (8, 9)]" -> [(1, 11), (6, 17), (8, 9)]
      - Flat list      : "[1, 2, 3, 4, 5, 6]"         -> [1, 2, 3, 4, 5, 6]
      - Space-separated: "1 2 4"                       -> [1, 2, 4]
      - Comma-separated: "1, 2, 4"                     -> [1, 2, 4]
    """
    s = s.strip()

    if s.startswith("["):
        try:
            result = ast.literal_eval(s)
        except (ValueError, SyntaxError) as e:
            raise ValueError(f"Could not parse string: {e}")
        if not isinstance(result, list):
            raise ValueError(f"Expected a list, got {type(result).__name__}")
        _validate_numbers(result)
        return result

    tokens = re.split(r'[\s,]+', s)
    try:
        return [int(t) if t.lstrip('-').isdigit() else float(t) for t in tokens if t]
    except ValueError:
        raise ValueError(f"Could not parse tokens as numbers: {tokens}")


def extract_mixed(s: str):
    """
    Parses a string like "19 12 [8, 14, 7, 11, 3]" into separate variables.
    Returns a tuple of (scalars..., list), e.g. (19, 12, [8, 14, 7, 11, 3])
    All values must be integers or floats.
    """
    s = s.strip()

    list_match = re.search(r'\[.*?\]', s)
    extracted_list = None
    if list_match:
        try:
            extracted_list = ast.literal_eval(list_match.group())
        except (ValueError, SyntaxError) as e:
            raise ValueError(f"Could not parse list portion: {e}")
        _validate_numbers(extracted_list)
        s = s[:list_match.start()].strip()

    tokens = re.split(r'[\s,]+', s)
    try:
        scalars = [int(t) if t.lstrip('-').isdigit() else float(t) for t in tokens if t]
    except ValueError:
        raise ValueError(f"Could not parse tokens as numbers: {tokens}")

    if extracted_list is not None:
        return (*scalars, extracted_list)
    return tuple(scalars)


def extract_scalar_and_list_of_lists(s: str):
    """
    Parses a string like "2 [[2, 9, 14, 16], [4, 10, 13, 15, 17]]"
    into a scalar and a list of lists.
    All values must be integers or floats.
    """
    s = s.strip()

    list_match = re.search(r'\[\[.*\]\]', s, re.DOTALL)
    if not list_match:
        raise ValueError("No list of lists found in string.")

    try:
        extracted_list_of_lists = ast.literal_eval(list_match.group())
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"Could not parse list of lists portion: {e}")

    if not isinstance(extracted_list_of_lists, list) or not all(isinstance(i, list) for i in extracted_list_of_lists):
        raise ValueError("Parsed value is not a list of lists.")

    _validate_numbers(extracted_list_of_lists)

    scalar_str = s[:list_match.start()].strip()
    if not scalar_str:
        raise ValueError("No scalar value found before the list of lists.")

    try:
        scalar = int(scalar_str) if scalar_str.lstrip('-').isdigit() else float(scalar_str)
    except ValueError:
        raise ValueError(f"Could not parse scalar: {scalar_str}")

    return scalar, extracted_list_of_lists

def extract_numbers_per_string(texts: Sequence[str]) -> List[np.ndarray]:
	"""
	Extract signed integers from each string in *texts*.

	Parameters
	----------
	texts : Sequence[str]
		Iterable of text fragments (list, tuple, pandas Series, …).

	Returns
	-------
	List[np.ndarray]
		A list whose i‑th element is a 1‑D NumPy array (dtype=int64)
		containing the integers found in texts[i] in their original order.
		If a string contains no integers an empty array is returned.

	Examples
	--------
	>>> lines = ["epoch 10, loss -25", "x=0 y=42 z=-1", "no digits"]
	>>> arrays = extract_integers_per_string(lines)
	>>> arrays[0]
	array([ 10, -25])
	>>> arrays[1]
	array([ 0, 42, -1])
	>>> arrays[2].size
	0
	"""
	return [
		np.array(_integer_pattern.findall(t), dtype=np.int64) - 1
		for t in texts
	]


def evaluate_route_coverage(route, required):
	"""
	Check whether `route` realises `required` as a contiguous block
	(forward or completely reversed) on the circular tour.

	Returns dict with keys:
		adjacency_acc  : proportion of adjacent required pairs that are contiguous (circular)
		strict_success : 1 iff coverage == 1 and full contiguity (forward or reverse)
	"""
	route_arr = np.asarray(route, dtype=np.int64)
	required_arr = np.asarray(required, dtype=np.int64)
	k = required_arr.size

	# Handle circular tour: remove trailing duplicate if present
	if route_arr.size > 1 and route_arr[0] == route_arr[-1]:
		route_no_dup = route_arr[:-1]
	else:
		route_no_dup = route_arr
	n = route_no_dup.size

	# 1. Coverage: whether each required city appears in route
	present = np.isin(required_arr, route_no_dup)
	coverage = present.mean()

	# Prepare mapping from city -> list of indices in route_no_dup
	idx_map = {}
	for idx, val in enumerate(route_no_dup):
		idx_map.setdefault(int(val), []).append(idx)

	# If insufficient coverage or trivial required length
	if coverage < 1.0 or k < 2 or n == 0:
		return 0, 0.0

	# 2. Check full contiguous presence (forward or reversed) on the circular route
	forward_contig = False
	reverse_contig = False
	# try each start position in the circular route
	for start in range(n):
		ok_f = True
		ok_r = True
		for j in range(k):
			if route_no_dup[(start + j) % n] != required_arr[j]:
				ok_f = False
			if route_no_dup[(start + j) % n] != required_arr[k - 1 - j]:
				ok_r = False
			if not (ok_f or ok_r):
				break
		if ok_f:
			forward_contig = True
			break
		if ok_r:
			reverse_contig = True
			break

	# 3. Adjacency accuracy (proportion of adjacent required pairs that are adjacent in the circular route,
	#    in either direction)
	contiguous_pairs = 0
	total_pairs = k - 1
	for a, b in zip(required_arr[:-1], required_arr[1:]):
		a_idxs = idx_map.get(int(a), [])
		b_idxs = set(idx_map.get(int(b), []))
		found = False
		for ia in a_idxs:
			if ((ia + 1) % n) in b_idxs or ((ia - 1) % n) in b_idxs:
				found = True
				break
		if found:
			contiguous_pairs += 1
	adjacency_acc = contiguous_pairs / total_pairs if total_pairs > 0 else 0.0

	strict_success = int(coverage == 1.0 and (forward_contig or reverse_contig))

	return strict_success, adjacency_acc


def has_gap_constraints(
		route: Union[Sequence[int], np.ndarray],
		objective: Union[Sequence[int], np.ndarray, Sequence[Sequence[int]]],
		*,
		undirected: bool = True
) -> Union[Tuple[bool, float], List[Tuple[bool, float]]]:
	"""
	Check TSP gap constraints on a route and return both feasibility and a closeness score.

	Objective formats:
	  - [a, b]       : a and b must be adjacent (expected gap N = 0).
	  - [N, a, b]    : exactly N nodes strictly between a and b.
	  - [a, b, N]    : same as above (ambiguous 3-item form is supported; both interpretations are tried).

	Returns
	-------
	(bool, float) or list[(bool, float)]
		For each objective: (is_satisfied, score in [0,1]).
		`score = 1 - abs(measured_distance - expected_distance) / ((len(route)-1)/2)`
		where measured_distance is the closest allowed direction/interpretation.
	"""
	# Keep the original length for the denominator
	L = len(route)
	if L == 0:
		raise ValueError("Route is empty.")
	# If closed, work on unique nodes but keep L for the score denominator
	r = list(route)
	if L >= 2 and r[0] == r[-1]:
		r = r[:-1]
	n = len(r)
	if n < 2:
		raise ValueError("Route must contain at least 2 unique nodes.")

	# denominator = ((len(route)-1)/2) for closed tours; else (len(route)/2)
	denom_nodes = (L - 1) if (len(route) >= 2 and route[0] == route[-1]) else L
	denom = denom_nodes / 2.0
	if denom <= 0:
		raise ValueError("Invalid route length for scoring.")

	pos = {node: i for i, node in enumerate(r)}
	rows, single = _normalize_objectives(objective)

	def best_gap_vs_expected(a: int, b: int, expected_N: int) -> Tuple[bool, float]:
		"""
		Return (exact_match, score) for a single directed/undirected comparison.
		If nodes invalid/missing or expected out of range, returns (False, 0.0).
		"""
		# quick rejects
		if a == b or a not in pos or b not in pos or expected_N < 0 or expected_N > max(0, n - 2):
			return False, 0.0

		ia, ib = pos[a], pos[b]
		forward_gap = (ib - ia - 1) % n
		gaps = [forward_gap]
		if undirected:
			backward_gap = (ia - ib - 1) % n
			gaps.append(backward_gap)

		# choose measured distance that maximizes the score (i.e., minimizes |gap - expected|)
		diffs = [abs(g - expected_N) for g in gaps]
		best_diff = min(diffs)
		exact = (best_diff == 0)
		score = 1.0 - (best_diff / denom)
		# clamp to [0,1]
		score = max(0.0, min(1.0, score))
		return exact, score

	results: List[Tuple[bool, float]] = []
	for row in rows:
		Lr = len(row)
		if Lr == 2:
			a, b = row
			ok, sc = best_gap_vs_expected(a, b, 0)  # adjacency ⇒ expected_N = 0
			results.append((ok, sc))
		elif Lr == 3:
			x, y, z = row
			# Try both interpretations: (N=x, a=y, b=z) and (a=x, b=y, N=z)
			ok1, sc1 = best_gap_vs_expected(y, z, x)
			ok2, sc2 = best_gap_vs_expected(x, y, z)
			# pick the interpretation with the higher score; exact if either exact
			ok = ok1 or ok2
			sc = max(sc1, sc2)
			results.append((ok, sc))
		else:
			results.append((False, 0.0))

	return results[0] if single else results


def _normalize_objectives(
		objective: Union[Sequence[int], np.ndarray, Sequence[Sequence[int]]]
) -> Tuple[List[List[int]], bool]:
	"""
	Normalize objective(s) into a list of rows (each length 2 or 3) and a single/batch flag.
	"""
	if isinstance(objective, np.ndarray):
		if objective.ndim == 1:
			row = objective.tolist()
			_validate_row_len(row)
			return [list(map(int, row))], True
		elif objective.ndim == 2 and objective.shape[1] in (2, 3):
			return [list(map(int, row)) for row in objective.tolist()], False
		else:
			obj_list = objective.tolist()
			if isinstance(obj_list, list) and obj_list and isinstance(obj_list[0], (list, tuple)):
				rows = []
				for row in obj_list:
					_validate_row_len(row)
					rows.append(list(map(int, row)))
				return rows, False

	if isinstance(objective, (list, tuple)):
		if objective and isinstance(objective[0], (list, tuple, np.ndarray)):
			rows = []
			for row in objective:
				row = row.tolist() if isinstance(row, np.ndarray) else list(row)
				_validate_row_len(row)
				rows.append(list(map(int, row)))
			return rows, False
		else:
			row = list(objective)
			_validate_row_len(row)
			return [list(map(int, row))], True

	row = list(objective)
	_validate_row_len(row)
	return [list(map(int, row))], True


def has_no_forbidden_edges(
		route: Union[Sequence[int], np.ndarray],
		forbidden: Sequence[Tuple[int, int]],
		*,
		undirected: bool = True
) -> Tuple[bool, float]:
	"""
	Check that no edge on the (circular) TSP route appears in the forbidden list.

	Scoring:
		score = (# forbidden edges NOT present in route) / (# all forbidden edges)
			  = correct_forbidden_edges / all_forbidden_edges
		If there are no forbidden edges, returns (True, 1.0).

	Parameters
	----------
	route : sequence of node IDs.
		May be closed (first == last) or open; if closed, the duplicate last node is ignored.
	forbidden : list of (a, b) tuples
		Each tuple encodes one forbidden edge, e.g., [(a1, b1), (a2, b2), ...].
	undirected : bool, default True
		If True, treats edges {a,b} and {b,a} as equivalent.

	Returns
	-------
	(ok, score) : (bool, float)
		ok    = True iff there are zero violations (no forbidden edge appears in the route).
		score = correct_forbidden_edges / all_forbidden_edges (in [0, 1]).
	"""
	r = np.asarray(route, dtype=np.int64)
	if r.size == 0:
		raise ValueError("Route is empty.")
	# Drop terminal duplicate if the tour is explicitly closed
	if r.size >= 2 and r[0] == r[-1]:
		r = r[:-1]
	n = r.size
	if n < 2:
		raise ValueError("Route must contain at least 2 unique nodes.")

	if not forbidden:
		return True, 1.0

	# Build route edge set (circular)
	route_edges = set()
	for i in range(n):
		a = int(r[i])
		b = int(r[(i + 1) % n])
		if undirected:
			if a == b:
				continue
			key = (min(a, b), max(a, b))
		else:
			key = (a, b)
		route_edges.add(key)

	# Build forbidden pair set
	forb_set = set()
	for a, b in forbidden:
		a, b = int(a), int(b)
		if undirected:
			if a == b:
				continue
			key = (min(a, b), max(a, b))
		else:
			key = (a, b)
		forb_set.add(key)

	all_forbidden = len(forb_set)
	if all_forbidden == 0:
		return True, 1.0

	# Violations are forbidden edges that appear in the route
	violations_present = sum(1 for e in forb_set if e in route_edges)
	correct_forbidden = all_forbidden - violations_present
	score = correct_forbidden / all_forbidden
	ok = (violations_present == 0)
	return ok, float(score)


# --- The Corrected Function ---
def has_cluster_constraint(route, cluster):
	"""
	Check that all nodes in `cluster` appear as a contiguous block on the circular route.

	Returns:
	   tuple: (strict_success, score)
	   - strict_success: 1 if all cluster nodes form a single contiguous block, 0 otherwise.
	   - score: The size of the largest contiguous sub-block of cluster nodes found
				in the route, divided by the total cluster size.
				(e.g., if cluster has 4 nodes, and the route has a block of 3, score is 0.75)
	"""
	route_arr = np.asarray(route, dtype=np.int64)
	cluster_arr = np.asarray(cluster, dtype=np.int64)
	k = cluster_arr.size

	# Handle circular tour: remove trailing duplicate if present
	if route_arr.size > 1 and route_arr[0] == route_arr[-1]:
		route_no_dup = route_arr[:-1]
	else:
		route_no_dup = route_arr

	n = route_no_dup.size

	if k == 0:
		return 1, 1.0  # Empty cluster is technically always satisfied

	# 1. Create a boolean mask: True if node is in cluster, False otherwise
	# np.isin is efficient for this.
	mask = np.isin(route_no_dup, cluster_arr)

	# 2. Handle Circularity
	# We concatenate the mask to itself. This allows a run of 'True'
	# that wraps from the end to the start to be counted as a single block.
	extended_mask = np.concatenate((mask, mask))

	# 3. Find the longest sequence of True values
	# We identify where the mask changes from False to True or True to False
	# and use diffs to calculate run lengths.

	# Pad with False at ends to ensure we catch runs at the very start/end of the array
	padded_mask = np.concatenate(([False], extended_mask, [False]))

	# Find indices where value changes
	changes = np.flatnonzero(padded_mask[1:] != padded_mask[:-1])

	# Get lengths of runs (distance between changes)
	run_lengths = changes[1:] - changes[:-1]

	# The runs alternate between False-runs and True-runs.
	# We need to know which ones are True.
	# padded_mask[1] is the first actual value. If it's True, the first run is True.
	# However, a simpler way after getting run_lengths is to filter by the value
	# at the start index of each run.

	if len(run_lengths) == 0:
		# Case where mask was all True or all False
		if mask[0]:
			max_contiguous = n  # All nodes are in cluster
		else:
			max_contiguous = 0  # No nodes in cluster
	else:
		# Check the value of the mask at the start of every run
		# changes[:-1] gives the starting indices of runs in padded_mask[1:] (which is extended_mask)
		run_starts = changes[:-1]
		true_runs = run_lengths[extended_mask[run_starts]]

		if len(true_runs) > 0:
			max_contiguous = np.max(true_runs)
		else:
			max_contiguous = 0

	# 4. Cap the max_contiguous at k
	# (In case the route is valid but simply repeats nodes, or n > k and we wrapped around)
	# However, logically, we just want the matched count relative to k.
	# Since we are checking against k (cluster size), we cap it to ensure score <= 1.0
	max_contiguous = min(max_contiguous, k)

	score = max_contiguous / k

	# strict_success is 1 only if we found a block of size k
	success = 1 if max_contiguous == k else 0

	return success, float(score)


def has_required_edges(
		route: Union[Sequence[int], np.ndarray],
		required: Sequence[Tuple[int, int]],
		*,
		undirected: bool = True
) -> Tuple[bool, float]:
	"""
	Check that every edge in `required` appears on the (circular) TSP route.

	Scoring:
		score = (# required edges present in route) / (# all required edges)
		If there are no required edges, returns (True, 1.0).

	Parameters
	----------
	route : sequence of node IDs.
		May be closed (first == last) or open; if closed, the duplicate last node is ignored.
	required : list of (a, b) tuples
		Each tuple encodes one required edge, e.g., [(a1, b1), (a2, b2), ...].
	undirected : bool, default True
		If True, treats edges {a,b} and {b,a} as equivalent.

	Returns
	-------
	(ok, score) : (bool, float)
		ok    = True iff every required edge appears in the route.
		score = required edges present / all required edges (in [0, 1]).
	"""
	r = np.asarray(route, dtype=np.int64)
	if r.size == 0:
		raise ValueError("Route is empty.")
	if r.size >= 2 and r[0] == r[-1]:
		r = r[:-1]
	n = r.size
	if n < 2:
		raise ValueError("Route must contain at least 2 unique nodes.")

	if not required:
		return True, 1.0

	# Build route edge set (circular)
	route_edges = set()
	for i in range(n):
		a = int(r[i])
		b = int(r[(i + 1) % n])
		if undirected:
			if a == b:
				continue
			key = (min(a, b), max(a, b))
		else:
			key = (a, b)
		route_edges.add(key)

	# Build required edge set
	req_set = set()
	for a, b in required:
		a, b = int(a), int(b)
		if undirected:
			if a == b:
				continue
			key = (min(a, b), max(a, b))
		else:
			key = (a, b)
		req_set.add(key)

	all_required = len(req_set)
	if all_required == 0:
		return True, 1.0

	present = sum(1 for e in req_set if e in route_edges)
	score = present / all_required
	ok = (present == all_required)
	return ok, float(score)


def has_multi_cluster_constraint(
		route: Union[Sequence[int], np.ndarray],
		n_required: int,
		clusters: List[List[int]],
) -> Tuple[int, float]:
	"""
	Check that at least `n_required` clusters from `clusters` appear as
	contiguous blocks on the (circular) TSP route.

	Node order within each cluster does not matter; only contiguity counts.
	Delegates per-cluster contiguity checking to `has_cluster_constraint`.

	Parameters
	----------
	route : sequence of node IDs
		May be closed (first == last) or open; a trailing duplicate is ignored.
	n_required : int
		Minimum number of clusters that must form fully contiguous blocks.
	clusters : list of lists of int
		Each inner list is a group of node IDs that should form a contiguous block.

	Returns
	-------
	(success, score) : (int, float)
		success = 1 if the number of fully contiguous clusters >= n_required, 0 otherwise.
		score   = (number of fully satisfied clusters) / len(clusters), in [0, 1].
		          Returns (1, 1.0) if clusters is empty.

	Examples
	--------
	>>> route = [1, 2, 14, 12, 18, 19, 16, 7, 9, 6, 10, 5, 4, 17, 13, 11, 8, 3, 20, 15, 1]
	>>> clusters = [[9, 10, 12, 13, 16, 18], [4, 5, 17], [2, 6, 11, 15], [3, 8, 20]]
	>>> has_multi_cluster_constraint(route, n_required=2, clusters=clusters)
	(1, 0.5)   # [4, 5, 17] and [3, 8, 20] are each contiguous blocks
	"""
	if not clusters:
		return 1, 1.0

	satisfied = sum(
		1 for cluster in clusters
		if has_cluster_constraint(route, cluster)[0] == 1
	)

	success = 1 if satisfied >= n_required else 0
	score = satisfied / len(clusters)
	return success, float(score)


def is_uniformly_distributed(route, subset, tolerance=0.2):
	"""
	Checks if a subset of nodes is roughly equally distributed within a TSP route.

	Args:
		route (list): The TSP tour (e.g., [1, 2, 3, ..., 1]).
		subset (list): The nodes to check for distribution (e.g., [2, 4, 6]).
		tolerance (float): The maximum allowed Coefficient of Variation (CV).
						   Lower = stricter. 0.0 is perfect uniformity.
						   0.2 (20%) is a good default for "roughly".

	Returns:
		bool: True if spread out, False otherwise.
		dict: Stats including the CV score and gaps for debugging.
	"""
	# 1. Pre-process route to handle the cycle (remove duplicate end if present)
	if route[0] == route[-1]:
		unique_route = route[:-1]
	else:
		unique_route = route

	n = len(unique_route)

	# Map node -> index for O(1) lookups
	node_to_index = {node: i for i, node in enumerate(unique_route)}

	# 2. Get indices of the subset nodes in the route
	# Filter out any subset nodes that might not be in the route (safety check)
	indices = sorted([node_to_index[node] for node in subset if node in node_to_index])

	if len(indices) < 2:
		return 1, 1

	# 3. Calculate Gaps (distances between consecutive subset nodes)
	gaps = []
	for i in range(len(indices) - 1):
		gaps.append(indices[i + 1] - indices[i])

	# Add the wrap-around gap (distance from last node back to first)
	wrap_around_gap = (n - indices[-1]) + indices[0]
	gaps.append(wrap_around_gap)

	# 4. Compute Statistics
	mean_gap = np.mean(gaps)
	std_dev = np.std(gaps)

	# Coefficient of Variation (CV)
	# If mean is 0 (shouldn't happen in valid TSP), set CV to 0
	cv = std_dev / mean_gap if mean_gap > 0 else 0.0

	is_spread_out = cv <= tolerance

	return float(is_spread_out), cv


def extract_anchor_and_options(text):
	"""
	Extracts an anchor number and a list of two option numbers from a string.

	Logic:
	1. If a number is repeated (e.g., in edge definitions), it is the anchor.
	2. If all numbers are unique, the two numbers closest to the word "or" are
	   the options, and the outlier is the anchor.
	"""

	# 1. Find all numbers and their positions in the text
	# We use finditer to get the value AND the start/end indices
	matches = list(re.finditer(r'\d+', text))

	if not matches:
		return None, []

	# Create a list of dictionaries for easier handling
	numbers = [{'val': int(m.group()), 'start': m.start(), 'end': m.end()} for m in matches]
	values = [n['val'] for n in numbers]

	# --- STRATEGY 1: Frequency Analysis ---
	# Used for cases like: "The edge (38, 8) or (38, 36)"
	# If a number appears more than once, it is the Anchor.

	counts = {x: values.count(x) for x in values}
	repeated_nums = [x for x, count in counts.items() if count > 1]

	if repeated_nums:
		anchor = repeated_nums[0]
		# The options are the numbers that are NOT the anchor
		# We use dict.fromkeys to remove duplicates while preserving order
		options = list(dict.fromkeys([x for x in values if x != anchor]))
		return anchor, options

	# --- STRATEGY 2: Proximity to "or" ---
	# Used for cases like: "13 is connected to 34 or 30"
	# The 'options' are the neighbors of the word 'or'. The 'anchor' is far away.

	or_match = re.search(r'\bor\b', text, re.IGNORECASE)

	if or_match:
		or_start, or_end = or_match.span()

		# Calculate the distance (gap) between each number and the word "or"
		for num in numbers:
			if num['end'] <= or_start:  # Number is to the left of 'or'
				dist = or_start - num['end']
			elif num['start'] >= or_end:  # Number is to the right of 'or'
				dist = num['start'] - or_end
			else:
				dist = 0  # Overlap (unlikely)
			num['dist'] = dist

		# Sort numbers by how close they are to "or" (ascending distance)
		# The closest two are the options, the furthest is the anchor.
		sorted_by_dist = sorted(numbers, key=lambda x: x['dist'])

		# Extract the values
		closest_two = [sorted_by_dist[0]['val'], sorted_by_dist[1]['val']]
		furthest = sorted_by_dist[-1]['val']

		return furthest, closest_two

	# Fallback if the sentence structure is unexpected
	return None, []

def parse_and_condition(condition_str: str) -> List[Tuple[int, str]]:
	"""
	Parse an AND condition string into a list of (condition_type_int, condition_data_str) tuples.

	Example
	-------
	>>> parse_and_condition("9 [2, 4, 18] AND 4 [(10, 18), (11, 17)]")
	[(9, '[2, 4, 18]'), (4, '[(10, 18), (11, 17)]')]
	"""
	parts = re.split(r'\bAND\b', condition_str, flags=re.IGNORECASE)
	if len(parts) < 2:
		raise ValueError(
			f"AND condition must contain at least two sub-conditions separated by 'AND', got: {condition_str!r}"
		)
	result = []
	for part in parts:
		part = part.strip()
		m = re.match(r'^(\d+)\s+(.*)', part, re.DOTALL)
		if not m:
			raise ValueError(f"Cannot parse sub-condition (expected '<int> <data>'): {part!r}")
		result.append((int(m.group(1)), m.group(2).strip()))
	return result


def _validate_row_len(row: Sequence[int]) -> None:
	if len(row) not in (2, 3):
		raise ValueError(
			f"Each objective must have length 2 ([a,b]) or 3 ([N,a,b] / [a,b,N]), got length {len(row)}."
		)


def is_connected(route: List[int], anchor: int, options: List[int]) -> Tuple[float, float]:
	"""
	Checks if the anchor node is immediately connected (adjacent) to any node
	in the options list within the provided route.

	Args:
		route: The TSP path (e.g., [1, 2, 3, 1]). Can be an open path or closed loop.
		anchor: The reference node ID to check connections from.
		options: A list of node IDs to check for connectivity.

	Returns:
		True if an edge exists between anchor and any node in options.
	"""
	# Convert options to a set for O(1) lookup speed, critical in large CO problems
	options_set = set(options)
	n = len(route)

	# Iterate through the route to find the anchor
	# We loop because in a closed loop representation (e.g., start/end are same),
	# the anchor might technically appear at index 0 and index -1.
	for i, node in enumerate(route):
		if node == anchor:
			# Check Predecessor (backward connection)
			if i > 0:
				if route[i - 1] in options_set:
					return 1.0, 1.0

			# Check Successor (forward connection)
			if i < n - 1:
				if route[i + 1] in options_set:
					return 1.0, 1.0

	return 0, 0


def extract_routing_info(text):
	# Common patterns that define the "Endpoints"
	endpoint_patterns = [
		# Pattern 1: Arrow Notation "X -> ... -> Y"
		# Matches: "10 -> {7, 16} -> 6"
		# We look for two arrows with content in between.
		r"(?:node\s+)?(?P<start>\d+)\s*->.*?->\s*(?:node\s+)?(?P<end>\d+)",

		# Pattern 2: Range "from X ... to Y"
		r"from\s+(?:node\s+)?(?P<start>\d+).*?to\s+(?:node\s+)?(?P<end>\d+)",

		# Pattern 3: Start triggers (Prepositions/Imperatives)
		r"(?:between|connecting|enclosed by|bounded by|connect|route)\s+(?:node\s+)?(?P<start>\d+)\s+and\s+(?:node\s+)?(?P<end>\d+)",

		# Pattern 4: End triggers (Active Verbs)
		r"(?:node\s+)?(?P<start>\d+)\s+and\s+(?:node\s+)?(?P<end>\d+)\s+(?:enclose|connect|bound)",

		# Pattern 5: Explicit Definition
		r"(?:node\s+)?(?P<start>\d+)\s+and\s+(?:node\s+)?(?P<end>\d+)\s+are\s+the\s+endpoints",
	]
	endpoints = []
	forbidden_indices = set()

	# 1. Find the Endpoints
	for pattern in endpoint_patterns:
		match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
		if match:
			p_start, p_end = match.group('start'), match.group('end')

			# Get exact indices to mask them out later
			s_span = match.span('start')
			e_span = match.span('end')

			endpoints = [int(p_start), int(p_end)]

			forbidden_indices.update(range(s_span[0], s_span[1]))
			forbidden_indices.update(range(e_span[0], e_span[1]))
			break

	if not endpoints:
		raise ValueError("Could not extract endpoints from text: {}".format(text))

	# 2. Extract Intermediate Nodes
	intermediates = []
	for m in re.finditer(r'\d+', text):
		# Only add if the number's position doesn't overlap with the endpoints
		if m.start() not in forbidden_indices:
			intermediates.append(int(m.group()))

	return endpoints, intermediates


def are_nodes_between(route: List[Any], endpoints: List[Any], check_nodes: List[Any]) -> Tuple[float, float]:
	"""
	Strict check that the nodes strictly between two 'endpoints' on an
	undirected TSP cyclic route are *exactly* 'check_nodes' — every check node
	is present and no other (unmentioned) node sits in that segment.

	An undirected cyclic tour has two arcs joining the endpoints; the interior
	of each arc is the set of nodes strictly between them on that side. The
	constraint is satisfied iff the interior of *one* of the two arcs equals
	the check-node set exactly. Node order within the segment does not matter
	(comparison is set-based), only membership.

	This is stricter than a subset test: a segment that contains the check
	nodes *plus* extra unmentioned nodes no longer satisfies the constraint.

	Args:
		route: The full TSP tour (e.g., [1, 2, 3, 4, 5, 1]).
			   Can handle closed loops (first==last) or open lists.
		endpoints: A list of exactly two nodes [start, end] defining the boundary.
		check_nodes: The nodes that must be the only nodes between the endpoints.

	Returns:
		(success, score):
		  success = 1.0 iff one arc's interior set equals set(check_nodes),
		            else 0.0.
		  score   = best Jaccard similarity |T ∩ S| / |T ∪ S| over the two arcs
		            (S = arc interior, T = check_nodes), in [0, 1]. It is 1.0
		            iff an exact match, and penalises both *missing* check nodes
		            and *extra* unmentioned nodes in the segment. Two empty sets
		            count as identical (score 1.0).
	"""

	# 1. Preprocessing: Handle cyclic representation
	# If the route is closed (first == last), perform calculations on the unique sequence
	clean_route = route[:-1] if route[0] == route[-1] else route

	u, v = endpoints

	# Validation: Ensure nodes exist in route
	if u not in clean_route or v not in clean_route:
		raise ValueError(f"Endpoints {endpoints} not found in route.")

	# 2. Rotate the route so 'u' is at the start (index 0)
	# This simplifies the problem to a linear list starting at u
	u_idx = clean_route.index(u)
	rotated_route = clean_route[u_idx:] + clean_route[:u_idx]

	# 3. Find index of 'v' in this new rotated frame
	v_idx_rotated = rotated_route.index(v)

	# 4. Extract the two possible segments (excluding the endpoints themselves)
	# Segment 1: The nodes strictly between u and v going forward
	segment_1 = set(rotated_route[1:v_idx_rotated])

	# Segment 2: The nodes strictly between v and u (the rest of the cycle)
	segment_2 = set(rotated_route[v_idx_rotated + 1:])

	# 5. Strict match: the segment interior must EQUAL the check-node set, so
	#    no unmentioned node may sit between the endpoints on that arc.
	targets = set(check_nodes)

	def _jaccard(seg: set) -> float:
		union = targets | seg
		if not union:  # both empty -> identical
			return 1.0
		return len(targets & seg) / len(union)

	success = (targets == segment_1) or (targets == segment_2)
	score = max(_jaccard(segment_1), _jaccard(segment_2))

	return float(success), float(score)


# ===========================================================================
# Zero-shot generalization conditions (TSP)
# ---------------------------------------------------------------------------
# DISPERSION (13), DISJUNCTIVE_SUBROUTE (14), ESCORT (15), ANCHORED_INSERTION
# (16). Each returns (strict_success, score in [0,1]) and mirrors the matching
# `satisfies_*` verifier used by the data generators (see data_generation_code/
# dispersion.py, disjunctive_subroute.py, escort.py, anchored_insertion.py).
# Routes are 0-based; a trailing duplicate (closed-tour marker) is ignored.
# ===========================================================================

def _dedup_cycle(route: Union[Sequence[int], np.ndarray]) -> List[int]:
    """Return the tour as a plain 0-based int list with any trailing duplicate
    (closed-tour marker) removed. Matches the pre-processing the other TSP
    checkers do."""
    r = np.asarray(route, dtype=np.int64)
    if r.size == 0:
        raise ValueError("Route is empty.")
    if r.size >= 2 and r[0] == r[-1]:
        r = r[:-1]
    if r.size < 2:
        raise ValueError("Route must contain at least 2 unique nodes.")
    return [int(x) for x in r]


def has_dispersion_constraint(
        route: Union[Sequence[int], np.ndarray],
        keep_apart: Sequence[int],
) -> Tuple[int, float]:
    """DISPERSION: no two members of the set `keep_apart` (S) may be adjacent on
    the (circular) tour. Mirrors ``satisfies_dispersion``.

    Scoring
    -------
    score   = (|S| - #members that touch another S member) / |S|
    success = 1 iff no tour edge has both endpoints in S (equivalently score == 1).
    An empty S is vacuously satisfied -> (1, 1.0).
    """
    r = _dedup_cycle(route)
    n = len(r)
    S = set(int(s) for s in keep_apart)
    if not S:
        return 1, 1.0

    violators = set()
    for i in range(n):
        a, b = r[i], r[(i + 1) % n]
        if a in S and b in S:
            violators.add(a)
            violators.add(b)

    score = (len(S) - len(violators)) / len(S)
    success = 1 if not violators else 0
    return success, float(max(0.0, min(1.0, score)))


def has_escort_constraint(
        route: Union[Sequence[int], np.ndarray],
        sensitive: Sequence[int],
        guards: Sequence[int],
) -> Tuple[int, float]:
    """ESCORT: every tour-neighbour of every sensitive node (S) must be a guard
    (G). Each sensitive node has two neighbour "slots" (left/right on the cyclic
    tour). Mirrors ``satisfies_escort``.

    Scoring
    -------
    score   = (# neighbour slots that are guards) / (2 * |S|)
    success = 1 iff every slot is a guard (score == 1.0).
    An empty S is vacuously satisfied -> (1, 1.0).
    """
    r = _dedup_cycle(route)
    n = len(r)
    S = set(int(s) for s in sensitive)
    G = set(int(g) for g in guards)
    if not S:
        return 1, 1.0

    idx_map = {}
    for i, v in enumerate(r):
        idx_map.setdefault(v, []).append(i)

    good = 0
    for s in S:
        positions = idx_map.get(s, [])
        if not positions:
            # A sensitive node absent from the tour touches nothing -> no
            # violation (matches the edge-scan semantics of satisfies_escort).
            good += 2
            continue
        i = positions[0]
        left = r[(i - 1) % n]
        right = r[(i + 1) % n]
        good += int(left in G) + int(right in G)

    total = 2 * len(S)
    score = good / total
    success = 1 if good == total else 0
    return success, float(max(0.0, min(1.0, score)))


def _ordered_block_match(r: List[int], seq: Sequence[int]) -> Tuple[bool, float]:
    """Match an ordered block `seq` against the cyclic 0-based tour `r`.

    Returns (is_contiguous, adjacency_fraction):
      is_contiguous       : True iff `seq` appears as a consecutive run on the
                            cyclic tour in either orientation (identical logic to
                            the generators' ``contains_ordered_block``).
      adjacency_fraction  : proportion of consecutive block pairs
                            (seq[i], seq[i+1]) that are tour edges (either
                            direction). 1.0 when fully contiguous; graded partial
                            credit otherwise. A block of length <= 1 scores 1.0.
    """
    n = len(r)
    seq = [int(x) for x in seq]
    m = len(seq)
    if m <= 1:
        return True, 1.0
    if m > n:
        return False, 0.0

    # Contiguity (either orientation) on the doubled tour.
    dbl = r + r
    fwd = seq
    bwd = list(reversed(seq))
    contig = False
    for i in range(n):
        w = dbl[i:i + m]
        if w == fwd or w == bwd:
            contig = True
            break

    # Graded adjacency: fraction of consecutive block pairs that are tour edges.
    idx_map = {}
    for idx, val in enumerate(r):
        idx_map.setdefault(val, []).append(idx)
    adj_pairs = 0
    for a, b in zip(seq[:-1], seq[1:]):
        hit = False
        for ia in idx_map.get(a, []):
            if r[(ia + 1) % n] == b or r[(ia - 1) % n] == b:
                hit = True
                break
        if hit:
            adj_pairs += 1
    score = adj_pairs / (m - 1)
    return contig, float(max(0.0, min(1.0, score)))


def has_disjunctive_subroute_constraint(
        route: Union[Sequence[int], np.ndarray],
        p1: Sequence[int],
        p2: Sequence[int],
) -> Tuple[int, float]:
    """DISJUNCTIVE_SUBROUTE: the tour must contain the ordered contiguous block
    `p1` OR the ordered contiguous block `p2` (either orientation). Mirrors
    ``satisfies_disjunctive``.

    Scoring
    -------
    success = 1 iff at least one branch is fully contiguous.
    score   = max over the two branches of the block adjacency fraction, so a
              tour that gets one branch almost contiguous still earns credit for
              the better branch.
    """
    r = _dedup_cycle(route)
    c1, s1 = _ordered_block_match(r, p1)
    c2, s2 = _ordered_block_match(r, p2)
    success = 1 if (c1 or c2) else 0
    score = max(s1, s2)
    return success, float(score)


def has_anchored_insertion_constraint(
        route: Union[Sequence[int], np.ndarray],
        block: Sequence[int],
) -> Tuple[int, float]:
    """ANCHORED_INSERTION: the tour must contain the ordered contiguous block
    `block` = [a, *payload, b] (either orientation). Mirrors
    ``satisfies_anchored_insertion``.

    Scoring
    -------
    success = 1 iff the whole block is contiguous.
    score   = fraction of consecutive block pairs that are tour edges.
    """
    r = _dedup_cycle(route)
    contig, score = _ordered_block_match(r, block)
    return (1 if contig else 0), float(score)


# ===========================================================================
# Zero-shot generalization conditions (TSP) -- second batch
# ---------------------------------------------------------------------------
# K_OF_M_EDGES (21), TWIN_SUBROUTES (22), GATEWAY_CLUSTER (23),
# K_OF_M_SUBROUTES (25). Each returns (strict_success, score in [0,1]) and
# mirrors the matching ``psi`` verifier in the data generators (see
# data_generation_code/{k_of_m_edges,twin_subroutes,gateway_cluster,
# k_of_m_subroutes}.py). K_OF_M_MIXED (26) is a conjunction of a 21-clause and
# a 25-clause; it shares the AND grammar (CondType 12) and is evaluated by
# recursion in ``eval_cond``, so it needs no verifier of its own. Routes are
# 0-based; a trailing duplicate (closed-tour marker) is ignored. The counting
# conditions score like ``has_multi_cluster_constraint`` (satisfied / m), which
# they lift the "at least N of M" quantifier from.
# ===========================================================================

def _cyclic_undirected_edges(r: List[int]) -> set:
    """Undirected edge set ``{(min, max)}`` of the cyclic 0-based tour ``r``
    (which must already have any trailing duplicate removed)."""
    n = len(r)
    edges = set()
    for i in range(n):
        a, b = r[i], r[(i + 1) % n]
        if a != b:
            edges.add((min(a, b), max(a, b)))
    return edges


def has_k_of_m_edges_constraint(
        route: Union[Sequence[int], np.ndarray],
        pairs: Sequence[Sequence[int]],
        k: int,
) -> Tuple[int, float]:
    """K_OF_M_EDGES (21): the tour must contain AT LEAST ``k`` of the ``m``
    candidate undirected edges ``pairs``. Mirrors ``k_of_m_edges.psi``.

    Scoring (mirrors ``has_multi_cluster_constraint``)
    --------------------------------------------------
    score   = (# candidate edges present in the tour) / m
    success = 1 iff (# candidate edges present) >= k.
    An empty candidate set is vacuously satisfied -> (1, 1.0).
    """
    r = _dedup_cycle(route)
    m = len(pairs)
    if m == 0:
        return 1, 1.0
    edges = _cyclic_undirected_edges(r)
    present = 0
    for uv in pairs:
        u, v = int(uv[0]), int(uv[1])
        if u != v and (min(u, v), max(u, v)) in edges:
            present += 1
    success = 1 if present >= k else 0
    return success, float(max(0.0, min(1.0, present / m)))


def has_twin_subroutes_constraint(
        route: Union[Sequence[int], np.ndarray],
        p1: Sequence[int],
        p2: Sequence[int],
) -> Tuple[int, float]:
    """TWIN_SUBROUTES (22): the tour must contain BOTH ordered contiguous
    blocks ``p1`` AND ``p2`` (each in either orientation). Mirrors
    ``twin_subroutes.psi``.

    Scoring
    -------
    success = 1 iff both blocks are fully contiguous.
    score   = mean of the two blocks' adjacency fractions (graded partial
              credit per block), so ``score == 1.0`` iff success.
    """
    r = _dedup_cycle(route)
    c1, s1 = _ordered_block_match(r, [int(x) for x in p1])
    c2, s2 = _ordered_block_match(r, [int(x) for x in p2])
    success = 1 if (c1 and c2) else 0
    return success, float(max(0.0, min(1.0, (s1 + s2) / 2.0)))


def has_k_of_m_subroutes_constraint(
        route: Union[Sequence[int], np.ndarray],
        blocks: Sequence[Sequence[int]],
        k: int,
) -> Tuple[int, float]:
    """K_OF_M_SUBROUTES (25): the tour must contain AT LEAST ``k`` of the ``m``
    ordered contiguous blocks ``blocks`` (each in either orientation). Mirrors
    ``k_of_m_subroutes.psi``.

    Scoring (mirrors ``has_multi_cluster_constraint``)
    --------------------------------------------------
    score   = (# fully-contiguous blocks) / m
    success = 1 iff (# fully-contiguous blocks) >= k.
    An empty block set is vacuously satisfied -> (1, 1.0).
    """
    r = _dedup_cycle(route)
    m = len(blocks)
    if m == 0:
        return 1, 1.0
    present = sum(
        1 for b in blocks if _ordered_block_match(r, [int(x) for x in b])[0]
    )
    success = 1 if present >= k else 0
    return success, float(max(0.0, min(1.0, present / m)))


def has_gateway_cluster_constraint(
        route: Union[Sequence[int], np.ndarray],
        cluster: Sequence[int],
        gateway: int,
) -> Tuple[int, float]:
    """GATEWAY_CLUSTER (23): the set ``cluster`` (S) must be visited as a single
    contiguous block AND the node ``gateway`` (g, which must not be in S) must
    be tour-adjacent to a member of S. Mirrors ``gateway_cluster.psi``.

    Scoring
    -------
    success = 1 iff S is contiguous, g is adjacent to some member of S, and g
              is not itself a member of S.
    score   = mean of (contiguity score, gateway-adjacency indicator), where
              the contiguity score is the largest contiguous S-block / |S|.
    """
    r = _dedup_cycle(route)
    n = len(r)
    S = [int(s) for s in cluster]
    g = int(gateway)
    S_set = set(S)

    # Contiguity of S (graded: largest contiguous S-block / |S|).
    clust_success, clust_score = has_cluster_constraint(r, S)

    # Gateway adjacency: g adjacent to >= 1 member of S on the cyclic tour.
    pos = {v: i for i, v in enumerate(r)}
    gateway_adjacent = False
    if g in pos:
        gi = pos[g]
        for s in S:
            si = pos.get(s)
            if si is not None and (gi - si) % n in (1, n - 1):
                gateway_adjacent = True
                break
    gateway_score = 1.0 if gateway_adjacent else 0.0

    success = int(bool(clust_success) and gateway_adjacent and (g not in S_set))
    score = (float(clust_score) + gateway_score) / 2.0
    return success, float(max(0.0, min(1.0, score)))


# ===========================================================================
# Zero-shot generalization conditions (TSP) -- third batch (edge CNF/DNF)
# ---------------------------------------------------------------------------
# DISJUNCTIVE_EDGE_BUNDLES (27) and EDGE_2CNF (29) share an identical Extra
# SHAPE -- a list of edge-lists [[[a,b],...], ...] -- but are semantic DUALS:
#   27 = OR over bundles, AND within a bundle  (>=1 bundle fully present)
#   29 = AND over clauses, OR within a clause  (every clause has >=1 edge)
# so they MUST be dispatched by CondType, never by shape (see the generators'
# note). ENFORCED_AND_FORBIDDEN (28) is the trained AND of ENFORCED_EDGES (10)
# and FORBIDDEN_EDGE (4); it shares the AND grammar and is evaluated by
# recursion in ``eval_cond``, so it needs no verifier here. Each returns
# (strict_success, score in [0,1]) and mirrors the matching ``psi`` in
# data_generation_code/{disjunctive_edge_bundles,edge_2cnf}.py. Routes are
# 0-based; a trailing duplicate (closed-tour marker) is ignored.
# ===========================================================================

def _edge_present(edges: set, uv) -> bool:
    """True iff the undirected edge ``uv`` is in the cyclic tour edge set."""
    u, v = int(uv[0]), int(uv[1])
    return u != v and (min(u, v), max(u, v)) in edges


def has_disjunctive_edge_bundles_constraint(
        route: Union[Sequence[int], np.ndarray],
        bundles: Sequence[Sequence[Sequence[int]]],
) -> Tuple[int, float]:
    """DISJUNCTIVE_EDGE_BUNDLES (27): the tour must FULLY contain at least one
    bundle -- every edge of some bundle is present (OR over bundles, AND within
    a bundle). Mirrors ``disjunctive_edge_bundles.psi``.

    Scoring
    -------
    success = 1 iff some bundle is fully present.
    score   = max over bundles of (edges of that bundle present / |bundle|), so
              the closest-to-complete bundle earns partial credit. score == 1.0
              iff success. Empty bundle list -> (1, 1.0).
    """
    r = _dedup_cycle(route)
    if not bundles:
        return 1, 1.0
    edges = _cyclic_undirected_edges(r)
    best = 0.0
    success = 0
    for bundle in bundles:
        m = len(bundle)
        if m == 0:  # vacuously full
            best, success = 1.0, 1
            continue
        present = sum(1 for uv in bundle if _edge_present(edges, uv))
        best = max(best, present / m)
        if present == m:
            success = 1
    return success, float(max(0.0, min(1.0, best)))


def has_edge_2cnf_constraint(
        route: Union[Sequence[int], np.ndarray],
        clauses: Sequence[Sequence[Sequence[int]]],
) -> Tuple[int, float]:
    """EDGE_2CNF (29): every clause must have AT LEAST ONE of its candidate
    edges present (AND over clauses, OR within a clause). Mirrors
    ``edge_2cnf.psi``.

    Scoring
    -------
    success = 1 iff every clause is satisfied (>= 1 edge present).
    score   = (# satisfied clauses) / (# clauses). score == 1.0 iff success.
              Empty clause list -> (1, 1.0).
    """
    r = _dedup_cycle(route)
    if not clauses:
        return 1, 1.0
    edges = _cyclic_undirected_edges(r)
    satisfied = sum(
        1 for clause in clauses if any(_edge_present(edges, uv) for uv in clause)
    )
    m = len(clauses)
    success = 1 if satisfied == m else 0
    return success, float(max(0.0, min(1.0, satisfied / m)))


# ===========================================================================
# Relabelled-id support (relabel.py NodeIdx field)
# ===========================================================================
#
# relabel.py rewrites the natural-language `command` and the `Extra` field so
# node references use a per-instance random label, while the `output` route
# stays in canonical 1..N ids. To evaluate a relabelled `Extra` against a
# canonical route we invert each *node* label back to its canonical id and
# then run the existing (canonical) constraint logic unchanged.
#
# The inversion is deliberately done per-condition at the *node-id* level
# rather than by mirroring relabel.py's positional masks: that way a
# relabel.py bug (e.g. it rewrites the FIXED_GAP distance parameter as if it
# were a node id) shows up as a constraint failure instead of being silently
# undone by a symmetric inverse. We do NOT assume relabel.py is correct.

def build_label_to_canonical(node_idx):
    """Inverse of relabel.py's NodeIdx mapping.

    relabel.py prepends ``NodeIdx m(1) m(2) ... m(N)`` where ``m(p)`` is the
    random label assigned to *canonical* node ``p`` (1-based). As a 0-based
    sequence ``node_idx[j]`` is therefore the label of canonical node
    ``j + 1``. Returns ``{label: canonical_id_1based}``.

    relabel.py is NOT trusted: a corrupt / non-injective NodeIdx (duplicate
    labels, non-integers, empty) raises ValueError so callers surface the
    data error rather than silently mis-scoring.
    """
    if node_idx is None:
        raise ValueError("node_idx is None")
    seq = list(node_idx)
    if len(seq) == 0:
        raise ValueError("node_idx is empty")
    inv = {}
    for j, raw in enumerate(seq):
        try:
            label = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"NodeIdx[{j}] is not an integer: {raw!r}")
        if label in inv:
            raise ValueError(
                f"NodeIdx is not injective: label {label} maps to canonical "
                f"nodes {inv[label]} and {j + 1}"
            )
        inv[label] = j + 1
    return inv


def _make_to_canonical(node_idx):
    """Return ``f(extra_id) -> canonical_id_1based``.

    Legacy (``node_idx is None``): identity — the Extra already uses canonical
    1-based ids. Relabel mode: invert the random label back to its canonical
    id; an Extra label absent from NodeIdx raises ValueError (relabel.py /
    dataset inconsistency).
    """
    if node_idx is None:
        return lambda v: int(v)
    inv = build_label_to_canonical(node_idx)

    def to_canonical(v):
        iv = int(v)
        if iv not in inv:
            raise ValueError(
                f"Extra references label {iv} with no NodeIdx entry "
                f"(relabel.py / dataset inconsistency)"
            )
        return inv[iv]

    return to_canonical


def _xform_gap_objective(obj, to_c):
    """Map only the *node* ids of a FIXED_GAP objective through ``to_c``.

    Accepted forms (see ``has_gap_constraints`` and the gap generator):
      ``[a, b]``     -> both are node ids
      ``[a, b, N]``  -> a, b are node ids; N is the gap parameter (NOT a node)
    A list of such rows is mapped element-wise. The gap generator emits the
    3-item ``a b N`` form, so N is left untouched on purpose: a relabel.py
    bug that rewrites N (it currently does) then surfaces as a constraint
    failure instead of being silently inverted away.
    """
    if len(obj) > 0 and isinstance(obj[0], (list, tuple)):
        return [_xform_gap_objective(list(row), to_c) for row in obj]
    if len(obj) == 2:
        return [to_c(obj[0]), to_c(obj[1])]
    if len(obj) == 3:
        return [to_c(obj[0]), to_c(obj[1]), obj[2]]
    return list(obj)


def eval_cond(route, condition, condition_type, node_idx=None):
	"""Evaluate one TSP condition on a (canonical, 0-based) route.

	Parameters
	----------
	route : sequence of int
		Canonical 0-based node ids the diffusion model emits (value ``v`` ==
		canonical node ``v + 1``). This is *not* relabelled.
	condition : sequence with the Extra string at ``condition[0]``.
	condition_type : ConditionType | int | tensor / numpy scalar.
	node_idx : optional sequence of int
		The per-instance ``NodeIdx`` field written by relabel.py: a length-N
		permutation where ``node_idx[j]`` is the random label of canonical
		node ``j + 1``. When given, every *node* id in the (relabelled) Extra
		is inverted back to its canonical id before the constraint is checked;
		non-node parameters (gap distance, MULTI_CLUSTER threshold, AND
		sub-types) are left untouched. When ``None`` (legacy), the Extra is
		assumed already canonical and behaviour is unchanged.

	Returns
	-------
	(strict_success, score) : (int, float)
	"""
	# Normalise condition_type: accept tensors, numpy scalars, enums, or plain ints.
	if hasattr(condition_type, 'item'):
		condition_type = condition_type.item()
	if hasattr(condition_type, 'value'):  # ConditionType enum member
		condition_type = condition_type.value
	condition_type = int(condition_type)

	# STANDARD (unconditional) samples have no constraint to evaluate.
	if condition_type == ConditionType.STANDARD.value:
		return 1, 1.0

	# Relabel support: map each Extra node label back to its canonical id.
	# Legacy callers (node_idx=None) get an identity transform, so behaviour
	# is byte-for-byte unchanged when no NodeIdx is supplied.
	to_c = _make_to_canonical(node_idx)

	if condition_type == ConditionType.FIXED_ROUTE.value:
		required = [to_c(r) - 1 for r in extract_list(condition[0])]
		all_success, avg_score = evaluate_route_coverage(route, required)
	elif condition_type == ConditionType.NOT_SUBROUTE.value:
		required = [to_c(r) - 1 for r in extract_list(condition[0])]
		eval_res = evaluate_route_coverage(route, required)
		# For NOT_SUBROUTE, invert both success and score (high adjacency_acc = bad for this condition)
		strict_success, adjacency_acc = eval_res
		inverted_success = 1 - strict_success
		all_success, avg_score = inverted_success, 1 - adjacency_acc
	elif condition_type == ConditionType.FIXED_GAP.value:
		objective = np.array(_xform_gap_objective(extract_list(condition[0]), to_c))
		all_success, avg_score = has_gap_constraints(np.asarray(route) + 1, objective)
	elif condition_type == ConditionType.FORBIDDEN_EDGE.value:
		forbidden = [(to_c(a) - 1, to_c(b) - 1) for a, b in extract_list(condition[0])]
		all_success, avg_score = has_no_forbidden_edges(route, forbidden)

	elif condition_type == ConditionType.CLUSTER.value:
		cluster = [to_c(c) - 1 for c in extract_list(condition[0])]
		all_success, avg_score = has_cluster_constraint(route, cluster)
	elif condition_type == ConditionType.ANTI_CLUSTER.value:
		cluster = [to_c(c) - 1 for c in extract_list(condition[0])]
		eval_res = has_cluster_constraint(route, cluster)
		# Invert both success and score (high clustering score = bad for this condition)
		strict_success, score = eval_res
		inverted_success = 1 - strict_success
		all_success, avg_score = inverted_success, 1 - score
	elif condition_type == ConditionType.MULTI_CLUSTER.value:
		n_required, clusters = extract_scalar_and_list_of_lists(condition[0])
		clusters = [[to_c(c) - 1 for c in cl] for cl in clusters]
		all_success, avg_score = has_multi_cluster_constraint(route, n_required, clusters)
	elif condition_type == ConditionType.SUBSET_BETWEEN.value:
		end_a, end_b, intermediates = extract_mixed(condition[0])

		endpoints = [to_c(ep) - 1 for ep in [end_a, end_b]]  # Convert to 0-based indexing
		intermediates = [to_c(im) - 1 for im in intermediates]  #
		all_success, avg_score = are_nodes_between(list(route), endpoints, intermediates)

	elif condition_type == ConditionType.ENFORCED_EDGES.value:
		required = [(to_c(a) - 1, to_c(b) - 1) for a, b in extract_list(condition[0])]
		all_success, avg_score = has_required_edges(route, required)

	elif condition_type == ConditionType.OR_CONSTRAINT.value:
		text_list = extract_list(condition[0])
		anchor, options = text_list[0], text_list[1:]
		anchor = to_c(anchor) - 1
		options = [to_c(opt) - 1 for opt in options]
		all_success, avg_score = is_connected(route, anchor, options)


	elif condition_type in (ConditionType.AND.value, ConditionType.K_OF_M_MIXED.value,
	                        ConditionType.ENFORCED_AND_FORBIDDEN.value):
		# AND (12), K_OF_M_MIXED (26) and ENFORCED_AND_FORBIDDEN (28) share the
		# same "<sub_ct> <extra> AND <sub_ct> <extra>" grammar: a conjunction
		# evaluated by recursing per sub-CondType (26 = K_OF_M_EDGES 21 AND
		# K_OF_M_SUBROUTES 25; 28 = ENFORCED_EDGES 10 AND FORBIDDEN_EDGE 4).
		# Success iff every clause holds; score is the mean of the clause scores.
		sub_conditions = parse_and_condition(condition[0])
		results = [eval_cond(route, [sub_cdata], sub_ctype, node_idx=node_idx) for sub_ctype, sub_cdata in sub_conditions]
		all_success = int(all(r[0] == 1 for r in results))
		avg_score = sum(r[1] for r in results) / len(results)

	elif condition_type == ConditionType.DISPERSION.value:
		# Extra <S> : a flat list of node ids that must be mutually non-adjacent.
		keep_apart = [to_c(s) - 1 for s in extract_list(condition[0])]
		all_success, avg_score = has_dispersion_constraint(route, keep_apart)

	elif condition_type == ConditionType.DISJUNCTIVE_SUBROUTE.value:
		# Extra [P1, P2] : two ordered subroutes; the tour must contain one.
		branches = extract_list(condition[0])
		if len(branches) != 2 or not all(isinstance(b, (list, tuple)) for b in branches):
			raise ValueError(f"DISJUNCTIVE_SUBROUTE Extra must be [P1, P2], got {branches!r}")
		p1 = [to_c(x) - 1 for x in branches[0]]
		p2 = [to_c(x) - 1 for x in branches[1]]
		all_success, avg_score = has_disjunctive_subroute_constraint(route, p1, p2)

	elif condition_type == ConditionType.ESCORT.value:
		# Extra [S, G] : sensitive nodes S, guard nodes G. Every neighbour of
		# each S node must be a guard.
		groups = extract_list(condition[0])
		if len(groups) != 2 or not all(isinstance(g, (list, tuple)) for g in groups):
			raise ValueError(f"ESCORT Extra must be [S, G], got {groups!r}")
		sensitive = [to_c(x) - 1 for x in groups[0]]
		guards = [to_c(x) - 1 for x in groups[1]]
		all_success, avg_score = has_escort_constraint(route, sensitive, guards)

	elif condition_type == ConditionType.ANCHORED_INSERTION.value:
		# Extra [a, payload, b] : contiguous ordered block a - payload... - b.
		parsed = extract_list(condition[0])
		if len(parsed) != 3 or not isinstance(parsed[1], (list, tuple)):
			raise ValueError(f"ANCHORED_INSERTION Extra must be [a, payload, b], got {parsed!r}")
		a_node, payload, b_node = parsed
		block = [to_c(a_node) - 1] + [to_c(x) - 1 for x in payload] + [to_c(b_node) - 1]
		all_success, avg_score = has_anchored_insertion_constraint(route, block)

	elif condition_type == ConditionType.K_OF_M_EDGES.value:
		# Extra [[[u1, v1], ...], k] : at least k of the m candidate edges.
		# Edge endpoints are node ids (inverted); k is a literal count.
		parsed = extract_list(condition[0])
		if len(parsed) != 2 or not isinstance(parsed[0], (list, tuple)):
			raise ValueError(f"K_OF_M_EDGES Extra must be [[[u, v], ...], k], got {parsed!r}")
		pairs_1b, k = parsed
		pairs = [(to_c(u) - 1, to_c(v) - 1) for (u, v) in pairs_1b]
		all_success, avg_score = has_k_of_m_edges_constraint(route, pairs, int(k))

	elif condition_type == ConditionType.TWIN_SUBROUTES.value:
		# Extra [P1, P2] : both ordered contiguous blocks must appear.
		branches = extract_list(condition[0])
		if len(branches) != 2 or not all(isinstance(b, (list, tuple)) for b in branches):
			raise ValueError(f"TWIN_SUBROUTES Extra must be [P1, P2], got {branches!r}")
		p1 = [to_c(x) - 1 for x in branches[0]]
		p2 = [to_c(x) - 1 for x in branches[1]]
		all_success, avg_score = has_twin_subroutes_constraint(route, p1, p2)

	elif condition_type == ConditionType.GATEWAY_CLUSTER.value:
		# Extra [S, g] : S contiguous and gateway g adjacent to a member of S.
		# S and g are all node ids (inverted); there is no non-node parameter.
		parsed = extract_list(condition[0])
		if len(parsed) != 2 or not isinstance(parsed[0], (list, tuple)) \
				or isinstance(parsed[1], (list, tuple)):
			raise ValueError(f"GATEWAY_CLUSTER Extra must be [S, g], got {parsed!r}")
		S_1b, g_1b = parsed
		cluster = [to_c(s) - 1 for s in S_1b]
		gateway = to_c(g_1b) - 1
		all_success, avg_score = has_gateway_cluster_constraint(route, cluster, gateway)

	elif condition_type == ConditionType.K_OF_M_SUBROUTES.value:
		# Extra [[P1, P2, ...], k] : at least k of the m ordered blocks.
		# Block members are node ids (inverted); k is a literal count.
		parsed = extract_list(condition[0])
		if len(parsed) != 2 or not isinstance(parsed[0], (list, tuple)) \
				or not all(isinstance(b, (list, tuple)) for b in parsed[0]):
			raise ValueError(f"K_OF_M_SUBROUTES Extra must be [[P1, ...], k], got {parsed!r}")
		blocks_1b, k = parsed
		blocks = [[to_c(x) - 1 for x in b] for b in blocks_1b]
		all_success, avg_score = has_k_of_m_subroutes_constraint(route, blocks, int(k))

	elif condition_type == ConditionType.DISJUNCTIVE_EDGE_BUNDLES.value:
		# Extra [[[a, b], ...], ...] : list of bundles (each a list of edges);
		# the tour must fully contain >= 1 bundle (OR over bundles, AND within).
		bundles_1b = extract_list(condition[0])
		if not bundles_1b or not all(isinstance(b, (list, tuple)) for b in bundles_1b):
			raise ValueError(f"DISJUNCTIVE_EDGE_BUNDLES Extra must be a list of edge-lists, got {bundles_1b!r}")
		bundles = [[(to_c(u) - 1, to_c(v) - 1) for (u, v) in bundle] for bundle in bundles_1b]
		all_success, avg_score = has_disjunctive_edge_bundles_constraint(route, bundles)

	elif condition_type == ConditionType.EDGE_2CNF.value:
		# Extra [[[a, b], ...], ...] : list of clauses (each a list of edges);
		# every clause must have >= 1 edge present (AND over clauses, OR within).
		# NOTE: identical Extra shape to CondType 27 but DUAL semantics.
		clauses_1b = extract_list(condition[0])
		if not clauses_1b or not all(isinstance(c, (list, tuple)) for c in clauses_1b):
			raise ValueError(f"EDGE_2CNF Extra must be a list of edge-lists, got {clauses_1b!r}")
		clauses = [[(to_c(u) - 1, to_c(v) - 1) for (u, v) in clause] for clause in clauses_1b]
		all_success, avg_score = has_edge_2cnf_constraint(route, clauses)

	else:
		raise NotImplementedError("Only FIXED_ROUTE and FIXED_GAP condition types are supported in eval_cond. "
		                          "The given condition type is {}".format(condition_type))
	all_success = int(all_success)  # Ensure it's an int (0 or 1)
	avg_score = float(avg_score)  # Ensure it's a float
	return all_success, avg_score
