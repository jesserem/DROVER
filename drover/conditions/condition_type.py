from enum import Enum

class ConditionType(Enum):
    STANDARD = 1
    FIXED_ROUTE = 2
    FIXED_GAP = 3
    FORBIDDEN_EDGE = 4
    CLUSTER = 5
    OR_CONSTRAINT = 6
    NOT_SUBROUTE = 7
    SUBSET_BETWEEN = 8
    ANTI_CLUSTER = 9
    ENFORCED_EDGES = 10
    MULTI_CLUSTER = 11
    AND = 12

    # --- Zero-shot generalization conditions (TSP) --------------------------
    DISPERSION = 13             # no two members of a set S may be tour-adjacent
    DISJUNCTIVE_SUBROUTE = 14   # tour contains ordered block P1 OR ordered block P2
    ESCORT = 15                 # every neighbour of each sensitive node is a guard
    ANCHORED_INSERTION = 16     # contiguous ordered block  a - payload... - b

    # --- Zero-shot generalization conditions (TSP), second batch ------------
    # Counting quantifiers and self-conjunctions lifted onto the trained
    # primitives (see data_generation_code/{k_of_m_edges,twin_subroutes,
    # gateway_cluster,k_of_m_subroutes,k_of_m_mixed}.py). CondType 24 is
    # intentionally unused here so the ids match those data generators.
    K_OF_M_EDGES = 21           # tour contains >= k of m candidate edges
    TWIN_SUBROUTES = 22         # tour contains BOTH ordered blocks P1 and P2
    GATEWAY_CLUSTER = 23        # set S contiguous AND gateway g adjacent to an S member
    K_OF_M_SUBROUTES = 25       # tour contains >= k of m ordered blocks
    K_OF_M_MIXED = 26           # (>= k_e of m_e edges) AND (>= k_s of m_s subroutes)
    # 27 and 29 share the same Extra SHAPE (a list of edge-lists) but are
    # semantic DUALS -- dispatch by CondType, never by shape.
    DISJUNCTIVE_EDGE_BUNDLES = 27  # >=1 bundle fully present (OR over bundles, AND within)
    ENFORCED_AND_FORBIDDEN = 28    # required edges present AND forbidden edges absent (10 AND 4)
    EDGE_2CNF = 29                 # every clause has >=1 edge present (AND over clauses, OR within)

    CVRP_SUBROUTE = 50          # contiguous customer segment in some route, in order
    # Vehicle assignment
    CVRP_SAME_ROUTE = 51        # set of customers all on the same vehicle
    CVRP_DIFFERENT_ROUTES = 52  # set of customers on pairwise different vehicles
    # Global structure
    CVRP_ROUTE_COUNT = 53       # at most K vehicles used
    # Position within a route
    CVRP_FIRST_IN_ROUTE = 54     # customer x is first in its route (right after depot)
    CVRP_LAST_IN_ROUTE = 55     # customer x is last in its route (right before depot)
    # Edge constraints (intra-route only — depot-touching edges excluded)
    CVRP_FORBIDDEN_EDGE = 56    # listed customer-customer edges may not appear in any route
    CVRP_ENFORCED_EDGES = 57    # listed customer-customer edges must each appear in some route
    CVRP_OR_CONSTRAINT = 58     # anchor customer adjacent to one of two options in some route

    # --- Zero-shot generalization conditions (CVRP) -------------------------
    # Logical compositions of the trained CVRP primitives, held out from
    # training (data_generation_cvrp/cvrp_zero_shot.py). Each is a DNF over
    # the primitives above; see cvrp_eval_util.cvrp_zero_shot_branches.
    CVRP_EDGE_2CNF = 60             # every clause has >= 1 of its edges in some route
    CVRP_K_OF_M_EDGES = 61          # >= k of m candidate edges in some route
    CVRP_DISJUNCTIVE_SUBROUTE = 62  # segment P1 OR segment P2 contiguous in some route
    CVRP_EDGE_BUNDLES = 63          # >= 1 bundle of edges fully present
    CVRP_TOGETHER_APART = 64        # set T on one vehicle AND set A off that vehicle
    CVRP_VEHICLE_OR = 65            # anchor shares a vehicle with a OR with b
    CVRP_ROUTE_START = 66           # a route opens with segment a, b, c (either end)
    CVRP_K_OF_M_FIRST = 67          # >= k of m customers depot-adjacent
    # Second batch: OR, counting and negation over one trained primitive.
    CVRP_GROUP_OR = 68              # set G1 on one vehicle OR set G2 on one vehicle
    CVRP_K_OF_M_SAME = 69           # >= k of m customers share the anchor's vehicle
    CVRP_EDGE_OR = 70               # edge e1 OR edge e2 (no shared customer)
    CVRP_FIRST_OR = 71              # customer a OR customer b depot-adjacent
    CVRP_NOT_BOTH_EDGES = 72        # NOT (e1 AND e2)
    CVRP_DIFFERENT_OR = 73          # anchor not on a vehicle with both a and b
    # Third batch: OR across two different primitives, one option suffices.
    CVRP_SAME_OR_EDGE = 74          # k and a on one vehicle OR edge (b, c) used
    CVRP_SUBROUTE_OR_SAME = 75      # segment a-b-c contiguous OR d and e on one vehicle
    CVRP_PAIR_AMONG_THREE = 76      # at least two of a, b, c share a vehicle
    # Fourth batch (blind < .25, DROVER > .8 criterion): three-option variants
    # of the passing operators, and counting over Same Route pairs.
    CVRP_K_OF_M_SAME_PAIRS = 77     # at least 2 of 3 pairs each share a vehicle
    CVRP_VEHICLE_OR_3 = 78          # k shares a vehicle with a, b or c
    CVRP_GROUP_OR_3 = 79            # one of three pairs shares a vehicle
    CVRP_EDGE_OR_3 = 80             # at least one of three edges

    MIS_FORCED_INCLUSION = 101
    MIS_FORBIDDEN_NODES = 102
    MIS_MUTUAL_EXCLUSION = 103

    MIS_NODES_AT_LEAST_K = 104
    MIS_NODES_EXACTLY_K = 105
    MIS_NODES_AT_MOST_K = 106
    MIS_DISJUNCTIVE_OPEN = 107

    # --- Zero-shot generalization conditions (MIS) --------------------------
    # Logical compositions of the trained MIS primitives, held out from
    # training (data_generation_mis/mis_zero_shot.py). Each is a DNF over the
    # primitives above; see mis_eval_util.mis_zero_shot_branches.
    MIS_EXCLUSION_OR = 120           # <= 1 of G1 OR <= 1 of G2
    MIS_FORCED_BUNDLE_OR = 121       # (a AND b) selected OR (c AND d) selected
    MIS_IMPLICATION = 122            # a selected -> b selected
    MIS_FORCED_AND_FORBIDDEN = 123   # F selected AND B not selected
    MIS_RANGE_COUNT = 124            # k_lo <= |S cap M| <= k_hi
    MIS_FORBIDDEN_BUNDLE_OR = 125    # (a, b) both out OR (c, d) both out
    MIS_COUNT_OR = 126               # >= k of M1 OR >= k of M2
    MIS_FORBIDDEN_AND_AT_LEAST = 127 # a not selected AND >= k of M
    # Second batch: inclusion-only compositions (a blind solver satisfies them
    # by chance almost never).
    MIS_ANCHORED_OR = 128            # a selected AND (b OR c selected)
    MIS_GROUP_COVER = 129            # >= 1 of every group
    MIS_FORCED_AND_AT_LEAST = 130    # F selected AND >= k of M
    MIS_COUNT_AND = 131              # >= k of M1 AND >= k of M2
    MIS_K_OF_GROUPS = 132            # >= 1 of at least k of the groups
    MIS_EXACTLY_ONE_EACH = 133       # exactly 1 of every group
    # Third batch: inclusion-only ORs whose options are single trained
    # primitives (one option suffices; the ANDs of batch 2 all failed).
    MIS_FORCED_OR_COUNT = 134        # a selected OR >= k of M
    MIS_FORCED_OR_PAIR = 135         # a selected OR (b AND c selected)
    MIS_PAIR_OR_COUNT = 136          # (a AND b selected) OR >= k of M
    MIS_K_OF_PAIRS = 137             # at least one pair fully selected
    MIS_FORCED_OR_EXACT = 138        # a selected OR exactly k of M
    MIS_FORBIDDEN_OR_COUNT = 139     # all of B left out OR >= k of M
    MIS_FORCED2_OR_COUNT = 140       # a OR b OR >= k of M
    MIS_FORCED_OR_RANGE = 141        # a OR k_lo <= |S cap M| <= k_hi
    MIS_FORCED2_OR_EXACT = 142       # a OR b OR exactly k of M


    @property
    def label(self):
        return self.name.lower()
