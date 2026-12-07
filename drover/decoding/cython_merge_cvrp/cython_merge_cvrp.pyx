"""
Patched cython merge with proper singleton handling.

Bug fix:
  For a singleton chain, cap_left and cap_right both refer to the same single
  customer's two abstract ports. The original code's CC-merge cap check uses
  `if u == begin_u: touch_u_cap = capped_left[u]`, which for a singleton
  always reads cap_left and never tries cap_right. If a DC edge has already
  set cap_left[u]=1, the CC merge is wrongly rejected.

  The fix:
    (1) For singletons, the cap check is "all ports used?" (cap_left AND
        cap_right both 1), not "wanted port used?".
    (2) After accepting a singleton merge, the new chain's cap on the
        singleton's side must be `cap_left[u] | cap_right[u]` — i.e.,
        "did u have *any* DC?" — because the DC could have been placed
        on either of the singleton's interchangeable ports.
"""
import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport sqrt


@cython.boundscheck(False)
@cython.wraparound(False)
cpdef merge_cvrp_cython(
    double[:, :] coords,
    double[:, :] adj_mat,
    double[:]    demands,
    double       capacity,
    bint         no_dist_div=False,
):
    cdef long N_full = coords.shape[0]
    cdef long N_cust = N_full - 1
    cdef long i, j, idx, e
    cdef np.int64_t edge_idx
    cdef int u, v
    cdef int begin_u, end_u, begin_v, end_v
    cdef double dx, dy, dist
    cdef double a_ij
    cdef double depot_score
    cdef long n_cc, n_dc, n_edges
    cdef long merge_iterations = 0
    cdef int new_root
    cdef np.uint8_t new_left_cap, new_right_cap
    cdef np.uint8_t touch_u_cap, touch_v_cap
    cdef np.uint8_t u_singleton, v_singleton
    cdef np.uint8_t u_dc_any, v_dc_any
    cdef double new_demand

    cdef int[:] route_begin = np.arange(N_cust, dtype='int32')
    cdef int[:] route_end   = np.arange(N_cust, dtype='int32')
    cdef double[:] chain_demand = np.zeros(N_cust, dtype=np.float64)
    cdef np.uint8_t[:] capped_left  = np.zeros(N_cust, dtype=np.uint8)
    cdef np.uint8_t[:] capped_right = np.zeros(N_cust, dtype=np.uint8)
    cdef int[:, :] nbr = np.full((N_cust, 2), -1, dtype=np.int32)
    cdef int[:] nbr_count = np.zeros(N_cust, dtype=np.int32)

    for i in range(N_cust):
        chain_demand[i] = demands[i + 1]

    n_cc = N_cust * (N_cust - 1) // 2
    n_dc = N_cust
    n_edges = n_cc + n_dc

    cdef np.ndarray[np.int32_t, ndim=1] edge_u_arr = np.empty(n_edges, dtype=np.int32)
    cdef np.ndarray[np.int32_t, ndim=1] edge_v_arr = np.empty(n_edges, dtype=np.int32)
    cdef np.ndarray[np.float64_t, ndim=1] edge_score = np.empty(n_edges, dtype=np.float64)
    cdef int[:]    edge_u_v = edge_u_arr
    cdef int[:]    edge_v_v = edge_v_arr
    cdef double[:] edge_s_v = edge_score

    e = 0
    for i in range(N_cust):
        for j in range(i + 1, N_cust):
            a_ij = adj_mat[i + 1, j + 1] + adj_mat[j + 1, i + 1]
            if no_dist_div:
                edge_s_v[e] = a_ij
            else:
                dx = coords[i + 1, 0] - coords[j + 1, 0]
                dy = coords[i + 1, 1] - coords[j + 1, 1]
                dist = sqrt(dx * dx + dy * dy)
                if dist < 1e-12:
                    edge_s_v[e] = a_ij * 1e12
                else:
                    edge_s_v[e] = a_ij / dist
            edge_u_v[e] = <int>i
            edge_v_v[e] = <int>j
            e += 1
    for j in range(N_cust):
        a_ij = adj_mat[0, j + 1] + adj_mat[j + 1, 0]
        if no_dist_div:
            depot_score = a_ij
        else:
            dx = coords[0, 0] - coords[j + 1, 0]
            dy = coords[0, 1] - coords[j + 1, 1]
            dist = sqrt(dx * dx + dy * dy)
            if dist < 1e-12:
                depot_score = a_ij * 1e12
            else:
                depot_score = a_ij / dist
        edge_u_v[e] = -1
        edge_v_v[e] = <int>j
        edge_s_v[e] = depot_score
        e += 1

    cdef np.ndarray[np.int64_t, ndim=1] order = np.argsort(-edge_score, kind='stable')
    cdef np.int64_t[:] order_v = order

    for idx in range(n_edges):
        edge_idx = order_v[idx]
        u = edge_u_v[edge_idx]
        v = edge_v_v[edge_idx]
        merge_iterations += 1

        if u == -1:
            # depot-customer edge: only valid if v is at a chain endpoint
            begin_v = find_begin(route_begin, v)
            end_v   = find_end(route_end,   v)
            if v == begin_v and capped_left[begin_v] == 0:
                capped_left[begin_v] = 1
            elif v == end_v and capped_right[begin_v] == 0:
                capped_right[begin_v] = 1
            else:
                continue
            if _all_capped(route_begin, capped_left, capped_right, N_cust):
                break
            continue

        # customer-customer edge
        begin_u = find_begin(route_begin, u)
        end_u   = find_end(route_end,   u)
        begin_v = find_begin(route_begin, v)
        end_v   = find_end(route_end,   v)

        if begin_u == begin_v:
            continue
        if u != begin_u and u != end_u:
            continue
        if v != begin_v and v != end_v:
            continue

        # ---- BUG FIX: singleton-aware cap check ----
        u_singleton = (begin_u == end_u)
        v_singleton = (begin_v == end_v)

        if u_singleton:
            # singleton has 2 interchangeable ports; merge OK iff at least one is free
            if capped_left[begin_u] and capped_right[begin_u]:
                continue
            touch_u_cap = 0
        else:
            if u == begin_u:
                touch_u_cap = capped_left[begin_u]
            else:
                touch_u_cap = capped_right[begin_u]

        if v_singleton:
            if capped_left[begin_v] and capped_right[begin_v]:
                continue
            touch_v_cap = 0
        else:
            if v == begin_v:
                touch_v_cap = capped_left[begin_v]
            else:
                touch_v_cap = capped_right[begin_v]

        if touch_u_cap or touch_v_cap:
            continue

        # tolerance of 1e-6 absorbs float32 quantization noise from upstream
        # demand normalisation; 1e-9 was too tight for fp32-stored demands.
        if chain_demand[begin_u] + chain_demand[begin_v] > capacity + 1e-6:
            continue

        # ---- Accept ----
        new_demand = chain_demand[begin_u] + chain_demand[begin_v]

        # For singletons, "did u/v have any DC?" — the DC could be on either port
        u_dc_any = capped_left[begin_u] | capped_right[begin_u]
        v_dc_any = capped_left[begin_v] | capped_right[begin_v]

        if u == begin_u and v == end_v:
            # case 1
            route_begin[begin_u] = begin_v
            route_end[end_v]     = end_u
            new_root = begin_v
            # new chain spatial: [v_chain (left) | u_chain (right)]
            if v_singleton:
                new_left_cap = v_dc_any
            else:
                new_left_cap = capped_left[begin_v]
            if u_singleton:
                new_right_cap = u_dc_any
            else:
                new_right_cap = capped_right[begin_u]

        elif u == end_u and v == begin_v:
            # case 2
            route_begin[begin_v] = begin_u
            route_end[end_u]     = end_v
            new_root = begin_u
            if u_singleton:
                new_left_cap = u_dc_any
            else:
                new_left_cap = capped_left[begin_u]
            if v_singleton:
                new_right_cap = v_dc_any
            else:
                new_right_cap = capped_right[begin_v]

        elif u == begin_u and v == begin_v:
            # case 3: both at LEFT, reverse v_chain
            route_begin[begin_u] = end_v
            route_begin[begin_v] = end_v
            route_begin[end_v]   = end_v
            route_end[end_v]     = end_u
            route_end[begin_v]   = end_u
            new_root = end_v
            # new chain: [v reversed (left) | u_chain (right)]
            # left is v_chain's RIGHT (capped_right[begin_v]), but for singleton it's any DC
            if v_singleton:
                new_left_cap = v_dc_any
            else:
                new_left_cap = capped_right[begin_v]
            if u_singleton:
                new_right_cap = u_dc_any
            else:
                new_right_cap = capped_right[begin_u]

        else:  # u == end_u and v == end_v
            # case 4: both at RIGHT, reverse v_chain
            route_end[end_u]     = begin_v
            route_begin[begin_v] = begin_u
            route_begin[end_v]   = begin_u
            route_end[end_v]     = begin_v
            route_end[begin_v]   = begin_v
            new_root = begin_u
            if u_singleton:
                new_left_cap = u_dc_any
            else:
                new_left_cap = capped_left[begin_u]
            if v_singleton:
                new_right_cap = v_dc_any
            else:
                new_right_cap = capped_left[begin_v]

        chain_demand[new_root] = new_demand
        capped_left[new_root]  = new_left_cap
        capped_right[new_root] = new_right_cap

        nbr[u, nbr_count[u]] = v
        nbr_count[u] += 1
        nbr[v, nbr_count[v]] = u
        nbr_count[v] += 1

        if _all_capped(route_begin, capped_left, capped_right, N_cust):
            break

    return _emit_route(N_full, N_cust, nbr, nbr_count, merge_iterations)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint _all_capped(int[:] route_begin,
                      np.uint8_t[:] capped_left, np.uint8_t[:] capped_right,
                      long N_cust):
    cdef long i
    cdef int b
    for i in range(N_cust):
        b = find_begin(route_begin, <int>i)
        if capped_left[b] == 0 or capped_right[b] == 0:
            return False
    return True


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _emit_route(long N_full, long N_cust,
                 int[:, :] nbr, int[:] nbr_count,
                 long merge_iterations):
    cdef np.ndarray[np.uint8_t, ndim=1] visited = np.zeros(N_cust, dtype=np.uint8)
    cdef np.uint8_t[:] vis = visited
    cdef list route = [0]
    cdef long i
    cdef int prev, curr, nxt, n0, n1

    for i in range(N_cust):
        if vis[i]:
            continue
        if nbr_count[i] >= 2:
            continue
        prev = -1
        curr = <int>i
        while True:
            vis[curr] = 1
            route.append(curr + 1)
            n0 = nbr[curr, 0]
            n1 = nbr[curr, 1]
            nxt = -1
            if n0 != -1 and n0 != prev:
                nxt = n0
            elif n1 != -1 and n1 != prev:
                nxt = n1
            if nxt == -1 or vis[nxt]:
                break
            prev = curr
            curr = nxt
        route.append(0)

    for i in range(N_cust):
        if vis[i]:
            continue
        prev = -1
        curr = <int>i
        while not vis[curr]:
            vis[curr] = 1
            route.append(curr + 1)
            n0 = nbr[curr, 0]
            n1 = nbr[curr, 1]
            nxt = -1
            if n0 != -1 and n0 != prev:
                nxt = n0
            elif n1 != -1 and n1 != prev:
                nxt = n1
            if nxt == -1:
                break
            prev = curr
            curr = nxt
        route.append(0)

    cdef np.ndarray[np.int32_t, ndim=1] route_arr = np.asarray(route, dtype=np.int32)

    cdef np.ndarray[np.float64_t, ndim=2] A_out = np.zeros((N_full, N_full), dtype=np.float64)
    cdef int a_, c_
    cdef long L = route_arr.shape[0]
    for i in range(L - 1):
        a_ = route_arr[i]
        c_ = route_arr[i + 1]
        if a_ != c_:
            A_out[a_, c_] = 1.0
            A_out[c_, a_] = 1.0

    return route_arr, A_out, merge_iterations


cpdef int find_begin(int[:] route_begin, int i):
    cdef int root = i
    cdef int curr, nxt
    while route_begin[root] != root:
        root = route_begin[root]
    curr = i
    while curr != root:
        nxt = route_begin[curr]
        route_begin[curr] = root
        curr = nxt
    return root


cpdef int find_end(int[:] route_end, int i):
    cdef int root = i
    cdef int curr, nxt
    while route_end[root] != root:
        root = route_end[root]
    curr = i
    while curr != root:
        nxt = route_end[curr]
        route_end[curr] = root
        curr = nxt
    return root
