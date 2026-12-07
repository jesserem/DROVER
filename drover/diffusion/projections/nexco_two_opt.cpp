// =====================================================================
// nexco_two_opt.cpp
//
// 2-opt refinement kernels for the NEXCO eval path, mirroring the
// build/binding conventions of nexco_projectors.cpp:
//
//   - pybind11 module                 (PYBIND11_MODULE)
//   - JIT-built via torch.utils.cpp_extension.load   (see nexco_two_opt.py)
//   - GIL released around the per-batch loops
//   - OpenMP parallelism across the batch dimension
//
// Two kernels are exposed:
//
//   two_opt_tsp_batch(points, tours, max_iters)
//       Best-improvement 2-opt on closed TSP tours. All tours share the
//       same instance coords (the caller batches multiple candidate tours
//       for one instance, then calls again for the next instance).
//
//   two_opt_cvrp_batch(points, demands, flat_routes, offsets, capacity,
//                      cap_eps, max_iters, depot_idx)
//       Best-improvement 2-opt on the flat depot-bounded CVRP route.
//       Reversals are allowed across subroute boundaries; capacity is
//       enforced on every accepted move.
//
// Conventions
// -----------
//   - coords:  (V, 2) float32 row-major; demands: (V,) float32.
//   - TSP tours: (B, L) int64, L = V + 1 (closed tour).
//   - CVRP routes: variable-length per route, packed as a flat int64
//     buffer with an int64 offsets array, offsets[b+1] - offsets[b] = L_b.
//     Each route must start and end with depot_idx.
//
// Capacity check for CVRP
// -----------------------
//   Δ-cost is O(1) per candidate (i, j). Feasibility check is needed only
//   when the reversed segment [i+1, j] contains a depot — otherwise the
//   subroute structure is unchanged and capacity is preserved by
//   construction (intra-subroute reversal). When a depot is inside the
//   segment, we walk the proposed-reversed route in O(L) and check that
//   every subroute's load stays within capacity + cap_eps.
//
//   cap_eps is clamped from below to 1e-4 inside the C++ binding (same
//   policy as nexco_projectors.cpp) so demand accumulation jitter doesn't
//   reject perfectly-feasible moves.
// =====================================================================

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;


// =====================================================================
// Helpers
// =====================================================================
static inline double euclid2(const float* points, int a, int b) {
    double ax = static_cast<double>(points[a * 2 + 0]);
    double ay = static_cast<double>(points[a * 2 + 1]);
    double bx = static_cast<double>(points[b * 2 + 0]);
    double by = static_cast<double>(points[b * 2 + 1]);
    double dx = ax - bx;
    double dy = ay - by;
    return std::sqrt(dx * dx + dy * dy);
}


// =====================================================================
// TSP 2-opt — best-improvement, closed tour [t0, t1, ..., t_{V-1}, t0].
// Mirrors the algebra in utils/tsp_utils.py::batched_two_opt_torch.
//
// L = V + 1 (number of entries in the closed tour, including repeat of t0).
// For each pair (i, j) with 0 <= i and j >= i + 2 and j + 1 <= L - 1:
//     Δ = d(t_i, t_j) + d(t_{i+1}, t_{j+1})
//       - d(t_i, t_{i+1}) - d(t_j, t_{j+1})
// =====================================================================
static int two_opt_tsp_single(
    const float* points,
    int*         tour,        // in/out, length L
    int          L,           // L = V + 1
    int          max_iters
) {
    int iters = 0;
    while (iters < max_iters) {
        double best_delta = -1e-9;
        int best_i = -1, best_j = -1;

        for (int i = 0; i < L - 1; ++i) {
            int a  = tour[i];
            int ap = tour[i + 1];
            double d_a_ap = euclid2(points, a, ap);
            for (int j = i + 2; j < L - 1; ++j) {
                int b  = tour[j];
                int bp = tour[j + 1];
                // Skip degenerate 2-opt where the new edges duplicate the
                // removed ones (rare but cheap to filter early).
                if (a == b || ap == bp) continue;

                double d_b_bp = euclid2(points, b,  bp);
                double d_a_b  = euclid2(points, a,  b);
                double d_ap_bp = euclid2(points, ap, bp);
                double delta = d_a_b + d_ap_bp - d_a_ap - d_b_bp;
                if (delta < best_delta) {
                    best_delta = delta;
                    best_i = i;
                    best_j = j;
                }
            }
        }

        if (best_i < 0) break;
        std::reverse(tour + best_i + 1, tour + best_j + 1);
        ++iters;
    }
    return iters;
}


// =====================================================================
// CVRP 2-opt — best-improvement on the flat depot-bounded route.
//
// route[0] == route[L - 1] == depot_idx is required. For each pair
// (i, j) with 0 <= i and j >= i + 2 and j + 1 <= L - 1:
//     Δ = d(r_i, r_j) + d(r_{i+1}, r_{j+1})
//       - d(r_i, r_{i+1}) - d(r_j, r_{j+1})
//
// Feasibility check is needed only when the reversed segment [i+1, j]
// contains a depot. Otherwise the move is intra-subroute and capacity is
// preserved by construction. When a depot is inside the segment, we
// walk the proposed route in O(L) and verify every subroute's load
// stays within capacity + cap_eps.
// =====================================================================
static inline bool reversed_capacity_ok(
    const int*    route,
    int           L,
    int           i,
    int           j,
    int           depot_idx,
    const double* demands,
    double        capacity,
    double        cap_eps
) {
    double load = 0.0;
    for (int k = 0; k < L; ++k) {
        int node;
        if (k <= i || k > j) {
            node = route[k];
        } else {
            // k in [i+1, j] is reversed: maps to mirror position.
            node = route[i + j + 1 - k];
        }
        if (node == depot_idx) {
            if (load > capacity + cap_eps) return false;
            load = 0.0;
        } else {
            load += demands[node];
        }
    }
    if (load > capacity + cap_eps) return false;
    return true;
}

static int two_opt_cvrp_single(
    const float*  points,
    const double* demands,    // double for accumulation precision
    int           depot_idx,
    double        capacity,
    double        cap_eps,
    int*          route,      // in/out, length L
    int           L,
    int           max_iters
) {
    // Prefix count of depot occurrences for the fast "does the reversed
    // segment cross a depot?" test. depot_pref[k] = # depots in route[0..k-1].
    std::vector<int> depot_pref(L + 1, 0);
    auto rebuild_pref = [&]() {
        depot_pref[0] = 0;
        for (int k = 0; k < L; ++k) {
            depot_pref[k + 1] = depot_pref[k] +
                                (route[k] == depot_idx ? 1 : 0);
        }
    };
    rebuild_pref();

    int iters = 0;
    while (iters < max_iters) {
        double best_delta = -1e-9;
        int best_i = -1, best_j = -1;

        for (int i = 0; i < L - 1; ++i) {
            int a  = route[i];
            int ap = route[i + 1];
            double d_a_ap = euclid2(points, a, ap);
            for (int j = i + 2; j < L - 1; ++j) {
                int b  = route[j];
                int bp = route[j + 1];
                if (a == b || ap == bp) continue;

                double d_b_bp  = euclid2(points, b,  bp);
                double d_a_b   = euclid2(points, a,  b);
                double d_ap_bp = euclid2(points, ap, bp);
                double delta = d_a_b + d_ap_bp - d_a_ap - d_b_bp;
                if (delta >= best_delta) continue;

                // Only verify capacity when the reversed segment crosses
                // a depot; intra-subroute reversals preserve loads.
                int depots_in_seg = depot_pref[j + 1] - depot_pref[i + 1];
                if (depots_in_seg > 0) {
                    if (!reversed_capacity_ok(
                            route, L, i, j,
                            depot_idx, demands, capacity, cap_eps)) {
                        continue;
                    }
                }
                best_delta = delta;
                best_i = i;
                best_j = j;
            }
        }

        if (best_i < 0) break;
        std::reverse(route + best_i + 1, route + best_j + 1);
        // Only rebuild the prefix counts if the reversal touched a depot.
        if (depot_pref[best_j + 1] - depot_pref[best_i + 1] > 0) {
            rebuild_pref();
        }
        ++iters;
    }
    return iters;
}


// =====================================================================
// Pybind11 batched entry points.
// =====================================================================

// ---------------------------------------------------------------------
// two_opt_tsp_batch
//
// All tours share the same instance coords. Returns (tours_out, iters).
// ---------------------------------------------------------------------
static py::tuple py_two_opt_tsp_batch(
    py::array_t<float,   py::array::c_style | py::array::forcecast> points,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> tours,
    int max_iters
) {
    if (points.ndim() != 2 || points.shape(1) != 2)
        throw std::runtime_error("points must be (V, 2) float32");
    if (tours.ndim() != 2)
        throw std::runtime_error("tours must be (B, L) int64");

    const int V = static_cast<int>(points.shape(0));
    const int B = static_cast<int>(tours.shape(0));
    const int L = static_cast<int>(tours.shape(1));

    // Closed tour expected; reject mismatched shapes early.
    if (L != V + 1)
        throw std::runtime_error("tours must have shape (B, V + 1)");

    py::array_t<int64_t> tours_out({B, L});
    py::array_t<int64_t> iters_out(B);
    std::memcpy(tours_out.mutable_data(), tours.data(),
                static_cast<std::size_t>(B) * L * sizeof(int64_t));

    const float* p_ptr   = points.data();
    int64_t*     to_ptr  = tours_out.mutable_data();
    int64_t*     it_ptr  = iters_out.mutable_data();

    // Per-batch scratch as int32 (the kernel mutates indices; round-trip
    // through int and back when writing the result).
    std::vector<std::vector<int>> scratch(B, std::vector<int>(L));
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < L; ++k) {
            scratch[b][k] = static_cast<int>(to_ptr[b * L + k]);
        }
    }

    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int b = 0; b < B; ++b) {
            int n_iters = two_opt_tsp_single(
                p_ptr, scratch[b].data(), L, max_iters);
            it_ptr[b] = static_cast<int64_t>(n_iters);
        }
    }

    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < L; ++k) {
            to_ptr[b * L + k] = static_cast<int64_t>(scratch[b][k]);
        }
    }
    return py::make_tuple(std::move(tours_out), std::move(iters_out));
}


// ---------------------------------------------------------------------
// two_opt_cvrp_batch
//
// Variable-length routes are packed into a flat int64 buffer with an
// (B+1,) int64 offsets array. All routes share the same instance coords
// and demands. Capacity and cap_eps are scalars (cap_eps is clamped from
// below to 1e-4 to match nexco_projectors.cpp).
//
// Returns (flat_routes_out, iters).
// ---------------------------------------------------------------------
static py::tuple py_two_opt_cvrp_batch(
    py::array_t<float,   py::array::c_style | py::array::forcecast> points,
    py::array_t<float,   py::array::c_style | py::array::forcecast> demands,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> flat_routes,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> offsets,
    int    depot_idx,
    double capacity,
    double cap_eps,
    int    max_iters
) {
    if (points.ndim() != 2 || points.shape(1) != 2)
        throw std::runtime_error("points must be (V, 2) float32");
    if (demands.ndim() != 1 || demands.shape(0) != points.shape(0))
        throw std::runtime_error("demands must be (V,) float32");
    if (flat_routes.ndim() != 1)
        throw std::runtime_error("flat_routes must be 1-D int64");
    if (offsets.ndim() != 1 || offsets.shape(0) < 1)
        throw std::runtime_error("offsets must be (B+1,) int64");

    if (cap_eps < 1e-4) cap_eps = 1e-4;

    const int B = static_cast<int>(offsets.shape(0)) - 1;
    const int V = static_cast<int>(points.shape(0));
    (void)V;
    const int64_t* off_ptr = offsets.data();
    const int64_t total_len = off_ptr[B];
    if (total_len != flat_routes.shape(0))
        throw std::runtime_error(
            "flat_routes length must equal offsets[B]");

    // Copy float32 demands to double for accumulation precision.
    std::vector<double> dem_d(V);
    {
        const float* dp = demands.data();
        for (int k = 0; k < V; ++k) dem_d[k] = static_cast<double>(dp[k]);
    }

    py::array_t<int64_t> flat_out(static_cast<py::ssize_t>(total_len));
    py::array_t<int64_t> iters_out(B);
    std::memcpy(flat_out.mutable_data(), flat_routes.data(),
                static_cast<std::size_t>(total_len) * sizeof(int64_t));

    const float* pts_ptr = points.data();
    int64_t*     out_ptr = flat_out.mutable_data();
    int64_t*     it_ptr  = iters_out.mutable_data();

    // Per-batch scratch (int) — see TSP version for rationale.
    std::vector<std::vector<int>> scratch(B);
    for (int b = 0; b < B; ++b) {
        int L = static_cast<int>(off_ptr[b + 1] - off_ptr[b]);
        scratch[b].resize(L);
        const int64_t* src = out_ptr + off_ptr[b];
        for (int k = 0; k < L; ++k) {
            scratch[b][k] = static_cast<int>(src[k]);
        }
    }

    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int b = 0; b < B; ++b) {
            int L = static_cast<int>(off_ptr[b + 1] - off_ptr[b]);
            if (L < 4) {
                it_ptr[b] = 0;
                continue;
            }
            int n_iters = two_opt_cvrp_single(
                pts_ptr, dem_d.data(),
                depot_idx, capacity, cap_eps,
                scratch[b].data(), L, max_iters);
            it_ptr[b] = static_cast<int64_t>(n_iters);
        }
    }

    for (int b = 0; b < B; ++b) {
        int L = static_cast<int>(off_ptr[b + 1] - off_ptr[b]);
        int64_t* dst = out_ptr + off_ptr[b];
        for (int k = 0; k < L; ++k) {
            dst[k] = static_cast<int64_t>(scratch[b][k]);
        }
    }
    return py::make_tuple(std::move(flat_out), std::move(iters_out));
}


PYBIND11_MODULE(nexco_two_opt_cpp, m) {
    m.doc() = "C++ 2-opt refinement kernels for the NEXCO eval path "
              "(TSP closed tour + CVRP flat depot-bounded route).";

    m.def("two_opt_tsp_batch", &py_two_opt_tsp_batch,
          py::arg("points"),
          py::arg("tours"),
          py::arg("max_iters"),
          R"doc(Best-improvement 2-opt over a batch of TSP closed tours.

Arguments:
    points:    (V, 2) float32 instance coords (shared across the batch).
    tours:     (B, V + 1) int64; tours[b] must start and end with the
               same node (closed tour).
    max_iters: max number of accepted swaps per tour.

Returns:
    (tours_out, iters) where tours_out has the same shape as `tours`
    and iters is (B,) int64.
)doc");

    m.def("two_opt_cvrp_batch", &py_two_opt_cvrp_batch,
          py::arg("points"),
          py::arg("demands"),
          py::arg("flat_routes"),
          py::arg("offsets"),
          py::arg("depot_idx") = 0,
          py::arg("capacity")  = 1.0,
          py::arg("cap_eps")   = 1e-4,
          py::arg("max_iters") = 1000,
          R"doc(Best-improvement 2-opt over a batch of CVRP flat depot-bounded routes.

Reversals are allowed across subroute boundaries; capacity is enforced
on every accepted move. cap_eps is clamped from below to 1e-4 to match
nexco_projectors.cpp.

Arguments:
    points:      (V, 2) float32 instance coords.
    demands:     (V,) float32; demand at the depot index is ignored.
    flat_routes: (sum(L_b),) int64 — variable-length routes concatenated.
    offsets:     (B + 1,) int64 — route b occupies flat_routes[offsets[b]:offsets[b+1]].
    depot_idx:   int, default 0.
    capacity:    float, default 1.0.
    cap_eps:     float, default 1e-4 (clamped from below).
    max_iters:   max accepted swaps per route.

Returns:
    (flat_routes_out, iters) preserving the same offsets layout.
)doc");

#ifdef _OPENMP
    m.attr("has_openmp") = py::bool_(true);
#else
    m.attr("has_openmp") = py::bool_(false);
#endif
}
