// =====================================================================
// nexco_projectors.cpp
//
// C++ port of the NEXCO feasibility projectors from
// lang_guided_nexco_diffusion.py:
//
//   _UnionFind                       -> struct UnionFind
//   _project_tsp_single              -> project_tsp_single  (+ batched)
//   _project_cvrp_single             -> project_cvrp_single (+ batched)
//   _complete_dangling_cvrp_single   -> complete_dangling_cvrp_single
//                                       (+ batched)
//
// Conventions
// -----------
// - All adjacency / probability arrays are float32, row-major,
//   shape (N, N) per instance or (B, N, N) for the batched entry points.
// - Demand bookkeeping is done in DOUBLE internally even when the
//   incoming demands are float32. This is the fix that lets `cap_eps`
//   remain at 1e-4 safely: float32 accumulation can otherwise reach
//   ~few * 1e-6 of error with N >= 100, which closes the safety margin.
// - `cap_eps` is a parameter with a minimum of 1e-4 enforced inside the
//   binding (silently raised if the caller passes something smaller).
// - Batched entry points release the GIL and use OpenMP across the
//   batch dimension. Each batch slice gets its own UnionFind, scratch
//   vectors, and output region, so the parallelization is trivially
//   safe.
//
// Build (preferred, JIT via torch.utils.cpp_extension)
// ----------------------------------------------------
//   from torch.utils.cpp_extension import load
//   nexco_cpp = load(
//       name="nexco_projectors",
//       sources=["nexco_projectors.cpp"],
//       extra_cflags=["-O3", "-std=c++17", "-fopenmp"],
//       extra_ldflags=["-fopenmp"],
//       verbose=True,
//   )
//
// Build (AOT via setuptools/pybind11)
// -----------------------------------
//   See nexco_projectors.py for the setup.py snippet at the bottom.
// =====================================================================

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

// =====================================================================
// Union-Find (path compression + union by rank).
// Direct C++ port of _UnionFind.
// =====================================================================
struct UnionFind {
    std::vector<int> parent;
    std::vector<int> rnk;

    explicit UnionFind(int n) : parent(n), rnk(n, 0) {
        for (int i = 0; i < n; ++i) parent[i] = i;
    }

    // Iterative find with one-step path compression (matches the Python).
    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    // Returns true if a merge actually happened.
    bool unite(int x, int y) {
        int rx = find(x), ry = find(y);
        if (rx == ry) return false;
        if (rnk[rx] < rnk[ry]) std::swap(rx, ry);
        parent[ry] = rx;
        if (rnk[rx] == rnk[ry]) rnk[rx] += 1;
        return true;
    }

    void reset(int n) {
        parent.assign(n, 0);
        for (int i = 0; i < n; ++i) parent[i] = i;
        rnk.assign(n, 0);
    }
};

// =====================================================================
// Helpers
// =====================================================================
struct Cand {
    float score;
    int   i;
    int   j;
};

// Descending-by-score comparator. Ties broken deterministically by (i, j).
static inline bool cand_gt(const Cand& a, const Cand& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.i != b.i) return a.i < b.i;
    return a.j < b.j;
}

static inline int compute_n_keep(int n_committed,
                                 int  keep_count,
                                 float retention_fraction) {
    if (keep_count >= 0) {
        int k = std::min(n_committed, keep_count);
        return k < 0 ? 0 : k;
    }
    if (n_committed == 0) return 0;
    float rho = retention_fraction;
    if (rho < 0.0f) rho = 0.0f;
    if (rho > 1.0f) rho = 1.0f;
    int k = static_cast<int>(std::ceil(static_cast<double>(rho) *
                                       static_cast<double>(n_committed)));
    return k < 1 ? 1 : k;
}

// =====================================================================
// TSP single-instance projector. Port of _project_tsp_single.
//
// x_in, p_in:  (N*N) float32 row-major.
// x_out:       (N*N) float32 row-major. May alias x_in.
// keep_count:  negative => fall back to retention_fraction; otherwise
//              the exact number of commits to retain.
// =====================================================================
static void project_tsp_single(
    const float* x_in,
    const float* p_in,
    int          N,
    float        alpha,
    float        retention_fraction,
    int          keep_count,
    float*       x_out
) {
    const std::size_t NN = static_cast<std::size_t>(N) * N;

    // Copy x_in -> x_out, zero the diagonal.
    if (x_out != x_in) std::memcpy(x_out, x_in, NN * sizeof(float));
    for (int i = 0; i < N; ++i) x_out[i * N + i] = 0.0f;

    // Degree from the (now diagonal-free) state.
    std::vector<int> degree(N, 0);
    for (int i = 0; i < N; ++i) {
        int d = 0;
        const float* row = x_out + i * N;
        for (int j = 0; j < N; ++j) if (row[j] > 0.5f) ++d;
        degree[i] = d;
    }
    int edges_in_state = 0;
    for (int d : degree) edges_in_state += d;
    edges_in_state /= 2;

    // Initialize UF with the existing upper-triangle edges.
    UnionFind uf(N);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (x_out[i * N + j] > 0.5f) uf.unite(i, j);
        }
    }

    // Collect candidate edges: upper triangle, not committed, finite,
    // score >= alpha.
    std::vector<Cand> cands;
    cands.reserve(static_cast<std::size_t>(N) * (N - 1) / 2);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (x_out[i * N + j] > 0.5f) continue;
            float s = p_in[i * N + j];
            if (!std::isfinite(s)) continue;     // catches NaN and -inf
            if (s < alpha) continue;
            cands.push_back({s, i, j});
        }
    }
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), cand_gt);

    std::vector<std::pair<int,int>> committed;
    committed.reserve(cands.size());

    // Greedy commit (NEXCO §3.4 instantiation for TSP).
    for (const Cand& c : cands) {
        int i = c.i, j = c.j;
        if (degree[i] >= 2 || degree[j] >= 2) continue;

        if (uf.find(i) == uf.find(j)) {
            // Closing a cycle: allowed only if it forms the Hamiltonian
            // tour --- the N-th edge with the right degree pattern.
            if (edges_in_state + 1 != N)                 continue;
            if (degree[i] != 1 || degree[j] != 1)        continue;

            bool ok = true;
            for (int k = 0; k < N; ++k) {
                if (k == i || k == j) continue;
                if (degree[k] != 2) { ok = false; break; }
            }
            if (!ok) continue;
        }

        x_out[i * N + j] = 1.0f;
        x_out[j * N + i] = 1.0f;
        ++degree[i];
        ++degree[j];
        uf.unite(i, j);
        ++edges_in_state;
        committed.emplace_back(i, j);
    }

    // Retention: roll back commits beyond n_keep (in commit order, i.e.
    // descending confidence, so the kept prefix is the top by score).
    int n_keep = compute_n_keep(static_cast<int>(committed.size()),
                                keep_count, retention_fraction);
    for (std::size_t k = static_cast<std::size_t>(n_keep);
         k < committed.size(); ++k) {
        int i = committed[k].first;
        int j = committed[k].second;
        x_out[i * N + j] = 0.0f;
        x_out[j * N + i] = 0.0f;
    }
}

// =====================================================================
// CVRP single-instance projector. Port of _project_cvrp_single.
//
// demands:   (N,) double. The depot's slot is ignored (treated as 0).
// capacity:  vehicle capacity, double.
// cap_eps:   tolerance for "merged_demand <= capacity + cap_eps".
//
// cust_demand is stored as a vector indexed by node id; only the value
// at the current root of a component is authoritative.
// =====================================================================
static void project_cvrp_single(
    const float*  x_in,
    const float*  p_in,
    int           N,
    int           depot_idx,
    const double* demands,
    float         alpha,
    float         retention_fraction,
    int           keep_count,
    double        capacity,
    double        cap_eps,
    float*        x_out
) {
    if (depot_idx < 0 || depot_idx >= N) {
        throw std::runtime_error("project_cvrp_single: depot_idx out of range");
    }

    const std::size_t NN = static_cast<std::size_t>(N) * N;
    if (x_out != x_in) std::memcpy(x_out, x_in, NN * sizeof(float));
    for (int i = 0; i < N; ++i) x_out[i * N + i] = 0.0f;

    // Degree from current state.
    std::vector<int> degree(N, 0);
    for (int i = 0; i < N; ++i) {
        int d = 0;
        const float* row = x_out + i * N;
        for (int j = 0; j < N; ++j) if (row[j] > 0.5f) ++d;
        degree[i] = d;
    }

    // Per-component demand bookkeeping. Index by node id; only the value
    // at the current UF root is meaningful. Depot's slot stays 0.
    UnionFind uf(N);
    std::vector<double> cust_demand(N, 0.0);
    for (int k = 0; k < N; ++k) {
        cust_demand[k] = (k == depot_idx) ? 0.0 : demands[k];
    }

    // Initialize UF + per-root sums from existing customer-customer
    // edges (depot-incident edges don't merge components).
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (x_out[i * N + j] <= 0.5f) continue;
            if (i == depot_idx || j == depot_idx) continue;
            int ri = uf.find(i), rj = uf.find(j);
            if (ri != rj) {
                double merged = cust_demand[ri] + cust_demand[rj];
                uf.unite(i, j);
                int new_root = uf.find(i);
                cust_demand[new_root] = merged;
                // The stale entry (cust_demand[old_root]) is no longer
                // queried because find(old) now returns new_root.
            }
        }
    }

    // Collect candidates.
    std::vector<Cand> cands;
    cands.reserve(static_cast<std::size_t>(N) * (N - 1) / 2);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (x_out[i * N + j] > 0.5f) continue;
            float s = p_in[i * N + j];
            if (!std::isfinite(s)) continue;
            if (s < alpha) continue;
            cands.push_back({s, i, j});
        }
    }
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), cand_gt);

    std::vector<std::pair<int,int>> committed;
    committed.reserve(cands.size());

    for (const Cand& c : cands) {
        int  i = c.i, j = c.j;
        bool i_dep = (i == depot_idx);
        bool j_dep = (j == depot_idx);

        // Degree caps: depot is uncapped (it gets many tour-closing
        // edges); customers have degree at most 2.
        if (!i_dep && degree[i] >= 2) continue;
        if (!j_dep && degree[j] >= 2) continue;

        // For customer-customer edges, check same-component and
        // capacity in DOUBLE precision.
        double merged_demand = -1.0;
        if (!i_dep && !j_dep) {
            int ri = uf.find(i), rj = uf.find(j);
            if (ri == rj) continue;
            merged_demand = cust_demand[ri] + cust_demand[rj];
            if (merged_demand > capacity + cap_eps) continue;
        }

        x_out[i * N + j] = 1.0f;
        x_out[j * N + i] = 1.0f;
        ++degree[i];
        ++degree[j];

        if (!i_dep && !j_dep) {
            int ri = uf.find(i), rj = uf.find(j);
            if (ri != rj) {
                uf.unite(i, j);
                int new_root = uf.find(i);
                cust_demand[new_root] = merged_demand;
            }
        }
        committed.emplace_back(i, j);
    }

    int n_keep = compute_n_keep(static_cast<int>(committed.size()),
                                keep_count, retention_fraction);
    for (std::size_t k = static_cast<std::size_t>(n_keep);
         k < committed.size(); ++k) {
        int i = committed[k].first;
        int j = committed[k].second;
        x_out[i * N + j] = 0.0f;
        x_out[j * N + i] = 0.0f;
    }
}

// =====================================================================
// Completion sweep. Port of _complete_dangling_cvrp_single.
//
// Bounded by 2N outer iterations. Each pass:
//   1. Collect customers with degree < 2 that are NOT depot-singletons.
//   2. Sort them by their current number of feasible options (fewest
//      first), break ties by node index to make the order deterministic.
//   3. Greedily add the best feasible neighbor for each.
// Terminates early when an iteration makes no progress.
// =====================================================================
static void complete_dangling_cvrp_single(
    const float*  x_in,
    const float*  p_in,
    int           N,
    int           depot_idx,
    const double* demands,
    double        capacity,
    double        cap_eps,
    float*        x_out
) {
    if (depot_idx < 0 || depot_idx >= N) {
        throw std::runtime_error(
            "complete_dangling_cvrp_single: depot_idx out of range");
    }

    const std::size_t NN = static_cast<std::size_t>(N) * N;
    if (x_out != x_in) std::memcpy(x_out, x_in, NN * sizeof(float));

    std::vector<int> degree(N, 0);
    for (int i = 0; i < N; ++i) {
        int d = 0;
        const float* row = x_out + i * N;
        for (int j = 0; j < N; ++j) if (row[j] > 0.5f) ++d;
        degree[i] = d;
    }

    UnionFind uf(N);
    std::vector<double> cust_demand(N, 0.0);
    for (int k = 0; k < N; ++k) {
        cust_demand[k] = (k == depot_idx) ? 0.0 : demands[k];
    }
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (x_out[i * N + j] <= 0.5f) continue;
            if (i == depot_idx || j == depot_idx) continue;
            int ri = uf.find(i), rj = uf.find(j);
            if (ri != rj) {
                double merged = cust_demand[ri] + cust_demand[rj];
                uf.unite(i, j);
                int new_root = uf.find(i);
                cust_demand[new_root] = merged;
            }
        }
    }

    auto is_completed_singleton = [&](int c) {
        return degree[c] == 1 && x_out[c * N + depot_idx] > 0.5f;
    };

    auto customer_options = [&](int c) {
        int n_options = 0;
        for (int j = 0; j < N; ++j) {
            if (j == c) continue;
            if (x_out[c * N + j] > 0.5f) continue;
            if (j != depot_idx && degree[j] >= 2) continue;
            ++n_options;
        }
        return n_options;
    };

    std::vector<int>  customers;
    std::vector<int>  options_buf;
    customers.reserve(N);
    options_buf.reserve(N);

    const int outer_cap = 2 * N;
    for (int iter = 0; iter < outer_cap; ++iter) {
        customers.clear();
        for (int c = 0; c < N; ++c) {
            if (c == depot_idx) continue;
            if (degree[c] >= 2) continue;
            if (is_completed_singleton(c)) continue;
            customers.push_back(c);
        }
        if (customers.empty()) break;

        // Sort by (#options ascending, node id ascending for determinism).
        options_buf.resize(customers.size());
        for (std::size_t k = 0; k < customers.size(); ++k) {
            options_buf[k] = customer_options(customers[k]);
        }
        std::vector<std::size_t> order(customers.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
            [&](std::size_t a, std::size_t b) {
                if (options_buf[a] != options_buf[b])
                    return options_buf[a] < options_buf[b];
                return customers[a] < customers[b];
            });

        bool progress = false;
        for (std::size_t kk : order) {
            int c = customers[kk];
            if (degree[c] >= 2) continue;

            int   best_j = -1;
            float best_score = -std::numeric_limits<float>::infinity();
            double best_merged = -1.0;
            bool   best_was_customer_link = false;

            for (int j = 0; j < N; ++j) {
                if (j == c) continue;
                if (x_out[c * N + j] > 0.5f) continue;
                bool j_dep = (j == depot_idx);
                if (!j_dep && degree[j] >= 2) continue;

                double merged = -1.0;
                if (!j_dep) {
                    int rc = uf.find(c), rj = uf.find(j);
                    if (rc == rj) continue;
                    merged = cust_demand[rc] + cust_demand[rj];
                    if (merged > capacity + cap_eps) continue;
                }

                float score = p_in[c * N + j];
                if (!std::isfinite(score)) continue;
                if (score > best_score) {
                    best_score = score;
                    best_j     = j;
                    best_merged = merged;
                    best_was_customer_link = !j_dep;
                }
            }

            if (best_j < 0) continue;

            x_out[c * N + best_j] = 1.0f;
            x_out[best_j * N + c] = 1.0f;
            ++degree[c];
            ++degree[best_j];
            if (best_was_customer_link) {
                int rc = uf.find(c), rj = uf.find(best_j);
                if (rc != rj) {
                    uf.unite(c, best_j);
                    int new_root = uf.find(c);
                    cust_demand[new_root] = best_merged;
                }
            }
            progress = true;
        }

        if (!progress) break;
    }
}

// =====================================================================
// MIS single-instance projector. NEXCO (ICLR 2026) §3.4 instantiated for
// the node-selection (Maximum Independent Set) task.
//
// x_in, p_in:  (N,) float32 — current selection / per-node confidence.
// adj:         (N*N) float32 row-major symmetric graph adjacency (0/1),
//              zero diagonal.
// x_out:       (N,) float32. May alias x_in.
//
// Feasibility predicate: a node may be activated only when NONE of its
// graph neighbours is active. Candidates (uncommitted nodes with
// finite score >= alpha) are examined in descending confidence; each
// accepted node blocks itself and all its neighbours from later
// acceptance, so the committed set is always an independent set and is
// independent from the pre-existing selection. Retention keeps the top
// keep_count commits (which, by the descending-confidence commit order,
// are the highest-confidence ones).
// =====================================================================
static void project_mis_single(
    const float* x_in,
    const float* p_in,
    const float* adj,
    int          N,
    float        alpha,
    float        retention_fraction,
    int          keep_count,
    float*       x_out
) {
    for (int i = 0; i < N; ++i) x_out[i] = x_in[i];

    // blocked[i] = node i is active, or adjacent to an active node.
    std::vector<char> blocked(N, 0);
    for (int i = 0; i < N; ++i) {
        if (x_out[i] > 0.5f) {
            blocked[i] = 1;
            const float* row = adj + static_cast<std::size_t>(i) * N;
            for (int j = 0; j < N; ++j) if (row[j] > 0.5f) blocked[j] = 1;
        }
    }

    std::vector<std::pair<float,int>> cands;
    cands.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (x_out[i] > 0.5f) continue;
        float s = p_in[i];
        if (!std::isfinite(s)) continue;     // catches NaN and -inf
        if (s < alpha) continue;
        cands.push_back(std::make_pair(s, i));
    }
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(),
        [](const std::pair<float,int>& a, const std::pair<float,int>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;     // deterministic tie-break
        });

    std::vector<int> committed;
    committed.reserve(cands.size());
    for (const auto& c : cands) {
        int i = c.second;
        if (blocked[i]) continue;
        x_out[i] = 1.0f;
        blocked[i] = 1;
        const float* row = adj + static_cast<std::size_t>(i) * N;
        for (int j = 0; j < N; ++j) if (row[j] > 0.5f) blocked[j] = 1;
        committed.push_back(i);
    }

    int n_keep = compute_n_keep(static_cast<int>(committed.size()),
                                keep_count, retention_fraction);
    for (std::size_t k = static_cast<std::size_t>(n_keep);
         k < committed.size(); ++k) {
        x_out[committed[k]] = 0.0f;
    }
}

// =====================================================================
// Pybind11 batched entry points.
// =====================================================================

// Common: validate array shape and contiguity, return raw pointer.
template <typename T>
static const T* require_3d(
    const py::array_t<T, py::array::c_style | py::array::forcecast>& arr,
    const char* name, int B, int N
) {
    if (arr.ndim() != 3)
        throw std::runtime_error(std::string(name) + " must be 3-D");
    if (arr.shape(0) != B || arr.shape(1) != N || arr.shape(2) != N)
        throw std::runtime_error(std::string(name) + " has wrong shape");
    return arr.data();
}

template <typename T>
static const T* require_2d(
    const py::array_t<T, py::array::c_style | py::array::forcecast>& arr,
    const char* name, int B, int N
) {
    if (arr.ndim() != 2)
        throw std::runtime_error(std::string(name) + " must be 2-D");
    if (arr.shape(0) != B || arr.shape(1) != N)
        throw std::runtime_error(std::string(name) + " has wrong shape");
    return arr.data();
}

static std::vector<int> parse_keep_count(py::object kc_obj, int B) {
    std::vector<int> kc(B, -1);
    if (kc_obj.is_none()) return kc;
    auto arr = kc_obj.cast<
        py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
    if (arr.ndim() != 1 || arr.shape(0) != B)
        throw std::runtime_error("keep_count must be a 1-D (B,) array");
    const int64_t* p = arr.data();
    for (int b = 0; b < B; ++b) kc[b] = static_cast<int>(p[b]);
    return kc;
}

// Convert float32 (B, N) demands to double (B*N) buffer.
static std::vector<double> demands_to_double(
    const py::array_t<float, py::array::c_style | py::array::forcecast>& dem,
    int B, int N
) {
    if (dem.ndim() != 2 || dem.shape(0) != B || dem.shape(1) != N)
        throw std::runtime_error("demands must be (B, N) float32");
    const float* p = dem.data();
    std::vector<double> out(static_cast<std::size_t>(B) * N);
    for (std::size_t k = 0; k < out.size(); ++k) {
        out[k] = static_cast<double>(p[k]);
    }
    return out;
}

// ---------------------------------------------------------------------
// project_tsp_batch
// ---------------------------------------------------------------------
static py::array_t<float> py_project_tsp_batch(
    py::array_t<float, py::array::c_style | py::array::forcecast> x,
    py::array_t<float, py::array::c_style | py::array::forcecast> p,
    float       alpha,
    float       retention_fraction,
    py::object  keep_count_obj
) {
    if (x.ndim() != 3) throw std::runtime_error("x must be (B, N, N)");
    int B = static_cast<int>(x.shape(0));
    int N = static_cast<int>(x.shape(1));
    require_3d<float>(p, "p", B, N);

    std::vector<int> kc = parse_keep_count(keep_count_obj, B);

    py::array_t<float> out({B, N, N});
    const float* x_ptr = x.data();
    const float* p_ptr = p.data();
    float*       o_ptr = out.mutable_data();
    const std::size_t stride = static_cast<std::size_t>(N) * N;

    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int b = 0; b < B; ++b) {
            project_tsp_single(
                x_ptr + b * stride,
                p_ptr + b * stride,
                N, alpha, retention_fraction, kc[b],
                o_ptr + b * stride);
        }
    }
    return out;
}

// ---------------------------------------------------------------------
// project_cvrp_batch
// ---------------------------------------------------------------------
static py::array_t<float> py_project_cvrp_batch(
    py::array_t<float,   py::array::c_style | py::array::forcecast> x,
    py::array_t<float,   py::array::c_style | py::array::forcecast> p,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> depot_idx,
    py::array_t<float,   py::array::c_style | py::array::forcecast> demands,
    float       alpha,
    float       retention_fraction,
    py::object  keep_count_obj,
    double      capacity,
    double      cap_eps
) {
    if (x.ndim() != 3) throw std::runtime_error("x must be (B, N, N)");
    int B = static_cast<int>(x.shape(0));
    int N = static_cast<int>(x.shape(1));
    require_3d<float>(p, "p", B, N);
    if (depot_idx.ndim() != 1 || depot_idx.shape(0) != B)
        throw std::runtime_error("depot_idx must be (B,) int64");
    require_2d<float>(demands, "demands", B, N);

    // Enforce the safety floor on cap_eps. The original Python had this
    // hard-coded to 1e-4; we keep that as the minimum.
    if (cap_eps < 1e-4) cap_eps = 1e-4;

    std::vector<int>    kc      = parse_keep_count(keep_count_obj, B);
    std::vector<double> dem_d   = demands_to_double(demands, B, N);
    const int64_t*      dep_ptr = depot_idx.data();

    py::array_t<float> out({B, N, N});
    const float* x_ptr = x.data();
    const float* p_ptr = p.data();
    float*       o_ptr = out.mutable_data();
    const std::size_t stride = static_cast<std::size_t>(N) * N;

    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int b = 0; b < B; ++b) {
            project_cvrp_single(
                x_ptr + b * stride,
                p_ptr + b * stride,
                N,
                static_cast<int>(dep_ptr[b]),
                dem_d.data() + static_cast<std::size_t>(b) * N,
                alpha, retention_fraction, kc[b],
                capacity, cap_eps,
                o_ptr + b * stride);
        }
    }
    return out;
}

// ---------------------------------------------------------------------
// complete_dangling_cvrp_batch
// ---------------------------------------------------------------------
static py::array_t<float> py_complete_dangling_cvrp_batch(
    py::array_t<float,   py::array::c_style | py::array::forcecast> x,
    py::array_t<float,   py::array::c_style | py::array::forcecast> p,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> depot_idx,
    py::array_t<float,   py::array::c_style | py::array::forcecast> demands,
    double      capacity,
    double      cap_eps
) {
    if (x.ndim() != 3) throw std::runtime_error("x must be (B, N, N)");
    int B = static_cast<int>(x.shape(0));
    int N = static_cast<int>(x.shape(1));
    require_3d<float>(p, "p", B, N);
    if (depot_idx.ndim() != 1 || depot_idx.shape(0) != B)
        throw std::runtime_error("depot_idx must be (B,) int64");
    require_2d<float>(demands, "demands", B, N);

    if (cap_eps < 1e-4) cap_eps = 1e-4;

    std::vector<double> dem_d   = demands_to_double(demands, B, N);
    const int64_t*      dep_ptr = depot_idx.data();

    py::array_t<float> out({B, N, N});
    const float* x_ptr = x.data();
    const float* p_ptr = p.data();
    float*       o_ptr = out.mutable_data();
    const std::size_t stride = static_cast<std::size_t>(N) * N;

    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int b = 0; b < B; ++b) {
            complete_dangling_cvrp_single(
                x_ptr + b * stride,
                p_ptr + b * stride,
                N,
                static_cast<int>(dep_ptr[b]),
                dem_d.data() + static_cast<std::size_t>(b) * N,
                capacity, cap_eps,
                o_ptr + b * stride);
        }
    }
    return out;
}

// ---------------------------------------------------------------------
// project_mis_batch
// ---------------------------------------------------------------------
static py::array_t<float> py_project_mis_batch(
    py::array_t<float, py::array::c_style | py::array::forcecast> x,   // (B, N)
    py::array_t<float, py::array::c_style | py::array::forcecast> p,   // (B, N)
    py::array_t<float, py::array::c_style | py::array::forcecast> adj, // (B, N, N)
    float       alpha,
    float       retention_fraction,
    py::object  keep_count_obj
) {
    if (x.ndim() != 2) throw std::runtime_error("x must be (B, N)");
    int B = static_cast<int>(x.shape(0));
    int N = static_cast<int>(x.shape(1));
    require_2d<float>(p, "p", B, N);
    require_3d<float>(adj, "adj", B, N);

    std::vector<int> kc = parse_keep_count(keep_count_obj, B);

    py::array_t<float> out({B, N});
    const float* x_ptr = x.data();
    const float* p_ptr = p.data();
    const float* a_ptr = adj.data();
    float*       o_ptr = out.mutable_data();
    const std::size_t nstride = static_cast<std::size_t>(N);
    const std::size_t astride = static_cast<std::size_t>(N) * N;

    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int b = 0; b < B; ++b) {
            project_mis_single(
                x_ptr + b * nstride,
                p_ptr + b * nstride,
                a_ptr + b * astride,
                N, alpha, retention_fraction, kc[b],
                o_ptr + b * nstride);
        }
    }
    return out;
}

PYBIND11_MODULE(nexco_projectors_cpp, m) {
    m.doc() = "C++ projectors for NEXCO TSP/CVRP/MIS feasibility (Wang et al. 2026).";

    m.def("project_mis_batch", &py_project_mis_batch,
        py::arg("x"),
        py::arg("p"),
        py::arg("adj"),
        py::arg("alpha"),
        py::arg("retention_fraction") = 1.0f,
        py::arg("keep_count")         = py::none(),
        R"doc(MIS (node-selection) feasibility projection over a batch.

Arguments:
    x:                  (B, N) float32, current partial node selection.
    p:                  (B, N) float32, per-node confidence.
    adj:                (B, N, N) float32, symmetric graph adjacency (0/1).
    alpha:              float, score threshold.
    retention_fraction: float in [0, 1]. Ignored if keep_count is given.
    keep_count:         optional int64 (B,) array; exact commits to keep.

Returns:
    (B, N) float32 projected node selection (an independent set).
)doc");

    m.def("project_tsp_batch", &py_project_tsp_batch,
        py::arg("x"),
        py::arg("p"),
        py::arg("alpha"),
        py::arg("retention_fraction") = 1.0f,
        py::arg("keep_count")         = py::none(),
        R"doc(TSP feasibility projection over a batch.

Arguments:
    x:                  (B, N, N) float32, current partial adjacency.
    p:                  (B, N, N) float32, confidence map.
    alpha:              float, score threshold.
    retention_fraction: float in [0, 1]. Ignored if keep_count is given.
    keep_count:         optional int64 (B,) array; exact commits to keep.

Returns:
    (B, N, N) float32 projected adjacency.
)doc");

    m.def("project_cvrp_batch", &py_project_cvrp_batch,
        py::arg("x"),
        py::arg("p"),
        py::arg("depot_idx"),
        py::arg("demands"),
        py::arg("alpha"),
        py::arg("retention_fraction") = 1.0f,
        py::arg("keep_count")         = py::none(),
        py::arg("capacity")           = 1.0,
        py::arg("cap_eps")            = 1e-4,
        R"doc(CVRP feasibility projection over a batch.

Arguments:
    x:                  (B, N, N) float32.
    p:                  (B, N, N) float32.
    depot_idx:          (B,) int64; per-instance depot index.
    demands:            (B, N) float32.
    alpha:              float, score threshold.
    retention_fraction: float in [0, 1].
    keep_count:         optional int64 (B,) array.
    capacity:           float (default 1.0).
    cap_eps:            float (default 1e-4). Clamped from below to 1e-4
                        internally; the original cap_eps was sometimes
                        too tight against float32 demand accumulation.
                        Internal demand bookkeeping is done in double.

Returns:
    (B, N, N) float32 projected adjacency.
)doc");

    m.def("complete_dangling_cvrp_batch", &py_complete_dangling_cvrp_batch,
        py::arg("x"),
        py::arg("p"),
        py::arg("depot_idx"),
        py::arg("demands"),
        py::arg("capacity") = 1.0,
        py::arg("cap_eps")  = 1e-4,
        R"doc(Completion sweep over a batch.

Bounded by 2N outer iterations per instance, terminates early when
an iteration makes no progress. Same cap_eps semantics as
project_cvrp_batch.
)doc");

#ifdef _OPENMP
    m.attr("has_openmp") = py::bool_(true);
#else
    m.attr("has_openmp") = py::bool_(false);
#endif
}
