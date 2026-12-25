// C++ port of Clarabel.rs src/solver/chordal/chordal_info.rs
#include "clarabel/solver/chordal/chordal_info_impl.hpp"
#include "clarabel/qdldl.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

namespace clarabel {

// -------------------------------------
// utility functions (chordal_info.rs)
// -------------------------------------

// returns true in every row in which [A;b] has a nonzero
static std::vector<char> find_aggregate_sparsity_mask(const CscMatrix &A,
                                                      std::span<const FloatT> b) {
    std::vector<char> active(b.size(), false);

    for (size_t r : A.rowval) {
        active[r] = true;
    }

    for (size_t i = 0; i < b.size(); ++i) {
        if (b[i] != 0.0) {
            active[i] = true;
        }
    }
    return active;
}

static void connect_graph(CscMatrix &L) {
    // unconnected blocks don't have any entries below the diagonal in their
    // right-most columns
    size_t n = L.ncols();

    for (size_t j = 0; j + 1 < n; ++j) {
        bool connected = false;
        for (size_t k = L.colptr[j]; k < L.colptr[j + 1]; ++k) {
            if (L.rowval[k] > j) {
                connected = true;
                break;
            }
        }

        // this insertion can happen in a midrange column, as long as
        // that column is the last one for a given block
        if (!connected) {
            L.set_entry(j + 1, j, 1.0);
        }
    }
}

static std::pair<CscMatrix, std::vector<size_t>> find_graph(std::span<const char> nz_mask) {
    size_t nz = 0;
    for (char x : nz_mask) {
        nz += x ? 1 : 0;
    }
    std::vector<size_t> rows;
    std::vector<size_t> cols;
    rows.reserve(nz);
    cols.reserve(nz);

    // check final row/col to get matrix dimension
    auto [m0, n0] = upper_triangular_index_to_coord(nz_mask.size() - 1);
    size_t m = m0 + 1;
    size_t n = n0 + 1;
    assert(m == n);

    for (size_t linearidx = 0; linearidx < nz_mask.size(); ++linearidx) {
        if (nz_mask[linearidx]) {
            auto [row, col] = upper_triangular_index_to_coord(linearidx);
            rows.push_back(row);
            cols.push_back(col);
        }
    }

    // pattern is a Float64 matrix since QDLDL does not support Bool matrices
    std::vector<FloatT> vals(rows.size(), 1.0);
    CscMatrix pattern = CscMatrix::new_from_triplets(m, n, rows, cols, vals);

    QDLDLSettings opts;
    opts.logical = true;
    QDLDLFactorisation factors(pattern, opts);

    CscMatrix L = std::move(factors.L);
    std::vector<size_t> ordering = factors.perm;

    // this takes care of the case that QDLDL returns an unconnected
    // adjacency matrix L
    connect_graph(L);

    return {L, ordering};
}

// -------------------------------------
// ChordalInfo::Impl
// -------------------------------------

ChordalInfo::Impl::Impl(const CscMatrix &A, std::span<const FloatT> b,
                        const std::vector<SupportedConeT> &cones,
                        const DefaultSettings &settings)
    : init_dims{A.ncols(), A.nrows()} {
    find_sparsity_patterns(A, b, cones, settings.chordal_decomposition_merge_method);

    // Only copy the generating cones if we have decomposition, since
    // otherwise this object is going to be dropped anyway
    if (is_decomposed()) {
        init_cones = cones;
    }
}

void ChordalInfo::Impl::find_sparsity_patterns(const CscMatrix &A, std::span<const FloatT> b,
                                               const std::vector<SupportedConeT> &cones,
                                               const std::string &merge_method) {
    auto rng_cones = cone_ranges(cones);

    // aggregate sparsity pattern across the rows of [A;b]
    std::vector<char> nz_mask = find_aggregate_sparsity_mask(A, b);

    // find the sparsity patterns of the PSD cones
    for (size_t coneidx = 0; coneidx < cones.size(); ++coneidx) {
        if (cones[coneidx].tag == SupportedConeTag::PSDTriangleCone) {
            auto [start, stop] = rng_cones[coneidx];
            std::span<char> mask(nz_mask.data() + start, stop - start);
            analyse_psdtriangle_sparsity_pattern(mask, cones[coneidx].dim, coneidx, merge_method);
        }
    }
}

void ChordalInfo::Impl::analyse_psdtriangle_sparsity_pattern(std::span<char> nz_mask,
                                                             size_t conedim, size_t coneidx,
                                                             const std::string &merge_method) {
    // Force the diagonal entries to be marked, otherwise
    // the symbolic LDL step will fail.
    for (size_t i = 0; i < conedim; ++i) {
        nz_mask[triangular_index(i)] = true;
    }

    bool all_dense = true;
    for (char x : nz_mask) {
        if (!x) {
            all_dense = false;
            break;
        }
    }
    if (all_dense) {
        return; // dense / decomposable
    }

    auto [L, ordering] = find_graph(nz_mask);

    SparsityPattern spattern(L, std::move(ordering), coneidx, merge_method);

    if (spattern.sntree.n_cliques == 1) {
        return; // not decomposed, or everything re-merged
    }

    spatterns.push_back(std::move(spattern));
}

// did any PSD cones get decomposed?
bool ChordalInfo::Impl::is_decomposed() const { return !spatterns.empty(); }

// total number of cones we started with
size_t ChordalInfo::Impl::init_cone_count() const { return init_cones.size(); }

// total number of PSD cones we started with
size_t ChordalInfo::Impl::init_psd_cone_count() const {
    size_t count = 0;
    for (const auto &c : init_cones) {
        if (c.tag == SupportedConeTag::PSDTriangleCone) {
            ++count;
        }
    }
    return count;
}

size_t ChordalInfo::Impl::final_cone_count() const {
    return init_cone_count() + final_psd_cones_added();
}

size_t ChordalInfo::Impl::final_psd_cone_count() const {
    return init_psd_cone_count() + final_psd_cones_added();
}

size_t ChordalInfo::Impl::premerge_psd_cone_count() const {
    return init_psd_cone_count() + premerge_psd_cones_added();
}

size_t ChordalInfo::Impl::decomposable_cone_count() const { return spatterns.size(); }

size_t ChordalInfo::Impl::final_psd_cones_added() const {
    // sum the number of cliques in each spattern
    size_t ncliques = 0;
    for (const auto &pattern : spatterns) {
        ncliques += pattern.sntree.n_cliques;
    }
    size_t ndecomposable = decomposable_cone_count();

    // subtract npatterns to avoid double counting the original decomposed cones
    return ncliques - ndecomposable;
}

size_t ChordalInfo::Impl::premerge_psd_cones_added() const {
    // sum the number of supernodes in each spattern
    size_t ncones = 0;
    for (const auto &pattern : spatterns) {
        ncones += pattern.sntree.snode.size();
    }
    size_t ndecomposable = decomposable_cone_count();

    // subtract npatterns to avoid double counting the original decomposed cones
    return ncones - ndecomposable;
}

std::pair<size_t, size_t> ChordalInfo::Impl::get_decomposed_dim_and_overlaps() const {
    size_t sum_cols = 0;
    size_t sum_overlaps = 0;
    auto patterns_iter = spatterns.begin();

    for (size_t coneidx = 0; coneidx < init_cones.size(); ++coneidx) {
        size_t cols, overlap;
        if (patterns_iter != spatterns.end() && patterns_iter->orig_index == coneidx) {
            std::tie(cols, overlap) = patterns_iter->sntree.get_decomposed_dim_and_overlaps();
            ++patterns_iter;
        } else {
            cols = init_cones[coneidx].nvars();
            overlap = 0;
        }
        sum_cols += cols;
        sum_overlaps += overlap;
    }

    return {sum_cols, sum_overlaps};
}

// -------------------------------------
// public ChordalInfo interface (forwarding)
// -------------------------------------

ChordalInfo::ChordalInfo(const CscMatrix &A, std::span<const FloatT> b,
                         const std::vector<SupportedConeT> &cones, const DefaultSettings &settings)
    : impl_(std::make_unique<Impl>(A, b, cones, settings)) {}

ChordalInfo::~ChordalInfo() = default;
ChordalInfo::ChordalInfo(ChordalInfo &&) noexcept = default;
ChordalInfo &ChordalInfo::operator=(ChordalInfo &&) noexcept = default;

bool ChordalInfo::is_decomposed() const { return impl_->is_decomposed(); }

size_t ChordalInfo::init_cone_count() const { return impl_->init_cone_count(); }
size_t ChordalInfo::init_psd_cone_count() const { return impl_->init_psd_cone_count(); }
size_t ChordalInfo::final_cone_count() const { return impl_->final_cone_count(); }
size_t ChordalInfo::final_psd_cone_count() const { return impl_->final_psd_cone_count(); }
size_t ChordalInfo::premerge_psd_cone_count() const { return impl_->premerge_psd_cone_count(); }
size_t ChordalInfo::decomposable_cone_count() const { return impl_->decomposable_cone_count(); }
size_t ChordalInfo::final_psd_cones_added() const { return impl_->final_psd_cones_added(); }
size_t ChordalInfo::premerge_psd_cones_added() const { return impl_->premerge_psd_cones_added(); }

std::pair<size_t, size_t> ChordalInfo::get_decomposed_dim_and_overlaps() const {
    return impl_->get_decomposed_dim_and_overlaps();
}

std::tuple<CscMatrix, std::vector<FloatT>, CscMatrix, std::vector<FloatT>,
           std::vector<SupportedConeT>>
ChordalInfo::decomp_augment(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                            std::span<const FloatT> b, const DefaultSettings &settings) {
    return impl_->decomp_augment(P, q, A, b, settings);
}

DefaultVariables ChordalInfo::decomp_reverse(const DefaultVariables &variables,
                                             const std::vector<SupportedConeT> &cones,
                                             const DefaultSettings &settings) const {
    return impl_->decomp_reverse(variables, cones, settings);
}

} // namespace clarabel
