// C++ port of Clarabel.rs src/solver/chordal/decomp/
// {mod,augment_standard,augment_compact,reverse_standard,reverse_compact,
//  psd_completion}.rs
#include "clarabel/solver/chordal/chordal_info_impl.hpp"
#include "clarabel/algebra/dense_factorizations.hpp"
#include "clarabel/solver/chordal/decomp_utils.hpp"

#include <algorithm>
#include <cassert>
#include <numeric>
#include <unordered_map>

namespace clarabel {

using chordal_internal::SparseVector;

namespace {

using Range = std::pair<size_t, size_t>;
constexpr size_t SENTINEL = std::numeric_limits<size_t>::max();

// -----------------------------------------
// shared range utilities (augment_compact.rs)
// -----------------------------------------

std::optional<Range> get_rows_subset(const size_t *rows, size_t len, Range row_range) {
    if (len == 0 || row_range.first == row_range.second) {
        return std::nullopt;
    }
    if (rows[len - 1] < row_range.first) {
        return std::nullopt;
    }
    if (rows[0] >= row_range.second) {
        return std::nullopt;
    }

    size_t s = static_cast<size_t>(std::lower_bound(rows, rows + len, row_range.first) - rows);
    size_t e = static_cast<size_t>(std::lower_bound(rows, rows + len, row_range.second) - rows);

    return Range{s, e};
}

std::optional<Range> get_rows_vec(const SparseVector &b, Range row_range) {
    return get_rows_subset(b.nzind.data(), b.nzind.size(), row_range);
}

std::optional<Range> get_rows_mat(const CscMatrix &A, size_t col, Range row_range) {
    Range colrange{A.colptr[col], A.colptr[col + 1]};
    const size_t *rows = A.rowval.data() + colrange.first;
    size_t len = colrange.second - colrange.first;
    auto se = get_rows_subset(rows, len, row_range);

    if (!se) {
        return std::nullopt;
    }
    return Range{colrange.first + se->first, colrange.first + se->second};
}

// -----------------------------------------
// augment_standard.rs helpers
// -----------------------------------------

void decompose_with_cone(std::vector<size_t> &H_I, std::vector<SupportedConeT> &cones_new,
                         const SupportedConeT &cone, size_t row) {
    for (size_t i = 0; i < cone.nvars(); ++i) {
        H_I.push_back(row + i);
    }
    cones_new.push_back(cone);
}

void add_subblock_map(std::vector<size_t> &H_I, const std::vector<size_t> &clique_vertices,
                      size_t row_start) {
    const std::vector<size_t> &v = clique_vertices;

    for (size_t j = 0; j < v.size(); ++j) {
        for (size_t i = 0; i <= j; ++i) {
            size_t row = coord_to_upper_triangular_index({v[i], v[j]});
            H_I.push_back(row_start + row);
        }
    }
}

void decompose_with_sparsity_pattern(std::vector<size_t> &H_I,
                                     std::vector<SupportedConeT> &cones_new,
                                     const SparsityPattern &spattern, size_t row) {
    const SuperNodeTree &sntree = spattern.sntree;

    for (size_t i = 0; i < sntree.n_cliques; ++i) {
        VertexSet clique = sntree.get_clique(i);

        // the graph and tree algorithms determined the clique vertices of an
        // AMD-permuted matrix. Since the location of the data hasn't changed
        // in reality, we have to map the clique vertices back
        std::vector<size_t> c;
        c.reserve(clique.len());
        for (size_t v : clique) {
            c.push_back(spattern.ordering[v]);
        }
        std::sort(c.begin(), c.end());

        add_subblock_map(H_I, c, row);

        // add a new cone for this subblock
        size_t cdim = sntree.get_nblk(i);
        cones_new.push_back(SupportedConeT::PSDTriangleConeT(cdim));
    }
}

// -----------------------------------------
// augment_compact.rs helpers
// -----------------------------------------

using BlockOverlapTriplet = std::tuple<size_t, size_t, bool>;

// Given a clique's supernodes and separators, compute all the indices (i, j)
// of the corresponding matrix block in the format (i, j, flag), where flag is
// true if entry (i, j) corresponds to an overlap of the clique.
std::vector<BlockOverlapTriplet> get_block_indices(const std::vector<size_t> &snode,
                                                   const std::vector<size_t> &separator,
                                                   size_t nv) {
    size_t N = separator.size() + snode.size();

    std::vector<BlockOverlapTriplet> block_indices;
    block_indices.reserve(triangular_number(N));

    for (size_t j : separator) {
        for (size_t i : separator) {
            if (i <= j) {
                block_indices.emplace_back(i, j, true);
            }
        }
    }

    for (size_t j : snode) {
        for (size_t i : snode) {
            if (i <= j) {
                block_indices.emplace_back(i, j, false);
            }
        }
    }

    for (size_t i : snode) {
        for (size_t j : separator) {
            block_indices.emplace_back(std::min(i, j), std::max(i, j), false);
        }
    }

    // sort_by_cached_key(x.1 * nv + x.0)  (stable)
    std::vector<size_t> keys(block_indices.size());
    for (size_t k = 0; k < keys.size(); ++k) {
        keys[k] = std::get<1>(block_indices[k]) * nv + std::get<0>(block_indices[k]);
    }
    std::vector<size_t> perm(keys.size());
    std::iota(perm.begin(), perm.end(), size_t{0});
    std::stable_sort(perm.begin(), perm.end(),
                     [&](size_t a, size_t b) { return keys[a] < keys[b]; });
    std::vector<BlockOverlapTriplet> sorted;
    sorted.reserve(block_indices.size());
    for (size_t k : perm) {
        sorted.push_back(block_indices[k]);
    }
    return sorted;
}

// Return the row ranges of each clique after the decomposition, shifted by
// `row_start`.
std::unordered_map<size_t, Range> clique_rows_map(size_t row_start, const SuperNodeTree &sntree) {
    size_t n_cliques = sntree.n_cliques;

    std::unordered_map<size_t, Range> out;
    out.reserve(n_cliques);

    for (size_t ii = n_cliques; ii-- > 0;) {
        size_t num_rows = triangular_number(sntree.get_nblk(ii));
        Range rows{row_start, row_start + num_rows};
        size_t indx = sntree.snode_post[ii];
        out.emplace(indx, rows);
        row_start += num_rows;
    }

    return out;
}

// Find the index of k=svec(i, j) in the parent clique `par_clique`.
size_t parent_block_indices(const std::vector<size_t> &parent_clique, size_t i, size_t j) {
    size_t ir = static_cast<size_t>(
        std::lower_bound(parent_clique.begin(), parent_clique.end(), i) - parent_clique.begin());
    size_t jr = static_cast<size_t>(
        std::lower_bound(parent_clique.begin(), parent_clique.end(), j) - parent_clique.begin());
    return coord_to_upper_triangular_index({ir, jr});
}

// Given the svec index `k` and an offset `row_range_col.first`, return the
// location of the (i, j)th entry in the row vector `rowval`, or nothing if
// the entry corresponds to an added edge (zero) from clique merging.
std::optional<size_t> get_row_index(size_t k, const std::vector<size_t> &rowval, Range row_range,
                                    Range row_range_col) {
    if (row_range_col == Range{0, 0}) {
        return std::nullopt;
    }

    size_t k_shift = row_range.first + k;

    // determine upper set boundary of where the row could be
    size_t u = std::min(row_range_col.second, row_range_col.first + k_shift + 1);

    // find index of first entry >= k_shift, starting in the interval [l, u]
    size_t l = row_range_col.first;
    size_t r = static_cast<size_t>(
        std::lower_bound(rowval.begin() + static_cast<ptrdiff_t>(l),
                         rowval.begin() + static_cast<ptrdiff_t>(u), k_shift) -
        rowval.begin());

    // if no r s.t. rowval[r] = k_shift was found, the (i, j)th entry
    // represents an added edge (zero) from clique merging
    if (r >= u || rowval[r] != k_shift) {
        return std::nullopt;
    }
    return r;
}

// Given the nominal entry position `k = linearindex(i, j)` find and modify
// with `new_row_val` the actual location of that entry in the row vector.
void modify_clique_rows(std::vector<size_t> &v, size_t k, const std::vector<size_t> &rowval,
                        size_t new_row_val, Range row_range, Range row_range_col) {
    std::optional<size_t> row_0 = get_row_index(k, rowval, row_range, row_range_col);

    // row_0 = nothing happens when (i, j) references an edge that was added
    // by merging cliques, and we can disregard it.
    if (row_0) {
        v[*row_0] = new_row_val;
    }
}

// Loop over all entries (i, j) in the clique and either set the correct row
// in `A_I` and `b_I` if (i, j) is not an overlap, or add an overlap column
// with (-1 and +1) in the correct positions.
size_t add_clique_entries(std::vector<size_t> &A_I, std::vector<size_t> &b_I,
                          const std::vector<size_t> &A_rowval,
                          const std::vector<size_t> &b_nzind,
                          const std::vector<BlockOverlapTriplet> &block_indices,
                          const std::vector<size_t> &parent_clique, Range parent_rows, size_t col,
                          size_t row_ptr, size_t overlap_ptr, Range row_range, Range row_range_col,
                          Range row_range_b) {
    for (size_t counter = 0; counter < block_indices.size(); ++counter) {
        size_t new_row_val = row_ptr + counter;
        auto [i, j, is_overlap] = block_indices[counter];

        // a block index that corresponds to an overlap
        if (is_overlap) {
            if (col == 0) {
                // this creates the +1 entry
                A_I[overlap_ptr] = new_row_val;
                // this creates the -1 entry
                A_I[overlap_ptr + 1] = parent_rows.first + parent_block_indices(parent_clique, i, j);
                overlap_ptr += 2;
            }
        } else {
            size_t k = coord_to_upper_triangular_index({i, j});
            modify_clique_rows(A_I, k, A_rowval, new_row_val, row_range, row_range_col);
            if (col == 0) {
                modify_clique_rows(b_I, k, b_nzind, new_row_val, row_range, row_range_b);
            }
        }
    }
    return overlap_ptr;
}

// Handles all cones that are not decomposed by a sparsity pattern
std::pair<size_t, size_t> add_entries_with_cone(std::vector<size_t> &Aa_I,
                                                std::vector<size_t> &ba_I,
                                                std::vector<SupportedConeT> &cones_new,
                                                std::vector<ConeMapEntry> &cone_maps,
                                                const CscMatrix &A, const SparseVector &b,
                                                Range row_range, const SupportedConeT &cone,
                                                size_t row_ptr, size_t overlap_ptr) {
    size_t n = A.ncols();
    ptrdiff_t offset =
        static_cast<ptrdiff_t>(row_ptr) - static_cast<ptrdiff_t>(row_range.first);

    // populate b
    auto row_range_col_b = get_rows_vec(b, row_range);
    if (row_range_col_b) {
        for (size_t k = row_range_col_b->first; k < row_range_col_b->second; ++k) {
            ba_I[k] = static_cast<size_t>(static_cast<ptrdiff_t>(b.nzind[k]) + offset);
        }
    }

    // populate A
    for (size_t col = 0; col < n; ++col) {
        // indices that store the rows in column col in A
        auto row_range_col = get_rows_mat(A, col, row_range);
        if (row_range_col) {
            for (size_t k = row_range_col->first; k < row_range_col->second; ++k) {
                Aa_I[k] = static_cast<size_t>(static_cast<ptrdiff_t>(A.rowval[k]) + offset);
            }
        }
    }

    // here we make a copy of the cone
    cones_new.push_back(cone);

    // since this cone is standalone and not decomposed, the index of its
    // origin cone must be either one more than the previous one, or 0 if it's
    // the first
    size_t orig_index = cone_maps.empty() ? 0 : cone_maps.back().orig_index + 1;

    cone_maps.push_back(ConeMapEntry{orig_index, std::nullopt});

    return {row_ptr + cone.nvars(), overlap_ptr};
}

// Returns a clique directly from index i, rather than accessing the snode and
// separators via the postordering.  Only used in the compact problem
// decomposition functions.
VertexSet get_clique_by_index(const SuperNodeTree &sntree, size_t i) {
    VertexSet out;
    out.extend(sntree.snode[i]);
    out.extend(sntree.separators[i]);
    return out;
}

// Handle decomposable cones with a SparsityPattern. The row vectors A_I and
// b_I have to be edited in such a way that entries of one clique appear
// contiguously.
std::pair<size_t, size_t> add_entries_with_sparsity_pattern(
    std::vector<size_t> &A_I, std::vector<size_t> &b_I,
    std::vector<SupportedConeT> &cones_new, std::vector<ConeMapEntry> &cone_maps,
    const CscMatrix &A, const SparseVector &b, Range row_range, const SparsityPattern &spattern,
    size_t spattern_index, size_t row_ptr, size_t overlap_ptr) {
    const SuperNodeTree &sntree = spattern.sntree;
    const std::vector<size_t> &ordering = spattern.ordering;

    size_t n = A.ncols();

    // determine the row ranges for each of the subblocks
    auto clique_to_rows = clique_rows_map(row_ptr, sntree);

    // loop over cliques in descending topological order
    for (size_t ii = sntree.n_cliques; ii-- > 0;) {
        size_t i = ii;

        // get supernodes and separators and undo the reordering
        std::vector<size_t> separator;
        std::vector<size_t> snode;
        for (size_t v : sntree.get_separators(i)) {
            separator.push_back(ordering[v]);
        }
        for (size_t v : sntree.get_snode(i)) {
            snode.push_back(ordering[v]);
        }
        std::sort(separator.begin(), separator.end());
        std::sort(snode.begin(), snode.end());

        // compute sorted block indices (i, j, flag) for this clique with an
        // information flag whether an entry (i, j) is an overlap
        auto block_indices = get_block_indices(snode, separator, ordering.size());

        // If we encounter an overlap with a parent clique we have to be able
        // to find the location of the overlapping entry. Therefore load and
        // reorder the parent clique
        Range parent_rows{0, 0};
        std::vector<size_t> parent_clique;
        if (i == (sntree.n_cliques - 1)) {
            parent_rows = {0, 0};
        } else {
            size_t parent_index = sntree.get_clique_parent(i);
            parent_rows = clique_to_rows.at(parent_index);
            VertexSet pc = get_clique_by_index(sntree, parent_index);
            parent_clique.reserve(pc.len());
            for (size_t v : pc) {
                parent_clique.push_back(ordering[v]);
            }
            std::sort(parent_clique.begin(), parent_clique.end());
        }

        // Loop over all the columns and shift the rows in A_I and b_I
        // according to the clique structure
        for (size_t col = 0; col < n; ++col) {
            Range row_range_col = get_rows_mat(A, col, row_range).value_or(Range{0, 0});

            Range row_range_b{0, 0};
            if (col == 0) {
                row_range_b = get_rows_vec(b, row_range).value_or(Range{0, 0});
            }

            overlap_ptr = add_clique_entries(A_I, b_I, A.rowval, b.nzind, block_indices,
                                             parent_clique, parent_rows, col, row_ptr,
                                             overlap_ptr, row_range, row_range_col, row_range_b);
        }

        // create new PSD cones for the subblocks, and tag them with their
        // tree and clique number
        size_t cone_dim = sntree.get_nblk(i);
        cones_new.push_back(SupportedConeT::PSDTriangleConeT(cone_dim));
        cone_maps.push_back(ConeMapEntry{spattern.orig_index,
                                         std::make_pair(spattern_index, i)});
        row_ptr += triangular_number(cone_dim);
    }

    return {row_ptr, overlap_ptr};
}

// -----------------------------------------
// reverse_standard.rs helpers
// -----------------------------------------

std::pair<std::vector<size_t>, std::vector<FloatT>> number_of_overlaps_in_rows(const CscMatrix &A) {
    // sum the entries row-wise
    std::vector<FloatT> n_overlaps(A.nrows(), 0.0);
    A.row_sums(n_overlaps);

    std::vector<size_t> ri;
    std::vector<FloatT> vals;
    for (size_t i = 0; i < n_overlaps.size(); ++i) {
        if (n_overlaps[i] > 1.0) {
            ri.push_back(i);
            vals.push_back(n_overlaps[i]);
        }
    }
    return {ri, vals};
}

// -----------------------------------------
// reverse_compact.rs helpers
// -----------------------------------------

size_t add_blocks_with_sparsity_pattern(std::vector<FloatT> &new_s,
                                        const std::vector<FloatT> &old_s,
                                        std::vector<FloatT> &new_z,
                                        const std::vector<FloatT> &old_z, Range row_range,
                                        const SparsityPattern &spattern, size_t clique_index,
                                        std::vector<size_t> &clique_buffer, size_t row_ptr) {
    const SuperNodeTree &sntree = spattern.sntree;
    const std::vector<size_t> &ordering = spattern.ordering;

    // load the clique into the buffer provided
    VertexSet clique = sntree.get_clique(clique_index);
    clique_buffer.resize(clique.len());
    size_t idx = 0;
    for (size_t v : clique) {
        clique_buffer[idx] = ordering[v];
        ++idx;
    }
    std::sort(clique_buffer.begin(), clique_buffer.end());

    size_t counter = 0;
    for (size_t j : clique_buffer) {
        for (size_t i : clique_buffer) {
            if (i <= j) {
                size_t offset = coord_to_upper_triangular_index({i, j});
                new_s[row_range.first + offset] += old_s[row_ptr + counter];
                // notice: z overwrites (instead of adding) the overlapping entries
                new_z[row_range.first + offset] = old_z[row_ptr + counter];
                ++counter;
            }
        }
    }

    return row_ptr + triangular_number(clique.len());
}

size_t add_blocks_with_cone(std::vector<FloatT> &new_s, const std::vector<FloatT> &old_s,
                            std::vector<FloatT> &new_z, const std::vector<FloatT> &old_z,
                            Range row_range, const SupportedConeT &cone, size_t row_ptr) {
    size_t nvars = cone.nvars();
    for (size_t k = 0; k < nvars; ++k) {
        new_s[row_range.first + k] = old_s[row_ptr + k];
        new_z[row_range.first + k] = old_z[row_ptr + k];
    }
    return row_ptr + nvars;
}

// -----------------------------------------
// psd_completion.rs helpers
// -----------------------------------------

// positive semidefinite completion (from Vandenberghe - Chordal Graphs...,
// p. 362).  input: A - positive definite completable matrix
void psd_complete(DenseMatrix &A, const SparsityPattern &pattern) {
    const SuperNodeTree &sntree = pattern.sntree;
    const std::vector<size_t> &p = pattern.ordering;
    std::vector<size_t> ip = invperm(p);
    size_t N = A.ncols();

    // permutate matrix based on ordering p
    // W is in the order that the cliques are based on
    DenseMatrix W = DenseMatrix::zeros(N, N);
    subsref(W, A, p, p);

    // go through supernode tree in descending order (given a post-ordering).
    DenseMatrix Waa, Wan, Wea, WeaY;

    CholeskyEngine chol(0);
    SVDEngine svd({0, 0});

    for (size_t jj = sntree.n_cliques - 1; jj-- > 0;) {
        size_t j = jj;

        // set of snd(i) sorted using the numerical ordering i,i+1,...i+ni
        const VertexSet &nu = sntree.get_snode(j);

        // index set containing the elements of col(i) \ snd(i)
        // sorted using numerical ordering σ(i)
        const VertexSet &alpha = sntree.get_separators(j);

        // index set containing the row indices of the lower-triangular zeros
        // in column i (i: representative index) sorted by σ(i)
        size_t i = nu[0];
        std::vector<size_t> eta;
        for (size_t x = i + 1; x < N; ++x) {
            if (!alpha.contains(x) && !nu.contains(x)) {
                eta.push_back(x);
            }
        }

        Waa.resize(alpha.len(), alpha.len());
        Wan.resize(alpha.len(), nu.len());
        Wea.resize(eta.size(), alpha.len());

        subsref(Waa, W, alpha.elems, alpha.elems);
        subsref(Wan, W, alpha.elems, nu.elems);
        subsref(Wea, W, eta, alpha.elems);

        // Solve Wαα \ Wαν.  First try Cholesky, and then fall back to pinv
        // if it fails.  NB: cholesky does not modify the matrix it factors,
        // but the SVD call will
        if (alpha.len() > 0) {
            chol.resize(alpha.len());
            try {
                chol.factor(Waa);
                chol.solve(Wan);
            } catch (const DenseFactorizationError &) {
                svd.resize({alpha.len(), alpha.len()});
                svd.factor(Waa); // throws on failure (Rust unwraps)
                svd.solve(Wan);  // pinv solve
            }
        }

        const DenseMatrix &Y = Wan; // solved in place
        WeaY.resize(eta.size(), nu.len());
        mul(WeaY, Wea, Y, 1.0, 0.0);

        subsasgn(W, eta, nu.elems, WeaY);

        // symmetry condition
        subsasgn(W, nu.elems, eta, adjoint(WeaY));
    }

    // invert the permutation
    subsref(A, W, ip, ip);
}

void complete(std::span<FloatT> z, const SparsityPattern &pattern) {
    size_t n = pattern.ordering.size();
    DenseMatrix Z = DenseMatrix::zeros(n, n);
    svec_to_mat(Z, z);
    psd_complete(Z, pattern);
    mat_to_svec(z, Z);
}

} // namespace

// -----------------------------------------
// decomp/mod.rs
// -----------------------------------------

std::tuple<CscMatrix, std::vector<FloatT>, CscMatrix, std::vector<FloatT>,
           std::vector<SupportedConeT>>
ChordalInfo::Impl::decomp_augment(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                                  std::span<const FloatT> b, const DefaultSettings &settings) {
    if (settings.chordal_decomposition_compact) {
        return decomp_augment_compact(P, q, A, b);
    }
    return decomp_augment_standard(P, q, A, b);
}

DefaultVariables ChordalInfo::Impl::decomp_reverse(
    const DefaultVariables &old_vars, const std::vector<SupportedConeT> &old_cones,
    const DefaultSettings &settings) const {
    // We should have either H (for standard decomp) or cone_maps (for
    // compact decomp) but never both, and they should be consistent with the
    // settings
    assert(settings.chordal_decomposition_compact == !H.has_value());
    assert(settings.chordal_decomposition_compact == cone_maps.has_value());

    // here `old_cones` are the ones that were used internally in the solver,
    // producing internal solution in `old_vars`; the cones for the problem as
    // provided by the user or the upstream presolver are held internally in
    // chordal_info.init_cones

    auto [n, m] = init_dims;
    DefaultVariables new_vars(n, m);

    std::copy_n(old_vars.x.begin(), n, new_vars.x.begin());

    // reassemble the original variables s and z
    if (settings.chordal_decomposition_compact) {
        decomp_reverse_compact(new_vars, old_vars, old_cones);
    } else {
        decomp_reverse_standard(new_vars, old_vars, old_cones);
    }

    if (settings.chordal_decomposition_complete_dual) {
        psd_completion(new_vars);
    }

    return new_vars;
}

// -----------------------------------------
// augment_standard.rs
// -----------------------------------------

std::tuple<CscMatrix, std::vector<FloatT>, CscMatrix, std::vector<FloatT>,
           std::vector<SupportedConeT>>
ChordalInfo::Impl::decomp_augment_standard(const CscMatrix &P, std::span<const FloatT> q,
                                           const CscMatrix &A, std::span<const FloatT> b) {
    // allocate H and new decomposed cones.  H will be stored in chordal_info
    // and is required for the reversal step
    auto [H_new, cones_new] = find_standard_H_and_cones();

    size_t Hn = H_new.ncols();

    CscMatrix zeros_nn = CscMatrix::zeros(Hn, Hn);
    CscMatrix P_new = CscMatrix::blockdiag({&P, &zeros_nn});

    std::vector<FloatT> q_new(q.size() + Hn, 0.0);
    std::copy(q.begin(), q.end(), q_new.begin());

    CscMatrix negI = CscMatrix::identity(Hn);
    negI.negate();
    CscMatrix Z = CscMatrix::zeros(Hn, A.ncols());

    CscMatrix A_new = CscMatrix::hvcat({{&A, &H_new}, {&Z, &negI}});

    std::vector<FloatT> b_new(b.size() + Hn, 0.0);
    std::copy(b.begin(), b.end(), b_new.begin());

    // save the H matrix for use when reconstructing the solution to the
    // original problem
    H = std::move(H_new);

    return {P_new, q_new, A_new, b_new, cones_new};
}

// Find the transformation matrix `H` and its associated cones for the
// standard decomposition.
std::pair<CscMatrix, std::vector<SupportedConeT>>
ChordalInfo::Impl::find_standard_H_and_cones() const {
    // the cones that we used to form the decomposition
    const auto &cones = init_cones;

    // preallocate H and new decomposed cones
    size_t lenH = find_H_col_dimension();
    std::vector<size_t> H_I;
    H_I.reserve(lenH);

    // ncones from decomposition, plus one for an additional equality constraint
    std::vector<SupportedConeT> cones_new;
    cones_new.reserve(final_cone_count() + 1);

    // +1 cone count above is for this equality constraint
    size_t m = init_dims.second;
    cones_new.push_back(SupportedConeT::ZeroConeT(m));

    // an iterator for the patterns.  We will expand cones assuming that they
    // are non-decomposed until we reach an index that agrees with the
    // internally stored coneidx of the next pattern.
    auto patterns_iter = spatterns.begin();
    size_t row = 0;

    for (size_t coneidx = 0; coneidx < cones.size(); ++coneidx) {
        const SupportedConeT &cone = cones[coneidx];
        if (patterns_iter != spatterns.end() && patterns_iter->orig_index == coneidx) {
            assert(cone.tag == SupportedConeTag::PSDTriangleCone);
            decompose_with_sparsity_pattern(H_I, cones_new, *patterns_iter, row);
            ++patterns_iter;
        } else {
            decompose_with_cone(H_I, cones_new, cone, row);
        }

        row += cone.nvars();
    }

    std::vector<size_t> H_J(lenH);
    std::iota(H_J.begin(), H_J.end(), size_t{0});
    CscMatrix H_new =
        CscMatrix::new_from_triplets(row, lenH, H_I, H_J, std::vector<FloatT>(lenH, 1.0));

    return {H_new, cones_new};
}

size_t ChordalInfo::Impl::find_H_col_dimension() const {
    auto [cols, overlaps] = get_decomposed_dim_and_overlaps();
    return cols;
}

// -----------------------------------------
// augment_compact.rs
// -----------------------------------------

std::tuple<CscMatrix, std::vector<FloatT>, CscMatrix, std::vector<FloatT>,
           std::vector<SupportedConeT>>
ChordalInfo::Impl::decomp_augment_compact(const CscMatrix &P, std::span<const FloatT> q,
                                          const CscMatrix &A, std::span<const FloatT> b) {
    auto [A_new, b_new, cones_new] = find_compact_A_b_and_cones(A, b);

    // how many variables did we add?
    size_t nadd = A_new.ncols() - A.ncols();

    CscMatrix zeros_add = CscMatrix::zeros(nadd, nadd);
    CscMatrix P_new = CscMatrix::blockdiag({&P, &zeros_add});

    std::vector<FloatT> q_new(q.size() + nadd, 0.0);
    std::copy(q.begin(), q.end(), q_new.begin());

    return {P_new, q_new, A_new, b_new, cones_new};
}

std::tuple<CscMatrix, std::vector<FloatT>, std::vector<SupportedConeT>>
ChordalInfo::Impl::find_compact_A_b_and_cones(const CscMatrix &A, std::span<const FloatT> b) {
    // the cones that we used to form the decomposition
    const auto &cones = init_cones;

    // determine number of final augmented matrix and number of overlapping entries
    auto [Aa_m, Aa_n, n_overlaps] = find_A_dimension(A);

    // allocate sparse components for the augmented A
    size_t Aa_nnz = A.nnz() + 2 * n_overlaps;
    std::vector<size_t> Aa_I(Aa_nnz, SENTINEL); // SENTINEL forces a failure if not overwritten
    std::vector<size_t> Aa_J = chordal_internal::extra_columns(Aa_nnz, A.nnz(), A.ncols());
    std::vector<FloatT> Aa_V = chordal_internal::alternating_sequence(Aa_nnz, A.nnz());
    chordal_internal::findnz_into(Aa_J, Aa_V, A);

    // allocate sparse components for the augmented b
    SparseVector bs = SparseVector::new_from_dense(b);
    std::vector<size_t> ba_I(bs.nzval.size(), SENTINEL);

    // preallocate the decomposed cones and the mapping from decomposed cones
    // back to the originals
    size_t n_decomposed = final_cone_count();
    std::vector<SupportedConeT> cones_new;
    cones_new.reserve(n_decomposed);
    std::vector<ConeMapEntry> cone_maps_new;
    cone_maps_new.reserve(n_decomposed);

    // an enumerate-like mutable iterator for the patterns.  We will expand
    // cones assuming that they are non-decomposed until we reach an index
    // that agrees with the internally stored orig_index of the next pattern.
    auto patterns_iter = spatterns.begin();
    size_t patterns_count = 0;
    auto row_ranges = cone_ranges(cones);

    size_t row_ptr = 0;         // index to start of next cone in A_I
    size_t overlap_ptr = A.nnz(); // index to next row for +1, -1 overlap entries

    for (size_t coneidx = 0; coneidx < cones.size(); ++coneidx) {
        const SupportedConeT &cone = cones[coneidx];
        Range row_range = row_ranges[coneidx];
        if (patterns_iter != spatterns.end() && patterns_iter->orig_index == coneidx) {
            assert(cone.tag == SupportedConeTag::PSDTriangleCone);
            std::tie(row_ptr, overlap_ptr) = add_entries_with_sparsity_pattern(
                Aa_I, ba_I, cones_new, cone_maps_new, A, bs, row_range, *patterns_iter,
                patterns_count, row_ptr, overlap_ptr);
            ++patterns_iter;
            ++patterns_count;
        } else {
            std::tie(row_ptr, overlap_ptr) =
                add_entries_with_cone(Aa_I, ba_I, cones_new, cone_maps_new, A, bs, row_range,
                                      cone, row_ptr, overlap_ptr);
        }
    }

    // save the cone_maps for use when reconstructing the solution to the
    // original problem
    cone_maps = std::move(cone_maps_new);

    // every entry must have been overwritten (Rust panics via usize::MAX here)
    for (size_t v : Aa_I) {
        assert(v != SENTINEL);
    }
    for (size_t v : ba_I) {
        assert(v != SENTINEL);
    }

    CscMatrix A_new = CscMatrix::new_from_triplets(Aa_m, Aa_n, Aa_I, Aa_J, Aa_V);

    SparseVector b_out;
    b_out.nzind = std::move(ba_I);
    b_out.nzval = std::move(bs.nzval);
    b_out.n = Aa_m;
    std::vector<FloatT> b_new = b_out.to_dense();

    return {A_new, b_new, cones_new};
}

// find the dimension of the `compact' form `A' matrix and its number of overlaps
std::tuple<size_t, size_t, size_t> ChordalInfo::Impl::find_A_dimension(const CscMatrix &A) const {
    auto [dim, num_overlaps] = get_decomposed_dim_and_overlaps();

    size_t rows = dim;
    size_t cols = A.ncols() + num_overlaps;

    return {rows, cols, num_overlaps};
}

// -----------------------------------------
// reverse_standard.rs
// -----------------------------------------

void ChordalInfo::Impl::decomp_reverse_standard(
    DefaultVariables &new_vars, const DefaultVariables &old_vars,
    const std::vector<SupportedConeT> &) const {
    const CscMatrix &Hmat = *H;
    size_t m = new_vars.dims().second;

    std::span<const FloatT> old_s_tail(old_vars.s.data() + m, old_vars.s.size() - m);
    Hmat.gemv(new_vars.s, old_s_tail, 1.0, 0.0);

    std::span<const FloatT> old_z_tail(old_vars.z.data() + m, old_vars.z.size() - m);
    Hmat.gemv(new_vars.z, old_z_tail, 1.0, 0.0);

    // to remove the overlaps we take the average of the values for each
    // overlap by dividing by the number of blocks that overlap in a
    // particular entry, i.e. number of 1s in each row of H
    auto [rows, nnzs] = number_of_overlaps_in_rows(Hmat);

    for (size_t k = 0; k < rows.size(); ++k) {
        new_vars.z[rows[k]] /= nnzs[k];
    }
}

// -----------------------------------------
// reverse_compact.rs
// -----------------------------------------

void ChordalInfo::Impl::decomp_reverse_compact(
    DefaultVariables &new_vars, const DefaultVariables &old_vars,
    const std::vector<SupportedConeT> &old_cones) const {
    const std::vector<FloatT> &old_s = old_vars.s;
    const std::vector<FloatT> &old_z = old_vars.z;
    std::vector<FloatT> &new_s = new_vars.s;
    std::vector<FloatT> &new_z = new_vars.z;

    // the cones for the originating problem, i.e. the cones that are
    // compatible with the new_vars we want to populate, are held in
    // chordal_info.init_cones

    const auto &cone_maps_ref = *cone_maps;
    auto row_ranges = cone_ranges(init_cones);
    size_t row_ptr = 0;

    // add the blocks for each cone requires a buffer in which to hold sorted
    // cliques.  Allocate it here to avoid repeated allocations.  The size of
    // each clique is never bigger than the associated nblk
    std::vector<size_t> clique_buffer(largest_nblk());

    for (size_t k = 0; k < old_cones.size(); ++k) {
        const SupportedConeT &cone = old_cones[k];
        const ConeMapEntry &cone_map = cone_maps_ref[k];
        Range row_range = row_ranges[cone_map.orig_index];

        if (!cone_map.tree_and_clique.has_value()) {
            row_ptr =
                add_blocks_with_cone(new_s, old_s, new_z, old_z, row_range, cone, row_ptr);
        } else {
            assert(cone.tag == SupportedConeTag::PSDTriangleCone);

            auto [tree_index, clique_index] = *cone_map.tree_and_clique;
            const SparsityPattern &pattern = spatterns[tree_index];

            row_ptr = add_blocks_with_sparsity_pattern(new_s, old_s, new_z, old_z, row_range,
                                                       pattern, clique_index, clique_buffer,
                                                       row_ptr);
        }
    }
}

// the largest nblk across all spatterns
size_t ChordalInfo::Impl::largest_nblk() const {
    size_t max_block = 0;
    for (const auto &sp : spatterns) {
        const auto &nblk = *sp.sntree.nblk;
        size_t m = nblk.empty() ? 0 : *std::max_element(nblk.begin(), nblk.end());
        max_block = std::max(max_block, m);
    }
    return max_block;
}

// -----------------------------------------
// psd_completion.rs
// -----------------------------------------

void ChordalInfo::Impl::psd_completion(DefaultVariables &variables) const {
    // working now with the cones from the original problem, not the
    // decomposed ones
    const auto &cones = init_cones;

    auto row_ranges = cone_ranges(cones);

    // loop over just the patterns
    for (const auto &pattern : spatterns) {
        Range row_range = row_ranges[pattern.orig_index];
        std::span<FloatT> z(variables.z.data() + row_range.first,
                            row_range.second - row_range.first);
        complete(z, pattern);
    }
}

} // namespace clarabel
