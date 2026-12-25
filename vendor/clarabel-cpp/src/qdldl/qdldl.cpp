// C++ port of Clarabel.rs src/qdldl/qdldl.rs
#include "clarabel/qdldl.hpp"
#include "clarabel/qdldl_internal.hpp"

#include "clarabel/amd.hpp"

#include <algorithm>
#include <cassert>
#include <numeric>

namespace clarabel {
QDLDLError::QDLDLError(QDLDLErrorKind k)
    : std::runtime_error([&] {
          switch (k) {
          case QDLDLErrorKind::IncompatibleDimension:
              return "Matrix dimension fields are incompatible";
          case QDLDLErrorKind::EmptyColumn:
              return "Matrix has a zero column";
          case QDLDLErrorKind::NotUpperTriangular:
              return "Matrix is not upper triangular";
          case QDLDLErrorKind::ZeroPivot:
              return "Matrix factorization produced a zero pivot";
          case QDLDLErrorKind::InvalidPermutation:
              return "Invalid permutation vector supplied";
          }
          return "QDLDL error";
      }()),
      kind(k) {}

namespace qdldl_internal {

static constexpr size_t QDLDL_UNKNOWN = std::numeric_limits<size_t>::max();

//---------------- etree ----------------

void etree(size_t n, const std::vector<size_t> &Ap, const std::vector<size_t> &Ai,
                        std::vector<size_t> &work, std::vector<size_t> &Lnz,
                        std::vector<size_t> &etree) {
    std::fill(work.begin(), work.end(), size_t{0});
    std::fill(Lnz.begin(), Lnz.end(), size_t{0});
    std::fill(etree.begin(), etree.end(), QDLDL_UNKNOWN);

    for (size_t j = 0; j < n; ++j) {
        work[j] = j;
        for (size_t p = Ap[j]; p < Ap[j + 1]; ++p) {
            size_t i = Ai[p];
            while (work[i] != j) {
                if (etree[i] == QDLDL_UNKNOWN) {
                    etree[i] = j;
                }
                Lnz[i] += 1;
                work[i] = j;
                i = etree[i];
            }
        }
    }
}

//---------------- factor inner ----------------

size_t factor_inner(size_t n, const std::vector<size_t> &Ap,
                                 const std::vector<size_t> &Ai, const std::vector<FloatT> &Ax,
                                 std::vector<size_t> &Lp, std::vector<size_t> &Li,
                                 std::vector<FloatT> &Lx, std::vector<FloatT> &D,
                                 std::vector<FloatT> &Dinv, const std::vector<size_t> &Lnz,
                                 const std::vector<size_t> &etree, std::vector<bool> &bwork,
                                 std::vector<size_t> &iwork, std::vector<FloatT> &fwork,
                                 bool logical_factor, const std::vector<int8_t> &Dsigns,
                                 bool regularize_enable, FloatT regularize_eps,
                                 FloatT regularize_delta, size_t &regularize_count) {
    regularize_count = 0;
    size_t positiveValuesInD = 0;

    // partition working memory into pieces
    auto &y_markers = bwork;
    std::span<size_t> y_idx(iwork.data(), n);
    std::span<size_t> elim_buffer(iwork.data() + n, n);
    std::span<size_t> next_colspace(iwork.data() + 2 * n, n);
    auto &y_vals = fwork;

    // set Lp to cumsum(Lnz), starting from zero
    Lp[0] = 0;
    size_t acc = 0;
    for (size_t i = 0; i < Lnz.size(); ++i) {
        acc += Lnz[i];
        Lp[i + 1] = acc;
    }

    // set all y_idx to be 'unused' initially; in each column of L,
    // the next available space to start is just the first space
    std::fill(y_markers.begin(), y_markers.end(), false);
    std::fill(y_vals.begin(), y_vals.end(), 0.0);
    std::fill(D.begin(), D.end(), 0.0);
    std::copy_n(Lp.begin(), Lp.size() - 1, next_colspace.begin());

    if (!logical_factor) {
        // Degenerate 0x0 factorization: nothing to do (Rust panics on
        // the bounds check below; we fail cleanly instead of UB).
        if (n == 0) {
            return 0;
        }
        // First element of the diagonal D.
        D[0] = Ax[0];
        if (regularize_enable) {
            FloatT sign = static_cast<FloatT>(Dsigns[0]);
            if (D[0] * sign < regularize_eps) {
                D[0] = regularize_delta * sign;
                regularize_count += 1;
            }
        }

        if (D[0] == 0.0) {
            throw QDLDLError(QDLDLErrorKind::ZeroPivot);
        }
        if (D[0] > 0.0) {
            positiveValuesInD += 1;
        }
        Dinv[0] = 1.0 / D[0];
    }

    // Start from second row (k=1) here. The upper LH corner is trivially 0
    // in L b/c we are only computing the subdiagonal elements
    for (size_t k = 1; k < n; ++k) {
        // NB : For each k, we compute a solution to
        // y = L(0:(k-1),0:k-1))\b, where b is the kth
        // column of A that sits above the diagonal.
        // The solution y is then the kth row of L,
        // with an implied '1' at the diagonal entry.

        size_t nnz_y = 0; // number of elements in this row of L

        // This loop determines where nonzeros will go in the kth
        // row of L, but doesn't compute the actual values
        for (size_t i = Ap[k]; i < Ap[k + 1]; ++i) {
            size_t bidx = Ai[i]; // we are working on this element of b

            // Initialize D[k] as the element of this column
            // corresponding to the diagonal place.  Don't use
            // this element as part of the elimination step
            // that computes the k^th row of L
            if (bidx == k) {
                D[k] = Ax[i];
                continue;
            }

            y_vals[bidx] = Ax[i]; // initialise y(bidx) = b(bidx)

            // use the forward elimination tree to figure
            // out which elements must be eliminated after
            // this element of b
            size_t next_idx = bidx;

            if (!y_markers[next_idx]) {
                // this y term not already visited
                y_markers[next_idx] = true;
                elim_buffer[0] = next_idx;
                size_t nnz_e = 1; // length of unvisited elimination path from here

                next_idx = etree[bidx];

                while (next_idx != QDLDL_UNKNOWN && next_idx < k) {
                    if (y_markers[next_idx]) {
                        break;
                    }
                    y_markers[next_idx] = true;
                    elim_buffer[nnz_e] = next_idx;
                    next_idx = etree[next_idx];
                    nnz_e += 1;
                }

                // now put the buffered elimination list into
                // my current ordering in reverse order
                while (nnz_e != 0) {
                    nnz_e -= 1;
                    y_idx[nnz_y] = elim_buffer[nnz_e];
                    nnz_y += 1;
                }
            }
        }

        // This for loop places nonzeros values in the k^th row
        for (size_t ii = nnz_y; ii-- > 0;) {
            size_t i = ii;
            // which column are we working on?
            size_t cidx = y_idx[i];

            // loop along the elements in this column of L
            // and subtract to solve to y
            size_t tmp_idx = next_colspace[cidx];

            // don't compute Lx for logical factorisation
            if (!logical_factor) {
                FloatT y_vals_cidx = y_vals[cidx];

                size_t f = Lp[cidx], l = tmp_idx;
                for (size_t p = f; p < l; ++p) {
                    y_vals[Li[p]] -= Lx[p] * y_vals_cidx;
                }

                // Now I have the cidx^th element of y = L\b.
                // so compute the corresponding element of
                // this row of L and put it into the right place
                FloatT Lx_tmp_idx = y_vals_cidx * Dinv[cidx];
                Lx[tmp_idx] = Lx_tmp_idx;
                D[k] -= y_vals_cidx * Lx_tmp_idx;
            }

            // record which row it went into
            Li[tmp_idx] = k;
            next_colspace[cidx] += 1;

            // reset the y_vals and indices back to zero/unused
            y_vals[cidx] = 0.0;
            y_markers[cidx] = false;
        }

        if (!logical_factor) {
            // apply dynamic regularization
            if (regularize_enable) {
                FloatT sign = static_cast<FloatT>(Dsigns[k]);
                if (D[k] * sign < regularize_eps) {
                    D[k] = regularize_delta * sign;
                    regularize_count += 1;
                }
            }

            // Maintain a count of the positive entries in D.
            // A zero pivot is a fatal error.
            if (D[k] == 0.0) {
                throw QDLDLError(QDLDLErrorKind::ZeroPivot);
            }
            if (D[k] > 0.0) {
                positiveValuesInD += 1;
            }

            Dinv[k] = 1.0 / D[k];
        }
    } // end for k

    return positiveValuesInD;
}

//---------------- triangular solves ----------------

// Solves (L+I)x = b, with x replacing b
void lsolve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
                         const std::vector<FloatT> &Lx, std::span<FloatT> x) {
    for (size_t i = 0; i < x.size(); ++i) {
        FloatT xi = x[i];
        for (size_t p = Lp[i]; p < Lp[i + 1]; ++p) {
            x[Li[p]] -= Lx[p] * xi;
        }
    }
}

// Solves (L+I)'x = b, with x replacing b
void ltsolve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
                          const std::vector<FloatT> &Lx, std::span<FloatT> x) {
    for (size_t ii = x.size(); ii-- > 0;) {
        FloatT s = 0.0;
        for (size_t p = Lp[ii]; p < Lp[ii + 1]; ++p) {
            s += Lx[p] * x[Li[p]];
        }
        x[ii] -= s;
    }
}

// Solves D(L+I)'x = b, with x replacing b
void dltsolve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
                           const std::vector<FloatT> &Lx, const std::vector<FloatT> &Dinv,
                           std::span<FloatT> x) {
    for (size_t ii = x.size(); ii-- > 0;) {
        FloatT s = 0.0;
        for (size_t p = Lp[ii]; p < Lp[ii + 1]; ++p) {
            s += Lx[p] * x[Li[p]];
        }
        x[ii] *= Dinv[ii];
        x[ii] -= s;
    }
}

// Solves Ax = b where A has given LDL factors, with x replacing b
void solve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
                        const std::vector<FloatT> &Lx, const std::vector<FloatT> &Dinv,
                        std::span<FloatT> b) {
    lsolve(Lp, Li, Lx, b);
    dltsolve(Lp, Li, Lx, Dinv, b);
}

// Construct an inverse permutation from a permutation. Throws on invalid input.
std::vector<size_t> invperm_checked(const std::vector<size_t> &p) {
    std::vector<size_t> b(p.size(), 0);
    for (size_t i = 0; i < p.size(); ++i) {
        size_t j = p[i];
        if (j < p.size() && b[j] == 0) {
            b[j] = i;
        } else {
            throw QDLDLError(QDLDLErrorKind::InvalidPermutation);
        }
    }
    return b;
}

// Given a sparse symmetric matrix A (upper triangular entries only), return
// permuted sparse symmetric matrix P = PAPt (also upper triangular), given
// the inverse permutation vector iperm, plus the index mapping A->PAPt.
// Follows Timothy Davis, Direct Methods for Sparse Linear Systems.
std::pair<CscMatrix, std::vector<size_t>> permute_symmetric(const CscMatrix &A, const std::vector<size_t> &iperm) {
    size_t n = A.nrows();
    CscMatrix P = CscMatrix::spalloc(n, n, A.nnz());

    std::vector<size_t> AtoPAPt(A.nnz(), 0);

    auto &Pr = P.rowval;
    auto &Pc = P.colptr;
    auto &Pv = P.nzval;
    const auto &Ar = A.rowval;
    const auto &Ac = A.colptr;
    const auto &Av = A.nzval;

    // 1. count number of entries that each column of P will have,
    // keeping in mind the row permutation
    std::vector<size_t> num_entries(n, 0);
    for (size_t colA = 0; colA < n; ++colA) {
        size_t colP = iperm[colA];
        for (size_t p = Ac[colA]; p < Ac[colA + 1]; ++p) {
            size_t rowA = Ar[p];
            size_t rowP = iperm[rowA];
            if (rowA <= colA) {
                size_t col_idx = std::max(rowP, colP);
                num_entries[col_idx] += 1;
            }
        }
    }

    // 2. calculate permuted Pc from number of entries
    Pc[0] = 0;
    size_t acc2 = 0;
    for (size_t k = 0; k < n; ++k) {
        Pc[k + 1] = acc2 + num_entries[k];
        acc2 = Pc[k + 1];
    }
    // reuse num_entries to keep track of free entries in rowval
    std::copy_n(Pc.begin(), n, num_entries.begin());
    auto &row_starts = num_entries;

    // 3. permute the row entries and position of corresponding nzval
    for (size_t colA = 0; colA < n; ++colA) {
        size_t colP = iperm[colA];
        for (size_t rowA_idx = Ac[colA]; rowA_idx < Ac[colA + 1]; ++rowA_idx) {
            size_t rowA = Ar[rowA_idx];
            if (rowA <= colA) {
                size_t rowP = iperm[rowA];
                size_t col_idx = std::max(colP, rowP);

                size_t rowP_idx = row_starts[col_idx];

                Pr[rowP_idx] = std::min(colP, rowP);
                Pv[rowP_idx] = Av[rowA_idx];

                AtoPAPt[rowA_idx] = rowP_idx;

                row_starts[col_idx] += 1;
            }
        }
    }

    return {std::move(P), std::move(AtoPAPt)};
}

} // namespace qdldl_internal

//---------------- workspace ----------------

namespace internal {

QDLDLWorkspace::QDLDLWorkspace(CscMatrix triuA_, std::vector<size_t> AtoPAPt_,
                               std::vector<int8_t> Dsigns_, bool regularize_enable_,
                               FloatT regularize_eps_, FloatT regularize_delta_)
    : triuA(std::move(triuA_)), AtoPAPt(std::move(AtoPAPt_)), Dsigns(std::move(Dsigns_)),
      regularize_enable(regularize_enable_), regularize_eps(regularize_eps_),
      regularize_delta(regularize_delta_) {
    size_t n = triuA.ncols();
    etree.resize(n);
    Lnz.resize(n);
    iwork.resize(n * 3);
    bwork.resize(n);
    fwork.resize(n);

    qdldl_internal::etree(triuA.nrows(), triuA.colptr, triuA.rowval, iwork, Lnz, etree);
}

} // namespace internal

//---------------- factorisation ----------------

static void check_structure(const CscMatrix &A) {
    if (!A.is_square()) {
        throw QDLDLError(QDLDLErrorKind::IncompatibleDimension);
    }
    if (!A.is_triu()) {
        throw QDLDLError(QDLDLErrorKind::NotUpperTriangular);
    }
    // Error if A doesn't have at least one entry in every column
    for (size_t i = 0; i + 1 < A.colptr.size(); ++i) {
        if (A.colptr[i] >= A.colptr[i + 1]) {
            throw QDLDLError(QDLDLErrorKind::EmptyColumn);
        }
    }
}

QDLDLFactorisation::QDLDLFactorisation(const CscMatrix &Ain,
                                       const std::optional<QDLDLSettings> &opts_)
    : workspace(CscMatrix(), {}, {}, true, 0.0, 0.0), // placeholder, replaced below
      is_symbolic(false) {
    check_structure(Ain);

    QDLDLSettings opts = opts_.value_or(QDLDLSettings{});

    size_t n = Ain.nrows();

    // Use AMD ordering if a user-provided ordering is not supplied.
    if (opts.perm.has_value()) {
        perm = *opts.perm;
        iperm = qdldl_internal::invperm_checked(perm);
    } else {
        amd::Control control; // default: dense=10.0, aggressive=true
        control.dense *= opts.amd_dense_scale;
        auto result = amd::order(Ain.nrows(), Ain.colptr, Ain.rowval, control);
        perm = std::move(result.perm);
        iperm = std::move(result.iperm);
    }

    // permute to (another) upper triangular matrix and record the
    // index mapping from the input's entries to the permutation's
    auto [A, AtoPAPt] = qdldl_internal::permute_symmetric(Ain, iperm);

    // handle the (possibly permuted) vector of diagonal D signs
    std::vector<int8_t> Dsigns(n, 1);
    if (opts.Dsigns.has_value()) {
        clarabel::permute(Dsigns, *opts.Dsigns, perm);
    }

    workspace = internal::QDLDLWorkspace(std::move(A), std::move(AtoPAPt), std::move(Dsigns),
                                         opts.regularize_enable, opts.regularize_eps,
                                         opts.regularize_delta);

    // total nonzeros in factorization
    size_t sumLnz = 0;
    for (size_t v : workspace.Lnz) {
        sumLnz += v;
    }

    // allocate space for the L matrix row indices and data
    L = CscMatrix::spalloc(n, n, sumLnz);

    // allocate for D and D inverse in LDL^T
    D.assign(n, 0.0);
    Dinv.assign(n, 0.0);

    // factor the matrix into A = LDL^T
    is_symbolic = opts.logical;
    if (is_symbolic) {
        vecmath::set(L.nzval, 1.0);
        vecmath::set(D, 1.0);
        vecmath::set(Dinv, 1.0);
    }
    refactor_impl(opts.logical);
}

void QDLDLFactorisation::refactor_impl(bool logical) {
    const CscMatrix &A = workspace.triuA;
    size_t pos_d_count = qdldl_internal::factor_inner(
        A.n, A.colptr, A.rowval, A.nzval, L.colptr, L.rowval, L.nzval, D, Dinv, workspace.Lnz,
        workspace.etree, workspace.bwork, workspace.iwork, workspace.fwork, logical,
        workspace.Dsigns, workspace.regularize_enable, workspace.regularize_eps,
        workspace.regularize_delta, workspace.regularize_count);
    workspace.positive_inertia = pos_d_count;
}

void QDLDLFactorisation::solve(std::span<FloatT> b) {
    assert(!is_symbolic);
    assert(b.size() == D.size());

    // permute b
    auto &tmp = workspace.fwork;
    clarabel::permute(tmp, std::vector<FloatT>(b.begin(), b.end()), perm);

    // solve in place with tmp as permuted RHS
    qdldl_internal::solve(L.colptr, L.rowval, L.nzval, Dinv, tmp);

    // inverse permutation to put unpermuted soln in b
    std::vector<FloatT> bout(b.size());
    clarabel::ipermute(bout, tmp, perm);
    std::copy(bout.begin(), bout.end(), b.begin());
}

void QDLDLFactorisation::update_values(std::span<const size_t> indices,
                                       std::span<const FloatT> values) {
    auto &nzval = workspace.triuA.nzval;
    const auto &AtoPAPt = workspace.AtoPAPt;
    for (size_t i = 0; i < indices.size(); ++i) {
        nzval[AtoPAPt[indices[i]]] = values[i];
    }
}

void QDLDLFactorisation::scale_values(std::span<const size_t> indices, FloatT scale) {
    auto &nzval = workspace.triuA.nzval;
    const auto &AtoPAPt = workspace.AtoPAPt;
    for (size_t idx : indices) {
        nzval[AtoPAPt[idx]] *= scale;
    }
}

void QDLDLFactorisation::offset_values(std::span<const size_t> indices, FloatT offset,
                                       std::span<const int8_t> signs) {
    assert(indices.size() == signs.size());
    auto &nzval = workspace.triuA.nzval;
    const auto &AtoPAPt = workspace.AtoPAPt;
    for (size_t i = 0; i < indices.size(); ++i) {
        int8_t s = signs[i];
        if (s > 0) {
            nzval[AtoPAPt[indices[i]]] += offset;
        } else if (s < 0) {
            nzval[AtoPAPt[indices[i]]] -= offset;
        }
    }
}

void QDLDLFactorisation::refactor() {
    // It never makes sense to call refactor for a logical factorization
    // since it will always be the same.  Calling this function implies
    // that we want a numerical factorization.
    is_symbolic = false;
    refactor_impl(false);
}

} // namespace clarabel
