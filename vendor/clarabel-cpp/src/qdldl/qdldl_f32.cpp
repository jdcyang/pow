// Float32 variant of QDLDL (see qdldl_f32.hpp).  The structural
// pipeline (AMD ordering, symmetric permutation, elimination tree)
// matches the double implementation in src/qdldl/qdldl.cpp exactly;
// all numeric work runs in float.
#include "clarabel/qdldl_f32.hpp"

#include "clarabel/amd.hpp"
#include "clarabel/qdldl_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

namespace clarabel {

namespace {

constexpr size_t QDLDL_UNKNOWN_F = std::numeric_limits<size_t>::max();

void etree_f(size_t n, const std::vector<size_t> &Ap, const std::vector<size_t> &Ai,
             std::vector<size_t> &work, std::vector<size_t> &Lnz,
             std::vector<size_t> &etree) {
    std::fill(work.begin(), work.end(), size_t{0});
    std::fill(Lnz.begin(), Lnz.end(), size_t{0});
    std::fill(etree.begin(), etree.end(), QDLDL_UNKNOWN_F);

    for (size_t j = 0; j < n; ++j) {
        work[j] = j;
        for (size_t p = Ap[j]; p < Ap[j + 1]; ++p) {
            size_t i = Ai[p];
            while (work[i] != j) {
                if (etree[i] == QDLDL_UNKNOWN_F) {
                    etree[i] = j;
                }
                Lnz[i] += 1;
                work[i] = j;
                i = etree[i];
            }
        }
    }
}

size_t factor_inner_f(size_t n, const std::vector<size_t> &Ap, const std::vector<size_t> &Ai,
                      const std::vector<float> &Ax, std::vector<size_t> &Lp,
                      std::vector<size_t> &Li, std::vector<float> &Lx, std::vector<float> &D,
                      std::vector<float> &Dinv, const std::vector<size_t> &Lnz,
                      const std::vector<size_t> &etree, std::vector<bool> &bwork,
                      std::vector<size_t> &iwork, std::vector<float> &fwork, bool logical_factor,
                      const std::vector<int8_t> &Dsigns, bool regularize_enable,
                      float regularize_eps, float regularize_delta, size_t &regularize_count) {
    regularize_count = 0;
    size_t positiveValuesInD = 0;

    auto &y_markers = bwork;
    std::span<size_t> y_idx(iwork.data(), n);
    std::span<size_t> elim_buffer(iwork.data() + n, n);
    std::span<size_t> next_colspace(iwork.data() + 2 * n, n);
    auto &y_vals = fwork;

    Lp[0] = 0;
    size_t acc = 0;
    for (size_t i = 0; i < Lnz.size(); ++i) {
        acc += Lnz[i];
        Lp[i + 1] = acc;
    }

    std::fill(y_markers.begin(), y_markers.end(), false);
    std::fill(y_vals.begin(), y_vals.end(), 0.0f);
    std::fill(D.begin(), D.end(), 0.0f);
    std::copy_n(Lp.begin(), Lp.size() - 1, next_colspace.begin());

    if (!logical_factor) {
        // Degenerate 0x0 factorization
        if (n == 0) {
            return 0;
        }
        D[0] = Ax[0];
        if (regularize_enable) {
            float sign = static_cast<float>(Dsigns[0]);
            if (D[0] * sign < regularize_eps) {
                D[0] = regularize_delta * sign;
                regularize_count += 1;
            }
        }
        if (D[0] == 0.0f) {
            throw QDLDLError(QDLDLErrorKind::ZeroPivot);
        }
        if (D[0] > 0.0f) {
            positiveValuesInD += 1;
        }
        Dinv[0] = 1.0f / D[0];
    }

    for (size_t k = 1; k < n; ++k) {
        size_t nnz_y = 0;

        for (size_t i = Ap[k]; i < Ap[k + 1]; ++i) {
            size_t bidx = Ai[i];

            if (bidx == k) {
                D[k] = Ax[i];
                continue;
            }

            y_vals[bidx] = Ax[i];

            size_t next_idx = bidx;

            if (!y_markers[next_idx]) {
                y_markers[next_idx] = true;
                elim_buffer[0] = next_idx;
                size_t nnz_e = 1;

                next_idx = etree[bidx];

                while (next_idx != QDLDL_UNKNOWN_F && next_idx < k) {
                    if (y_markers[next_idx]) {
                        break;
                    }
                    y_markers[next_idx] = true;
                    elim_buffer[nnz_e] = next_idx;
                    next_idx = etree[next_idx];
                    nnz_e += 1;
                }

                while (nnz_e != 0) {
                    nnz_e -= 1;
                    y_idx[nnz_y] = elim_buffer[nnz_e];
                    nnz_y += 1;
                }
            }
        }

        for (size_t ii = nnz_y; ii-- > 0;) {
            size_t i = ii;
            size_t cidx = y_idx[i];
            size_t tmp_idx = next_colspace[cidx];

            if (!logical_factor) {
                float y_vals_cidx = y_vals[cidx];

                size_t f = Lp[cidx], l = tmp_idx;
                for (size_t p = f; p < l; ++p) {
                    y_vals[Li[p]] -= Lx[p] * y_vals_cidx;
                }

                float Lx_tmp_idx = y_vals_cidx * Dinv[cidx];
                Lx[tmp_idx] = Lx_tmp_idx;
                D[k] -= y_vals_cidx * Lx_tmp_idx;
            }

            Li[tmp_idx] = k;
            next_colspace[cidx] += 1;

            y_vals[cidx] = 0.0f;
            y_markers[cidx] = false;
        }

        if (!logical_factor) {
            if (regularize_enable) {
                float sign = static_cast<float>(Dsigns[k]);
                if (D[k] * sign < regularize_eps) {
                    D[k] = regularize_delta * sign;
                    regularize_count += 1;
                }
            }
            if (D[k] == 0.0f) {
                throw QDLDLError(QDLDLErrorKind::ZeroPivot);
            }
            if (D[k] > 0.0f) {
                positiveValuesInD += 1;
            }
            Dinv[k] = 1.0f / D[k];
        }
    }

    return positiveValuesInD;
}

void lsolve_f(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
              const std::vector<float> &Lx, std::span<float> x) {
    for (size_t i = 0; i < x.size(); ++i) {
        float xi = x[i];
        for (size_t p = Lp[i]; p < Lp[i + 1]; ++p) {
            x[Li[p]] -= Lx[p] * xi;
        }
    }
}

void dltsolve_f(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
                const std::vector<float> &Lx, const std::vector<float> &Dinv,
                std::span<float> x) {
    for (size_t ii = x.size(); ii-- > 0;) {
        float s = 0.0f;
        for (size_t p = Lp[ii]; p < Lp[ii + 1]; ++p) {
            s += Lx[p] * x[Li[p]];
        }
        x[ii] *= Dinv[ii];
        x[ii] -= s;
    }
}

void check_structure_f(const CscMatrix &A) {
    if (!A.is_square()) {
        throw QDLDLError(QDLDLErrorKind::IncompatibleDimension);
    }
    if (!A.is_triu()) {
        throw QDLDLError(QDLDLErrorKind::NotUpperTriangular);
    }
    for (size_t i = 0; i + 1 < A.colptr.size(); ++i) {
        if (A.colptr[i] >= A.colptr[i + 1]) {
            throw QDLDLError(QDLDLErrorKind::EmptyColumn);
        }
    }
}

} // namespace

QDLDLFactorisationF32::QDLDLFactorisationF32(const CscMatrix &Ain,
                                             const std::optional<QDLDLSettings> &opts_)
    : is_symbolic(false) {
    check_structure_f(Ain);

    QDLDLSettings opts = opts_.value_or(QDLDLSettings{});
    size_t n = Ain.nrows();

    // ordering (identical to the double implementation)
    if (opts.perm.has_value()) {
        perm = *opts.perm;
        iperm = qdldl_internal::invperm_checked(perm);
    } else {
        amd::Control control;
        control.dense *= opts.amd_dense_scale;
        auto result = amd::order(Ain.nrows(), Ain.colptr, Ain.rowval, control);
        perm = std::move(result.perm);
        iperm = std::move(result.iperm);
    }

    // permute to upper triangular form (double), then cast values
    auto [A, AtoPAPt] = qdldl_internal::permute_symmetric(Ain, iperm);

    std::vector<int8_t> Dsigns(n, 1);
    if (opts.Dsigns.has_value()) {
        clarabel::permute(Dsigns, *opts.Dsigns, perm);
    }

    workspace.n = n;
    workspace.triu_colptr = std::move(A.colptr);
    workspace.triu_rowval = std::move(A.rowval);
    workspace.triu_nzval.assign(A.nzval.begin(), A.nzval.end());
    workspace.AtoPAPt = std::move(AtoPAPt);
    workspace.Dsigns = std::move(Dsigns);
    workspace.regularize_enable = opts.regularize_enable;
    workspace.regularize_eps = static_cast<float>(opts.regularize_eps);
    workspace.regularize_delta = static_cast<float>(opts.regularize_delta);

    // elimination tree / L structure
    workspace.etree.resize(n);
    workspace.Lnz.resize(n);
    workspace.iwork.resize(n * 3);
    workspace.bwork.resize(n);
    workspace.fwork.resize(n);
    etree_f(n, workspace.triu_colptr, workspace.triu_rowval, workspace.iwork, workspace.Lnz,
            workspace.etree);

    size_t sumLnz = 0;
    for (size_t v : workspace.Lnz) {
        sumLnz += v;
    }

    L_colptr.assign(n + 1, 0);
    L_rowval.assign(sumLnz, 0);
    L_nzval.assign(sumLnz, 0.0f);
    D.assign(n, 0.0f);
    Dinv.assign(n, 0.0f);

    is_symbolic = opts.logical;
    if (is_symbolic) {
        std::fill(L_nzval.begin(), L_nzval.end(), 1.0f);
        std::fill(D.begin(), D.end(), 1.0f);
        std::fill(Dinv.begin(), Dinv.end(), 1.0f);
    }
    refactor_impl(opts.logical);
}

void QDLDLFactorisationF32::refactor_impl(bool logical) {
    size_t pos_d_count = factor_inner_f(
        workspace.n, workspace.triu_colptr, workspace.triu_rowval, workspace.triu_nzval,
        L_colptr, L_rowval, L_nzval, D, Dinv, workspace.Lnz, workspace.etree, workspace.bwork,
        workspace.iwork, workspace.fwork, logical, workspace.Dsigns, workspace.regularize_enable,
        workspace.regularize_eps, workspace.regularize_delta, workspace.regularize_count);
    workspace.positive_inertia = pos_d_count;
}

void QDLDLFactorisationF32::solve(std::span<FloatT> b) {
    assert(!is_symbolic);
    assert(b.size() == D.size());

    auto &tmp = workspace.fwork;
    std::vector<float> bin(b.size());
    std::vector<float> bout(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        bin[i] = static_cast<float>(b[perm[i]]);
    }
    std::copy(bin.begin(), bin.end(), tmp.begin());

    lsolve_f(L_colptr, L_rowval, L_nzval, tmp);
    dltsolve_f(L_colptr, L_rowval, L_nzval, Dinv, tmp);

    for (size_t i = 0; i < b.size(); ++i) {
        b[perm[i]] = static_cast<FloatT>(tmp[i]);
    }
    (void)bout;
}

void QDLDLFactorisationF32::update_values(std::span<const size_t> indices,
                                          std::span<const FloatT> values) {
    auto &nzval = workspace.triu_nzval;
    const auto &AtoPAPt = workspace.AtoPAPt;
    for (size_t i = 0; i < indices.size(); ++i) {
        nzval[AtoPAPt[indices[i]]] = static_cast<float>(values[i]);
    }
}

void QDLDLFactorisationF32::scale_values(std::span<const size_t> indices, FloatT scale) {
    auto &nzval = workspace.triu_nzval;
    const auto &AtoPAPt = workspace.AtoPAPt;
    float s = static_cast<float>(scale);
    for (size_t idx : indices) {
        nzval[AtoPAPt[idx]] *= s;
    }
}

void QDLDLFactorisationF32::offset_values(std::span<const size_t> indices, FloatT offset,
                                          std::span<const int8_t> signs) {
    assert(indices.size() == signs.size());
    auto &nzval = workspace.triu_nzval;
    const auto &AtoPAPt = workspace.AtoPAPt;
    float off = static_cast<float>(offset);
    for (size_t i = 0; i < indices.size(); ++i) {
        int8_t sgn = signs[i];
        if (sgn > 0) {
            nzval[AtoPAPt[indices[i]]] += off;
        } else if (sgn < 0) {
            nzval[AtoPAPt[indices[i]]] -= off;
        }
    }
}

void QDLDLFactorisationF32::refactor() {
    is_symbolic = false;
    refactor_impl(false);
}

bool QDLDLFactorisationF32::dinv_is_finite() const {
    for (float v : Dinv) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

} // namespace clarabel
