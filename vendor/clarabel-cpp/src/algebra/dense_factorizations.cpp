// C++ port of Clarabel.rs src/algebra/dense/blas/{syevr,cholesky,svd,lu}.rs
//
// Self-contained replacements for the LAPACK calls:
//  - syevr  -> Householder tridiagonalization + implicit-shift QL
//              (tred2/tqli, Numerical Recipes 2nd ed. sec. 11.1-11.3)
//  - potrf/potrs -> textbook lower-triangular Cholesky
//  - gesdd/gesvd -> one-sided Jacobi SVD
//  - gesv   -> Gaussian elimination with partial pivoting
#include "clarabel/algebra/dense_factorizations.hpp"

#include <cmath>
#include <limits>

namespace clarabel {

namespace {
constexpr FloatT EPS = std::numeric_limits<FloatT>::epsilon();

//-----------------------------------------------
// tred2: Householder reduction of a symmetric matrix to
// tridiagonal form.  On input `a` is n x n symmetric (lower
// triangle referenced).  On output, if accumulate is set, `a`
// is replaced by the orthogonal matrix Q of the similarity
// transformation; d = diagonal, e = subdiagonal (e[0] unused).
void tred2(DenseMatrix &a, std::vector<FloatT> &d, std::vector<FloatT> &e, bool accumulate) {
    size_t n = a.nrows();
    d.assign(n, 0.0);
    e.assign(n, 0.0);

    for (ptrdiff_t i = static_cast<ptrdiff_t>(n) - 1; i >= 1; --i) {
        ptrdiff_t l = i - 1;
        FloatT h = 0.0, scale = 0.0;
        if (l > 0) {
            for (ptrdiff_t k = 0; k <= l; ++k) {
                scale += std::fabs(a(i, k));
            }
            if (scale == 0.0) {
                e[i] = a(i, l);
            } else {
                for (ptrdiff_t k = 0; k <= l; ++k) {
                    a(i, k) /= scale;
                    h += a(i, k) * a(i, k);
                }
                FloatT f = a(i, l);
                FloatT g = (f >= 0.0 ? -std::sqrt(h) : std::sqrt(h));
                e[i] = scale * g;
                h -= f * g;
                a(i, l) = f - g;
                f = 0.0;
                for (ptrdiff_t j = 0; j <= l; ++j) {
                    a(j, i) = a(i, j) / h;
                    FloatT gg = 0.0;
                    for (ptrdiff_t k = 0; k <= j; ++k) {
                        gg += a(j, k) * a(i, k);
                    }
                    for (ptrdiff_t k = j + 1; k <= l; ++k) {
                        gg += a(k, j) * a(i, k);
                    }
                    e[j] = gg / h;
                    f += e[j] * a(i, j);
                }
                FloatT hh = f / (h + h);
                for (ptrdiff_t j = 0; j <= l; ++j) {
                    FloatT f2 = a(i, j);
                    FloatT gg = e[j] - hh * f2;
                    e[j] = gg;
                    for (ptrdiff_t k = 0; k <= j; ++k) {
                        a(j, k) -= (f2 * e[k] + gg * a(i, k));
                    }
                }
            }
        } else {
            e[i] = a(i, l);
        }
        d[i] = h;
    }

    if (!accumulate) {
        // tridiagonal diagonal is left on the diagonal of a
        for (size_t i = 0; i < n; ++i) {
            d[i] = a(i, i);
        }
        e[0] = 0.0;
        return;
    }

    // accumulate the transformation matrix Q in place of a
    d[0] = 0.0;
    e[0] = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ptrdiff_t l = static_cast<ptrdiff_t>(i) - 1;
        if (d[i] != 0.0) {
            for (ptrdiff_t j = 0; j <= l; ++j) {
                FloatT g = 0.0;
                for (ptrdiff_t k = 0; k <= l; ++k) {
                    g += a(i, k) * a(k, j);
                }
                for (ptrdiff_t k = 0; k <= l; ++k) {
                    a(k, j) -= g * a(k, i);
                }
            }
        }
        d[i] = a(i, i);
        a(i, i) = 1.0;
        for (ptrdiff_t j = 0; j <= l; ++j) {
            a(j, i) = 0.0;
            a(i, j) = 0.0;
        }
    }
}

FloatT pythag(FloatT a, FloatT b) {
    FloatT absa = std::fabs(a), absb = std::fabs(b);
    if (absa > absb) {
        FloatT r = absb / absa;
        return absa * std::sqrt(1.0 + r * r);
    } else if (absb == 0.0) {
        return 0.0;
    } else {
        FloatT r = absa / absb;
        return absb * std::sqrt(1.0 + r * r);
    }
}

//-----------------------------------------------
// tqli: QL algorithm with implicit shifts.  Determines the
// eigenvalues (and optionally eigenvectors) of a symmetric
// tridiagonal matrix given by d (diagonal) and e (subdiagonal,
// e[0] unused).  z, if non-null, must contain the matrix Q
// from tred2 on input and receives the eigenvectors as columns.
// Throws DenseFactorizationError(Eigen, ...) if an eigenvalue
// fails to converge.
void tqli(std::vector<FloatT> &d, std::vector<FloatT> &e, DenseMatrix *z) {
    size_t n = d.size();

    // shift subdiagonal
    for (size_t i = 1; i < n; ++i) {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for (size_t l = 0; l < n; ++l) {
        size_t iter = 0;
        size_t m;
        for (;;) {
            // look for a single small subdiagonal element to split the matrix
            for (m = l; m + 1 < n; ++m) {
                FloatT dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) + dd == dd) {
                    break;
                }
            }
            if (m == l) {
                break;
            }
            if (iter++ == 30) {
                throw DenseFactorizationError(DenseFactorizationErrorKind::Eigen,
                                              static_cast<int>(l) + 1);
            }
            FloatT g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            FloatT r = pythag(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? std::fabs(r) : -std::fabs(r)));
            FloatT s = 1.0, c = 1.0, p = 0.0;
            FloatT f = 0.0, b = 0.0;
            bool broke = false;
            ptrdiff_t i = static_cast<ptrdiff_t>(m) - 1;
            for (; i >= static_cast<ptrdiff_t>(l); --i) {
                f = s * e[i];
                b = c * e[i];
                e[i + 1] = (r = pythag(f, g));
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if (z != nullptr) {
                    for (size_t k = 0; k < n; ++k) {
                        f = (*z)(k, i + 1);
                        (*z)(k, i + 1) = s * (*z)(k, i) + c * f;
                        (*z)(k, i) = c * (*z)(k, i) - s * f;
                    }
                }
            }
            if (broke) {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

// sort eigenvalues ascending, reordering eigenvector columns to match
void sort_eigenpairs_ascending(std::vector<FloatT> &d, DenseMatrix *z) {
    size_t n = d.size();
    for (size_t i = 0; i + 1 < n; ++i) {
        size_t k = i;
        FloatT p = d[i];
        for (size_t j = i + 1; j < n; ++j) {
            if (d[j] < p) {
                p = d[j];
                k = j;
            }
        }
        if (k != i) {
            std::swap(d[k], d[i]);
            if (z != nullptr) {
                for (size_t j = 0; j < n; ++j) {
                    std::swap((*z)(j, i), (*z)(j, k));
                }
            }
        }
    }
}

} // namespace

//===============================================
// EigEngine
//===============================================

EigEngine::EigEngine(size_t n_) : lambda(n_, 0.0), V(std::nullopt) {}

void EigEngine::checkdim(const DenseMatrix &A) const {
    if (!A.is_square() || A.nrows() != n()) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::IncompatibleDimension);
    }
}

void EigEngine::eigvals(DenseMatrix &A) {
    checkdim(A);
    switch (n()) {
    case 1:
        lambda[0] = A(0, 0);
        return;
    case 2: {
        // symmetric 2x2, stack allocated
        DenseMatrixSym2 As =
            DenseMatrixSym2::from_symmetric(symmetric(A, MatrixTriangle::Triu));
        std::array<FloatT, 2> e = As.eigvals();
        std::copy(e.begin(), e.end(), lambda.begin());
        return;
    }
    case 3: {
        // symmetric 3x3, stack allocated
        DenseMatrixSym3 As =
            DenseMatrixSym3::from_symmetric(symmetric(A, MatrixTriangle::Triu));
        std::array<FloatT, 3> e = As.eigvals();
        std::copy(e.begin(), e.end(), lambda.begin());
        return;
    }
    default:
        syevr_impl(A, false);
        return;
    }
}

void EigEngine::eigen(DenseMatrix &A) {
    checkdim(A);
    size_t n_ = n();
    if (!V.has_value()) {
        V = DenseMatrix::zeros(n_, n_);
    }
    switch (n_) {
    case 1:
        lambda[0] = A(0, 0);
        (*V)(0, 0) = 1.0;
        return;
    case 2: {
        DenseMatrixSym2 As =
            DenseMatrixSym2::from_symmetric(symmetric(A, MatrixTriangle::Triu));
        DenseMatrix2 Vs = DenseMatrix2::zeros();
        std::array<FloatT, 2> e = As.eigen(Vs);
        std::copy(e.begin(), e.end(), lambda.begin());
        std::copy(Vs.data.begin(), Vs.data.end(), V->data.begin());
        return;
    }
    case 3: {
        DenseMatrixSym3 As =
            DenseMatrixSym3::from_symmetric(symmetric(A, MatrixTriangle::Triu));
        DenseMatrix3 Vs = DenseMatrix3::zeros();
        std::array<FloatT, 3> e = As.eigen(Vs);
        std::copy(e.begin(), e.end(), lambda.begin());
        std::copy(Vs.data.begin(), Vs.data.end(), V->data.begin());
        return;
    }
    default:
        syevr_impl(A, true);
        return;
    }
}

void EigEngine::syevr_impl(DenseMatrix &A, bool vectors) {
    size_t n_ = n();

    // work on a copy (the factorization destroys its input, like LAPACK)
    DenseMatrix &W = vectors ? *V : A;
    if (vectors) {
        W.copy_from_slice(A.data);
    }

    // symmetrize: reference the upper triangle only (LAPACK uplo = 'U'),
    // while tred2 works on the lower triangle
    for (size_t j = 0; j < n_; ++j) {
        for (size_t i = 0; i < j; ++i) {
            W(i, j) = W(j, i);
        }
    }

    std::vector<FloatT> d, e;
    tred2(W, d, e, vectors);
    tqli(d, e, vectors ? &W : nullptr);
    sort_eigenpairs_ascending(d, vectors ? &W : nullptr);
    lambda = std::move(d);
}

//===============================================
// CholeskyEngine
//===============================================

CholeskyEngine::CholeskyEngine(size_t n_) : L(DenseMatrix::zeros(n_, n_)) {}

void CholeskyEngine::resize(size_t n_) { L.resize(n_, n_); }

void CholeskyEngine::checkdim_factor(const DenseMatrix &A) const {
    if (!A.is_square() || A.nrows() != n()) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::IncompatibleDimension);
    }
}

void CholeskyEngine::checkdim_solve(const DenseMatrix &B) const {
    if (B.nrows() != n()) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::IncompatibleDimension);
    }
}

FloatT CholeskyEngine::logdet() const {
    FloatT ld = 0.0;
    size_t n_ = L.nrows();
    for (size_t i = 0; i < n_; ++i) {
        ld += std::log(L(i, i));
    }
    return ld + ld;
}

void CholeskyEngine::factor(DenseMatrix &A) {
    checkdim_factor(A);
    size_t n_ = n();

    switch (n_) {
    case 1: {
        FloatT a = A(0, 0);
        if (a <= 0.0) {
            // check for positive definite
            throw DenseFactorizationError(DenseFactorizationErrorKind::Cholesky, 1);
        }
        L(0, 0) = std::sqrt(a);
        return;
    }
    case 2: {
        // symmetric 2x2, stack allocated
        DenseMatrixSym2 As =
            DenseMatrixSym2::from_symmetric(symmetric(A, MatrixTriangle::Triu));
        DenseMatrixSym2 Ls = DenseMatrixSym2::zeros();
        Ls.cholesky_2x2_explicit_factor(As);

        // push the result into our internal factor matrix
        // internal representation is lower triangular
        L(0, 0) = Ls.data[0];
        L(1, 0) = Ls.data[1];
        L(1, 1) = Ls.data[2];
        return;
    }
    case 3: {
        // symmetric 3x3, stack allocated
        DenseMatrixSym3 As =
            DenseMatrixSym3::from_symmetric(symmetric(A, MatrixTriangle::Triu));
        DenseMatrixSym3 Ls = DenseMatrixSym3::zeros();
        Ls.cholesky_3x3_explicit_factor(As);

        // push the result into our internal factor matrix
        // internal representation is lower triangular
        L(0, 0) = Ls.data[0];
        L(1, 0) = Ls.data[1];
        L(2, 0) = Ls.data[3];
        L(1, 1) = Ls.data[2];
        L(2, 1) = Ls.data[4];
        L(2, 2) = Ls.data[5];
        return;
    }
    default: {
        // potrf factors in place, so first copy A onto our internal
        // factor matrix L.  We reference the upper triangle of A, but
        // want a lower triangular result, so copy the triu part of A
        // into tril of L before we factor it.
        for (size_t j = 0; j < n_; ++j) {
            for (size_t i = j; i < n_; ++i) {
                L(i, j) = A(j, i);
            }
        }

        // textbook lower-triangular potrf (in place on L)
        for (size_t j = 0; j < n_; ++j) {
            FloatT ajj = L(j, j);
            for (size_t k = 0; k < j; ++k) {
                ajj -= L(j, k) * L(j, k);
            }
            if (ajj <= 0.0) {
                // leading principal minor (j+1) is not positive definite
                throw DenseFactorizationError(DenseFactorizationErrorKind::Cholesky,
                                              static_cast<int>(j) + 1);
            }
            L(j, j) = std::sqrt(ajj);
            for (size_t i = j + 1; i < n_; ++i) {
                FloatT s = L(i, j);
                for (size_t k = 0; k < j; ++k) {
                    s -= L(i, k) * L(j, k);
                }
                L(i, j) = s / L(j, j);
            }
        }
        return;
    }
    }
}

void CholeskyEngine::solve(DenseMatrix &B) {
    checkdim_solve(B);
    size_t n_ = n();

    switch (n_) {
    case 1: {
        FloatT l = L(0, 0);
        FloatT a = l * l;
        for (size_t col = 0; col < B.ncols(); ++col) {
            B(0, col) /= a;
        }
        return;
    }
    case 2: {
        DenseMatrixSym2 Ls =
            DenseMatrixSym2::from_symmetric(symmetric(L, MatrixTriangle::Tril));
        std::array<FloatT, 2> x{};
        for (size_t col = 0; col < B.ncols(); ++col) {
            std::span<FloatT> b = B.col_slice(col);
            Ls.cholesky_2x2_explicit_solve(x, b);
            std::copy(x.begin(), x.end(), b.begin());
        }
        return;
    }
    case 3: {
        DenseMatrixSym3 Ls =
            DenseMatrixSym3::from_symmetric(symmetric(L, MatrixTriangle::Tril));
        std::array<FloatT, 3> x{};
        for (size_t col = 0; col < B.ncols(); ++col) {
            std::span<FloatT> b = B.col_slice(col);
            Ls.cholesky_3x3_explicit_solve(x, b);
            std::copy(x.begin(), x.end(), b.begin());
        }
        return;
    }
    default: {
        // potrs with a lower triangular factor: solve L y = B then L' x = y
        for (size_t col = 0; col < B.ncols(); ++col) {
            // forward substitution (unit lower solve against L)
            for (size_t i = 0; i < n_; ++i) {
                FloatT s = B(i, col);
                for (size_t k = 0; k < i; ++k) {
                    s -= L(i, k) * B(k, col);
                }
                B(i, col) = s / L(i, i);
            }
            // backward substitution (upper solve against L')
            for (ptrdiff_t i = static_cast<ptrdiff_t>(n_) - 1; i >= 0; --i) {
                FloatT s = B(i, col);
                for (size_t k = static_cast<size_t>(i) + 1; k < n_; ++k) {
                    s -= L(k, i) * B(k, col);
                }
                B(i, col) = s / L(i, i);
            }
        }
        return;
    }
    }
}

//===============================================
// SVDEngine
//===============================================

SVDEngine::SVDEngine(std::pair<size_t, size_t> size) {
    auto [m, n] = size;
    size_t k = std::min(m, n);
    s.assign(k, 0.0);
    U = DenseMatrix::zeros(m, k);
    Vt = DenseMatrix::zeros(k, n);
}

void SVDEngine::resize(std::pair<size_t, size_t> size) {
    auto [m, n] = size;
    size_t k = std::min(m, n);
    s.resize(k);
    U.resize(m, k);
    Vt.resize(k, n);
}

void SVDEngine::checkdim_factor(const DenseMatrix &A) const {
    auto [m, n] = A.size();
    if (U.nrows() != m || Vt.ncols() != n) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::IncompatibleDimension);
    }
}

void SVDEngine::checkdim_solve(const DenseMatrix &B) const {
    // get the dimensions for the SVD factors
    size_t m = U.nrows();
    size_t n = Vt.ncols();

    // this function only implemented for square matrices because
    // otherwise writing the solution in place does not make sense.
    // Only needed at present for rank-deficient, symmetric square
    // solves in PSD completion.
    if (m != n) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::IncompatibleDimension);
    }

    // the number of columns in B
    if (B.nrows() != m) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::IncompatibleDimension);
    }
}

void SVDEngine::factor(DenseMatrix &A) {
    checkdim_factor(A);

    // all special cases are square
    if (A.is_square()) {
        switch (A.nrows()) {
        case 1: {
            U(0, 0) = 1.0;
            Vt(0, 0) = 1.0;
            s[0] = A(0, 0);
            if (s[0] < 0.0) {
                s[0] = -s[0];
                U(0, 0) = -1.0;
            }
            return;
        }
        case 2: {
            DenseMatrix2 As = DenseMatrix2::from_matrix(A);
            DenseMatrix2 Vs = DenseMatrix2::zeros();
            DenseMatrix2 Us = DenseMatrix2::zeros();

            std::array<FloatT, 2> sv = As.svd(Us, Vs);
            std::copy(sv.begin(), sv.end(), s.begin());
            std::copy(Us.data.begin(), Us.data.end(), U.data.begin());

            // Vt is stored in transposed form
            Vs.transpose_in_place();
            std::copy(Vs.data.begin(), Vs.data.end(), Vt.data.begin());
            return;
        }
        case 3: {
            DenseMatrix3 As = DenseMatrix3::from_matrix(A);
            DenseMatrix3 Vs = DenseMatrix3::zeros();
            DenseMatrix3 Us = DenseMatrix3::zeros();

            std::array<FloatT, 3> sv = As.svd(Us, Vs);
            std::copy(sv.begin(), sv.end(), s.begin());
            std::copy(Us.data.begin(), Us.data.end(), U.data.begin());

            // Vt is stored in transposed form
            Vs.transpose_in_place();
            std::copy(Vs.data.begin(), Vs.data.end(), Vt.data.begin());
            return;
        }
        default:
            factor_jacobi(A);
            return;
        }
    }
    // non-square matrices
    factor_jacobi(A);
}

void SVDEngine::factor_jacobi(DenseMatrix &A) {
    // one-sided Jacobi SVD (replaces ?gesdd/?gesvd).
    // Orthogonalizes the columns of a working copy of A with Jacobi
    // rotations applied from the right, accumulating V.
    size_t m = U.nrows();
    size_t n = Vt.ncols();
    size_t k = std::min(m, n);

    DenseMatrix W = A;                  // working copy
    DenseMatrix Vf = DenseMatrix::identity(n); // right singular vectors

    auto col_dot = [&](size_t p, size_t q) {
        FloatT acc = 0.0;
        for (size_t i = 0; i < m; ++i) {
            acc += W(i, p) * W(i, q);
        }
        return acc;
    };
    auto rotate_cols = [&](DenseMatrix &M, size_t p, size_t q, FloatT c, FloatT sn) {
        size_t rows = M.nrows();
        for (size_t i = 0; i < rows; ++i) {
            FloatT mip = M(i, p), miq = M(i, q);
            M(i, p) = c * mip - sn * miq;
            M(i, q) = sn * mip + c * miq;
        }
    };

    constexpr int max_sweeps = 100;
    bool converged = false;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool rotated = false;
        for (size_t p = 0; p + 1 < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                FloatT a = col_dot(p, p);
                FloatT b = col_dot(q, q);
                FloatT c = col_dot(p, q);
                if (a <= 0.0 || b <= 0.0) {
                    continue; // zero column: nothing to rotate
                }
                if (std::fabs(c) <= EPS * std::sqrt(a * b)) {
                    continue; // pair already numerically orthogonal
                }
                auto [cs, sn, t] = dense_fixed_detail::compute_jacobi_rotation(c, a, b);
                (void)t;
                rotate_cols(W, p, q, cs, sn);
                rotate_cols(Vf, p, q, cs, sn);
                rotated = true;
            }
        }
        if (!rotated) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::SVD, max_sweeps);
    }

    // singular values are the column norms of the orthogonalized W
    std::vector<FloatT> svals(n, 0.0);
    for (size_t j = 0; j < n; ++j) {
        svals[j] = std::sqrt(col_dot(j, j));
    }

    // economy size: keep the k largest singular values, descending
    std::vector<size_t> perm(n);
    std::iota(perm.begin(), perm.end(), size_t{0});
    std::stable_sort(perm.begin(), perm.end(),
                     [&](size_t a_, size_t b_) { return svals[a_] > svals[b_]; });

    for (size_t i = 0; i < k; ++i) {
        size_t src = perm[i];
        s[i] = svals[src];
        FloatT inv = svals[src] > 0.0 ? 1.0 / svals[src] : 0.0;
        for (size_t r = 0; r < m; ++r) {
            U(r, i) = svals[src] > 0.0 ? W(r, src) * inv : 0.0;
        }
        for (size_t c = 0; c < n; ++c) {
            Vt(i, c) = Vf(c, src);
        }
    }
}

void SVDEngine::solve(DenseMatrix &B) {
    checkdim_solve(B);

    // get the dimensions for the SVD factors
    size_t m = U.nrows();
    size_t n = Vt.ncols();
    size_t k = std::min(m, n); // number of singular values

    // the number of columns in B
    size_t nrhs = B.ncols();

    // compute a tolerance for the singular values to be considered invertible
    FloatT tol = EPS * std::fabs(s[0]) * static_cast<FloatT>(k);

    // will compute B <- Vt' * (Σ^-1 * (U' * B))
    // we need a workspace that is at least nrhs * k to hold the
    // product C = U' * B, plus k elements for the inverted
    // singular values
    work.resize(k + k * nrhs, 0.0);
    std::span<FloatT> sinv(work.data(), k);
    BorrowedDenseMatrixMut C(std::span<FloatT>(work.data() + k, k * nrhs), k, nrhs);

    // C <- U' * B
    mul(C, adjoint(U), B, 1.0, 0.0);

    // C <- Σ^-1 * C (thresholding small singular values)
    for (size_t i = 0; i < k; ++i) {
        sinv[i] = std::fabs(s[i]) > tol ? 1.0 / std::fabs(s[i]) : 0.0;
    }
    for (size_t col = 0; col < nrhs; ++col) {
        for (size_t i = 0; i < k; ++i) {
            C(i, col) *= sinv[i];
        }
    }

    // B <- V * C
    mul(B, adjoint(Vt), C, 1.0, 0.0);
}

//===============================================
// LuSolver
//===============================================

void LuSolver::lusolve(DenseMatrix &A, DenseMatrix &B) {
    if (!A.is_square() || A.ncols() != B.nrows()) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::IncompatibleDimension);
    }

    size_t n = A.nrows();
    size_t nrhs = B.ncols();
    ipiv.resize(n);

    // Gaussian elimination with partial pivoting (dgesv):
    // factor A = P L U in place, applying the row interchanges
    // to B as they occur
    for (size_t j = 0; j < n; ++j) {
        // find pivot
        size_t p = j;
        FloatT pmax = std::fabs(A(j, j));
        for (size_t i = j + 1; i < n; ++i) {
            FloatT v = std::fabs(A(i, j));
            if (v > pmax) {
                pmax = v;
                p = i;
            }
        }
        ipiv[j] = p;
        if (A(p, j) == 0.0) {
            // exactly singular: U(j,j) would be zero
            throw DenseFactorizationError(DenseFactorizationErrorKind::LU,
                                          static_cast<int>(j) + 1);
        }
        if (p != j) {
            for (size_t c = 0; c < n; ++c) {
                std::swap(A(j, c), A(p, c));
            }
            for (size_t c = 0; c < nrhs; ++c) {
                std::swap(B(j, c), B(p, c));
            }
        }
        // multipliers
        FloatT ajj = A(j, j);
        for (size_t i = j + 1; i < n; ++i) {
            A(i, j) /= ajj;
        }
        // rank-1 update of the trailing submatrix (and B)
        for (size_t c = j + 1; c < n; ++c) {
            FloatT ajc = A(j, c);
            for (size_t i = j + 1; i < n; ++i) {
                A(i, c) -= A(i, j) * ajc;
            }
        }
        for (size_t c = 0; c < nrhs; ++c) {
            FloatT bjc = B(j, c);
            for (size_t i = j + 1; i < n; ++i) {
                B(i, c) -= A(i, j) * bjc;
            }
        }
    }

    // back substitution against U (unit diagonal L already applied to B)
    for (size_t col = 0; col < nrhs; ++col) {
        for (ptrdiff_t i = static_cast<ptrdiff_t>(n) - 1; i >= 0; --i) {
            FloatT s = B(i, col);
            for (size_t k = static_cast<size_t>(i) + 1; k < n; ++k) {
                s -= A(i, k) * B(k, col);
            }
            B(i, col) = s / A(i, i);
        }
    }
}

} // namespace clarabel
