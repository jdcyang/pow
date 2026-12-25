// C++ port of Clarabel.rs src/algebra/dense/blas/
// {syevr,cholesky,svd,lu}.rs (factorization engines) and
// {gemm,gemv,symv,syrk,syr2k}.rs (matrix multiply ops).
//
// All routines are self-contained (no BLAS/LAPACK):
//  - EigEngine: fixed 1x1/2x2/3x3 paths, otherwise Householder
//    tridiagonalization + implicit-shift QL (tred2/tqli).
//  - CholeskyEngine: fixed 1x1/2x2/3x3 paths, otherwise potrf.
//  - SVDEngine: fixed 1x1/2x2/3x3 square paths, otherwise
//    one-sided Jacobi SVD.
//  - LuSolver: Gaussian elimination with partial pivoting (dgesv).
#pragma once

#include "clarabel/algebra/dense_fixed.hpp"
#include "clarabel/algebra/dense_matrix.hpp"
#include "clarabel/algebra/utils.hpp"

#include <optional>
#include <vector>

namespace clarabel {

//-----------------------------------------------
// EigEngine (syevr.rs)
//
// Symmetric eigendecomposition A = V diag(λ) V'.
// Eigenvalues are produced in ascending order with
// orthonormal eigenvectors as columns of V.
class EigEngine {
  public:
    /// Computed eigenvalues in ascending order
    std::vector<FloatT> lambda;

    /// Computed eigenvectors (allocated on first eigen() call)
    std::optional<DenseMatrix> V;

    explicit EigEngine(size_t n);

    size_t n() const { return lambda.size(); }

    /// Eigenvalues only.  Throws DenseFactorizationError on failure.
    void eigvals(DenseMatrix &A);

    /// Eigenvalues and eigenvectors.  Throws DenseFactorizationError on failure.
    void eigen(DenseMatrix &A);

  private:
    void checkdim(const DenseMatrix &A) const;
    // tred2/tqli based eigensolver for n >= 4
    void syevr_impl(DenseMatrix &A, bool vectors);
};

//-----------------------------------------------
// CholeskyEngine (cholesky.rs)
//
// Cholesky factorization A = L L' with lower triangular L
// stored as a square dense matrix (upper triangle zeroed).
class CholeskyEngine {
  public:
    /// lower triangular factor (stored as square dense)
    DenseMatrix L;

    explicit CholeskyEngine(size_t n);

    void resize(size_t n);
    size_t n() const { return L.nrows(); }

    /// Factor A.  Throws DenseFactorizationError(Cholesky, k) if the
    /// leading principal minor k is not positive definite, or
    /// DenseFactorizationError(IncompatibleDimension) on bad size.
    void factor(DenseMatrix &A);

    /// Solve A X = B in place into B (after factor()).
    void solve(DenseMatrix &B);

    /// log(det(A)) = 2 * sum(log(diag(L)))
    FloatT logdet() const;

  private:
    void checkdim_factor(const DenseMatrix &A) const;
    void checkdim_solve(const DenseMatrix &B) const;
};

//-----------------------------------------------
// SVDEngine (svd.rs)
//
// Economy-size SVD A = U diag(s) Vt with U (m x k), Vt (k x n),
// k = min(m,n), singular values in descending order.
class SVDEngine {
  public:
    /// Computed singular values (descending)
    std::vector<FloatT> s;

    /// Left and right SVD matrices, each containing min(m,n)
    /// vectors.  Right singular vectors stored in transposed form.
    DenseMatrix U, Vt;

    explicit SVDEngine(std::pair<size_t, size_t> size);

    void resize(std::pair<size_t, size_t> size);

    /// Factor A.  Throws DenseFactorizationError on failure.
    void factor(DenseMatrix &A);

    /// Rank-deficient square solve A X = B in place into B,
    /// thresholding small singular values (PSD completion use).
    void solve(DenseMatrix &B);

  private:
    void checkdim_factor(const DenseMatrix &A) const;
    void checkdim_solve(const DenseMatrix &B) const;
    // one-sided Jacobi SVD for the general (non-fixed) path
    void factor_jacobi(DenseMatrix &A);

    std::vector<FloatT> work; // solve workspace
};

//-----------------------------------------------
// LuSolver (lu.rs)
//
// Solves A X = B in place into B via Gaussian elimination
// with partial pivoting (like dgesv).  A is overwritten.
struct LuSolver {
    std::vector<size_t> ipiv;

    LuSolver() = default;

    /// Throws DenseFactorizationError(LU, k) on a zero pivot k,
    /// or DenseFactorizationError(IncompatibleDimension) on bad size.
    void lusolve(DenseMatrix &A, DenseMatrix &B);
};

//-----------------------------------------------
// matrix multiply ops ({gemm,gemv,symv,syrk,syr2k}.rs)
// Generic over the owned/borrowed/adjoint/symmetric matrix types.

// C = α A B + β C  (gemm.rs)
template <typename MATC, typename MATA, typename MATB>
void mul(MATC &C, const MATA &A, const MATB &B, FloatT alpha, FloatT beta) {
    assert(A.ncols() == B.nrows() && C.nrows() == A.nrows() && C.ncols() == B.ncols());

    size_t m = C.nrows(), n = C.ncols(), k = A.ncols();
    if (m == 0 || n == 0) {
        return;
    }

    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < m; ++i) {
            FloatT acc = 0.0;
            for (size_t p = 0; p < k; ++p) {
                acc += A(i, p) * B(p, j);
            }
            C(i, j) = alpha * acc + beta * C(i, j);
        }
    }
}

// y = α A x + β y  (gemv.rs; works for both DenseMatrix and AdjointDense)
template <typename M>
void gemv(const M &A, std::span<const FloatT> x, std::span<FloatT> y, FloatT alpha, FloatT beta) {
    size_t m = A.nrows(), n = A.ncols();
    assert(n == x.size() && m == y.size());

    for (size_t i = 0; i < m; ++i) {
        FloatT acc = 0.0;
        for (size_t j = 0; j < n; ++j) {
            acc += A(i, j) * x[j];
        }
        y[i] = alpha * acc + beta * y[i];
    }
}

// y = α A x + β y for a symmetric-view matrix (symv.rs)
template <typename M>
void symv(const SymmetricDense<M> &A, std::span<const FloatT> x, std::span<FloatT> y, FloatT alpha,
          FloatT beta) {
    size_t n = A.nrows();
    assert(A.ncols() == n && n == x.size() && n == y.size());

    for (size_t i = 0; i < n; ++i) {
        y[i] *= beta;
    }

    auto accumulate = [&](size_t r, size_t c) {
        FloatT a = A(r, c);
        y[r] += alpha * a * x[c];
        if (r != c) {
            y[c] += alpha * a * x[r];
        }
    };

    if (A.uplo == MatrixTriangle::Triu) {
        for (size_t c = 0; c < n; ++c) {
            for (size_t r = 0; r <= c; ++r) {
                accumulate(r, c);
            }
        }
    } else {
        for (size_t c = 0; c < n; ++c) {
            for (size_t r = c; r < n; ++r) {
                accumulate(r, c);
            }
        }
    }
}

// C = α A A' + β C, writing only the triangle `uplo` of C (syrk.rs).
// A may itself be an Adjoint view, in which case C = α A' A + β C.
template <typename MATA>
void syrk(DenseMatrix &C, const MATA &A, FloatT alpha, FloatT beta, MatrixTriangle uplo) {
    assert(C.nrows() == A.nrows());
    assert(C.ncols() == A.nrows());

    size_t n = C.nrows(), k = A.ncols();
    if (n == 0) {
        return;
    }

    auto accumulate = [&](size_t i, size_t j) {
        FloatT acc = 0.0;
        for (size_t p = 0; p < k; ++p) {
            acc += A(i, p) * A(j, p);
        }
        C(i, j) = alpha * acc + beta * C(i, j);
    };

    if (uplo == MatrixTriangle::Triu) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = 0; i <= j; ++i) {
                accumulate(i, j);
            }
        }
    } else {
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = j; i < n; ++i) {
                accumulate(i, j);
            }
        }
    }
}

// C = α (A B' + B A') + β C, writing only the triangle `uplo` of C (syr2k.rs)
template <typename MATA, typename MATB>
void syr2k(DenseMatrix &C, const MATA &A, const MATB &B, FloatT alpha, FloatT beta,
           MatrixTriangle uplo) {
    assert(C.nrows() == A.nrows());
    assert(C.nrows() == B.nrows());
    assert(C.ncols() == B.nrows());
    assert(A.ncols() == B.ncols());

    size_t n = C.nrows(), k = A.ncols();
    if (n == 0) {
        return;
    }

    auto accumulate = [&](size_t i, size_t j) {
        FloatT acc = 0.0;
        for (size_t p = 0; p < k; ++p) {
            acc += A(i, p) * B(j, p) + B(i, p) * A(j, p);
        }
        C(i, j) = alpha * acc + beta * C(i, j);
    };

    if (uplo == MatrixTriangle::Triu) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = 0; i <= j; ++i) {
                accumulate(i, j);
            }
        }
    } else {
        for (size_t j = 0; j < n; ++j) {
            for (size_t i = j; i < n; ++i) {
                accumulate(i, j);
            }
        }
    }
}

} // namespace clarabel
