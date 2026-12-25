// C++ port of Clarabel.rs src/algebra/dense/fixed/
// (dense2x2/{core,cholesky,eigen,svd}.rs, dense3x3/{core,cholesky,eigen,svd}.rs)
#include "clarabel/algebra/dense_fixed.hpp"

#include <cmath>
#include <limits>

namespace clarabel {

namespace {
constexpr FloatT EPS = std::numeric_limits<FloatT>::epsilon();
}

//===============================================
// shared internal helpers
//===============================================

namespace dense_fixed_detail {

std::tuple<FloatT, FloatT, FloatT> compute_jacobi_rotation(FloatT Apq, FloatT App, FloatT Aqq) {
    // compute the Jacobi rotation for the given index
    if (Apq == 0.0) {
        return {1.0, 0.0, 0.0};
    }

    FloatT diffdiag = Aqq - App;
    FloatT absApp = std::fabs(App);
    FloatT absAqq = std::fabs(Aqq);

    FloatT d = absApp > absAqq ? absApp : absAqq; // assumes finite

    if (d < EPS || std::fabs(diffdiag) < EPS * d) {
        // diagonal elements nearly equal, use 45 degrees
        FloatT c = FRAC_1_SQRT_2;
        FloatT s = FRAC_1_SQRT_2;
        return {c, s, 1.0};
    } else {
        FloatT theta = diffdiag / (Apq * 2.0);

        // need caution here if theta^2 overflows
        FloatT thetasq = theta * theta;
        FloatT t;
        if (std::isfinite(thetasq)) {
            t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(1.0 + thetasq));
        } else {
            t = 0.5 / theta;
        }
        FloatT c = 1.0 / std::sqrt(1.0 + t * t);
        FloatT s = t * c;

        return {c, s, t};
    }
}

void update_eigenvectors3(DenseMatrix3 &V, size_t p, size_t q, FloatT c, FloatT s) {
    for (size_t i = 0; i < 3; ++i) {
        FloatT Vip = V(i, p);
        FloatT Viq = V(i, q);
        V(i, p) = c * Vip - s * Viq;
        V(i, q) = s * Vip + c * Viq;
    }
}

std::array<FloatT, 3> sort3(FloatT a, FloatT b, FloatT c) {
    if (a > b) {
        std::swap(a, b);
    }
    if (a > c) {
        std::swap(a, c);
    }
    if (b > c) {
        std::swap(b, c);
    }
    return {a, b, c};
}

namespace {

// sort three values ascending, applying the same swaps to the columns of M
std::array<FloatT, 3> sort3_with_columns(FloatT a, FloatT b, FloatT c, DenseMatrix3 &M) {
    if (a > b) {
        std::swap(a, b);
        std::swap(M.data[0], M.data[3]);
        std::swap(M.data[1], M.data[4]);
        std::swap(M.data[2], M.data[5]);
    }
    if (a > c) {
        std::swap(a, c);
        std::swap(M.data[0], M.data[6]);
        std::swap(M.data[1], M.data[7]);
        std::swap(M.data[2], M.data[8]);
    }
    if (b > c) {
        std::swap(b, c);
        std::swap(M.data[3], M.data[6]);
        std::swap(M.data[4], M.data[7]);
        std::swap(M.data[5], M.data[8]);
    }
    return {a, b, c};
}

// indices of the values if sorted by absolute value, largest to smallest
std::array<size_t, 3> sort3_idx(const std::array<FloatT, 3> &v) {
    FloatT abs0 = std::fabs(v[0]);
    FloatT abs1 = std::fabs(v[1]);
    FloatT abs2 = std::fabs(v[2]);

    if (abs0 > abs1 && abs0 > abs2) {
        if (abs1 > abs2) {
            return {0, 1, 2};
        } else {
            return {0, 2, 1};
        }
    } else if (abs1 > abs2) {
        if (abs0 > abs2) {
            return {1, 0, 2};
        } else {
            return {1, 2, 0};
        }
    } else if (abs0 > abs1) {
        return {2, 0, 1};
    } else {
        return {2, 1, 0};
    }
}

void scale3(std::array<FloatT, 3> &v, FloatT s) {
    v[0] *= s;
    v[1] *= s;
    v[2] *= s;
}

std::array<FloatT, 3> cross3(const std::array<FloatT, 3> &v1, const std::array<FloatT, 3> &v2) {
    return {v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0]};
}

FloatT dot3(const std::array<FloatT, 3> &v1, const std::array<FloatT, 3> &v2) {
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
}

FloatT norm3(const std::array<FloatT, 3> &v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

// find the largest off-diagonal term of a packed symmetric 3x3.
// returns (data index, p, q, max_off_diag)
struct LargestOffDiag {
    size_t idx;
    size_t p, q;
    FloatT max_off_diag;
};

LargestOffDiag find_largest_off_diag(const DenseMatrixSym3 &A) {
    FloatT abs12 = std::fabs(A.data[1]);
    FloatT abs13 = std::fabs(A.data[3]);
    FloatT abs23 = std::fabs(A.data[4]);

    size_t idx = 1;
    FloatT max_off_diag = abs12;
    size_t p = 0, q = 1;

    if (abs13 > max_off_diag) {
        idx = 3;
        max_off_diag = abs13;
        p = 0;
        q = 2;
    }
    if (abs23 > max_off_diag) {
        idx = 4;
        max_off_diag = abs23;
        p = 1;
        q = 2;
    }
    return {idx, p, q, max_off_diag};
}

} // namespace

// Map a packed-triangle index to (Apq, App, Aqq)
std::tuple<FloatT, FloatT, FloatT> get_rotation_elements(const DenseMatrixSym3 &A, size_t idx) {
    switch (idx) {
    case 1:
        return {A.data[1], A.data[0], A.data[2]}; // A12, A11, A22
    case 3:
        return {A.data[3], A.data[0], A.data[5]}; // A13, A11, A33
    case 4:
        return {A.data[4], A.data[2], A.data[5]}; // A23, A22, A33
    default:
        assert(false && "Invalid index for Jacobi rotation");
        return {0.0, 0.0, 0.0};
    }
}

void apply_rotation(DenseMatrixSym3 &A, size_t idx, FloatT c, FloatT s, FloatT t) {
    FloatT tau = s / (c + 1.0);
    FloatT tApq = t * A.data[idx];

    switch (idx) {
    case 1: {
        // rotating away the A12 term
        FloatT A13 = A.data[3], A23 = A.data[4];
        A.data[3] = A13 - s * (A23 + tau * A13);
        A.data[4] = A23 + s * (A13 - tau * A23);
        A.data[0] -= tApq;
        A.data[2] += tApq;
        break;
    }
    case 3: {
        // the A13 term
        FloatT A12 = A.data[1], A23 = A.data[4];
        A.data[1] = A12 - s * (A23 + tau * A12);
        A.data[4] = A23 + s * (A12 - tau * A23);
        A.data[0] -= tApq;
        A.data[5] += tApq;
        break;
    }
    case 4: {
        // the A23 term
        FloatT A12 = A.data[1], A13 = A.data[3];
        A.data[1] = A12 - s * (A13 + tau * A12);
        A.data[3] = A13 + s * (A12 - tau * A13);
        A.data[2] -= tApq;
        A.data[5] += tApq;
        break;
    }
    default:
        assert(false && "Invalid index for Jacobi rotation");
    }

    // eliminate the rotated off-diagonal
    A.data[idx] = 0.0;
}

std::array<FloatT, 3> eigvals_analytic(const DenseMatrixSym3 &A) {
    // 3x3 analytic eigenvalue method (method of Cardano), Kopp (2008)

    constexpr FloatT C_27_OVER_2 = 27.0 / 2.0;
    constexpr FloatT C_27_OVER_4 = 27.0 / 4.0;
    constexpr FloatT ONE_THIRD = 1.0 / 3.0;
    const FloatT SQRT3_INV = 1.0 / std::sqrt(3.0);

    // Matrix is represented as :
    // A = [a b c]
    //     [* d e]
    //     [* * f]
    FloatT A11 = A.data[0]; // == a
    FloatT A12 = A.data[1]; // == b
    FloatT A22 = A.data[2]; // == c
    FloatT A13 = A.data[3]; // == d
    FloatT A23 = A.data[4]; // == e
    FloatT A33 = A.data[5]; // == f

    // precompute products
    FloatT de = A12 * A23;
    FloatT dd = A12 * A12;
    FloatT ee = A23 * A23;
    FloatT ff = A13 * A13;

    // Coefficients of the characteristic polynomial
    FloatT m = A11 + A22 + A33;
    FloatT c1 = (A11 * (A22 + A33) + A22 * A33) - (dd + ee + ff);
    FloatT c0 = A33 * dd + A11 * ee + A22 * ff - A11 * A22 * A33 - A13 * de * 2.0;

    // p, q and sqrt(p)
    FloatT p = m * m - c1 * 3.0;
    FloatT q = m * (p - c1 * 1.5) - C_27_OVER_2 * c0;
    FloatT sqrt_p = std::sqrt(std::fabs(p));

    // phi
    FloatT phi = (c1 * c1) * (p - c1) * 0.25 + c0 * (q + C_27_OVER_4 * c0);
    phi = ONE_THIRD * std::atan2(std::sqrt(std::fabs(phi * 27.0)), q);

    // c and s
    FloatT s = SQRT3_INV * sqrt_p * std::sin(phi);
    FloatT c = sqrt_p * std::cos(phi);

    // eigenvalues (sorted small to large)
    FloatT w1 = ONE_THIRD * (m - c);
    FloatT w2 = w1 + s;
    FloatT w0 = w1 + c;
    w1 = w1 - s;

    return {w1, w2, w0};
}

bool eigvecs_analytic(const DenseMatrixSym3 &A, std::array<FloatT, 3> w, DenseMatrix3 *V) {
    // analytically computes eigenvectors given eigenvalues,
    // returning false if the accuracy is not good enough

    // tolerance for orthogonality
    const FloatT DOT_TOL = std::sqrt(EPS) * (1.0 / 256.0);

    std::array<size_t, 3> sidx = sort3_idx(w);
    FloatT wmax = std::fabs(w[sidx[0]]);

    // compute the threshold from Kopp eq 44, but
    // using the largest eigenvalue first
    FloatT wmaxsq = wmax * wmax;
    FloatT tol = wmax < 1.0 ? EPS * 256.0 * wmaxsq : EPS * 256.0 * (wmaxsq * wmaxsq);

    // bail if the condition number is too large
    FloatT cond = std::fabs(w[sidx[0]] / w[sidx[2]]);
    if (cond > 1.0 / std::sqrt(EPS)) {
        return false;
    }

    // compute the first eigenvector (A1 - w1e1) x (A2 - w1e2)
    std::array<FloatT, 3> a = {
        A.data[0] - w[sidx[0]], // A11 - w1
        A.data[1],              // A21 == A12
        A.data[3],              // A31 == A13
    };
    std::array<FloatT, 3> b = {
        A.data[1],              // A12
        A.data[2] - w[sidx[0]], // A22 - w1
        A.data[4],              // A32 == A23
    };
    std::array<FloatT, 3> v1 = cross3(a, b);
    FloatT normv1 = norm3(v1);

    if (normv1 < tol) {
        return false;
    }

    // compute the second eigenvector (A1 - w2e1) x (A2 - w2e2)
    a = {
        A.data[0] - w[sidx[1]], // A11 - w2
        A.data[1],              // A21 == A12
        A.data[3],              // A31 == A13
    };
    b = {
        A.data[1],              // A12
        A.data[2] - w[sidx[1]], // A22 - w2
        A.data[4],              // A32 == A23
    };
    std::array<FloatT, 3> v2 = cross3(a, b);
    FloatT normv2 = norm3(v2);

    if (normv2 < tol) {
        return false;
    }

    // normalize and check orthogonality for the first two vectors
    scale3(v1, 1.0 / normv1);
    scale3(v2, 1.0 / normv2);

    if (std::fabs(dot3(v1, v2)) > DOT_TOL) {
        return false;
    }

    std::array<FloatT, 3> v3 = cross3(v1, v2);

    // check orthogonality of A*v3 with the first two vectors.
    // Should be zero because Q'*A*Q should be diagonal
    std::array<FloatT, 3> Av3{};
    A.mul(Av3, v3);

    if (std::fabs(dot3(Av3, v1)) > DOT_TOL) {
        return false;
    }
    if (std::fabs(dot3(Av3, v2)) > DOT_TOL) {
        return false;
    }

    // if we get this far, the eigenvectors are reasonable
    // and we store them in V.
    if (V != nullptr) {
        std::copy(v1.begin(), v1.end(), V->data.begin() + 0);
        std::copy(v2.begin(), v2.end(), V->data.begin() + 3);
        std::copy(v3.begin(), v3.end(), V->data.begin() + 6);
    }
    return true;
}

std::array<FloatT, 3> eigen_jacobi(DenseMatrixSym3 A, DenseMatrix3 *V) {
    // Jacobi method for eigenvalue computation
    if (V != nullptr) {
        V->set_identity();
    }

    const FloatT tol = EPS * 256.0;

    // benchmarks never exceed 12 iterations in f64
    for (int iter = 0; iter < 25; ++iter) {
        LargestOffDiag lod = find_largest_off_diag(A);

        // check convergence
        if (lod.max_off_diag < tol) {
            break;
        }

        // compute the Jacobi rotation
        auto [Apq, App, Aqq] = get_rotation_elements(A, lod.idx);
        auto [c, s, t] = compute_jacobi_rotation(Apq, App, Aqq);

        // apply rotation to A (and update eigenvectors...)
        apply_rotation(A, lod.idx, c, s, t);

        if (V != nullptr) {
            update_eigenvectors3(*V, lod.p, lod.q, c, s);
        }
    }

    // eigenvalues are on the diagonal of A, returned sorted ascending
    if (V != nullptr) {
        return sort3_with_columns(A.data[0], A.data[2], A.data[5], *V);
    } else {
        return sort3(A.data[0], A.data[2], A.data[5]);
    }
}

//===============================================
// two-sided rotations for SVD
//===============================================

namespace {

// stable hypot avoiding overflow in x^2 + y^2
FloatT hypot_fast(FloatT x, FloatT y) {
    x = std::fabs(x);
    y = std::fabs(y);

    FloatT maxval = x > y ? x : y;
    FloatT minval = x > y ? y : x;

    if (minval == 0.0) {
        return maxval;
    }
    FloatT r = minval / maxval;
    return maxval * std::sqrt(1.0 + r * r);
}

// computes a rotation such that Q'A is symmetric.
// returns (c, s, S11, S12, S22)
std::tuple<FloatT, FloatT, FloatT, FloatT, FloatT> compute_polar_2x2(FloatT App, FloatT Aqp,
                                                                      FloatT Apq, FloatT Aqq) {
    FloatT x = App + Aqq;
    FloatT y = Aqp - Apq;

    FloatT d = hypot_fast(x, y);

    FloatT c, s;
    if (d == 0.0) {
        c = 1.0;
        s = 0.0;
    } else {
        c = x / d;
        s = -y / d;
    }

    FloatT S11 = App * c - Aqp * s;
    FloatT S22 = Aqq * c + Apq * s;
    FloatT S12 = Apq * c - Aqq * s;

    return {c, s, S11, S12, S22};
}

} // namespace

TwoSidedRotation compute_two_sided_rotation(FloatT App, FloatT Aqp, FloatT Apq, FloatT Aqq) {
    // polar rotation to symmetrize
    auto [cp, sp, S11, S12, S22] = compute_polar_2x2(App, Aqp, Apq, Aqq);

    // then symmetric rotation to diagonalize S
    auto [cj, sj, t] = compute_jacobi_rotation(S12, S11, S22);

    // the RHS rotation is the jacobi one
    FloatT cr = cj, sr = sj;

    // the diagonal elements
    FloatT d1 = S11 - t * S12;
    FloatT d2 = S22 + t * S12;

    // The LHS is the composition of the two rotations
    FloatT cl = cp * cj - sp * sj;
    FloatT sl = cp * sj + sp * cj;

    return {cl, sl, cr, sr, d1, d2};
}

} // namespace dense_fixed_detail

//===============================================
// DenseMatrixSym2
//===============================================

void DenseMatrixSym2::mul(std::span<FloatT> y, std::span<const FloatT> x) const {
    // matrix is packed triu of a 2x2, so unroll it here
    y[0] = (data[0] * x[0]) + (data[1] * x[1]);
    y[1] = (data[1] * x[0]) + (data[2] * x[1]);
}

void DenseMatrixSym2::scaled_from(FloatT c, const DenseMatrixSym2 &B) {
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = c * B.data[i];
    }
}

DenseMatrix DenseMatrixSym2::to_dense() const {
    DenseMatrix A = DenseMatrix::zeros(N, N);
    for (size_t c = 0; c < N; ++c) {
        for (size_t r = 0; r < N; ++r) {
            A(r, c) = (*this)(r, c);
        }
    }
    return A;
}

void DenseMatrixSym2::cholesky_2x2_explicit_factor(const DenseMatrixSym2 &A) {
    DenseMatrixSym2 &L = *this;

    FloatT t = A(0, 0);
    if (t <= 0.0) {
        // positive value k means non-positive pivot leading minor k
        throw DenseFactorizationError(DenseFactorizationErrorKind::Cholesky, 1);
    }

    L(0, 0) = std::sqrt(t);
    L(1, 0) = A(1, 0) / L(0, 0);

    t = A(1, 1) - L(1, 0) * L(1, 0);

    if (t <= 0.0) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::Cholesky, 2);
    }

    L(1, 1) = std::sqrt(t);
}

void DenseMatrixSym2::cholesky_2x2_explicit_solve(std::span<FloatT> x,
                                                  std::span<const FloatT> b) const {
    const DenseMatrixSym2 &L = *this;

    // Solve Lc = b
    FloatT c0 = b[0] / L(0, 0);
    FloatT c1 = (b[1] - L(1, 0) * c0) / L(1, 1);

    // Solve L^T x = c
    x[1] = c1 / L(1, 1);
    x[0] = (c0 - L(1, 0) * x[1]) / L(0, 0);
}

// shared implementation (dense2x2/eigen.rs eig2)
namespace {
std::array<FloatT, 2> eig2(const DenseMatrixSym2 &A, DenseMatrix2 *V) {
    // assume 2x2 input here
    FloatT App = A.data[0];
    FloatT Apq = A.data[1];
    FloatT Aqq = A.data[2];
    auto [c, s, t] = dense_fixed_detail::compute_jacobi_rotation(Apq, App, Aqq);
    // one step Givens rotation
    FloatT tApq = t * Apq;
    FloatT e1 = App - tApq;
    FloatT e2 = Aqq + tApq;
    bool noswap = e1 < e2;
    std::array<FloatT, 2> e = noswap ? std::array<FloatT, 2>{e1, e2}
                                     : std::array<FloatT, 2>{e2, e1};

    // compute eigenvectors if needed
    if (V != nullptr) {
        if (noswap) {
            (*V)(0, 0) = c;
            (*V)(1, 0) = -s;
            (*V)(0, 1) = s;
            (*V)(1, 1) = c;
        } else {
            (*V)(0, 0) = s;
            (*V)(1, 0) = c;
            (*V)(0, 1) = c;
            (*V)(1, 1) = -s;
        }
    }
    return e;
}
} // namespace

std::array<FloatT, 2> DenseMatrixSym2::eigvals() const { return eig2(*this, nullptr); }

std::array<FloatT, 2> DenseMatrixSym2::eigen(DenseMatrix2 &V) const { return eig2(*this, &V); }

//===============================================
// DenseMatrixSym3
//===============================================

void DenseMatrixSym3::mul(std::span<FloatT> y, std::span<const FloatT> x) const {
    // matrix is packed triu of a 3x3, so unroll it here
    y[0] = (data[0] * x[0]) + (data[1] * x[1]) + (data[3] * x[2]);
    y[1] = (data[1] * x[0]) + (data[2] * x[1]) + (data[4] * x[2]);
    y[2] = (data[3] * x[0]) + (data[4] * x[1]) + (data[5] * x[2]);
}

FloatT DenseMatrixSym3::norm_fro() const {
    // Frobenius norm.  Count the packed off diagonals twice.
    FloatT sumsq = 0.0;
    // diagonal terms
    sumsq += data[0] * data[0] + data[2] * data[2] + data[5] * data[5];
    // off diagonals
    sumsq += (data[1] * data[1] + data[3] * data[3] + data[4] * data[4]) * 2.0;
    return std::sqrt(sumsq);
}

FloatT DenseMatrixSym3::quad_form(std::span<const FloatT> y, std::span<const FloatT> x) const {
    // returns y'*H*x
    FloatT out = 0.0;
    out += y[0] * (data[0] * x[0] + data[1] * x[1] + data[3] * x[2]);
    out += y[1] * (data[1] * x[0] + data[2] * x[1] + data[4] * x[2]);
    out += y[2] * (data[3] * x[0] + data[4] * x[1] + data[5] * x[2]);
    return out;
}

void DenseMatrixSym3::scaled_from(FloatT c, const DenseMatrixSym3 &B) {
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = c * B.data[i];
    }
}

DenseMatrix DenseMatrixSym3::to_dense() const {
    DenseMatrix A = DenseMatrix::zeros(N, N);
    for (size_t c = 0; c < N; ++c) {
        for (size_t r = 0; r < N; ++r) {
            A(r, c) = (*this)(r, c);
        }
    }
    return A;
}

void DenseMatrixSym3::cholesky_3x3_explicit_factor(const DenseMatrixSym3 &A) {
    DenseMatrixSym3 &L = *this;

    FloatT t = A(0, 0);
    if (t <= 0.0) {
        // positive value k means non-positive pivot leading minor k
        throw DenseFactorizationError(DenseFactorizationErrorKind::Cholesky, 1);
    }

    L(0, 0) = std::sqrt(t);
    L(1, 0) = A(1, 0) / L(0, 0);

    t = A(1, 1) - L(1, 0) * L(1, 0);

    if (t <= 0.0) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::Cholesky, 2);
    }

    L(1, 1) = std::sqrt(t);
    L(2, 0) = A(2, 0) / L(0, 0);
    L(2, 1) = (A(2, 1) - L(1, 0) * L(2, 0)) / L(1, 1);

    t = A(2, 2) - L(2, 0) * L(2, 0) - L(2, 1) * L(2, 1);

    if (t <= 0.0) {
        throw DenseFactorizationError(DenseFactorizationErrorKind::Cholesky, 3);
    }
    L(2, 2) = std::sqrt(t);
}

void DenseMatrixSym3::cholesky_3x3_explicit_solve(std::span<FloatT> x,
                                                  std::span<const FloatT> b) const {
    const DenseMatrixSym3 &L = *this;

    // Forward substitution: Solve Lc = b
    FloatT c0 = b[0] / L(0, 0);
    FloatT c1 = (b[1] - L(1, 0) * c0) / L(1, 1);
    FloatT c2 = (b[2] - L(2, 0) * c0 - L(2, 1) * c1) / L(2, 2);

    // Backward substitution: Solve L^T x = c
    x[2] = c2 / L(2, 2);
    x[1] = (c1 - L(2, 1) * x[2]) / L(1, 1);
    x[0] = (c0 - L(1, 0) * x[1] - L(2, 0) * x[2]) / L(0, 0);
}

std::array<FloatT, 3> DenseMatrixSym3::eigvals() const {
    // hybrid: analytic first, Jacobi fallback
    std::array<FloatT, 3> w = dense_fixed_detail::eigvals_analytic(*this);
    if (dense_fixed_detail::eigvecs_analytic(*this, w, nullptr)) {
        return w;
    }
    return dense_fixed_detail::eigen_jacobi(*this, nullptr);
}

std::array<FloatT, 3> DenseMatrixSym3::eigen(DenseMatrix3 &V) const {
    // hybrid: analytic first, Jacobi fallback
    std::array<FloatT, 3> w = dense_fixed_detail::eigvals_analytic(*this);
    if (dense_fixed_detail::eigvecs_analytic(*this, w, &V)) {
        return w;
    }
    return dense_fixed_detail::eigen_jacobi(*this, &V);
}

//===============================================
// DenseMatrix2
//===============================================

void DenseMatrix2::set_identity() {
    data.fill(0.0);
    for (size_t i = 0; i < N; ++i) {
        (*this)(i, i) = 1.0;
    }
}

void DenseMatrix2::swap_columns(size_t i, size_t j) {
    for (size_t r = 0; r < N; ++r) {
        std::swap((*this)(r, i), (*this)(r, j));
    }
}

void DenseMatrix2::flip_column(size_t i) {
    for (size_t r = 0; r < N; ++r) {
        (*this)(r, i) = -(*this)(r, i);
    }
}

void DenseMatrix2::transpose_in_place() { std::swap((*this)(0, 1), (*this)(1, 0)); }

void DenseMatrix2::mul(std::span<FloatT> y, std::span<const FloatT> x) const {
    y[0] = (*this)(0, 0) * x[0] + (*this)(0, 1) * x[1];
    y[1] = (*this)(1, 0) * x[0] + (*this)(1, 1) * x[1];
}

DenseMatrix DenseMatrix2::to_dense() const {
    return DenseMatrix(N, N, std::vector<FloatT>(data.begin(), data.end()));
}

std::array<FloatT, 2> DenseMatrix2::svd(DenseMatrix2 &U, DenseMatrix2 &V) const {
    // two-sided Jacobi method for SVD; a single givens + Jacobi
    // rotation is enough for a 2x2 matrix
    const DenseMatrix2 &A = *this;
    auto rot = dense_fixed_detail::compute_two_sided_rotation(A(0, 0), A(1, 0), A(0, 1), A(1, 1));

    // set order and signs (sort in descending order by absolute value)
    FloatT absa = std::fabs(rot.d1);
    FloatT absb = std::fabs(rot.d2);
    bool nega = std::signbit(rot.d1);
    bool negb = std::signbit(rot.d2);

    U(0, 0) = rot.cl;
    U(1, 0) = -rot.sl;
    U(0, 1) = rot.sl;
    U(1, 1) = rot.cl;

    V(0, 0) = rot.cr;
    V(1, 0) = -rot.sr;
    V(0, 1) = rot.sr;
    V(1, 1) = rot.cr;

    // flip column signs first before sorting
    if (nega) {
        U.flip_column(0);
    }
    if (negb) {
        U.flip_column(1);
    }

    // Compare and swap a and b if needed
    if (absa < absb) {
        std::swap(absa, absb);
        U.swap_columns(0, 1);
        V.swap_columns(0, 1);
    }

    return {absa, absb};
}

//===============================================
// DenseMatrix3
//===============================================

void DenseMatrix3::set_identity() {
    data.fill(0.0);
    for (size_t i = 0; i < N; ++i) {
        (*this)(i, i) = 1.0;
    }
}

void DenseMatrix3::swap_columns(size_t i, size_t j) {
    for (size_t r = 0; r < N; ++r) {
        std::swap((*this)(r, i), (*this)(r, j));
    }
}

void DenseMatrix3::flip_column(size_t i) {
    for (size_t r = 0; r < N; ++r) {
        (*this)(r, i) = -(*this)(r, i);
    }
}

void DenseMatrix3::transpose_in_place() {
    for (size_t c = 0; c < N; ++c) {
        for (size_t r = 0; r < c; ++r) {
            std::swap((*this)(r, c), (*this)(c, r));
        }
    }
}

void DenseMatrix3::mul(std::span<FloatT> y, std::span<const FloatT> x) const {
    std::fill(y.begin(), y.end(), 0.0);
    // column major order, but it probably doesn't matter
    for (size_t c = 0; c < N; ++c) {
        FloatT xc = x[c];
        for (size_t r = 0; r < N; ++r) {
            y[r] += (*this)(r, c) * xc;
        }
    }
}

DenseMatrix DenseMatrix3::to_dense() const {
    return DenseMatrix(N, N, std::vector<FloatT>(data.begin(), data.end()));
}

namespace {

// find largest off-diagonal pair in an asymmetric 3x3 matrix.
// returns (p, q, max_off_diag) where max_off_diag is the abs sum
// of the largest off-diagonal pair
std::tuple<size_t, size_t, FloatT> find_largest_off_diag_nonsym(const DenseMatrix3 &A) {
    FloatT absA12 = std::fabs(A(0, 1)) + std::fabs(A(1, 0));
    FloatT absA13 = std::fabs(A(0, 2)) + std::fabs(A(2, 0));
    FloatT absA23 = std::fabs(A(1, 2)) + std::fabs(A(2, 1));

    size_t p = 0, q = 1;
    FloatT max_off_diag = absA12;

    if (absA13 > max_off_diag) {
        p = 0;
        q = 2;
        max_off_diag = absA13;
    }
    if (absA23 > max_off_diag) {
        p = 1;
        q = 2;
        max_off_diag = absA23;
    }
    return {p, q, max_off_diag};
}

void apply_two_sided_rotation(DenseMatrix3 &A, size_t p, size_t q, FloatT cl, FloatT sl, FloatT cr,
                              FloatT sr, FloatT d1, FloatT d2) {
    assert(p < q);
    A(p, p) = d1;
    A(q, q) = d2;

    auto lr_rotate = [&](size_t p, size_t q, size_t r) {
        FloatT Apr = A(p, r), Aqr = A(q, r);
        FloatT Arp = A(r, p), Arq = A(r, q);
        A(p, r) = Apr * cl - Aqr * sl;
        A(q, r) = Aqr * cl + Apr * sl;
        A(r, p) = Arp * cr - Arq * sr;
        A(r, q) = Arq * cr + Arp * sr;
    };

    if (p == 0) {
        if (q == 1) {
            lr_rotate(0, 1, 2);
        } else {
            lr_rotate(0, 2, 1);
        }
    } else {
        lr_rotate(1, 2, 0);
    }

    // eliminate the rotated off-diagonal
    A(p, q) = 0.0;
    A(q, p) = 0.0;
}

// sort in descending order by absolute value, flipping signs of the
// columns of U so that singular values are positive
std::array<FloatT, 3> fix_order_and_signs_3x3(FloatT a, FloatT b, FloatT c, DenseMatrix3 &U,
                                              DenseMatrix3 &V) {
    FloatT absa = std::fabs(a), absb = std::fabs(b), absc = std::fabs(c);
    bool nega = std::signbit(a), negb = std::signbit(b), negc = std::signbit(c);

    // flip column signs first before sorting
    if (nega) {
        U.flip_column(0);
    }
    if (negb) {
        U.flip_column(1);
    }
    if (negc) {
        U.flip_column(2);
    }

    // Compare and swap a and b if needed
    if (absa < absb) {
        std::swap(absa, absb);
        U.swap_columns(0, 1);
        V.swap_columns(0, 1);
    }

    // Compare and swap a and c if needed
    if (absa < absc) {
        std::swap(absa, absc);
        U.swap_columns(0, 2);
        V.swap_columns(0, 2);
    }

    // One more swap to fix b and c only if necessary
    if (absb < absc) {
        std::swap(absb, absc);
        U.swap_columns(1, 2);
        V.swap_columns(1, 2);
    }

    return {absa, absb, absc};
}

} // namespace

std::array<FloatT, 3> DenseMatrix3::svd(DenseMatrix3 &U, DenseMatrix3 &V) const {
    // two-sided Jacobi method for SVD
    DenseMatrix3 A = *this;
    U.set_identity();
    V.set_identity();

    const FloatT tol = EPS * 256.0;

    // benchmarks never exceed 10 iterations in f64
    for (int iter = 0; iter < 25; ++iter) {
        auto [p, q, max_off_diag] = find_largest_off_diag_nonsym(A);

        // check convergence
        if (max_off_diag < tol) {
            break;
        }

        auto rot =
            dense_fixed_detail::compute_two_sided_rotation(A(p, p), A(q, p), A(p, q), A(q, q));

        apply_two_sided_rotation(A, p, q, rot.cl, rot.sl, rot.cr, rot.sr, rot.d1, rot.d2);

        // Update U and V
        dense_fixed_detail::update_eigenvectors3(U, p, q, rot.cl, rot.sl);
        dense_fixed_detail::update_eigenvectors3(V, p, q, rot.cr, rot.sr);
    }

    return fix_order_and_signs_3x3(A(0, 0), A(1, 1), A(2, 2), U, V);
}

} // namespace clarabel
