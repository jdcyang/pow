// C++ port of Clarabel.rs src/algebra/dense/fixed/
// (types/{square,symmetric}.rs, dense2x2/{core,cholesky,eigen,svd}.rs,
//  dense3x3/{core,cholesky,eigen,svd}.rs)
//
// Statically-sized 2x2/3x3 dense matrices with cholesky/eigen/svd.
// Square types are column-major; symmetric types store the packed
// upper triangle (same layout as the Rust crate).
#pragma once

#include "clarabel/algebra/dense_matrix.hpp"
#include "clarabel/algebra/utils.hpp"

#include <array>
#include <span>
#include <tuple>

namespace clarabel {

struct DenseMatrix2;
struct DenseMatrix3;
struct DenseMatrixSym2;
struct DenseMatrixSym3;

//-----------------------------------------------
// internal decomposition helpers shared by the 2x2/3x3
// eigen and svd code (dense3x3/{eigen,svd}.rs internals)
namespace dense_fixed_detail {

// Jacobi rotation for a 2x2 symmetric problem.
// Returns (c, s, t) with t = tan(theta), c = cos, s = sin.
std::tuple<FloatT, FloatT, FloatT> compute_jacobi_rotation(FloatT Apq, FloatT App, FloatT Aqq);

// two-sided rotation for a 2x2 nonsymmetric problem.
// Returns (cl, sl, cr, sr, d1, d2).
struct TwoSidedRotation {
    FloatT cl, sl, cr, sr, d1, d2;
};
TwoSidedRotation compute_two_sided_rotation(FloatT App, FloatT Aqp, FloatT Apq, FloatT Aqq);

// V(:,[p,q]) rotation update used by 3x3 eigen/svd
void update_eigenvectors3(DenseMatrix3 &V, size_t p, size_t q, FloatT c, FloatT s);

// Map a packed-triangle index of a symmetric 3x3 to (Apq, App, Aqq)
std::tuple<FloatT, FloatT, FloatT> get_rotation_elements(const DenseMatrixSym3 &A, size_t idx);

// apply a Jacobi rotation to a packed symmetric 3x3 (dense3x3/eigen.rs)
void apply_rotation(DenseMatrixSym3 &A, size_t idx, FloatT c, FloatT s, FloatT t);

// sort three values ascending
std::array<FloatT, 3> sort3(FloatT a, FloatT b, FloatT c);

// Kopp analytic eigenvalues for a symmetric 3x3 (ascending)
std::array<FloatT, 3> eigvals_analytic(const DenseMatrixSym3 &A);

// Kopp analytic eigenvectors given eigenvalues.  Returns false
// (method failure) if the vectors are not accurate enough.
bool eigvecs_analytic(const DenseMatrixSym3 &A, std::array<FloatT, 3> w, DenseMatrix3 *V);

// Jacobi eigendecomposition of a symmetric 3x3 (ascending eigenvalues).
// Works on a copy of A.  V (if non-null) receives eigenvectors as columns.
std::array<FloatT, 3> eigen_jacobi(DenseMatrixSym3 A, DenseMatrix3 *V);

} // namespace dense_fixed_detail

//-----------------------------------------------
// DenseMatrixSym2: packed upper triangle of a symmetric 2x2
// data = [A00, A01, A11]
struct DenseMatrixSym2 {
    std::array<FloatT, 3> data{};

    static constexpr size_t N = 2;
    static DenseMatrixSym2 zeros() { return DenseMatrixSym2{}; }

    // triangular packed index; symmetric access
    static constexpr size_t index_linear(size_t r, size_t c) {
        return r < c ? r + triangular_number(c) : c + triangular_number(r);
    }
    FloatT &operator()(size_t r, size_t c) { return data[index_linear(r, c)]; }
    FloatT operator()(size_t r, size_t c) const { return data[index_linear(r, c)]; }

    // y = H*x (unrolled)
    void mul(std::span<FloatT> y, std::span<const FloatT> x) const;

    void scaled_from(FloatT c, const DenseMatrixSym2 &B);
    void copy_from(const DenseMatrixSym2 &src) { data = src.data; }

    // unpack to a full 2x2 dense matrix
    DenseMatrix to_dense() const;

    // pack from a symmetric view of an NxN matrix
    template <typename M> static DenseMatrixSym2 from_symmetric(const SymmetricDense<M> &B) {
        assert(B.nrows() == N && B.ncols() == N);
        DenseMatrixSym2 A;
        for (size_t c = 0; c < N; ++c) {
            for (size_t r = 0; r <= c; ++r) {
                A(r, c) = B(r, c);
            }
        }
        return A;
    }

    // Unrolled 2x2 cholesky decomposition without pivoting.
    // Throws DenseFactorizationError(Cholesky, k) on non-positive pivot k.
    void cholesky_2x2_explicit_factor(const DenseMatrixSym2 &A);

    // Unrolled 2x2 forward/backward substitution for a Cholesky factor.
    void cholesky_2x2_explicit_solve(std::span<FloatT> x, std::span<const FloatT> b) const;

    // 2x2 symmetric eigendecomposition (single Jacobi rotation).
    // Eigenvalues in ascending order; eigenvectors as columns of V.
    std::array<FloatT, 2> eigvals() const;
    std::array<FloatT, 2> eigen(DenseMatrix2 &V) const;
};

//-----------------------------------------------
// DenseMatrixSym3: packed upper triangle of a symmetric 3x3
// data = [A00, A01, A11, A02, A12, A22]
struct DenseMatrixSym3 {
    std::array<FloatT, 6> data{};

    static constexpr size_t N = 3;
    static DenseMatrixSym3 zeros() { return DenseMatrixSym3{}; }

    static constexpr size_t index_linear(size_t r, size_t c) {
        return r < c ? r + triangular_number(c) : c + triangular_number(r);
    }
    FloatT &operator()(size_t r, size_t c) { return data[index_linear(r, c)]; }
    FloatT operator()(size_t r, size_t c) const { return data[index_linear(r, c)]; }

    // y = H*x (unrolled)
    void mul(std::span<FloatT> y, std::span<const FloatT> x) const;

    FloatT norm_fro() const;
    FloatT quad_form(std::span<const FloatT> y, std::span<const FloatT> x) const;

    void scaled_from(FloatT c, const DenseMatrixSym3 &B);
    void copy_from(const DenseMatrixSym3 &src) { data = src.data; }

    DenseMatrix to_dense() const;

    template <typename M> static DenseMatrixSym3 from_symmetric(const SymmetricDense<M> &B) {
        assert(B.nrows() == N && B.ncols() == N);
        DenseMatrixSym3 A;
        for (size_t c = 0; c < N; ++c) {
            for (size_t r = 0; r <= c; ++r) {
                A(r, c) = B(r, c);
            }
        }
        return A;
    }

    // Unrolled 3x3 cholesky decomposition without pivoting.
    // Throws DenseFactorizationError(Cholesky, k) on non-positive pivot k.
    void cholesky_3x3_explicit_factor(const DenseMatrixSym3 &A);

    // Unrolled 3x3 forward/backward substitution for a Cholesky factor.
    void cholesky_3x3_explicit_solve(std::span<FloatT> x, std::span<const FloatT> b) const;

    // 3x3 symmetric eigendecomposition using a hybrid analytic (Kopp)
    // / Jacobi method.  Eigenvalues in ascending order; eigenvectors
    // as columns of V.
    std::array<FloatT, 3> eigvals() const;
    std::array<FloatT, 3> eigen(DenseMatrix3 &V) const;
};

//-----------------------------------------------
// DenseMatrix2: square 2x2, column major
struct DenseMatrix2 {
    std::array<FloatT, 4> data{};

    static constexpr size_t N = 2;
    static DenseMatrix2 zeros() { return DenseMatrix2{}; }

    FloatT &operator()(size_t r, size_t c) { return data[r + N * c]; }
    FloatT operator()(size_t r, size_t c) const { return data[r + N * c]; }

    void set_identity();
    std::span<FloatT> col_slice(size_t j) { return {data.data() + j * N, N}; }
    std::span<const FloatT> col_slice(size_t j) const { return {data.data() + j * N, N}; }
    void swap_columns(size_t i, size_t j);
    void flip_column(size_t i);
    void transpose_in_place();

    // y = A*x
    void mul(std::span<FloatT> y, std::span<const FloatT> x) const;

    DenseMatrix to_dense() const;

    template <typename M> static DenseMatrix2 from_matrix(const M &m) {
        assert(m.nrows() == N && m.ncols() == N);
        DenseMatrix2 A;
        for (size_t c = 0; c < N; ++c) {
            for (size_t r = 0; r < N; ++r) {
                A(r, c) = m(r, c);
            }
        }
        return A;
    }

    // 2x2 SVD using a two-sided Jacobi method.
    // Singular values in descending order; U, V orthogonal.
    std::array<FloatT, 2> svd(DenseMatrix2 &U, DenseMatrix2 &V) const;
};

//-----------------------------------------------
// DenseMatrix3: square 3x3, column major
struct DenseMatrix3 {
    std::array<FloatT, 9> data{};

    static constexpr size_t N = 3;
    static DenseMatrix3 zeros() { return DenseMatrix3{}; }

    FloatT &operator()(size_t r, size_t c) { return data[r + N * c]; }
    FloatT operator()(size_t r, size_t c) const { return data[r + N * c]; }

    void set_identity();
    std::span<FloatT> col_slice(size_t j) { return {data.data() + j * N, N}; }
    std::span<const FloatT> col_slice(size_t j) const { return {data.data() + j * N, N}; }
    void swap_columns(size_t i, size_t j);
    void flip_column(size_t i);
    void transpose_in_place();

    // y = A*x
    void mul(std::span<FloatT> y, std::span<const FloatT> x) const;

    DenseMatrix to_dense() const;

    template <typename M> static DenseMatrix3 from_matrix(const M &m) {
        assert(m.nrows() == N && m.ncols() == N);
        DenseMatrix3 A;
        for (size_t c = 0; c < N; ++c) {
            for (size_t r = 0; r < N; ++r) {
                A(r, c) = m(r, c);
            }
        }
        return A;
    }

    // 3x3 SVD using a two-sided Jacobi method.
    // Singular values in descending order; U, V orthogonal.
    std::array<FloatT, 3> svd(DenseMatrix3 &U, DenseMatrix3 &V) const;
};

} // namespace clarabel
