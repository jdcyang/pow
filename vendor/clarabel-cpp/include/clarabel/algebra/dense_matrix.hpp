// C++ port of Clarabel.rs src/algebra/dense/{types,core,matrix_math,block_concatenate}.rs
//
// Dense column-major matrix plus read-only Adjoint/Symmetric views.
#pragma once

#include "clarabel/algebra/utils.hpp"
#include "clarabel/algebra/vecmath.hpp"

#include <initializer_list>
#include <vector>

namespace clarabel {

constexpr FloatT FRAC_1_SQRT_2 = 0.707106781186547524400844362104849039;

//-----------------------------------------------
// DenseMatrix: owned, column-major storage
struct DenseMatrix {
    size_t mrows = 0;
    size_t ncols_ = 0;
    std::vector<FloatT> data; // column major

    DenseMatrix() = default;
    DenseMatrix(size_t m, size_t n, std::vector<FloatT> data_);
    DenseMatrix(std::initializer_list<std::initializer_list<FloatT>> rows);
    explicit DenseMatrix(const std::vector<std::vector<FloatT>> &rows);

    static DenseMatrix zeros(size_t m, size_t n);
    static DenseMatrix identity(size_t n);
    static DenseMatrix new_from_slice(size_t m, size_t n, std::span<const FloatT> src);

    bool operator==(const DenseMatrix &other) const = default;

    size_t nrows() const { return mrows; }
    size_t ncols() const { return ncols_; }
    std::pair<size_t, size_t> size() const { return {mrows, ncols_}; }
    bool is_square() const { return mrows == ncols_; }

    // Resize, preserving or expanding allocated space.  Values may be garbage.
    void resize(size_t m, size_t n);

    size_t index_linear(size_t r, size_t c) const { return r + mrows * c; }
    FloatT &operator()(size_t r, size_t c) { return data[index_linear(r, c)]; }
    const FloatT &operator()(size_t r, size_t c) const { return data[index_linear(r, c)]; }

    std::span<FloatT> col_slice(size_t col) {
        return std::span<FloatT>(data).subspan(col * mrows, mrows);
    }
    std::span<const FloatT> col_slice(size_t col) const {
        return std::span<const FloatT>(data).subspan(col * mrows, mrows);
    }

    bool is_triu() const;
    bool is_tril() const;

    void set_identity();
    void copy_from_slice(std::span<const FloatT> src) { vecmath::copy_from(data, src); }

    // A = (A + A')/2
    void symmetric_part();

    //--- MatrixMath ---
    void col_sums(std::span<FloatT> sums) const;
    void row_sums(std::span<FloatT> sums) const;
    void col_norms(std::span<FloatT> norms) const;
    void col_norms_no_reset(std::span<FloatT> norms) const;
    void col_norms_sym(std::span<FloatT> norms) const;
    void col_norms_sym_no_reset(std::span<FloatT> norms) const;
    void row_norms(std::span<FloatT> norms) const;
    void row_norms_no_reset(std::span<FloatT> norms) const;

    //--- MatrixMathMut ---
    void scale(FloatT c) { vecmath::scale(data, c); }
    void negate() { vecmath::negate(data); }
    void lscale(std::span<const FloatT> l);
    void rscale(std::span<const FloatT> r);
    void lrscale(std::span<const FloatT> l, std::span<const FloatT> r);

    //--- block concatenation ---
    static DenseMatrix hcat(const DenseMatrix &A, const DenseMatrix &B);
    static DenseMatrix vcat(const DenseMatrix &A, const DenseMatrix &B);
    static DenseMatrix hvcat(const std::vector<std::vector<const DenseMatrix *>> &mats);
    static DenseMatrix blockdiag(const std::vector<const DenseMatrix *> &mats);
};

//-----------------------------------------------
// BorrowedMatrix: read-only view on external data (column-major)
struct BorrowedDenseMatrix {
    const FloatT *data = nullptr;
    size_t mrows = 0;
    size_t ncols_ = 0;

    BorrowedDenseMatrix() = default;
    BorrowedDenseMatrix(const FloatT *d, size_t m, size_t n) : data(d), mrows(m), ncols_(n) {}
    BorrowedDenseMatrix(std::span<const FloatT> d, size_t m, size_t n)
        : data(d.data()), mrows(m), ncols_(n) {}

    size_t nrows() const { return mrows; }
    size_t ncols() const { return ncols_; }
    std::pair<size_t, size_t> size() const { return {mrows, ncols_}; }
    size_t index_linear(size_t r, size_t c) const { return r + mrows * c; }
    const FloatT &operator()(size_t r, size_t c) const { return data[index_linear(r, c)]; }
    std::span<const FloatT> col_slice(size_t col) const {
        return {data + col * mrows, mrows};
    }
};

// mutable borrowed view
struct BorrowedDenseMatrixMut {
    FloatT *data = nullptr;
    size_t mrows = 0;
    size_t ncols_ = 0;

    BorrowedDenseMatrixMut() = default;
    BorrowedDenseMatrixMut(FloatT *d, size_t m, size_t n) : data(d), mrows(m), ncols_(n) {}
    BorrowedDenseMatrixMut(std::span<FloatT> d, size_t m, size_t n)
        : data(d.data()), mrows(m), ncols_(n) {}

    size_t nrows() const { return mrows; }
    size_t ncols() const { return ncols_; }
    std::pair<size_t, size_t> size() const { return {mrows, ncols_}; }
    size_t index_linear(size_t r, size_t c) const { return r + mrows * c; }
    FloatT &operator()(size_t r, size_t c) { return data[index_linear(r, c)]; }
    const FloatT &operator()(size_t r, size_t c) const { return data[index_linear(r, c)]; }
    std::span<FloatT> col_slice(size_t col) { return {data + col * mrows, mrows}; }
    std::span<const FloatT> col_slice(size_t col) const { return {data + col * mrows, mrows}; }
};

//-----------------------------------------------
// Adjoint view (read-only transpose).  Generic over source matrix type.
template <typename M> struct AdjointDense {
    const M *src;
    size_t nrows() const { return src->ncols(); }
    size_t ncols() const { return src->nrows(); }
    std::pair<size_t, size_t> size() const { return {nrows(), ncols()}; }
    const FloatT &operator()(size_t r, size_t c) const { return (*src)(c, r); }
};

// Symmetric view (read-only).  uplo selects the stored triangle of the source.
template <typename M> struct SymmetricDense {
    const M *src;
    MatrixTriangle uplo;
    size_t nrows() const { return src->nrows(); }
    size_t ncols() const { return src->ncols(); }
    std::pair<size_t, size_t> size() const { return {nrows(), ncols()}; }
    bool is_triu_src() const { return uplo == MatrixTriangle::Triu; }
    bool is_tril_src() const { return uplo == MatrixTriangle::Tril; }
    const FloatT &operator()(size_t r, size_t c) const {
        bool in_src = (uplo == MatrixTriangle::Triu) ? (r <= c) : (r >= c);
        return in_src ? (*src)(r, c) : (*src)(c, r);
    }
};

template <typename M> AdjointDense<M> adjoint(const M &m) { return AdjointDense<M>{&m}; }
template <typename M> SymmetricDense<M> symmetric(const M &m, MatrixTriangle uplo) {
    return SymmetricDense<M>{&m, uplo};
}

// pack the upper triangle of a symmetric-view matrix into v (length n(n+1)/2)
template <typename M> void pack_triu(const SymmetricDense<M> &S, std::span<FloatT> v) {
    size_t n = S.ncols();
    assert(v.size() == triangular_number(n));
    size_t k = 0;
    for (size_t col = 0; col < n; ++col) {
        for (size_t row = 0; row <= col; ++row) {
            v[k] = S(row, col);
            ++k;
        }
    }
}

//-----------------------------------------------
// generic indexed assignment (accepts owned/view sources)

// self[rows,cols] = source
template <typename DST, typename SRC, typename RI, typename CI>
void subsasgn(DST &self, const RI &rows, const CI &cols, const SRC &source) {
    size_t j = 0;
    for (size_t col : cols) {
        size_t i = 0;
        for (size_t row : rows) {
            self(row, col) = source(i, j);
            ++i;
        }
        ++j;
    }
}

// self = source[rows,cols]
template <typename DST, typename SRC, typename RI, typename CI>
void subsref(DST &self, const SRC &source, const RI &rows, const CI &cols) {
    size_t j = 0;
    for (size_t col : cols) {
        size_t i = 0;
        for (size_t row : rows) {
            self(i, j) = source(row, col);
            ++i;
        }
        ++j;
    }
}

// self = A ⊗ B
template <typename MATA, typename MATB>
void kron(DenseMatrix &self, const MATA &A, const MATB &B) {
    auto [pp, qq] = A.size();
    auto [rr, ss] = B.size();
    assert(self.nrows() == pp * rr);
    assert(self.ncols() == qq * ss);

    size_t i = 0;
    for (size_t q = 0; q < qq; ++q) {
        for (size_t s = 0; s < ss; ++s) {
            for (size_t p = 0; p < pp; ++p) {
                FloatT Apq = A(p, q);
                for (size_t r = 0; r < rr; ++r) {
                    self.data[i] = Apq * B(r, s);
                    ++i;
                }
            }
        }
    }
}

//-----------------------------------------------
// svec <-> mat conversions (scaled vectorization of symmetric matrices)

template <typename M> void svec_to_mat(M &M_, std::span<const FloatT> x) {
    size_t idx = 0;
    for (size_t col = 0; col < M_.ncols(); ++col) {
        for (size_t row = 0; row <= col; ++row) {
            if (row == col) {
                M_(row, col) = x[idx];
            } else {
                M_(row, col) = x[idx] * FRAC_1_SQRT_2;
                M_(col, row) = x[idx] * FRAC_1_SQRT_2;
            }
            ++idx;
        }
    }
}

template <typename M> void mat_to_svec(std::span<FloatT> x, const M &M_) {
    size_t idx = 0;
    for (size_t col = 0; col < M_.ncols(); ++col) {
        for (size_t row = 0; row <= col; ++row) {
            if (row == col) {
                x[idx] = M_(row, col);
            } else {
                x[idx] = (M_(row, col) + M_(col, row)) * FRAC_1_SQRT_2;
            }
            ++idx;
        }
    }
}

} // namespace clarabel
