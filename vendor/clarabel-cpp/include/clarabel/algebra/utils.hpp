// C++ port of Clarabel.rs src/algebra/utils.rs (permutation utilities)
// and src/algebra/matrix_types.rs + error_types.rs
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace clarabel {

//-----------------------------------------------
// error types (error_types.rs)

struct MatrixConcatenationError : public std::runtime_error {
    MatrixConcatenationError() : std::runtime_error("Incompatible dimensions") {}
};

enum class SparseFormatErrorKind {
    IncompatibleDimension,
    BadRowOrdering,
    BadRowval,
    BadColptr,
    SparsityMismatch,
};

struct SparseFormatError : public std::runtime_error {
    SparseFormatErrorKind kind;
    explicit SparseFormatError(SparseFormatErrorKind k)
        : std::runtime_error(message_for(k)), kind(k) {}
    static const char *message_for(SparseFormatErrorKind k) {
        switch (k) {
        case SparseFormatErrorKind::IncompatibleDimension:
            return "Matrix dimension fields and/or array lengths are incompatible";
        case SparseFormatErrorKind::BadRowOrdering:
            return "Data is not sorted by row index within each column";
        case SparseFormatErrorKind::BadRowval:
            return "Row value exceeds the matrix row dimension";
        case SparseFormatErrorKind::BadColptr:
            return "Bad column pointer values";
        case SparseFormatErrorKind::SparsityMismatch:
            return "sparsity pattern mismatch";
        }
        return "sparse format error";
    }
};

// Error type returned by dense factorization routines.
enum class DenseFactorizationErrorKind { IncompatibleDimension, Eigen, SVD, Cholesky, LU };

struct DenseFactorizationError : public std::runtime_error {
    DenseFactorizationErrorKind kind;
    int info;
    DenseFactorizationError(DenseFactorizationErrorKind k, int info_ = 0)
        : std::runtime_error("dense factorization error"), kind(k), info(info_) {}
};

//-----------------------------------------------
// matrix types (matrix_types.rs)

enum class MatrixTriangle { Triu, Tril };

inline MatrixTriangle transpose(MatrixTriangle t) {
    return t == MatrixTriangle::Triu ? MatrixTriangle::Tril : MatrixTriangle::Triu;
}

enum class MatrixShape { N, T };

inline MatrixShape transpose(MatrixShape s) { return s == MatrixShape::N ? MatrixShape::T : MatrixShape::N; }

//-----------------------------------------------
// permutation utilities (utils.rs)

// x[i] = b[p[i]]
template <typename T>
inline void permute(std::vector<T> &x, const std::vector<T> &b, const std::vector<size_t> &p) {
    assert(x.size() == b.size() && x.size() == p.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = b[p[i]];
    }
}

// x[p[i]] = b[i]
template <typename T>
inline void ipermute(std::vector<T> &x, const std::vector<T> &b, const std::vector<size_t> &p) {
    assert(x.size() == b.size() && x.size() == p.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[p[i]] = b[i];
    }
}

// Construct an inverse permutation from a permutation
inline std::vector<size_t> invperm(const std::vector<size_t> &p) {
    std::vector<size_t> b(p.size(), 0);
    for (size_t i = 0; i < p.size(); ++i) {
        assert(p[i] < p.size() && b[p[i]] == 0);
        b[p[i]] = i;
    }
    return b;
}

template <typename T>
inline void sortperm(std::vector<size_t> &p, const std::vector<T> &v) {
    assert(p.size() == v.size());
    std::iota(p.begin(), p.end(), size_t{0});
    // stable sort, matching Rust's sort_by_key
    std::stable_sort(p.begin(), p.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
}

template <typename T, typename F>
inline void sortperm_by(std::vector<size_t> &p, const std::vector<T> &v, F compare) {
    assert(p.size() == v.size());
    std::iota(p.begin(), p.end(), size_t{0});
    std::stable_sort(p.begin(), p.end(),
                     [&](size_t a, size_t b) { return compare(v[a], v[b]) < 0; });
}

template <typename T> inline void sortperm_rev(std::vector<size_t> &p, const std::vector<T> &v) {
    sortperm_by(p, v, [](const T &a, const T &b) { return (a > b) ? -1 : (a < b ? 1 : 0); });
}

// index of the maximum element; matches Rust's max_by_key, which
// returns the LAST of equal maxima on ties
template <typename T> inline std::optional<size_t> findmax(const std::vector<T> &v) {
    if (v.empty()) {
        return std::nullopt;
    }
    size_t idx = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[idx] <= v[i]) {
            idx = i;
        }
    }
    return idx;
}

} // namespace clarabel
