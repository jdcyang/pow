// C++ port of Clarabel.rs src/qdldl/qdldl.rs
//
// QDLDL: LDL^T factorization of symmetric quasidefinite matrices.
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/algebra/utils.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace clarabel {

// Error codes returnable from QDLDLFactorisation factor operations
enum class QDLDLErrorKind {
    IncompatibleDimension,
    EmptyColumn,
    NotUpperTriangular,
    ZeroPivot,
    InvalidPermutation,
};

struct QDLDLError : public std::runtime_error {
    QDLDLErrorKind kind;
    explicit QDLDLError(QDLDLErrorKind k);
};

// Required settings for QDLDLFactorisation
struct QDLDLSettings {
    // "dense scale" parameter for AMD ordering
    double amd_dense_scale = 1.0;
    // optional user-supplied permutation vector
    std::optional<std::vector<size_t>> perm;
    // logical factorisation only, no numerical factorisation
    bool logical = false;
    // optional user-supplied signs of the diagonal elements of D in LDL^T
    std::optional<std::vector<int8_t>> Dsigns;
    // enable regularization during factorisation
    bool regularize_enable = true;
    // regularization epsilon parameter
    FloatT regularize_eps = 1e-12;
    // regularization delta parameter
    FloatT regularize_delta = 1e-7;
};

namespace internal {
struct QDLDLWorkspace {
    // internal workspace data
    std::vector<size_t> etree;
    std::vector<size_t> Lnz;
    std::vector<size_t> iwork;
    std::vector<bool> bwork;
    std::vector<FloatT> fwork;

    // number of positive values in D
    size_t positive_inertia = 0;

    // the post-ordering PAPt upper triangular factorisation target
    CscMatrix triuA;

    // mapping from entries in the triu form of the original input to
    // the post-ordering triu form used for the factorization
    std::vector<size_t> AtoPAPt;

    // regularization signs and parameters
    std::vector<int8_t> Dsigns;
    bool regularize_enable;
    FloatT regularize_eps;
    FloatT regularize_delta;

    // number of regularized entries in D
    size_t regularize_count = 0;

    QDLDLWorkspace(CscMatrix triuA_, std::vector<size_t> AtoPAPt_, std::vector<int8_t> Dsigns_,
                   bool regularize_enable_, FloatT regularize_eps_, FloatT regularize_delta_);
};
} // namespace internal

// Performs LDL^T factorization of a symmetric quasidefinite matrix
class QDLDLFactorisation {
public:
    // permutation vector
    std::vector<size_t> perm;
    // inverse permutation
    std::vector<size_t> iperm;
    // lower triangular factor L in LDL^T
    CscMatrix L;
    // vector of diagonal elements of D in LDL^T
    std::vector<FloatT> D;
    // vector of reciprocal diagonal elements of D in LDL^T
    std::vector<FloatT> Dinv;

private:
    internal::QDLDLWorkspace workspace;
    bool is_symbolic;

public:
    // create a new LDL^T factorisation.  Throws QDLDLError.
    explicit QDLDLFactorisation(const CscMatrix &Ain,
                                const std::optional<QDLDLSettings> &opts = std::nullopt);

    // returns the number of positive eigenvalues
    size_t positive_inertia() const { return workspace.positive_inertia; }

    // number of regularisation shifts applied during factorisation
    size_t regularize_count() const { return workspace.regularize_count; }

    // Solves Ax = b using LDL factors for A, in place (x replaces b).
    // Must not be called on a logical (symbolic-only) factorisation.
    void solve(std::span<FloatT> b);

    // Update a subset of the values of the matrix to be (re)factored.
    void update_values(std::span<const size_t> indices, std::span<const FloatT> values);

    // Scale a subset of the values of the matrix to be (re)factored.
    void scale_values(std::span<const size_t> indices, FloatT scale);

    // Offset a subset of the values of the matrix, with signs a vector of
    // +/-1 values indicating the direction of shifts.
    void offset_values(std::span<const size_t> indices, FloatT offset,
                       std::span<const int8_t> signs);

    // Refactor a matrix after its data has been modified.  Throws QDLDLError.
    void refactor();

    // number of nonzeros in A for A = LDL^T
    size_t nnzA() const { return workspace.triuA.nnz(); }

    // number of nonzeros in L for A = LDL^T
    size_t nnzL() const { return L.nnz(); }

    // is this a symbolic-only factorisation?
    bool symbolic() const { return is_symbolic; }

private:
    void refactor_impl(bool logical);
};

} // namespace clarabel
