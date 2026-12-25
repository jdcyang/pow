// Small internal helpers shared by the chordal decomp implementation and
// unit tests (ports of pieces of augment_compact.rs and sparsevector/mod.rs).
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"

namespace clarabel::chordal_internal {

// Sparse vector type (port of algebra/sparsevector/mod.rs, internal use)
struct SparseVector {
    size_t n = 0;                  // vector dimension
    std::vector<size_t> nzind;     // entry indices
    std::vector<FloatT> nzval;     // nonzero elements

    static SparseVector new_from_dense(std::span<const FloatT> values) {
        SparseVector out;
        for (size_t i = 0; i < values.size(); ++i) {
            if (values[i] != 0.0) {
                out.nzind.push_back(i);
                out.nzval.push_back(values[i]);
            }
        }
        out.n = values.size();
        return out;
    }

    // into dense vector
    std::vector<FloatT> to_dense() const {
        std::vector<FloatT> v(n, 0.0);
        for (size_t i = 0; i < nzind.size(); ++i) {
            v[nzind[i]] = nzval[i];
        }
        return v;
    }
};

// Returns the appropriate values for `A.nzval`, including, starting from
// `n_start`, the alternating (+1, -1) entries for the overlaps.
inline std::vector<FloatT> alternating_sequence(size_t total_length, size_t n_start) {
    std::vector<FloatT> v(total_length, 1.0);
    for (size_t i = n_start + 1; i < v.size(); i += 2) {
        v[i] = -1.0;
    }
    return v;
}

// Returns the appropriate values for the columns of the augmented problem
// matrix `A`, including, starting from `n_start`, the columns for the
// (+1, -1) entries for the overlaps.
inline std::vector<size_t> extra_columns(size_t total_length, size_t n_start, size_t start_val) {
    std::vector<size_t> v(total_length, 0);
    if (total_length < 1) {
        return v;
    }
    for (size_t i = n_start; i + 1 < v.size(); i += 2) {
        v[i] = start_val;
        v[i + 1] = start_val;
        ++start_val;
    }
    return v;
}

// Given sparse matrix components, write the columns and non-zero values
// into the first `S.nnz()` entries of `J` and `V`.
inline void findnz_into(std::vector<size_t> &J, std::vector<FloatT> &V, const CscMatrix &S) {
    size_t count = 0;
    for (size_t col = 0; col < S.ncols(); ++col) {
        for (size_t k = S.colptr[col]; k < S.colptr[col + 1]; ++k) {
            J[count] = col;
            V[count] = S.nzval[k];
            ++count;
        }
    }
}

} // namespace clarabel::chordal_internal
