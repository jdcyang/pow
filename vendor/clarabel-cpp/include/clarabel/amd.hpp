// C++ port of the Rust `amd` crate (v0.2.2), itself a port of SuiteSparse AMD
// by Timothy A. Davis, Patrick R. Amestoy and Iain S. Duff.
//
// Approximate minimum degree (AMD) ordering for the pattern of A+A'.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace clarabel {
namespace amd {

struct Control {
    // "dense" if degree > dense * sqrt(n)
    double dense = 10.0;
    // Do aggressive absorption.
    bool aggressive = true;
};

enum class Status {
    OK,
    // Input arguments are not valid.
    Invalid,
    // Input matrix is OK for order, but columns were not sorted, and/or
    // duplicate entries were present. AMD had to do extra work before
    // ordering the matrix. This is a warning, not an error.
    OkButJumbled,
};

struct Info {
    // Return status of order().
    Status status = Status::OK;
    // A is n-by-n.
    size_t n = 0;
    // Number of nonzeros in A.
    size_t nz = 0;
    // Symmetry of pattern (true is sym., false is unsym.)
    bool symmetry = false;
    // Number of entries on diagonal.
    size_t nz_diag = 0;
    // nz in A+A'.
    size_t nz_a_plus_at = 0;
    // Number of "dense" rows/columns in A.
    size_t n_dense = 0;
    // Number of garbage collections in AMD.
    size_t n_cmp_a = 0;
    // Approx. nz in L, excluding the diagonal.
    size_t lnz = 0;
    // Number of fl. point divides for LU and LDL'.
    size_t n_div = 0;
    // Number of fl. point (*,-) pairs for LDL'.
    size_t n_mult_subs_ldl = 0;
    // Number of fl. point (*,-) pairs for LU.
    size_t n_mult_subs_lu = 0;
    // Max nz. in any column of L, incl. diagonal.
    size_t d_max = 0;
};

struct OrderResult {
    std::vector<size_t> perm;
    std::vector<size_t> iperm;
    Info info;
};

// Compute the AMD ordering of the n-by-n matrix with column pointers Ap
// (length n+1) and row indices Ai (length Ap[n]).
// Throws std::runtime_error if the matrix is invalid (Status::Invalid).
OrderResult order(size_t n, std::span<const size_t> Ap, std::span<const size_t> Ai,
                  const Control& control);

} // namespace amd
} // namespace clarabel
