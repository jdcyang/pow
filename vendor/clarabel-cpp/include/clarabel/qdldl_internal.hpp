// Internal QDLDL routines exposed for unit testing (port of qdldl.rs private fns).
// Not part of the public API.
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace clarabel::qdldl_internal {

void etree(size_t n, const std::vector<size_t> &Ap, const std::vector<size_t> &Ai,
           std::vector<size_t> &work, std::vector<size_t> &Lnz, std::vector<size_t> &etree_out);

void lsolve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
            const std::vector<FloatT> &Lx, std::span<FloatT> x);

void ltsolve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
             const std::vector<FloatT> &Lx, std::span<FloatT> x);

void dltsolve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
              const std::vector<FloatT> &Lx, const std::vector<FloatT> &Dinv,
              std::span<FloatT> x);

void solve(const std::vector<size_t> &Lp, const std::vector<size_t> &Li,
           const std::vector<FloatT> &Lx, const std::vector<FloatT> &Dinv, std::span<FloatT> b);

// throws QDLDLError(InvalidPermutation) on invalid permutation
std::vector<size_t> invperm_checked(const std::vector<size_t> &p);

std::pair<CscMatrix, std::vector<size_t>> permute_symmetric(const CscMatrix &A,
                                                            const std::vector<size_t> &iperm);

// internal numeric factorization routine (used by QDLDLFactorisation)
size_t factor_inner(size_t n, const std::vector<size_t> &Ap, const std::vector<size_t> &Ai,
                    const std::vector<FloatT> &Ax, std::vector<size_t> &Lp,
                    std::vector<size_t> &Li, std::vector<FloatT> &Lx, std::vector<FloatT> &D,
                    std::vector<FloatT> &Dinv, const std::vector<size_t> &Lnz,
                    const std::vector<size_t> &etree, std::vector<bool> &bwork,
                    std::vector<size_t> &iwork, std::vector<FloatT> &fwork, bool logical_factor,
                    const std::vector<int8_t> &Dsigns, bool regularize_enable,
                    FloatT regularize_eps, FloatT regularize_delta, size_t &regularize_count);

} // namespace clarabel::qdldl_internal
