// Forward/reverse-mode differentiation of the solution map for LP/QP
// problems with Zero and Nonnegative cones, in the spirit of
// "Differentiating through a Cone Program" (Agrawal et al. 2019) and
// dOPT (arXiv:2609.33828).
//
// At a solution (x*, s*, z*) of
//   min (1/2)x'Px + q'x   s.t.  Ax + s = b,  s in {0}^m0 x R_+^m1,
// the active-set KKT conditions are
//   P dx + A0'dz0 + A1_A' dz_A = -dq
//   A0 dx                    = db0      (zero-cone rows)
//   A1_A dx                  = db_A     (active NN rows, s_i = 0)
//   dz_I                     = 0        (inactive NN rows, s_i > 0)
// which is a single symmetric indefinite linear system.  Both the
// forward sensitivity (dx/dq, dx/db) and the reverse-mode adjoint are
// obtained from one factorization.
//
// Requirements: strict complementarity (s_i + z_i > 0 for all NN rows)
// and linear independence of active constraint rows.  Uses a dense LU
// factorization of the active KKT matrix, so this is intended for
// small-to-moderate sizes (the KSE use case).
#pragma once

#include "clarabel/algebra/dense_factorizations.hpp"
#include "clarabel/algebra/dense_matrix.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/solution.hpp"

#include <vector>

namespace clarabel {

class Differentiator {
public:
    // Build from the solver's problem data and solution.
    // tol_active: NN rows with s_i < tol_active are treated as active.
    // tikhonov: optional diagonal regularization added to the active
    // KKT matrix (for degenerate active sets; the derivative is taken
    // of the regularized system, which is the standard fix).
    // Throws SolverError if the active KKT matrix is singular.
    Differentiator(const DefaultProblemData &data, const DefaultSolution &solution,
                   FloatT tol_active = 1e-7, FloatT tikhonov = 0.0);

    // forward mode: sensitivity of the primal solution x* w.r.t. q and b.
    // dx_dq: dense n x n (column-major), column j = dx*/dq_j.
    // dx_db: dense n x m (column-major), column j = dx*/db_j.
    void forward_differentiate(std::vector<FloatT> &dx_dq, std::vector<FloatT> &dx_db);

    // reverse mode: adjoints of q and b w.r.t. a seed vector g = dL/dx.
    // adj_q = -(dq part of KKT^{-1} seed), adj_b = db part.
    void reverse_differentiate(std::span<const FloatT> seed_x, std::vector<FloatT> &adj_q,
                               std::vector<FloatT> &adj_b);

    // number of active NN rows
    size_t n_active() const { return n_active_; }

private:
    const DefaultProblemData &data_;
    size_t n_, m_;
    std::vector<size_t> act_rows_;   // zero-cone rows first, then active NN rows
    std::vector<bool> nn_active_;    // per NN-row activity flag
    size_t n_zero_ = 0, n_active_ = 0;

    DenseMatrix kkt_dense_; // (n + m_act) x (n + m_act)
    LuSolver lu_;
};

} // namespace clarabel
