// Implementation of the active-set differentiator (see differentiate.hpp).
#include "clarabel/solver/implementations/default/differentiate.hpp"
#include "clarabel/solver/implementations/default/solver.hpp"

namespace clarabel {

Differentiator::Differentiator(const DefaultProblemData &data, const DefaultSolution &solution,
                               FloatT tol_active, FloatT tikhonov)
    : data_(data), n_(data.n), m_(data.m) {
    if (solution.status != SolverStatus::Solved && solution.status != SolverStatus::AlmostSolved) {
        throw SolverError("differentiation requires a (nearly) solved problem");
    }

    // classify rows: zero-cone rows (equality) and NN rows with activity
    nn_active_.assign(m_, false);
    // Work in ORIGINAL user coordinates: the solver's internal data is
    // equilibrated, while the solution is unscaled back on output.
    // Unscale a private copy of (P, q, A, b) using the same formulas as
    // DefaultSolver::save_to_file.
    const auto &dinv = data.equilibration.dinv;
    const auto &einv = data.equilibration.einv;
    FloatT cinv = 1.0 / data.equilibration.c;
    CscMatrix P = data.P;
    CscMatrix A = data.A;
    std::vector<FloatT> q = data.q;
    std::vector<FloatT> b = data.b;
    P.lrscale(dinv, dinv);
    P.scale(cinv);
    A.lrscale(einv, dinv);
    vecmath::hadamard(q, dinv);
    vecmath::scale(q, cinv);
    vecmath::hadamard(b, einv);

    size_t row = 0;
    for (const auto &cone : data.cones) {
        size_t numel = cone.nvars();
        if (cone.tag == SupportedConeTag::ZeroCone) {
            for (size_t k = 0; k < numel; ++k) {
                act_rows_.push_back(row + k);
            }
            n_zero_ += numel;
        } else if (cone.tag == SupportedConeTag::NonnegativeCone) {
            for (size_t k = 0; k < numel; ++k) {
                if (solution.s[row + k] < tol_active) {
                    act_rows_.push_back(row + k);
                    nn_active_[row + k] = true;
                    ++n_active_;
                }
            }
        } else {
            throw SolverError(
                "differentiation is only supported for Zero and Nonnegative cones");
        }
        row += numel;
    }

    size_t ma = act_rows_.size();
    size_t dim = n_ + ma;

    // assemble the dense active KKT matrix [P  A_act'; A_act  0]
    // (P stored triu -> symmetrize)
    kkt_dense_ = DenseMatrix::zeros(dim, dim);
    for (size_t c = 0; c < n_; ++c) {
        for (size_t k = P.colptr[c]; k < P.colptr[c + 1]; ++k) {
            size_t r = P.rowval[k];
            kkt_dense_(r, c) = P.nzval[k];
            kkt_dense_(c, r) = P.nzval[k];
        }
    }
    for (size_t j = 0; j < ma; ++j) {
        size_t rowidx = act_rows_[j];
        // A row -> KKT column n_ + j
        // iterate A columns (columns are variables); A is m x n CSC:
        // rowidx-th row => entries where rowval == rowidx
        for (size_t c = 0; c < n_; ++c) {
            for (size_t k = A.colptr[c]; k < A.colptr[c + 1]; ++k) {
                if (A.rowval[k] == rowidx) {
                    kkt_dense_(c, n_ + j) = A.nzval[k];
                    kkt_dense_(n_ + j, c) = A.nzval[k];
                }
            }
        }
    }

    if (tikhonov != 0.0) {
        for (size_t i = 0; i < dim; ++i) {
            kkt_dense_(i, i) += tikhonov;
        }
    }

    // validate factorability once (LuSolver refactors its argument on
    // each call, so we always pass it a copy of the original matrix)
    {
        DenseMatrix A_copy = kkt_dense_;
        DenseMatrix B = DenseMatrix::zeros(dim, 1);
        lu_.lusolve(A_copy, B);
    }
}

void Differentiator::forward_differentiate(std::vector<FloatT> &dx_dq,
                                           std::vector<FloatT> &dx_db) {
    size_t ma = act_rows_.size();
    size_t dim = n_ + ma;
    dx_dq.assign(n_ * n_, 0.0);
    dx_db.assign(n_ * m_, 0.0);

    // solve KKT * [dx; dz] = rhs per unit RHS using the pre-factored LU.
    // NOTE: lusolve consumes (factors) its matrix argument; our LuSolver
    // keeps the factorization in kkt_dense_ from the constructor call,
    // so we re-factor defensively only when needed.  To keep this simple
    // we re-factor per batch: build the full RHS matrix and solve once.

    // dx/dq: columns are KKT^{-1} [-e_j; 0]
    DenseMatrix RHS = DenseMatrix::zeros(dim, n_);
    for (size_t j = 0; j < n_; ++j) {
        RHS(j, j) = -1.0;
    }
    DenseMatrix A_copy = kkt_dense_;
    lu_.lusolve(A_copy, RHS);
    for (size_t i = 0; i < n_; ++i) {
        for (size_t j = 0; j < n_; ++j) {
            dx_dq[j * n_ + i] = RHS(i, j);
        }
    }

    // dx/db: columns are KKT^{-1} [0; e_a] mapped back to full m
    DenseMatrix RHSb = DenseMatrix::zeros(dim, ma);
    for (size_t a = 0; a < ma; ++a) {
        RHSb(n_ + a, a) = 1.0;
    }
    DenseMatrix A_copy2 = kkt_dense_;
    lu_.lusolve(A_copy2, RHSb);
    for (size_t a = 0; a < ma; ++a) {
        for (size_t i = 0; i < n_; ++i) {
            dx_db[act_rows_[a] * n_ + i] = RHSb(i, a);
        }
    }
}

void Differentiator::reverse_differentiate(std::span<const FloatT> seed_x,
                                           std::vector<FloatT> &adj_q,
                                           std::vector<FloatT> &adj_b) {
    size_t ma = act_rows_.size();
    size_t dim = n_ + ma;
    assert(seed_x.size() == n_);

    // KKT is symmetric, so the adjoint uses the same factorization:
    // solve KKT * w = [seed; 0], then adj_q = -w_x, adj_b = w_z.
    DenseMatrix w = DenseMatrix::zeros(dim, 1);
    for (size_t i = 0; i < n_; ++i) {
        w(i, 0) = seed_x[i];
    }
    DenseMatrix A_copy = kkt_dense_;
    lu_.lusolve(A_copy, w);

    adj_q.assign(n_, 0.0);
    adj_b.assign(m_, 0.0);
    for (size_t i = 0; i < n_; ++i) {
        adj_q[i] = -w(i, 0);
    }
    for (size_t a = 0; a < ma; ++a) {
        adj_b[act_rows_[a]] = w(n_ + a, 0);
    }
}

} // namespace clarabel
