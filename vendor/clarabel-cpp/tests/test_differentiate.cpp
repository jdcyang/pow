// Tests for the active-set differentiator (LP/QP, Zero+NN cones)
#include "test_common.hpp"
#include "clarabel/solver/implementations/default/differentiate.hpp"

using namespace clarabel;

// example_qp data (strictly complementary at the solution)
static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
qp_data() {
    CscMatrix P{{6., 0.}, {0., 4.}};
    std::vector<double> q = {-1., -4.};
    CscMatrix A{{1., -2.}, {1., 0.}, {0., 1.}, {-1., 0.}, {0., -1.}};
    std::vector<double> b = {0., 1., 1., 1., 1.};
    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(1),
                                         SupportedConeT::NonnegativeConeT(4)};
    return {P, q, A, b, cones};
}

static DefaultSettings quiet() {
    DefaultSettings s;
    s.verbose = false;
    s.tol_feas = 1e-10;
    s.tol_gap_abs = 1e-10;
    s.tol_gap_rel = 1e-10;
    return s;
}

static void test_forward_vs_finite_difference() {
    auto [P, q, A, b, cones] = qp_data();

    DefaultSolver solver(P, q, A, b, cones, quiet());
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::Solved);

    Differentiator diff(solver.data, solver.solution, 1e-6);
    // example_qp has no active NN rows (all slacks > 1e-6) — only the
    // zero-cone equality row is in the active KKT system
    CHECK(diff.n_active() == 0);

    std::vector<double> dx_dq, dx_db;
    diff.forward_differentiate(dx_dq, dx_db);

    // finite-difference check of dx/dq
    double eps = 1e-5;
    for (size_t j = 0; j < q.size(); ++j) {
        auto q2 = q;
        q2[j] += eps;
        DefaultSolver s2(P, q2, A, b, cones, quiet());
        s2.warm_start(solver.solution.x, solver.solution.s, solver.solution.z);
        s2.solve();
        CHECK(s2.solution.status == SolverStatus::Solved);
        for (size_t i = 0; i < q.size(); ++i) {
            double fd = (s2.solution.x[i] - solver.solution.x[i]) / eps;
            double ana = dx_dq[j * q.size() + i];
            if (std::fabs(fd) > 1e-4) {
                CHECK(std::fabs(fd - ana) < 2e-2);
            } else {
                CHECK(std::fabs(ana) < 2e-2);
            }
        }
    }

    // finite-difference check of dx/db
    for (size_t j = 0; j < b.size(); ++j) {
        auto b2 = b;
        b2[j] += eps;
        DefaultSolver s2(P, q, A, b2, cones, quiet());
        s2.warm_start(solver.solution.x, solver.solution.s, solver.solution.z);
        s2.solve();
        CHECK(s2.solution.status == SolverStatus::Solved);
        for (size_t i = 0; i < q.size(); ++i) {
            double fd = (s2.solution.x[i] - solver.solution.x[i]) / eps;
            double ana = dx_db[j * q.size() + i];
            if (std::fabs(fd) > 1e-4) {
                CHECK(std::fabs(fd - ana) < 2e-2);
            } else {
                CHECK(std::fabs(ana) < 2e-2);
            }
        }
    }
}

static void test_reverse_mode_identity() {
    auto [P, q, A, b, cones] = qp_data();

    DefaultSolver solver(P, q, A, b, cones, quiet());
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::Solved);

    Differentiator diff(solver.data, solver.solution, 1e-6);

    // identity check: for a scalar loss L(x) = g'x, the adjoint of the
    // loss w.r.t. (q,b) should match dL = g' dx_dq dq + g' dx_db db.
    std::vector<double> g = {0.7, -1.3};
    std::vector<double> adj_q, adj_b;
    diff.reverse_differentiate(g, adj_q, adj_b);

    std::vector<double> dx_dq, dx_db;
    diff.forward_differentiate(dx_dq, dx_db);

    size_t n = q.size();
    for (size_t j = 0; j < n; ++j) {
        double fwd = 0.0;
        for (size_t i = 0; i < n; ++i) {
            fwd += g[i] * dx_dq[j * n + i];
        }
        CHECK(std::fabs(fwd - adj_q[j]) < 1e-10);
    }
    for (size_t j = 0; j < b.size(); ++j) {
        double fwd = 0.0;
        for (size_t i = 0; i < n; ++i) {
            fwd += g[i] * dx_db[j * n + i];
        }
        CHECK(std::fabs(fwd - adj_b[j]) < 1e-10);
    }
}

// basic_qp infeasible variant (from tests/basic_qp.rs)
static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
qp_infeasible_data() {
    // P = [4. 1; 1 2]
    CscMatrix P(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4., 1., 1., 2.});
    // A = [1. 1; 1 0; 0 1]; A = [-A; A]
    CscMatrix A(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1., 1., 1., 1.});
    CscMatrix A1 = A;
    A1.negate();
    CscMatrix Acat = CscMatrix::vcat(A1, A);
    std::vector<double> q = {1., 1.};
    std::vector<double> b = {-1., 0., 0., 1., 0.7, 0.7};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(3),
                                         SupportedConeT::NonnegativeConeT(3)};
    return {P, q, Acat, b, cones};
}

static void test_unsolved_rejected() {
    auto [P, q, A, b, cones] = qp_infeasible_data();
    auto b2 = b;
    b2[0] = -1.;
    b2[3] = -1.; // primal infeasible
    DefaultSolver solver(P, q, A, b2, cones, quiet());
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::PrimalInfeasible);

    bool threw = false;
    try {
        Differentiator diff(solver.data, solver.solution);
    } catch (const SolverError &) {
        threw = true;
    }
    CHECK(threw);
}

static void test_tikhonov_allows_degenerate() {
    // degenerate case: two IDENTICAL active constraint rows (x1 <= 1
    // appears twice), so the active KKT is singular
    //   min 0.5(x1^2+x2^2) - 2x1 - 0.5x2  s.t. x1<=1 (x2), x2 <= 2
    // solution x* = (1, 0.5) with both duplicate rows active
    CscMatrix P = CscMatrix::identity(2);
    std::vector<double> q = {-2., -0.5};
    CscMatrix A{{1., 0.}, {1., 0.}, {0., 1.}};
    std::vector<double> b = {1., 1., 2.};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(3)};
    DefaultSolver solver(P, q, A, b, cones, quiet());
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::Solved);

    // unregularized: singular active KKT (rows [1,-2],[1,0],[0,1]
    // are linearly dependent) -> throws
    bool threw = false;
    try {
        Differentiator diff(solver.data, solver.solution, 1e-6, 0.0);
    } catch (const DenseFactorizationError &) {
        threw = true;
    }
    CHECK(threw);

    // Tikhonov-regularized: works
    threw = false;
    try {
        Differentiator diff(solver.data, solver.solution, 1e-6, 1e-8);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw);
}

int main() {
    test_forward_vs_finite_difference();
    test_reverse_mode_identity();
    test_tikhonov_allows_degenerate();
    test_unsolved_rejected();
    return testutil::report("test_differentiate");
}
