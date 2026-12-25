// Port of Clarabel.rs tests/basic_unconstrained.rs and basic_eq_constrained.rs
#include "test_common.hpp"

using namespace clarabel;

static void test_unconstrained_feasible() {
    CscMatrix P = CscMatrix::identity(3);
    std::vector<double> c = {1., 2., -3.};
    CscMatrix A = CscMatrix::zeros(0, 3); // no constraints
    std::vector<double> b;
    std::vector<SupportedConeT> cones;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    std::vector<double> refsol = {-1., -2., 3.};
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);
    CHECK(solver.solution.status == SolverStatus::Solved);
}

static void test_unconstrained_dual_infeasible() {
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {1., 0., 0.};
    CscMatrix A = CscMatrix::zeros(0, 3); // no constraints
    std::vector<double> b;
    std::vector<SupportedConeT> cones;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::DualInfeasible);
}

static CscMatrix eq_constrained_A1() {
    // A = [0. 1. 1.; 0. 1. -1.]
    return CscMatrix(2, 3, {0, 0, 2, 4}, {0, 1, 0, 1}, {1., 1., 1., -1.});
}

static CscMatrix eq_constrained_A2() {
    // A = [0 1 1; 0 1 -1; 1 2 -1; 2 -1 3]
    return CscMatrix(4, 3, {0, 2, 6, 10}, {2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
                     {1., 2., 1., 1., 2., -1., 1., -1., -1., 3.});
}

static void test_eq_constrained_feasible() {
    CscMatrix P = CscMatrix::identity(3);
    std::vector<double> c = {0., 0., 0.};
    CscMatrix A = eq_constrained_A1();
    std::vector<double> b = {2., 0.};
    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(2)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    std::vector<double> refsol = {0., 1., 1.};
    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);
}

static void test_eq_constrained_primal_infeasible() {
    CscMatrix P = CscMatrix::identity(3);
    std::vector<double> c = {0., 0., 0.};
    CscMatrix A = eq_constrained_A2(); // 4 constraints, 3 vars
    std::vector<double> b = {1., 1., 1., 1.};
    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(4)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::PrimalInfeasible);
}

static void test_eq_constrained_dual_infeasible() {
    CscMatrix P = CscMatrix::identity(3);
    P.nzval[0] = 0.;
    std::vector<double> c = {1., 1., 1.};
    CscMatrix A = eq_constrained_A1();
    std::vector<double> b = {2., 0.};
    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(2)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::DualInfeasible);
}

int main() {
    test_unconstrained_feasible();
    test_unconstrained_dual_infeasible();
    test_eq_constrained_feasible();
    test_eq_constrained_primal_infeasible();
    test_eq_constrained_dual_infeasible();
    return testutil::report("test_basic_unconstrained");
}
