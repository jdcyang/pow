// Port of Clarabel.rs tests/basic_qp.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
basic_qp_data() {
    // P = [4. 1; 1 2]
    CscMatrix P(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4., 1., 1., 2.});

    // A = [1. 1; 1 0; 0 1]; A = [-A; A]
    CscMatrix A(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1., 1., 1., 1.});

    CscMatrix A1 = A, A2 = A;
    A1.negate();
    CscMatrix Acat = CscMatrix::vcat(A1, A2);

    std::vector<double> c = {1., 1.};
    std::vector<double> b = {-1., 0., 0., 1., 0.7, 0.7};

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(3),
                                         SupportedConeT::NonnegativeConeT(3)};

    return {P, c, Acat, b, cones};
}

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
basic_qp_data_dual_inf() {
    // P = [1. 1; 1 1]
    CscMatrix P(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {1., 1., 1., 1.});

    // A = [1. 1; 1 0]
    CscMatrix A(2, 2, {0, 2, 3}, {0, 1, 0}, {1., 1., 1.});

    std::vector<double> c = {1., -1.};
    std::vector<double> b = {1., 1.};

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(2)};

    return {P, c, A, b, cones};
}

static void test_qp_univariate() {
    CscMatrix P = CscMatrix::identity(1);
    std::vector<double> c = {0.};
    CscMatrix A = CscMatrix::identity(1);
    std::vector<double> b = {1.};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(1)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(std::fabs(solver.solution.x[0]) <= 1e-6);
    CHECK(std::fabs(solver.solution.obj_val) <= 1e-6);
    CHECK(std::fabs(solver.solution.obj_val_dual) <= 1e-6);
}

static void test_qp_feasible() {
    auto [P, c, A, b, cones] = basic_qp_data();

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);

    std::vector<double> refsol = {0.3, 0.7};
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);

    double refobj = 1.8800000298331538;
    CHECK(std::fabs(solver.solution.obj_val - refobj) <= 1e-6);
    CHECK(std::fabs(solver.solution.obj_val_dual - refobj) <= 1e-6);
}

static void test_qp_singleton_constraints() {
    auto [P, c, A, b, cones] = basic_qp_data();
    DefaultSettings settings;

    DefaultSolver solver1(P, c, A, b, cones, settings);
    solver1.solve();

    std::vector<SupportedConeT> cones2(6, SupportedConeT::NonnegativeConeT(1));
    DefaultSolver solver2(P, c, A, b, cones2, settings);
    solver2.solve();

    std::vector<SupportedConeT> cones3(6, SupportedConeT::SecondOrderConeT(1));
    DefaultSolver solver3(P, c, A, b, cones3, settings);
    solver3.solve();

    CHECK(solver1.solution.status == solver2.solution.status);
    CHECK(solver1.solution.status == solver3.solution.status);
    CHECK(solver1.solution.obj_val == solver2.solution.obj_val);
    CHECK(solver1.solution.obj_val == solver3.solution.obj_val);
    CHECK(solver1.solution.x == solver2.solution.x);
    CHECK(solver1.solution.x == solver3.solution.x);
}

static void test_qp_primal_infeasible() {
    auto [P, c, A, b, cones] = basic_qp_data();

    b[0] = -1.;
    b[3] = -1.;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::PrimalInfeasible);
    CHECK(std::isnan(solver.solution.obj_val));
    CHECK(std::isnan(solver.solution.obj_val_dual));
}

static void test_qp_dual_infeasible() {
    auto [P, c, A, b, cones] = basic_qp_data_dual_inf();

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(solver.solution.obj_val));
    CHECK(std::isnan(solver.solution.obj_val_dual));
}

static void test_qp_dual_infeasible_ill_cond() {
    auto [P, c, A0, b0, cones0] = basic_qp_data_dual_inf();

    // A = [1, 1], a single row sparse matrix
    CscMatrix A(1, 2, {0, 1, 2}, {0, 0}, {1., 1.});

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(1)};
    std::vector<double> b = {1.};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(solver.solution.obj_val));
    CHECK(std::isnan(solver.solution.obj_val_dual));
}

int main() {
    test_qp_univariate();
    test_qp_feasible();
    test_qp_singleton_constraints();
    test_qp_primal_infeasible();
    test_qp_dual_infeasible();
    test_qp_dual_infeasible_ill_cond();
    return testutil::report("test_basic_qp");
}
