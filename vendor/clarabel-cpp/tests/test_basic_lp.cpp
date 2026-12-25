// Port of Clarabel.rs tests/basic_lp.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
basic_lp_data() {
    CscMatrix P = CscMatrix::zeros(3, 3);

    CscMatrix I1 = CscMatrix::identity(3);
    CscMatrix I2 = CscMatrix::identity(3);
    I2.negate();
    CscMatrix A = CscMatrix::vcat(I1, I2);
    A.scale(2.);

    std::vector<double> c = {3., -2., 1.};
    std::vector<double> b(6, 1.);

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(3),
                                         SupportedConeT::NonnegativeConeT(3)};

    return {P, c, A, b, cones};
}

static void test_lp_feasible() {
    auto [P, c, A, b, cones] = basic_lp_data();

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);

    std::vector<double> refsol = {-0.5, 0.5, -0.5};
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-8);

    double refobj = -3.;
    CHECK(std::fabs(solver.solution.obj_val - refobj) <= 1e-8);
    CHECK(std::fabs(solver.solution.obj_val_dual - refobj) <= 1e-8);
}

static void test_lp_primal_infeasible() {
    auto [P, c, A, b, cones] = basic_lp_data();

    b[0] = -1.;
    b[3] = -1.;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::PrimalInfeasible);
    CHECK(std::isnan(solver.solution.obj_val));
    CHECK(std::isnan(solver.solution.obj_val_dual));
}

static void test_lp_dual_infeasible() {
    auto [P, c0, A, b, cones] = basic_lp_data();

    A.nzval[1] = 1.; // swap lower bound on first variable to redundant upper bound
    std::vector<double> c = {1., 0., 0.};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(solver.solution.obj_val));
    CHECK(std::isnan(solver.solution.obj_val_dual));
}

static void test_lp_dual_infeasible_ill_cond() {
    auto [P, c0, A, b, cones] = basic_lp_data();

    A.nzval[0] = std::numeric_limits<double>::epsilon();
    A.nzval[1] = 0.0;
    std::vector<double> c = {1., 0., 0.};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::DualInfeasible);
    CHECK(std::isnan(solver.solution.obj_val));
    CHECK(std::isnan(solver.solution.obj_val_dual));
}

int main() {
    test_lp_feasible();
    test_lp_primal_infeasible();
    test_lp_dual_infeasible();
    test_lp_dual_infeasible_ill_cond();
    return testutil::report("test_basic_lp");
}
