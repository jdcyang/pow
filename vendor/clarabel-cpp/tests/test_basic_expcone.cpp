// Port of Clarabel.rs tests/basic_expcone.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
basic_expcone_data() {
    // produces data for the following exponential cone problem
    // max  x
    // s.t. y * exp(x / y) <= z
    //      y == 1, z == exp(5)
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {-1., 0., 0.};

    CscMatrix A1 = CscMatrix::identity(3);
    A1.negate();
    std::vector<double> b1 = {0., 0., 0.};

    CscMatrix A2(2, 3, {0, 0, 1, 2}, {0, 1}, {1., 1.});
    std::vector<double> b2 = {1., std::exp(5.)};

    CscMatrix A = CscMatrix::vcat(A1, A2);
    std::vector<double> b = b1;
    b.insert(b.end(), b2.begin(), b2.end());

    std::vector<SupportedConeT> cones = {SupportedConeT::ExponentialConeT(),
                                         SupportedConeT::ZeroConeT(2)};

    return {P, c, A, b, cones};
}

static void test_expcone_feasible() {
    auto [P, c, A, b, cones] = basic_expcone_data();

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);

    std::vector<double> refsol = {5.0, 1.0, std::exp(5.0)};
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);

    double refobj = -5.0;
    CHECK(std::fabs(solver.info.cost_primal - refobj) <= 1e-6);
}

static void test_expcone_primal_infeasible() {
    auto [P, c, A, b, cones] = basic_expcone_data();

    b[4] = -1.;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::PrimalInfeasible);
}

static void test_expcone_dual_infeasible() {
    // same as default, but no equality constraint
    CscMatrix P = CscMatrix::zeros(3, 3);
    std::vector<double> c = {-1., 0., 0.};

    CscMatrix A = CscMatrix::identity(3);
    A.negate();
    std::vector<double> b = {0., 0., 0.};
    std::vector<SupportedConeT> cones = {SupportedConeT::ExponentialConeT()};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::DualInfeasible);
}

int main() {
    test_expcone_feasible();
    test_expcone_primal_infeasible();
    test_expcone_dual_infeasible();
    return testutil::report("test_basic_expcone");
}
