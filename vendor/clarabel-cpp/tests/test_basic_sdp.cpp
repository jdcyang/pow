// Port of Clarabel.rs tests/basic_sdp.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
basic_sdp_data() {
    // problem will be 3x3, so upper triangle
    // of problem data has 6 entries
    CscMatrix P = CscMatrix::identity(6);
    CscMatrix A = CscMatrix::identity(6);

    std::vector<double> c(6, 0.0);
    std::vector<double> b = {-3., 1., 4., 1., 2., 5.};

    std::vector<SupportedConeT> cones = {SupportedConeT::PSDTriangleConeT(3)};

    return {P, c, A, b, cones};
}

static std::pair<std::vector<double>, double> basic_sdp_solution() {
    std::vector<double> refsol = {
        -3.0729833267361095, 0.3696004167288786,   -0.022226685581313674,
        0.31441213129613066, -0.026739700851545107, -0.016084530571308823,
    };
    double refobj = 4.840076866013861;
    return {refsol, refobj};
}

static void test_sdp_feasible() {
    auto [P, c, A, b, cones] = basic_sdp_data();
    auto [refsol, refobj] = basic_sdp_solution();

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);
    CHECK(std::fabs(solver.info.cost_primal - refobj) <= 1e-6);
}

static void test_sdp_empty_cone() {
    auto [P, c, A, b, cones] = basic_sdp_data();
    auto [refsol, refobj] = basic_sdp_solution();

    cones.push_back(SupportedConeT::PSDTriangleConeT(0));

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);
    CHECK(std::fabs(solver.info.cost_primal - refobj) <= 1e-6);
}

static void test_sdp_primal_infeasible() {
    auto [P, c, A, b, cones] = basic_sdp_data();

    // this adds a negative definiteness constraint to x
    CscMatrix A2 = A;
    A2.negate();
    CscMatrix Acat = CscMatrix::vcat(A, A2);
    b.insert(b.end(), b.size(), 0.0);
    cones.push_back(cones[0]);

    DefaultSettings settings;
    DefaultSolver solver(P, c, Acat, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::PrimalInfeasible);
}

int main() {
    test_sdp_feasible();
    test_sdp_empty_cone();
    test_sdp_primal_infeasible();
    return testutil::report("test_basic_sdp");
}
