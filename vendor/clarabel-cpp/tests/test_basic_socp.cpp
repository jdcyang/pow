// Port of Clarabel.rs tests/basic_socp.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
basic_socp_data() {
    // P matrix data taken from corresponding Julia unit test.
    // These nzvals form a 3x3 positive definite matrix
    std::vector<double> nzval = {
        1.4652521089139698,  0.6137176286085666, -1.1527861771130112,
        0.6137176286085666,  2.219109946678485,  -1.4400420548730628,
        -1.1527861771130112, -1.4400420548730628, 1.6014483534926371,
    };

    CscMatrix P(3, 3, {0, 3, 6, 9}, {0, 1, 2, 0, 1, 2, 0, 1, 2}, nzval);

    // A = [2I; -2I; I]
    CscMatrix I1 = CscMatrix::identity(3);
    CscMatrix I2 = CscMatrix::identity(3);
    I2.negate();
    CscMatrix A = CscMatrix::vcat(I1, I2);
    A.scale(2.);
    A = CscMatrix::vcat(A, I1);

    std::vector<double> c = {0.1, -2.0, 1.0};
    std::vector<double> b = {1., 1., 1., 1., 1., 1., 0., 0., 0.};

    std::vector<SupportedConeT> cones = {
        SupportedConeT::NonnegativeConeT(3),
        SupportedConeT::NonnegativeConeT(3),
        SupportedConeT::SecondOrderConeT(3),
    };

    return {P, c, A, b, cones};
}

static void test_socp_feasible() {
    auto [P, c, A, b, cones] = basic_socp_data();

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);

    std::vector<double> refsol = {-0.5, 0.435603, -0.245459};
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-4);

    double refobj = -8.4590e-01;
    CHECK(std::fabs(solver.solution.obj_val - refobj) <= 1e-4);
    CHECK(std::fabs(solver.solution.obj_val_dual - refobj) <= 1e-4);
}

static void test_socp_feasible_sparse() {
    // same data, but with one SOC cone so that we get the
    // sparse representation for code coverage
    auto [P, c, A, b, cones0] = basic_socp_data();
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(3),
                                         SupportedConeT::SecondOrderConeT(6)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
}

static void test_socp_infeasible() {
    auto [P, c, A, b, cones] = basic_socp_data();

    // make the cone constraint unsatisfiable
    b[6] = -10.;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::PrimalInfeasible);
    CHECK(std::isnan(solver.solution.obj_val));
    CHECK(std::isnan(solver.solution.obj_val_dual));
}

int main() {
    test_socp_feasible();
    test_socp_feasible_sparse();
    test_socp_infeasible();
    return testutil::report("test_basic_socp");
}
