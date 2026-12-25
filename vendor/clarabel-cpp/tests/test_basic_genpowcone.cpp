// Port of Clarabel.rs tests/basic_genpowcone.rs
#include "test_common.hpp"

using namespace clarabel;

static void test_genpowcone() {
    // solve the following power cone problem
    // max  x1^0.6 y^0.4 + x2^0.1
    // s.t. x1, y, x2 >= 0
    //      x1 + 2y + 3x2 == 3
    size_t n = 6;
    CscMatrix P = CscMatrix::zeros(n, n);
    std::vector<double> c = {0., 0., -1., 0., 0., -1.};

    // (x1, y, z1) in K_genpow([0.6,0.4], 1)
    // (x2, y2, z2) in K_genpow([0.1,0.9], 1)
    CscMatrix A1 = CscMatrix::identity(n);
    A1.negate();
    std::vector<double> b1(n, 0.);

    CscMatrix A2{{1., 2., 0., 3., 0., 0.}, {0., 0., 0., 0., 1., 0.}};
    std::vector<double> b2 = {3., 1.};

    CscMatrix A = CscMatrix::vcat(A1, A2);
    std::vector<double> b = b1;
    b.insert(b.end(), b2.begin(), b2.end());

    std::vector<SupportedConeT> cones = {
        SupportedConeT::GenPowerConeT({0.6, 0.4}, 1),
        SupportedConeT::GenPowerConeT({0.1, 0.9}, 1),
        SupportedConeT::ZeroConeT(2)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);

    double refobj = -1.8458;
    CHECK(std::fabs(solver.info.cost_primal - refobj) <= 1e-3);
}

int main() {
    test_genpowcone();
    return testutil::report("test_basic_genpowcone");
}
