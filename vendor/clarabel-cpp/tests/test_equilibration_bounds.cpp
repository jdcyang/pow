// Port of Clarabel.rs tests/equilibration_bounds.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
equilibration_test_data() {
    // P = [4. 1; 1 2]
    CscMatrix P(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4., 1., 1., 2.});

    // A = [1. 1; 1 0; 0 1]; A = [-A; A]
    CscMatrix A0(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1., 1., 1., 1.});
    CscMatrix A1 = A0;
    A1.negate();
    CscMatrix A = CscMatrix::vcat(A1, A0);

    std::vector<double> c = {1., 1.};
    std::vector<double> b = {-1., 0., 0., 1., 0.7, 0.7};

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(3),
                                         SupportedConeT::NonnegativeConeT(3)};

    return {P, c, A, b, cones};
}

static void test_equilibrate_lower_bound() {
    auto [P, c, A, b, cones] = equilibration_test_data();
    DefaultSettings settings;

    auto P2 = P;
    P2.nzval[0] = 1e-15;

    DefaultSolver solver(P2, c, A, b, cones, settings);
    solver.solve();

    const auto &d = solver.data.equilibration.d;
    const auto &e = solver.data.equilibration.e;

    CHECK(vecmath::minimum(d) >= settings.equilibrate_min_scaling);
    CHECK(vecmath::minimum(e) >= settings.equilibrate_min_scaling);
    CHECK(vecmath::maximum(d) <= settings.equilibrate_max_scaling);
    CHECK(vecmath::maximum(e) <= settings.equilibrate_max_scaling);
}

static void test_equilibrate_upper_bound() {
    auto [P, c, A, b, cones] = equilibration_test_data();

    auto A2 = A;
    A2.nzval[0] = 1e+15;

    DefaultSettings settings;
    settings.max_iter = 10;

    DefaultSolver solver(P, c, A2, b, cones, settings);

    const auto &d = solver.data.equilibration.d;
    const auto &e = solver.data.equilibration.e;

    CHECK(vecmath::minimum(d) >= settings.equilibrate_min_scaling);
    CHECK(vecmath::minimum(e) >= settings.equilibrate_min_scaling);
    CHECK(vecmath::maximum(d) <= settings.equilibrate_max_scaling);
    CHECK(vecmath::maximum(e) <= settings.equilibrate_max_scaling);

    // forces poorly converging test
    solver.solve();
    CHECK(solver.solution.status == SolverStatus::MaxIterations);
}

static void test_equilibrate_zero_rows() {
    auto [P, c, A, b, cones] = equilibration_test_data();
    DefaultSettings settings;

    auto A2 = A;
    vecmath::set(A2.nzval, 0.0);

    DefaultSolver solver(P, c, A2, b, cones, settings);
    solver.solve();

    const auto &e = solver.data.equilibration.e;
    for (double v : e) {
        CHECK(v == 1.0);
    }
}

int main() {
    test_equilibrate_lower_bound();
    test_equilibrate_upper_bound();
    test_equilibrate_zero_rows();
    return testutil::report("test_equilibration_bounds");
}
