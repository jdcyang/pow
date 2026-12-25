// Port of Clarabel.rs tests/presolve.rs
#include "test_common.hpp"

using namespace clarabel;

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
presolve_test_data() {
    size_t n = 3;
    CscMatrix P = CscMatrix::identity(n);
    CscMatrix A2 = CscMatrix::identity(n);
    A2.negate();
    CscMatrix A = CscMatrix::vcat(P, A2);
    A.scale(2.);

    std::vector<double> c = {3., -2., 1.};
    std::vector<double> b(2 * n, 1.);

    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(3),
                                         SupportedConeT::NonnegativeConeT(3)};

    return {P, c, A, b, cones};
}

static void test_presolve_single_unbounded() {
    auto [P, c, A, b, cones] = presolve_test_data();

    b[3] = 1e30;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(solver.variables.z.size() == 5);
    CHECK(solver.solution.z[3] == 0.);
    CHECK(solver.solution.s[3] == get_infinity());
}

static void test_presolve_single_unbounded_2() {
    // tests against https://github.com/oxfordcontrol/Clarabel.rs/issues/127
    auto [P, c, A, b, cones0] = presolve_test_data();

    auto b2 = b;
    b2[4] = 1e30;

    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(2),
                                         SupportedConeT::NonnegativeConeT(4)};

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b2, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(solver.variables.z.size() == 5);
}

static void test_presolve_completely_redundant_cone() {
    auto [P, c, A, b, cones] = presolve_test_data();

    b[0] = 1e30;
    b[1] = 1e30;
    b[2] = 1e30;

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(solver.variables.z.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(solver.solution.z[i] == 0.);
    }
    double inf = get_infinity();
    for (size_t i = 0; i < 3; ++i) {
        CHECK(solver.solution.s[i] == inf);
    }
    std::vector<double> refsol = {-0.5, 2., -0.5};
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);
}

static void test_presolve_every_constraint_redundant() {
    auto [P, c, A, b, cones] = presolve_test_data();

    for (auto &v : b) {
        v = 1e30;
    }

    DefaultSettings settings;
    DefaultSolver solver(P, c, A, b, cones, settings);
    solver.solve();

    CHECK(solver.solution.status == SolverStatus::Solved);
    CHECK(solver.variables.z.size() == 0);
    std::vector<double> refsol = {-3., 2., -1.};
    CHECK(testutil::vec_dist(solver.solution.x, refsol) <= 1e-6);
}

static void test_presolve_settable_bound() {
    default_infinity();
    double default_bound = get_infinity();
    set_infinity(1e21);
    CHECK(get_infinity() == 1e21);
    default_infinity();
    CHECK(get_infinity() == default_bound);
}

int main() {
    test_presolve_single_unbounded();
    test_presolve_single_unbounded_2();
    test_presolve_completely_redundant_cone();
    test_presolve_every_constraint_redundant();
    test_presolve_settable_bound();
    return testutil::report("test_presolve");
}
