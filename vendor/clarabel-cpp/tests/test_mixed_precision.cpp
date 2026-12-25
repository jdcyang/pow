// Tests for the mixed-precision KKT backend (float32 factor + double IR)
#include "test_common.hpp"

using namespace clarabel;

static DefaultSettings quiet() {
    DefaultSettings s;
    s.verbose = false;
    return s;
}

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

static std::tuple<CscMatrix, std::vector<double>, CscMatrix, std::vector<double>,
                  std::vector<SupportedConeT>>
socp_data() {
    CscMatrix P{{0., 0.}, {0., 2.}};
    std::vector<double> q = {0., 0.};
    CscMatrix A{{0., 0.}, {-2., 0.}, {0., -1.}};
    std::vector<double> b = {1., -2., -2.};
    std::vector<SupportedConeT> cones = {SupportedConeT::SecondOrderConeT(3)};
    return {P, q, A, b, cones};
}

static void test_qp_mixed() {
    auto [P, q, A, b, cones] = qp_data();

    DefaultSettings s64 = quiet();
    DefaultSolver s64sv(P, q, A, b, cones, s64);
    s64sv.solve();
    CHECK(s64sv.solution.status == SolverStatus::Solved);

    DefaultSettings smix = quiet();
    smix.direct_solve_method = "qdldl_mixed";
    DefaultSolver smixsv(P, q, A, b, cones, smix);
    smixsv.solve();

    // float32 factor + double IR should still converge to full accuracy
    CHECK(smixsv.solution.status == SolverStatus::Solved);
    CHECK(std::fabs(smixsv.solution.obj_val - s64sv.solution.obj_val) < 1e-7);
    CHECK(vecmath::dist(smixsv.solution.x, s64sv.solution.x) < 1e-6);
    std::printf("QP mixed: double %u iters, mixed %u iters\n", s64sv.solution.iterations,
                smixsv.solution.iterations);
}

static void test_socp_mixed() {
    auto [P, q, A, b, cones] = socp_data();

    DefaultSolver s64sv(P, q, A, b, cones, quiet());
    s64sv.solve();
    CHECK(s64sv.solution.status == SolverStatus::Solved);

    DefaultSettings smix = quiet();
    smix.direct_solve_method = "qdldl_mixed";
    DefaultSolver smixsv(P, q, A, b, cones, smix);
    smixsv.solve();

    CHECK(smixsv.solution.status == SolverStatus::Solved);
    CHECK(std::fabs(smixsv.solution.obj_val - s64sv.solution.obj_val) < 1e-7);
    CHECK(vecmath::dist(smixsv.solution.x, s64sv.solution.x) < 1e-6);
    std::printf("SOCP mixed: double %u iters, mixed %u iters\n", s64sv.solution.iterations,
                smixsv.solution.iterations);
}

static void test_lp_box_mixed() {
    // larger LP: 200d box (example_box data)
    size_t n = 200;
    CscMatrix P = CscMatrix::identity(n);
    CscMatrix I2 = CscMatrix::identity(n);
    I2.negate();
    CscMatrix A = CscMatrix::vcat(CscMatrix::identity(n), I2);
    std::vector<double> q(n, 1.0);
    std::vector<double> b(2 * n, 1.0);
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(2 * n)};

    DefaultSolver s64sv(P, q, A, b, cones, quiet());
    s64sv.solve();
    CHECK(s64sv.solution.status == SolverStatus::Solved);

    DefaultSettings smix = quiet();
    smix.direct_solve_method = "qdldl_mixed";
    DefaultSolver smixsv(P, q, A, b, cones, smix);
    smixsv.solve();

    CHECK(smixsv.solution.status == SolverStatus::Solved);
    CHECK(std::fabs(smixsv.solution.obj_val - s64sv.solution.obj_val) < 1e-5);
    CHECK(vecmath::dist(smixsv.solution.x, s64sv.solution.x) < 1e-4);
}

int main() {
    test_qp_mixed();
    test_socp_mixed();
    test_lp_box_mixed();
    return testutil::report("test_mixed_precision");
}
