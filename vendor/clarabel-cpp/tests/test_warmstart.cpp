// Tests for warm starting via the smoothing operator (arXiv:2512.00693)
#include "test_common.hpp"
#include "clarabel/solver/warm_start.hpp"

using namespace clarabel;

// reference problem: example_qp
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

// reference SOCP: example_socp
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

//---- smoothing operator FOC residual tests ----

static void test_smoothing_nn_foc() {
    // FOC: s - c + μ∇f(s) = 0 with ∇f(s)_i = -1/s_i
    std::vector<double> c = {0.3, -2.0, 5.0, 0.0, -1e-8};
    double mu = 1e-4;
    std::vector<double> s(5);
    warmstart::smoothing_nn(c, mu, s);
    for (size_t i = 0; i < c.size(); ++i) {
        CHECK(s[i] > 0.0);
        double foc = (s[i] - c[i]) - mu / s[i];
        CHECK(std::fabs(foc) < 1e-9);
    }
}

static void test_smoothing_soc_foc() {
    // FOC: s - c + μ/r · (s0, -s1) = 0 with r = s0^2 - ||s1||^2
    std::vector<std::vector<double>> cases = {
        {2.0, 0.5, -0.3}, {-1.0, 0.2, 0.2}, {0.0, 0.5, -0.5}, {3.0, 0.0, 0.0}, {0.5, 4.0, 0.1}};
    double mu = 1e-3;
    for (const auto &c : cases) {
        std::vector<double> s(3);
        warmstart::smoothing_soc(c, mu, s);
        double r = s[0] * s[0] - s[1] * s[1] - s[2] * s[2];
        CHECK(r > 0.0);
        double foc0 = (s[0] - c[0]) - mu * s[0] / r;
        double foc1 = (s[1] - c[1]) + mu * s[1] / r;
        double foc2 = (s[2] - c[2]) + mu * s[2] / r;
        CHECK(std::fabs(foc0) < 1e-9);
        CHECK(std::fabs(foc1) < 1e-9);
        CHECK(std::fabs(foc2) < 1e-9);
    }
}

static void test_smoothing_psd_foc() {
    // FOC in matrix form: S - C - μS⁻¹ = 0
    size_t n = 3;
    // symmetric C with packed upper triangle (svec: diag, sqrt2*offdiag)
    DenseMatrix Cmat{{2.0, 0.5, -0.3}, {0.5, 3.0, 0.2}, {-0.3, 0.2, 1.0}};
    std::vector<double> c(triangular_number(n));
    mat_to_svec(c, symmetric(Cmat, MatrixTriangle::Triu));
    double mu = 1e-2;

    std::vector<double> s(c.size());
    DenseMatrix workmat, workQ;
    EigEngine eig(0);
    warmstart::smoothing_psd(c, mu, s, workmat, workQ, eig);

    DenseMatrix Smat = DenseMatrix::zeros(n, n);
    svec_to_mat(Smat, std::span<const FloatT>(s));

    // verify S - C - μS⁻¹ ≈ 0 by multiplying through by S:
    // S(S - C - μS⁻¹) = S² - SC - μI ≈ 0
    double maxerr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double s2 = 0.0, sc = 0.0;
            for (size_t k = 0; k < n; ++k) {
                s2 += Smat(i, k) * Smat(k, j);
                sc += Smat(i, k) * Cmat(k, j);
            }
            double foc = s2 - sc - (i == j ? mu : 0.0);
            maxerr = std::max(maxerr, std::fabs(foc));
        }
    }
    CHECK(maxerr < 1e-9);

    // eigenvalues of S must be positive
    EigEngine eig2(n);
    eig2.eigvals(Smat);
    CHECK(eig2.lambda[0] > 0.0);
}

//---- cold vs warm start iteration comparison ----

static DefaultSettings quiet_settings() {
    DefaultSettings s;
    s.verbose = false;
    s.presolve_enable = true;
    return s;
}

static void test_warmstart_qp_sequence() {
    auto [P, q, A, b, cones] = qp_data();

    // initial solve
    DefaultSolver solver0(P, q, A, b, cones, quiet_settings());
    solver0.solve();
    CHECK(solver0.solution.status == SolverStatus::Solved);

    uint32_t cold_total = 0, warm_total = 0;
    auto b_cur = b;
    std::vector<double> xw = solver0.solution.x, sw = solver0.solution.s,
                        zw = solver0.solution.z;

    for (int k = 1; k <= 5; ++k) {
        // small perturbation of the rhs
        b_cur[1] += 0.05;
        b_cur[2] += 0.03;

        // cold start
        DefaultSolver sc(P, q, A, b_cur, cones, quiet_settings());
        sc.solve();
        cold_total += sc.solution.iterations;

        // warm start from previous solution
        DefaultSolver sw2(P, q, A, b_cur, cones, quiet_settings());
        sw2.warm_start(xw, sw, zw);
        sw2.solve();
        warm_total += sw2.solution.iterations;

        // solutions must agree
        CHECK(sw2.solution.status == SolverStatus::Solved);
        CHECK(std::fabs(sw2.solution.obj_val - sc.solution.obj_val) < 1e-6);
        CHECK(vecmath::dist(sw2.solution.x, sc.solution.x) < 1e-5);

        xw = sw2.solution.x;
        sw = sw2.solution.s;
        zw = sw2.solution.z;
    }

    std::printf("QP sequence: cold %u iters, warm %u iters (ratio %.2f)\n", cold_total,
                warm_total, (double)warm_total / std::max(1u, cold_total));
    // warm start should not need more iterations than cold start
    CHECK(warm_total <= cold_total);
}

static void test_warmstart_socp_sequence() {
    auto [P, q, A, b0, cones] = socp_data();

    DefaultSolver solver0(P, q, A, b0, cones, quiet_settings());
    solver0.solve();
    CHECK(solver0.solution.status == SolverStatus::Solved);

    uint32_t cold_total = 0, warm_total = 0;
    auto b_cur = b0;
    std::vector<double> xw = solver0.solution.x, sw = solver0.solution.s,
                        zw = solver0.solution.z;

    for (int k = 1; k <= 5; ++k) {
        b_cur[0] += 0.05;

        DefaultSolver sc(P, q, A, b_cur, cones, quiet_settings());
        sc.solve();
        cold_total += sc.solution.iterations;

        DefaultSolver sw2(P, q, A, b_cur, cones, quiet_settings());
        sw2.warm_start(xw, sw, zw);
        sw2.solve();
        warm_total += sw2.solution.iterations;

        CHECK(sw2.solution.status == SolverStatus::Solved);
        CHECK(std::fabs(sw2.solution.obj_val - sc.solution.obj_val) < 1e-6);

        xw = sw2.solution.x;
        sw = sw2.solution.s;
        zw = sw2.solution.z;
    }

    std::printf("SOCP sequence: cold %u iters, warm %u iters (ratio %.2f)\n", cold_total,
                warm_total, (double)warm_total / std::max(1u, cold_total));
    CHECK(warm_total <= cold_total);
}

static void test_warmstart_complementarity() {
    // (s0, z0) should lie on the central path with <s0, z0> = ν μ0/λ
    auto [P, q, A, b0, cones] = socp_data();
    DefaultSolver solver0(P, q, A, b0, cones, quiet_settings());
    solver0.solve();

    double mu0 = 1e-3, lambda = 1.0;
    std::vector<double> s0(3), z0(3);
    CompositeCone cc(cones);
    warmstart::apply(cc, solver0.solution.s, solver0.solution.z, mu0, lambda, s0, z0);

    double sz = vecmath::dot(s0, z0);
    CHECK(std::fabs(sz - 1.0 * mu0 / lambda) < 1e-9); // ν = 1 for a single SOC
}

int main() {
    test_smoothing_nn_foc();
    test_smoothing_soc_foc();
    test_smoothing_psd_foc();
    test_warmstart_complementarity();
    test_warmstart_qp_sequence();
    test_warmstart_socp_sequence();
    return testutil::report("test_warmstart");
}
