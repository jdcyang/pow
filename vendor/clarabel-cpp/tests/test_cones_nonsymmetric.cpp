// Tests for the nonsymmetric cones (ports of the Rust internal unit test
// for the Wright-Omega function, plus sanity tests for the ExponentialCone,
// PowerCone and GenPowerCone).
#include "clarabel/solver/cones/expcone.hpp"
#include "clarabel/solver/cones/genpowcone.hpp"
#include "clarabel/solver/cones/powcone.hpp"
#include "clarabel/solver/cones/supportedcone.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace clarabel;

static int failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

static bool near(FloatT a, FloatT b, FloatT tol = 1e-10) {
    return std::fabs(a - b) <= tol * std::max({1.0, std::fabs(a), std::fabs(b)});
}

//-----------------------------------------------
// port of #[test] test_wright_omega from expcone.rs
static void test_wright_omega() {
    // y = ω(z) should solve y + ln(y) = z.
    const FloatT pts[] = {1e-7, 1e-5, 1e-3, 1e-1, 1e1, 1e3, 1e5, 1e7, 1e9};

    for (FloatT z : pts) {
        FloatT y = expcone_internal::wright_omega(z);
        FloatT zsolved = y + std::log(y);
        FloatT err = std::fabs(z - zsolved);
        CHECK(err / z < 1e-9);
    }
}

//-----------------------------------------------
// (a) update_scaling -> get_Hs consistency: mul_Hs(x) must equal the
// matrix-vector product with the 3x3 matrix reconstructed from get_Hs.
static void test_3d_cone_Hs_consistency(Cone &cone, std::span<FloatT> s, std::span<FloatT> z) {
    cone.unit_initialization(z, s);

    std::array<FloatT, 3> x = {0.7, -1.2, 2.3};
    std::array<FloatT, 3> y_ref{}, y_mul{}, work{};

    for (ScalingStrategy strategy : {ScalingStrategy::PrimalDual, ScalingStrategy::Dual}) {
        CHECK(cone.update_scaling(s, z, 1.3, strategy));

        std::array<FloatT, 6> hs{};
        cone.get_Hs(hs);

        // reconstruct the symmetric 3x3 (packed triu: [00, 01, 11, 02, 12, 22])
        y_ref[0] = hs[0] * x[0] + hs[1] * x[1] + hs[3] * x[2];
        y_ref[1] = hs[1] * x[0] + hs[2] * x[1] + hs[4] * x[2];
        y_ref[2] = hs[3] * x[0] + hs[4] * x[1] + hs[5] * x[2];

        cone.mul_Hs(y_mul, x, work);

        for (size_t i = 0; i < 3; ++i) {
            CHECK(near(y_mul[i], y_ref[i]));
        }
    }
}

//-----------------------------------------------
static void test_expcone() {
    ExponentialCone cone;
    CHECK(cone.degree() == 3);
    CHECK(cone.numel() == 3);
    CHECK(!cone.is_symmetric());
    CHECK(cone.allows_primal_dual_scaling());
    CHECK(!cone.Hs_is_diagonal());
    CHECK(cone.tag() == SupportedConeTag::ExponentialCone);

    std::array<FloatT, 3> s{}, z{};
    test_3d_cone_Hs_consistency(cone, s, z);

    // (b) barrier finite at the interior (unit initialization) point
    std::array<FloatT, 3> zero{};
    FloatT b = cone.compute_barrier(z, s, zero, zero, 0.5);
    CHECK(std::isfinite(b));

    // barrier is +inf outside: dual-infeasible z (z3 entry sign ok, res < 0)
    std::array<FloatT, 3> zbad = {-1.0, -5.0, 1.0};
    b = cone.compute_barrier(zbad, s, zero, zero, 0.5);
    CHECK(std::isinf(b) && b > 0.0);

    // barrier is +inf outside: primal s with s2 = 0
    std::array<FloatT, 3> sbad = {0.0, 1.0, 1.0};
    b = cone.compute_barrier(z, sbad, zero, zero, 0.5);
    CHECK(std::isinf(b) && b > 0.0);

    // (c) step_length against hand-computed values.
    // s = z = (-1,1,1), ds = dz = (0,0,-1):
    //   primal feasible iff log(1-α) + 1 > 0  =>  α < 1 - e^-1 ≈ 0.6321
    //     backtrack 1.0, 0.8, 0.64 (fail), 0.512 (ok)  => αs = 0.8^3
    //   dual feasible iff 2 + log(1-α) > 0    =>  α < 1 - e^-2 ≈ 0.8647
    //     backtrack 1.0 (fail), 0.8 (ok)               => αz = 0.8
    DefaultSettings settings;
    std::array<FloatT, 3> sp = {-1.0, 1.0, 1.0};
    std::array<FloatT, 3> dz = {0.0, 0.0, -1.0};
    std::array<FloatT, 3> ds = {0.0, 0.0, -1.0};
    auto [alpha_z, alpha_s] = cone.step_length(dz, ds, sp, sp, settings, 1.0);
    CHECK(near(alpha_z, 0.8, 1e-12));
    CHECK(near(alpha_s, 0.8 * 0.8 * 0.8, 1e-12));
}

//-----------------------------------------------
static void test_powcone() {
    constexpr FloatT alpha = 0.5;
    PowerCone cone(alpha);
    CHECK(cone.degree() == 3);
    CHECK(cone.numel() == 3);
    CHECK(!cone.is_symmetric());
    CHECK(cone.allows_primal_dual_scaling());
    CHECK(cone.tag() == SupportedConeTag::PowerCone);

    std::array<FloatT, 3> s{}, z{};
    test_3d_cone_Hs_consistency(cone, s, z);

    // (b) barrier finite at the interior (unit initialization) point
    std::array<FloatT, 3> zero{};
    FloatT b = cone.compute_barrier(z, s, zero, zero, 0.5);
    CHECK(std::isfinite(b));

    // barrier is +inf outside: dual-infeasible z = (1,1,5):
    // (1/α)^(2α) * (1/(1-α))^(2-2α) - 25 = 4 - 25 < 0
    std::array<FloatT, 3> zbad = {1.0, 1.0, 5.0};
    b = cone.compute_barrier(zbad, s, zero, zero, 0.5);
    CHECK(std::isinf(b) && b > 0.0);

    // barrier is +inf outside: primal s with s1 = 0, s3 = 0
    std::array<FloatT, 3> sbad = {0.0, 1.0, 0.0};
    b = cone.compute_barrier(z, sbad, zero, zero, 0.5);
    CHECK(std::isinf(b) && b > 0.0);

    // (c) step_length against hand-computed values.
    // s = z = (1,1,0) (interior: res_primal = 1, res_dual = 4),
    // ds = dz = (0,0,-2):
    //   primal feasible iff 1 - 4α² > 0 => α < 0.5
    //     backtrack 1.0, 0.8, 0.64, 0.512 (fail), 0.4096 (ok) => αs = 0.8^4
    //   dual feasible iff 4 - 4α² > 0   => α < 1.0
    //     backtrack 1.0 (fail: res = 0), 0.8 (ok)             => αz = 0.8
    DefaultSettings settings;
    std::array<FloatT, 3> sp = {1.0, 1.0, 0.0};
    std::array<FloatT, 3> dz = {0.0, 0.0, -2.0};
    std::array<FloatT, 3> ds = {0.0, 0.0, -2.0};
    auto [alpha_z, alpha_s] = cone.step_length(dz, ds, sp, sp, settings, 1.0);
    CHECK(near(alpha_z, 0.8, 1e-12));
    CHECK(near(alpha_s, 0.8 * 0.8 * 0.8 * 0.8, 1e-12));
}

//-----------------------------------------------
static void test_genpowcone() {
    std::vector<FloatT> alpha = {0.5, 0.5};
    size_t dim2 = 1;
    GenPowerCone cone(alpha, dim2);
    CHECK(cone.degree() == 3); // dim1 + 1
    CHECK(cone.numel() == 3);
    CHECK(!cone.is_symmetric());
    CHECK(cone.is_sparse_expandable());
    CHECK(!cone.allows_primal_dual_scaling());
    CHECK(cone.Hs_is_diagonal());
    CHECK(cone.tag() == SupportedConeTag::GenPowerCone);

    size_t dim = cone.numel();
    std::vector<FloatT> s(dim), z(dim);
    cone.unit_initialization(z, s);
    // s = z = (sqrt(1.5), sqrt(1.5), 0)
    CHECK(near(s[0], std::sqrt(1.5)));
    CHECK(near(s[1], std::sqrt(1.5)));
    CHECK(s[2] == 0.0);

    FloatT mu = 1.3;
    CHECK(cone.update_scaling(s, z, mu, ScalingStrategy::Dual));

    // (a) get_Hs returns the positive diagonal μ*[d1; d2] block
    std::vector<FloatT> hs(dim);
    cone.get_Hs(hs);
    for (FloatT v : hs) {
        CHECK(std::isfinite(v) && v > 0.0);
    }

    // (a) mul_Hs must be a symmetric linear operator:
    // e_j'(Hs e_i) == e_i'(Hs e_j), and Hs should be positive definite
    std::vector<FloatT> work(dim);
    std::vector<std::vector<FloatT>> cols(dim, std::vector<FloatT>(dim));
    for (size_t i = 0; i < dim; ++i) {
        std::vector<FloatT> ei(dim, 0.0);
        ei[i] = 1.0;
        cone.mul_Hs(cols[i], ei, work);
    }
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            CHECK(near(cols[i][j], cols[j][i], 1e-9));
        }
    }
    for (FloatT x0 : {0.3, -0.7, 1.1}) {
        std::vector<FloatT> x = {x0, -0.4 * x0, 0.9 * x0};
        std::vector<FloatT> y(dim);
        cone.mul_Hs(y, x, work);
        FloatT qf = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            qf += x[i] * y[i];
        }
        CHECK(qf > 0.0);
    }

    // (b) barrier finite at the interior (unit initialization) point
    std::vector<FloatT> zero(dim, 0.0);
    FloatT b = cone.compute_barrier(z, s, zero, zero, 0.5);
    CHECK(std::isfinite(b));

    // barrier is +inf outside: dual-infeasible z = (1,1,10):
    // (1/α1)^(2α1) * (1/α2)^(2α2) - 100 = 4 - 100 < 0
    std::vector<FloatT> zbad = {1.0, 1.0, 10.0};
    b = cone.compute_barrier(zbad, s, zero, zero, 0.5);
    CHECK(std::isinf(b) && b > 0.0);

    // barrier is +inf outside: primal s with s1 = 0
    std::vector<FloatT> sbad = {0.0, 1.0, 0.0};
    b = cone.compute_barrier(z, sbad, zero, zero, 0.5);
    CHECK(std::isinf(b) && b > 0.0);

    // (c) step_length against hand-computed values.
    // s = z = (1,1,0), ds = dz = (0,0,-2):
    //   primal feasible iff 1 - 4α² > 0 => αs = 0.8^4 (as for PowerCone)
    //   dual feasible iff 4 - 4α² > 0   => αz = 0.8
    DefaultSettings settings;
    std::vector<FloatT> sp = {1.0, 1.0, 0.0};
    std::vector<FloatT> dz = {0.0, 0.0, -2.0};
    std::vector<FloatT> ds = {0.0, 0.0, -2.0};
    auto [alpha_z, alpha_s] = cone.step_length(dz, ds, sp, sp, settings, 1.0);
    CHECK(near(alpha_z, 0.8, 1e-12));
    CHECK(near(alpha_s, 0.8 * 0.8 * 0.8 * 0.8, 1e-12));
}

//-----------------------------------------------
static void test_make_cone() {
    ConePtr c1 = make_cone(SupportedConeT::ExponentialConeT());
    CHECK(c1->numel() == 3);
    CHECK(c1->tag() == SupportedConeTag::ExponentialCone);

    ConePtr c2 = make_cone(SupportedConeT::PowerConeT(0.4));
    CHECK(c2->numel() == 3);
    CHECK(c2->tag() == SupportedConeTag::PowerCone);

    ConePtr c3 = make_cone(SupportedConeT::GenPowerConeT({0.25, 0.75}, 2));
    CHECK(c3->numel() == 4);
    CHECK(c3->degree() == 3);
    CHECK(c3->tag() == SupportedConeTag::GenPowerCone);
}

int main() {
    test_wright_omega();
    test_expcone();
    test_powcone();
    test_genpowcone();
    test_make_cone();

    if (failures == 0) {
        std::printf("test_cones_nonsymmetric: all tests passed\n");
        return 0;
    }
    std::printf("test_cones_nonsymmetric: %d failures\n", failures);
    return 1;
}
