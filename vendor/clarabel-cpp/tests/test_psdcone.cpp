// Sanity tests for the PSD triangle cone port
// (include/clarabel/solver/cones/psdtrianglecone.hpp).
// The Rust source psdtrianglecone.rs has no #[cfg(test)] tests,
// so these are behavioral sanity checks on a small (n=2, dim=3) cone.
#include "clarabel/solver/cones/psdtrianglecone.hpp"
#include "clarabel/solver/cones/supportedcone.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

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

static const double SQRT2 = 1.41421356237309504880;

// unpack a packed-triu vector into a dense symmetric matrix
static DenseMatrix unpack_triu(std::span<const FloatT> packed, size_t n) {
    DenseMatrix H = DenseMatrix::zeros(n, n);
    size_t k = 0;
    for (size_t col = 0; col < n; ++col) {
        for (size_t row = 0; row <= col; ++row) {
            H(row, col) = packed[k];
            H(col, row) = packed[k];
            ++k;
        }
    }
    return H;
}

static void test_factory() {
    ConePtr cone = make_cone(SupportedConeT::PSDTriangleConeT(2));
    CHECK(cone->tag() == SupportedConeTag::PSDTriangleCone);
    CHECK(cone->degree() == 2);
    CHECK(cone->numel() == 3);
    CHECK(cone->is_symmetric());
    CHECK(!cone->is_sparse_expandable());
    CHECK(cone->allows_primal_dual_scaling());
    CHECK(!cone->Hs_is_diagonal());
}

static void test_svec_round_trip() {
    std::vector<double> x = {4.0, SQRT2, 3.0};
    DenseMatrix M = DenseMatrix::zeros(2, 2);
    svec_to_mat(M, std::span<const double>(x));
    CHECK(M(0, 0) == 4.0);
    CHECK(std::fabs(M(0, 1) - 1.0) < 1e-15);
    CHECK(std::fabs(M(1, 0) - 1.0) < 1e-15);
    CHECK(M(1, 1) == 3.0);

    std::vector<double> y(3, 0.0);
    mat_to_svec(std::span<double>(y), M);
    CHECK(vecmath::norm_inf_diff(y, x) < 1e-14);
}

static void test_update_scaling_and_scaling_point() {
    PSDTriangleCone cone(2);

    // S = [[4, 1], [1, 3]],  Z = [[2, 0.25], [0.25, 1]]  (both interior)
    std::vector<double> s = {4.0, SQRT2, 3.0};
    std::vector<double> z = {2.0, 0.25 * SQRT2, 1.0};

    CHECK(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

    // The scaling point must satisfy  W z = W^{-T} s = svec(diag(λ)).
    const std::vector<double> &lambda = cone.data.lambda;
    std::vector<double> wz(3, 0.0), ws(3, 0.0);
    cone.mul_W(MatrixShape::N, std::span<double>(wz), std::span<const double>(z), 1.0, 0.0);
    cone.mul_Winv(MatrixShape::T, std::span<double>(ws), std::span<const double>(s), 1.0, 0.0);

    std::vector<double> expect = {lambda[0], 0.0, lambda[1]};
    CHECK(vecmath::norm_inf_diff(wz, expect) < 1e-12);
    CHECK(vecmath::norm_inf_diff(ws, expect) < 1e-12);

    // λ should be positive for interior (s, z)
    CHECK(lambda[0] > 0.0);
    CHECK(lambda[1] > 0.0);
}

static void test_Hs_consistency() {
    PSDTriangleCone cone(2);

    std::vector<double> s = {4.0, SQRT2, 3.0};
    std::vector<double> z = {2.0, 0.25 * SQRT2, 1.0};
    CHECK(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

    // packed upper triangle of the 3x3 Hs matrix
    std::vector<double> packed(6, 0.0);
    cone.get_Hs(std::span<double>(packed));
    DenseMatrix Hs = unpack_triu(packed, 3);

    std::vector<double> x = {1.0, -2.0, 0.5};
    std::vector<double> y(3, 0.0), work(3, 0.0);
    cone.mul_Hs(std::span<double>(y), std::span<const double>(x), std::span<double>(work));

    std::vector<double> yref(3, 0.0);
    gemv(Hs, std::span<const double>(x), std::span<double>(yref), 1.0, 0.0);

    CHECK(vecmath::norm_inf_diff(y, yref) < 1e-12);

    // Hs should be positive definite: x'Hs x > 0 for nonzero x
    double qf = vecmath::dot(std::span<const double>(x), std::span<const double>(yref));
    CHECK(qf > 0.0);
}

static void test_barrier() {
    PSDTriangleCone cone(2);

    std::vector<double> s = {4.0, SQRT2, 3.0};
    std::vector<double> z = {2.0, 0.25 * SQRT2, 1.0};
    std::vector<double> d(3, 0.0);

    double barrier = cone.compute_barrier(z, s, d, d, 0.5);
    CHECK(std::isfinite(barrier));

    // expected: -(logdet(Z) + logdet(S)) for zero step
    // logdet(S) = log(4*3 - 1) = log(11); logdet(Z) = log(2*1 - 0.0625)
    double expect = -(std::log(11.0) + std::log(1.9375));
    CHECK(std::fabs(barrier - expect) < 1e-10);

    // a step that leaves the cone: Rust logdet_barrier returns +inf on
    // Cholesky failure and compute_barrier subtracts it, so the cone
    // barrier becomes -inf (matching Rust behavior exactly)
    std::vector<double> dz = {-4.0, 0.0, 0.0};
    double inf_barrier = cone.compute_barrier(z, s, dz, d, 1.0);
    CHECK(inf_barrier == -std::numeric_limits<double>::infinity());
}

static void test_step_length() {
    PSDTriangleCone cone(2);

    std::vector<double> s = {4.0, SQRT2, 3.0};
    std::vector<double> z = {2.0, 0.25 * SQRT2, 1.0};
    CHECK(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

    DefaultSettings settings;

    // zero direction: full step allowed
    std::vector<double> d0(3, 0.0);
    auto [az0, as0] = cone.step_length(d0, d0, z, s, settings, 0.99);
    CHECK(az0 == 0.99);
    CHECK(as0 == 0.99);

    // a violating direction: bounded step in (0, alpha_max)
    std::vector<double> dz = {-4.0, 0.0, 0.0};
    auto [az1, as1] = cone.step_length(dz, d0, z, s, settings, 0.99);
    CHECK(az1 > 0.0);
    CHECK(az1 < 0.99);
    CHECK(as1 == 0.99);
}

static void test_margins() {
    PSDTriangleCone cone(2);
    // Z = diag(2, -0.5) in svec form
    std::vector<double> z = {2.0, 0.0, -0.5};
    auto [alpha, beta] = cone.margins(std::span<double>(z), PrimalOrDualCone::PrimalCone);
    CHECK(std::fabs(alpha - (-0.5)) < 1e-14);
    CHECK(std::fabs(beta - 2.0) < 1e-14);

    // interior point: alpha >= 0
    std::vector<double> z2 = {2.0, 0.0, 1.0};
    auto [alpha2, beta2] = cone.margins(std::span<double>(z2), PrimalOrDualCone::PrimalCone);
    CHECK(std::fabs(alpha2 - 1.0) < 1e-14);
    CHECK(std::fabs(beta2 - 3.0) < 1e-14);
}

static void test_circ_and_affine_ds() {
    PSDTriangleCone cone(2);

    std::vector<double> s = {4.0, SQRT2, 3.0};
    std::vector<double> z = {2.0, 0.25 * SQRT2, 1.0};
    CHECK(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

    // e ∘ e = e for the unit element e = svec(I) = [1, 0, 1]
    std::vector<double> e = {1.0, 0.0, 1.0};
    std::vector<double> out(3, 0.0);
    cone.circ_op(std::span<double>(out), std::span<const double>(e), std::span<const double>(e));
    CHECK(vecmath::norm_inf_diff(out, e) < 1e-14);

    // affine_ds is svec(diag(λ.^2))
    std::vector<double> ds(3, 0.0);
    cone.affine_ds(std::span<double>(ds), std::span<const double>(s));
    const std::vector<double> &lambda = cone.data.lambda;
    std::vector<double> expect = {lambda[0] * lambda[0], 0.0, lambda[1] * lambda[1]};
    CHECK(vecmath::norm_inf_diff(ds, expect) == 0.0);

    // λ \ svec(diag(λ)) = e
    std::vector<double> in = {lambda[0], 0.0, lambda[1]};
    std::vector<double> back(3, 0.0);
    cone.lambda_inv_circ_op(std::span<double>(back), std::span<const double>(in));
    CHECK(vecmath::norm_inf_diff(back, e) < 1e-12);
}

static void test_scaling_failure_on_boundary() {
    PSDTriangleCone cone(2);
    // rank-deficient s (on the boundary): cholesky must fail
    std::vector<double> s = {1.0, 0.0, 0.0};
    std::vector<double> z = {2.0, 0.0, 1.0};
    CHECK(!cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));
}

static void test_identity_scaling() {
    PSDTriangleCone cone(2);
    cone.set_identity_scaling();
    // with R = Rinv = I, W x = x
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y(3, 0.0);
    cone.mul_W(MatrixShape::N, std::span<double>(y), std::span<const double>(x), 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(y, x) < 1e-14);
    std::vector<double> y2(3, 0.0);
    cone.mul_Winv(MatrixShape::T, std::span<double>(y2), std::span<const double>(x), 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(y2, x) < 1e-14);
}

// n=4 exercises the general (non-fixed) Cholesky/SVD/eigen paths
static void test_general_path_n4() {
    const size_t n = 4;
    const size_t dim = triangular_number(n);
    PSDTriangleCone cone(n);

    // S = M M', Z = N N' with M, N lower triangular, positive diagonals
    DenseMatrix M{{2.0, 0.0, 0.0, 0.0}, {1.0, 3.0, 0.0, 0.0}, {0.5, -1.0, 2.0, 0.0}, {1.0, 0.5, 1.0, 1.5}};
    DenseMatrix N{{1.5, 0.0, 0.0, 0.0}, {-0.5, 2.0, 0.0, 0.0}, {0.25, 1.0, 1.0, 0.0}, {0.0, -0.5, 0.5, 2.0}};
    DenseMatrix Sm = DenseMatrix::zeros(n, n);
    DenseMatrix Zm = DenseMatrix::zeros(n, n);
    mul(Sm, M, adjoint(M), 1.0, 0.0);
    mul(Zm, N, adjoint(N), 1.0, 0.0);

    std::vector<double> s(dim, 0.0), z(dim, 0.0);
    mat_to_svec(std::span<double>(s), Sm);
    mat_to_svec(std::span<double>(z), Zm);

    CHECK(cone.update_scaling(s, z, 1.0, ScalingStrategy::PrimalDual));

    // scaling point: W z = W^{-T} s = svec(diag(λ))
    const std::vector<double> &lambda = cone.data.lambda;
    std::vector<double> expect(dim, 0.0);
    for (size_t k = 0; k < n; ++k) {
        expect[triangular_index(k)] = lambda[k];
    }
    std::vector<double> wz(dim, 0.0), ws(dim, 0.0);
    cone.mul_W(MatrixShape::N, std::span<double>(wz), std::span<const double>(z), 1.0, 0.0);
    cone.mul_Winv(MatrixShape::T, std::span<double>(ws), std::span<const double>(s), 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(wz, expect) < 1e-10);
    CHECK(vecmath::norm_inf_diff(ws, expect) < 1e-10);

    // get_Hs / mul_Hs consistency
    std::vector<double> packed(triangular_number(dim), 0.0);
    cone.get_Hs(std::span<double>(packed));
    DenseMatrix Hs = unpack_triu(packed, dim);

    std::vector<double> x(dim, 0.0);
    for (size_t i = 0; i < dim; ++i) {
        x[i] = 0.3 * static_cast<double>(i) - 1.0;
    }
    std::vector<double> y(dim, 0.0), work(dim, 0.0), yref(dim, 0.0);
    cone.mul_Hs(std::span<double>(y), std::span<const double>(x), std::span<double>(work));
    gemv(Hs, std::span<const double>(x), std::span<double>(yref), 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(y, yref) < 1e-10);
}


int main() {
    test_factory();
    test_svec_round_trip();
    test_update_scaling_and_scaling_point();
    test_Hs_consistency();
    test_barrier();
    test_step_length();
    test_margins();
    test_circ_and_affine_ds();
    test_scaling_failure_on_boundary();
    test_identity_scaling();
    test_general_path_n4();

    if (failures == 0) {
        std::printf("test_psdcone: OK\n");
        return 0;
    }
    std::printf("test_psdcone: %d FAILURES\n", failures);
    return 1;
}
