// Port of unit tests from Clarabel.rs
//   src/solver/core/kktsolvers/direct/quasidef/kkt_assembly.rs (#[cfg(test)])
// plus integration tests of DirectLDLKKTSolver / DefaultKKTSystem based
// on the QP from Clarabel.rs tests/basic_qp.rs.
#include "clarabel/solver/core/kktsolvers/quasidef.hpp"

#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/cones/individual_cones.hpp"
#include "clarabel/solver/implementations/default/kktsystem.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <cmath>
#include <cstdio>


using namespace clarabel;

static int failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

//--------------------------------------------------------------
// test_kkt_assembly_upper_lower from kkt_assembly.rs

static CscMatrix test_P() {
    return CscMatrix({{1., 2., 4.}, //
                      {0., 3., 5.}, //
                      {0., 0., 6.}});
}

static CscMatrix test_A() {
    return CscMatrix({{7., 0., 8.},  //
                      {0., 9., 10.}, //
                      {1., 2., 3.},  //
                      {7., 0., 8.},  //
                      {0., 9., 10.}, //
                      {1., 2., 3.}});
}

// fill the sparse expansion terms for the sparse cones
static void fill_sparse_cone(CscMatrix &K, const KKTDataMaps &map) {
    for (const auto &sparsemap_var : map.sparse_maps) {
        const auto &sparsemap = std::get<SOCExpansionMap>(sparsemap_var);
        for (size_t i : sparsemap.v) {
            K.nzval[i] = 2.;
        }
        for (size_t i : sparsemap.u) {
            K.nzval[i] = 3.;
        }
        for (size_t i : sparsemap.D) {
            K.nzval[i] = 4.;
        }
    }
}

static void test_kkt_assembly_upper_lower() {
    CscMatrix P = test_P();
    CscMatrix A = test_A();

    CscMatrix Ku_true_nncone({{1., 2., 4., 7., 0., 1., 7., 0., 1.},   //
                              {0., 3., 5., 0., 9., 2., 0., 9., 2.},   //
                              {0., 0., 6., 8., 10., 3., 8., 10., 3.}, //
                              {0., 0., 0., -1., 0., 0., 0., 0., 0.},  //
                              {0., 0., 0., 0., -1., 0., 0., 0., 0.},  //
                              {0., 0., 0., 0., 0., -1., 0., 0., 0.},  //
                              {0., 0., 0., 0., 0., 0., -1., 0., 0.},  //
                              {0., 0., 0., 0., 0., 0., 0., -1., 0.},  //
                              {0., 0., 0., 0., 0., 0., 0., 0., -1.}});

    CscMatrix Kl_true_nncone({{1., 0., 0., 0., 0., 0., 0., 0., 0.},   //
                              {2., 3., 0., 0., 0., 0., 0., 0., 0.},   //
                              {4., 5., 6., 0., 0., 0., 0., 0., 0.},   //
                              {7., 0., 8., -1., 0., 0., 0., 0., 0.},  //
                              {0., 9., 10., 0., -1., 0., 0., 0., 0.}, //
                              {1., 2., 3., 0., 0., -1., 0., 0., 0.},  //
                              {7., 0., 8., 0., 0., 0., -1., 0., 0.},  //
                              {0., 9., 10., 0., 0., 0., 0., -1., 0.}, //
                              {1., 2., 3., 0., 0., 0., 0., 0., -1.}});

    // (as in the Rust test: a pair of ExponentialCones — numel 3,
    // dense Hs triangle, not sparse expandable)
    CscMatrix Ku_true_expcones({{1., 2., 4., 7., 0., 1., 7., 0., 1.},    //
                                {0., 3., 5., 0., 9., 2., 0., 9., 2.},    //
                                {0., 0., 6., 8., 10., 3., 8., 10., 3.},  //
                                {0., 0., 0., -1., -1., -1., 0., 0., 0.}, //
                                {0., 0., 0., 0., -1., -1., 0., 0., 0.},  //
                                {0., 0., 0., 0., 0., -1., 0., 0., 0.},   //
                                {0., 0., 0., 0., 0., 0., -1., -1., -1.}, //
                                {0., 0., 0., 0., 0., 0., 0., -1., -1.},  //
                                {0., 0., 0., 0., 0., 0., 0., 0., -1.}});

    CscMatrix Kl_true_expcones({{1., 0., 0., 0., 0., 0., 0., 0., 0.},    //
                                {2., 3., 0., 0., 0., 0., 0., 0., 0.},    //
                                {4., 5., 6., 0., 0., 0., 0., 0., 0.},    //
                                {7., 0., 8., -1., 0., 0., 0., 0., 0.},   //
                                {0., 9., 10., -1., -1., 0., 0., 0., 0.}, //
                                {1., 2., 3., -1., -1., -1., 0., 0., 0.}, //
                                {7., 0., 8., 0., 0., 0., -1., 0., 0.},   //
                                {0., 9., 10., 0., 0., 0., -1., -1., 0.}, //
                                {1., 2., 3., 0., 0., 0., -1., -1., -1.}});

    CscMatrix Ku_true_socone({{1., 2., 4., 7., 0., 1., 7., 0., 1., 0., 0.},   //
                              {0., 3., 5., 0., 9., 2., 0., 9., 2., 0., 0.},   //
                              {0., 0., 6., 8., 10., 3., 8., 10., 3., 0., 0.}, //
                              {0., 0., 0., -1., 0., 0., 0., 0., 0., 2., 3.},  //
                              {0., 0., 0., 0., -1., 0., 0., 0., 0., 2., 3.},  //
                              {0., 0., 0., 0., 0., -1., 0., 0., 0., 2., 3.},  //
                              {0., 0., 0., 0., 0., 0., -1., 0., 0., 2., 3.},  //
                              {0., 0., 0., 0., 0., 0., 0., -1., 0., 2., 3.},  //
                              {0., 0., 0., 0., 0., 0., 0., 0., -1., 2., 3.},  //
                              {0., 0., 0., 0., 0., 0., 0., 0., 0., 4., 0.},   //
                              {0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 4.}});

    CscMatrix Kl_true_socone({{1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.},   //
                              {2., 3., 0., 0., 0., 0., 0., 0., 0., 0., 0.},   //
                              {4., 5., 6., 0., 0., 0., 0., 0., 0., 0., 0.},   //
                              {7., 0., 8., -1., 0., 0., 0., 0., 0., 0., 0.},  //
                              {0., 9., 10., 0., -1., 0., 0., 0., 0., 0., 0.}, //
                              {1., 2., 3., 0., 0., -1., 0., 0., 0., 0., 0.},  //
                              {7., 0., 8., 0., 0., 0., -1., 0., 0., 0., 0.},  //
                              {0., 9., 10., 0., 0., 0., 0., -1., 0., 0., 0.}, //
                              {1., 2., 3., 0., 0., 0., 0., 0., -1., 0., 0.},  //
                              {0., 0., 0., 2., 2., 2., 2., 2., 2., 4., 0.},   //
                              {0., 0., 0., 3., 3., 3., 3., 3., 3., 0., 4.}});

    // diagonal lower right block tests
    // --------------------------------
    {
        CompositeCone cones({SupportedConeT::NonnegativeConeT(6)});

        auto [Ku, mapu] = assemble_kkt_matrix(P, A, cones, MatrixTriangle::Triu);
        for (size_t i : mapu.Hsblocks) {
            Ku.nzval[i] = -1.;
        }
        CHECK(Ku == Ku_true_nncone);

        auto [Kl, mapl] = assemble_kkt_matrix(P, A, cones, MatrixTriangle::Tril);
        for (size_t i : mapl.Hsblocks) {
            Kl.nzval[i] = -1.;
        }
        CHECK(Kl == Kl_true_nncone);
    }

    // dense blocks lower right block tests (pair of ExponentialCones,
    // as in the Rust test_kkt_assembly_upper_lower)
    // --------------------------------
    {
        CompositeCone cones({SupportedConeT::ExponentialConeT(),
                             SupportedConeT::ExponentialConeT()});

        auto [Ku, mapu] = assemble_kkt_matrix(P, A, cones, MatrixTriangle::Triu);
        for (size_t i : mapu.Hsblocks) {
            Ku.nzval[i] = -1.;
        }
        CHECK(Ku == Ku_true_expcones);

        auto [Kl, mapl] = assemble_kkt_matrix(P, A, cones, MatrixTriangle::Tril);
        for (size_t i : mapl.Hsblocks) {
            Kl.nzval[i] = -1.;
        }
        CHECK(Kl == Kl_true_expcones);
    }

    // sparsified-SOC lower right block tests
    // --------------------------------
    {
        CompositeCone cones({SupportedConeT::SecondOrderConeT(6)});

        auto [Ku, mapu] = assemble_kkt_matrix(P, A, cones, MatrixTriangle::Triu);
        fill_sparse_cone(Ku, mapu);
        for (size_t i : mapu.Hsblocks) {
            Ku.nzval[i] = -1.;
        }
        CHECK(Ku == Ku_true_socone);

        auto [Kl, mapl] = assemble_kkt_matrix(P, A, cones, MatrixTriangle::Tril);
        fill_sparse_cone(Kl, mapl);
        for (size_t i : mapl.Hsblocks) {
            Kl.nzval[i] = -1.;
        }
        CHECK(Kl == Kl_true_socone);
    }
}

//--------------------------------------------------------------
// QP data from Clarabel.rs tests/basic_qp.rs

struct BasicQP {
    CscMatrix P; // triu
    std::vector<FloatT> q;
    CscMatrix A;
    std::vector<FloatT> b;
    size_t n = 2;
    size_t m = 6;
};

static BasicQP basic_qp() {
    // P = [4. 1;1 2], upper triangle only
    CscMatrix P(2, 2, {0, 1, 3}, {0, 0, 1}, {4., 1., 2.});

    // A = [-A0; A0] with A0 = [1. 1;1 0; 0 1]
    CscMatrix A(6, 2, {0, 4, 8}, {0, 1, 3, 4, 0, 2, 3, 5},
                {-1., -1., 1., 1., -1., -1., 1., 1.});

    BasicQP out;
    out.P = std::move(P);
    out.q = {1., 1.};
    out.A = std::move(A);
    out.b = {-1., 0., 0., 1., 0.7, 0.7};
    return out;
}

// dense symmetric expansion of a triangular CscMatrix
static std::vector<std::vector<FloatT>> to_dense_sym(const CscMatrix &K, MatrixTriangle uplo) {
    size_t n = K.n;
    std::vector<std::vector<FloatT>> D(n, std::vector<FloatT>(n, 0.0));
    for (size_t col = 0; col < n; ++col) {
        for (size_t idx = K.colptr[col]; idx < K.colptr[col + 1]; ++idx) {
            size_t row = K.rowval[idx];
            D[row][col] = K.nzval[idx];
            if (row != col) {
                D[col][row] = K.nzval[idx];
            }
        }
    }
    (void)uplo;
    return D;
}

// dense gaussian elimination with partial pivoting (test only)
static std::vector<FloatT> dense_solve(std::vector<std::vector<FloatT>> M,
                                       std::vector<FloatT> rhs) {
    size_t n = rhs.size();
    for (size_t col = 0; col < n; ++col) {
        size_t piv = col;
        for (size_t r = col + 1; r < n; ++r) {
            if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) {
                piv = r;
            }
        }
        std::swap(M[piv], M[col]);
        std::swap(rhs[piv], rhs[col]);
        for (size_t r = col + 1; r < n; ++r) {
            FloatT f = M[r][col] / M[col][col];
            if (f == 0.0) {
                continue;
            }
            for (size_t c = col; c < n; ++c) {
                M[r][c] -= f * M[col][c];
            }
            rhs[r] -= f * rhs[col];
        }
    }
    std::vector<FloatT> x(n, 0.0);
    for (size_t i = n; i-- > 0;) {
        FloatT acc = rhs[i];
        for (size_t c = i + 1; c < n; ++c) {
            acc -= M[i][c] * x[c];
        }
        x[i] = acc / M[i][i];
    }
    return x;
}

//--------------------------------------------------------------
// integration test: DirectLDLKKTSolver assemble+factor+solve on the
// basic QP, verifying the KKT residual to ~1e-10

static void test_directldl_solve_qp() {
    BasicQP qp = basic_qp();

    DefaultSettings settings;
    // disable static regularization so we can check the residual of
    // the *unshifted* KKT system to tight tolerance
    settings.static_regularization_enable = false;

    // Nonnegative cones, identity scaling (Hs = I)
    CompositeCone cones({SupportedConeT::NonnegativeConeT(3),
                         SupportedConeT::NonnegativeConeT(3)});
    cones.set_identity_scaling();

    DirectLDLKKTSolver solver(qp.P, qp.A, cones, qp.m, qp.n, settings);
    CHECK(solver.update(cones, settings));

    // rhs matching the QP initial point solve: [-q; b]
    std::vector<FloatT> rx = {-1., -1.};
    std::vector<FloatT> rz = qp.b;
    solver.setrhs(rx, rz);

    std::vector<FloatT> x(qp.n, 0.0);
    std::vector<FloatT> z(qp.m, 0.0);
    CHECK(solver.solve(std::span<FloatT>(x), std::span<FloatT>(z), settings));

    // residual check against the internal KKT matrix: K * [x;z] = rhs
    const CscMatrix &K = solver.kkt_matrix();
    std::vector<FloatT> xz(qp.n + qp.m);
    std::copy(x.begin(), x.end(), xz.begin());
    std::copy(z.begin(), z.end(), xz.begin() + qp.n);

    std::vector<FloatT> rhs(qp.n + qp.m);
    std::copy(rx.begin(), rx.end(), rhs.begin());
    std::copy(rz.begin(), rz.end(), rhs.begin() + qp.n);

    std::vector<FloatT> prods(qp.n + qp.m, 0.0);
    K.symv(MatrixTriangle::Triu, prods, xz, 1.0, 0.0);
    FloatT res = vecmath::norm_inf_diff(prods, rhs);
    CHECK(res < 1e-10);

    // cross-check against an independent dense solve
    std::vector<FloatT> sol = dense_solve(to_dense_sym(K, MatrixTriangle::Triu), rhs);
    CHECK(vecmath::norm_inf_diff(xz, sol) < 1e-10);
}

// same, but with a large SOC exercising the sparse rank-2 expansion
static void test_directldl_solve_soc() {
    BasicQP qp = basic_qp();

    DefaultSettings settings;
    settings.static_regularization_enable = false;

    CompositeCone cones({SupportedConeT::SecondOrderConeT(6)});
    cones.set_identity_scaling();

    DirectLDLKKTSolver solver(qp.P, qp.A, cones, qp.m, qp.n, settings);
    CHECK(solver.update(cones, settings));

    // arbitrary rhs (tail entries for expansion rows are zeroed by setrhs)
    std::vector<FloatT> rx = {2., -3.};
    std::vector<FloatT> rz = {1., -2., 0.5, 4., -1., 2.};
    solver.setrhs(rx, rz);

    std::vector<FloatT> x(qp.n, 0.0);
    std::vector<FloatT> z(qp.m, 0.0);
    CHECK(solver.solve(std::span<FloatT>(x), std::span<FloatT>(z), settings));

    // compare the (x,z) parts against an independent dense solve of the
    // full expanded system (n + m + p = 10)
    const CscMatrix &K = solver.kkt_matrix();
    size_t dim = qp.n + qp.m + 2;
    CHECK(K.n == dim);

    std::vector<FloatT> rhs(dim, 0.0);
    std::copy(rx.begin(), rx.end(), rhs.begin());
    std::copy(rz.begin(), rz.end(), rhs.begin() + qp.n);

    std::vector<FloatT> sol = dense_solve(to_dense_sym(K, MatrixTriangle::Triu), rhs);

    std::vector<FloatT> xz(sol.begin(), sol.begin() + qp.n + qp.m);
    std::vector<FloatT> got(qp.n + qp.m);
    std::copy(x.begin(), x.end(), got.begin());
    std::copy(z.begin(), z.end(), got.begin() + qp.n);
    CHECK(vecmath::norm_inf_diff(got, xz) < 1e-10);

    // and the dense solution itself should satisfy the system
    auto D = to_dense_sym(K, MatrixTriangle::Triu);
    std::vector<FloatT> prods(dim, 0.0);
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            prods[i] += D[i][j] * sol[j];
        }
    }
    CHECK(vecmath::norm_inf_diff(prods, rhs) < 1e-10);
}

//--------------------------------------------------------------
// integration test: DefaultKKTSystem solve_initial_point and the
// affine-step solve, checked against the KKT equations

static void test_kktsystem_qp() {
    BasicQP qp = basic_qp();

    DefaultSettings settings;
    settings.presolve_enable = false;
    settings.chordal_decomposition_enable = false;
    settings.static_regularization_enable = false;
    settings.verbose = false;

    // DefaultProblemData expects full symmetric P; it converts to triu
    CscMatrix P_full(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {4., 1., 1., 2.});
    std::vector<SupportedConeT> cone_types = {SupportedConeT::NonnegativeConeT(3),
                                              SupportedConeT::NonnegativeConeT(3)};

    DefaultProblemData data(P_full, qp.q, qp.A, qp.b, cone_types, settings);
    CHECK(data.n == qp.n);
    CHECK(data.m == qp.m);

    // NB: data.cones is not used here.  The pre-existing
    // DefaultProblemData ctor leaves the cones member empty (a local
    // variable shadows it in the ctor body), so build the composite
    // cone from the input cone list directly.
    CompositeCone cones(cone_types);
    cones.set_identity_scaling();

    DefaultKKTSystem kkt(data, cones, settings);
    CHECK(kkt.update(data, cones, settings));

    //--- solve_initial_point (QP branch): KKT [x;z] = [-q;b], s = -z ---
    DefaultVariables variables(qp.n, qp.m);
    CHECK(kkt.solve_initial_point(variables, data, settings));

    // with identity scaling on NN cones, Hs = I, so the KKT system is
    // [P A'; A -I] [x; z] = [-q; b]
    {
        std::vector<FloatT> top(qp.n, 0.0), bot(qp.m, 0.0);
        data.P.symv(MatrixTriangle::Triu, top, variables.x, 1.0, 0.0);
        data.A.gemv_T(top, variables.z, 1.0, 1.0); // top = Px + A'z
        for (size_t i = 0; i < qp.n; ++i) {
            top[i] += data.q[i]; // expect 0
        }
        data.A.gemv(bot, variables.x, 1.0, 0.0); // bot = Ax
        for (size_t i = 0; i < qp.m; ++i) {
            bot[i] -= variables.z[i] + data.b[i]; // expect 0 (Ax - z = b)
        }
        CHECK(vecmath::norm_inf(top) < 1e-10);
        CHECK(vecmath::norm_inf(bot) < 1e-10);
        // s = -z
        for (size_t i = 0; i < qp.m; ++i) {
            CHECK(std::fabs(variables.s[i] + variables.z[i]) < 1e-12);
        }
    }

    //--- full affine step solve ---
    // equations solved (affine): ds_const = s, and
    //   KKT [x1; z1] = [rhs.x; s - rhs.z]
    //   KKT [x2; z2] = [-q; b]              (constant solve from update)
    //   lhs.x = x1 + lhs.tau * x2,  lhs.z = z1 + lhs.tau * z2
    // therefore:
    //   KKT [lhs.x; lhs.z] = [rhs.x - tau*q; s - rhs.z + tau*b]
    {
        DefaultVariables rhs(qp.n, qp.m);
        rhs.x = {1.0, -2.0};
        rhs.z = {0.5, -0.5, 1.0, -1.0, 0.25, 0.75};
        rhs.s = {3.0, 1.0, 4.0, 1.0, 5.0, 9.0};
        rhs.tau = 2.0;
        rhs.kappa = 0.5;

        variables.x = {0.5, -0.25};
        variables.z = {2.0, 1.0, 3.0, 1.0, 2.0, 1.0};
        variables.s = {1.5, 2.5, 1.0, 0.5, 3.0, 2.0};
        variables.tau = 1.0;
        variables.kappa = 1.0;

        DefaultVariables lhs(qp.n, qp.m);
        CHECK(kkt.solve(lhs, rhs, data, variables, cones, StepDirection::Affine, settings));

        FloatT tau = lhs.tau;

        std::vector<FloatT> top(qp.n, 0.0), bot(qp.m, 0.0);
        data.P.symv(MatrixTriangle::Triu, top, lhs.x, 1.0, 0.0);
        data.A.gemv_T(top, lhs.z, 1.0, 1.0); // top = P lhs.x + A' lhs.z
        for (size_t i = 0; i < qp.n; ++i) {
            top[i] -= rhs.x[i] - tau * data.q[i]; // expect 0
        }
        data.A.gemv(bot, lhs.x, 1.0, 0.0); // bot = A lhs.x
        for (size_t i = 0; i < qp.m; ++i) {
            // expect A lhs.x - lhs.z = s - rhs.z + tau*b
            bot[i] -= lhs.z[i] + variables.s[i] - rhs.z[i] + tau * data.b[i];
        }
        CHECK(vecmath::norm_inf(top) < 1e-10);
        CHECK(vecmath::norm_inf(bot) < 1e-10);

        // lhs.s = -(Hs lhs.z + ds_const) = -(lhs.z + s)  (identity Hs)
        for (size_t i = 0; i < qp.m; ++i) {
            CHECK(std::fabs(lhs.s[i] + lhs.z[i] + variables.s[i]) < 1e-10);
        }
        // lhs.kappa = -(rhs.kappa + kappa*lhs.tau)/tau
        CHECK(std::fabs(lhs.kappa +
                        (rhs.kappa + variables.kappa * lhs.tau) / variables.tau) < 1e-10);
    }
}

int main() {
    test_kkt_assembly_upper_lower();
    test_directldl_solve_qp();
    test_directldl_solve_soc();
    test_kktsystem_qp();

    if (failures == 0) {
        std::printf("test_kkt: all tests passed\n");
        return 0;
    }
    std::printf("test_kkt: %d failures\n", failures);
    return 1;
}
