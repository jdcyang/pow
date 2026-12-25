// Port of unit tests from Clarabel.rs:
//   src/algebra/dense/fixed/dense2x2/{cholesky,svd}.rs
//   src/algebra/dense/fixed/dense3x3/{core,cholesky,eigen,svd}.rs
//   src/algebra/dense/blas/{syevr,cholesky,svd,lu,gemm,gemv,symv,syrk,syr2k}.rs
// plus n >= 4 coverage tests for the self-contained
// eigensolver / SVD / Cholesky paths.
#include "clarabel/algebra/dense_factorizations.hpp"
#include "clarabel/algebra/dense_fixed.hpp"
#include "clarabel/algebra/dense_matrix.hpp"
#include <cstdio>
#include <tuple>

using namespace clarabel;
using clarabel::dense_fixed_detail::apply_rotation;
using clarabel::dense_fixed_detail::compute_jacobi_rotation;
using clarabel::dense_fixed_detail::eigen_jacobi;
using clarabel::dense_fixed_detail::eigvals_analytic;
using clarabel::dense_fixed_detail::eigvecs_analytic;
using clarabel::dense_fixed_detail::get_rotation_elements;
using clarabel::dense_fixed_detail::sort3;

static int failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                            \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

//-----------------------------------------------
// helpers

static bool is_ascending(const std::vector<FloatT> &s) {
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        if (s[i] > s[i + 1]) {
            return false;
        }
    }
    return true;
}

static bool is_descending(const std::vector<FloatT> &s) {
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        if (s[i] < s[i + 1]) {
            return false;
        }
    }
    return true;
}

// scale columns of A by s: A(:,j) *= s(j)
static void scale_cols(DenseMatrix &A, const std::vector<FloatT> &s) {
    for (size_t c = 0; c < A.ncols(); ++c) {
        for (size_t r = 0; r < A.nrows(); ++r) {
            A(r, c) *= s[c];
        }
    }
}

//-----------------------------------------------
// fixed 3x3 helpers (dense3x3/eigen.rs test module)

static std::pair<DenseMatrixSym3, std::array<FloatT, 3>> matrix_example_nice() {
    // A =
    // 4.0  2.0  2.0
    // 2.0  3.0  1.0
    // 2.0  1.0  -3.0
    DenseMatrixSym3 A{{4.0, 2.0, 3.0, 2.0, 1.0, -3.0}};
    std::array<FloatT, 3> trueD{-3.565507919110752, 1.47313296881958, 6.092374950291167};
    return {A, trueD};
}

static std::pair<DenseMatrixSym3, std::array<FloatT, 3>> matrix_example_degen() {
    DenseMatrixSym3 A{{-5.0, -5.0, -5.0, -5.0, -5.0, -5.0}};
    std::array<FloatT, 3> trueD{-15.0, 0.0, 0.0};
    return {A, trueD};
}

static std::pair<DenseMatrixSym3, std::array<FloatT, 3>> matrix_example_hard() {
    // A =
    // 1e+5  1e+2  1e+2
    // 1e+2  1e+5  1e-5
    // 1e+2  1e-5  1e+5
    DenseMatrixSym3 A{{1e5, 1e2, 1e5, 1e2, 1e-5, 1e5}};
    // computed via Julia BigFloat + GenericLinearAlgebra.jl
    std::array<FloatT, 3> trueD{99858.57864876269, 99999.99999, 100141.42136123731};
    return {A, trueD};
}

static bool check_eigvals3(const std::array<FloatT, 3> &dtest,
                           const std::array<FloatT, 3> &dtrue) {
    for (size_t i = 0; i < 3; ++i) {
        if (std::fabs(dtest[i] - dtrue[i]) / std::max(1.0, std::fabs(dtrue[i])) > 1e-7) {
            return false;
        }
    }
    return true;
}

static bool check_eigvecs3_with_tol(const DenseMatrixSym3 &A, const DenseMatrix3 &V,
                                    const std::array<FloatT, 3> &w, FloatT tol) {
    for (size_t i = 0; i < 3; ++i) {
        std::vector<FloatT> v(V.col_slice(i).begin(), V.col_slice(i).end());
        std::array<FloatT, 3> out{};
        A.mul(out, v);
        // r = A*v - w(i)*v
        std::vector<FloatT> r(3);
        for (size_t j = 0; j < 3; ++j) {
            r[j] = out[j] - w[i] * v[j];
        }
        if (vecmath::norm(r) > tol) {
            return false;
        }
    }
    return true;
}

static bool check_eigvecs3(const DenseMatrixSym3 &A, const DenseMatrix3 &V,
                           const std::array<FloatT, 3> &w) {
    // eigenvalues should be ascending
    for (size_t i = 0; i + 1 < 3; ++i) {
        if (w[i] > w[i + 1]) {
            return false;
        }
    }
    return check_eigvecs3_with_tol(A, V, w, 1e-10);
}

//===============================================
// dense3x3/core.rs tests
//===============================================

static void test_3x3_sym_matrix_index() {
    DenseMatrixSym3 H = DenseMatrixSym3::zeros();

    // assume upper triangle, check lower
    H(0, 0) = 1.;
    H(0, 1) = 2.;
    H(1, 1) = 3.;
    H(0, 2) = 4.;
    H(1, 2) = 5.;
    H(2, 2) = 6.;

    CHECK(H(1, 0) == 2.);
    CHECK(H(2, 0) == 4.);
    CHECK(H(2, 1) == 5.);

    // data should be packed like this
    CHECK((H.data == std::array<FloatT, 6>{1., 2., 3., 4., 5., 6.}));

    CHECK(H(0, 1) == H(1, 0));
    CHECK(H(0, 2) == H(2, 0));
    CHECK(H(2, 1) == H(1, 2));
}

static void test_3x3_sym_index_linear() {
    // upper triangular mapping
    CHECK(DenseMatrixSym3::index_linear(0, 0) == 0);
    CHECK(DenseMatrixSym3::index_linear(0, 1) == 1);
    CHECK(DenseMatrixSym3::index_linear(1, 1) == 2);
    CHECK(DenseMatrixSym3::index_linear(0, 2) == 3);
    CHECK(DenseMatrixSym3::index_linear(1, 2) == 4);
    CHECK(DenseMatrixSym3::index_linear(2, 2) == 5);

    // and the implied lower parts
    CHECK(DenseMatrixSym3::index_linear(1, 0) == 1);
    CHECK(DenseMatrixSym3::index_linear(2, 0) == 3);
    CHECK(DenseMatrixSym3::index_linear(2, 1) == 4);
}

static void test_3x3_ops() {
    std::array<FloatT, 3> x{-2., -7., 3.};
    std::array<FloatT, 3> y{};

    DenseMatrixSym3 H = DenseMatrixSym3::zeros();
    H(0, 0) = 1.;
    H(0, 1) = 2.;
    H(1, 1) = 3.;
    H(0, 2) = 4.;
    H(1, 2) = 5.;
    H(2, 2) = 6.;

    // multiplication
    H.mul(y, x);
    CHECK(y[0] == -4.);
    CHECK(y[1] == -10.);
    CHECK(y[2] == -25.);

    // frobenius norm
    CHECK(std::fabs(H.norm_fro() - 11.661903789690601) < 1e-15);

    // quadratic form
    CHECK(H.quad_form(x, x) == 3.);
}

static void test_3x3_transpose_in_place() {
    DenseMatrix H1{{1., 4., 7.}, {2., 5., 8.}, {3., 6., 9.}};
    DenseMatrix H2{{1., 2., 3.}, {4., 5., 6.}, {7., 8., 9.}};

    DenseMatrix3 A = DenseMatrix3::from_matrix(H1);
    A.transpose_in_place();
    CHECK(std::equal(A.data.begin(), A.data.end(), H2.data.begin()));
}

static void test_3x3_from_sym() {
    DenseMatrix H{{1., 4., 7.}, {2., 5., 8.}, {3., 6., 9.}};

    DenseMatrixSym3 A =
        DenseMatrixSym3::from_symmetric(symmetric(H, MatrixTriangle::Triu));
    CHECK((A.data == std::array<FloatT, 6>{1., 4., 5., 7., 8., 9.}));

    DenseMatrixSym3 B =
        DenseMatrixSym3::from_symmetric(symmetric(H, MatrixTriangle::Tril));
    CHECK((B.data == std::array<FloatT, 6>{1., 2., 5., 3., 6., 9.}));
}

static void test_3x3_sym_into_matrix() {
    DenseMatrix A{{1., 2., 3.}, {2., 5., 8.}, {3., 8., 9.}};

    DenseMatrixSym3 B{{1., 2., 5., 3., 8., 9.}};
    DenseMatrix Bfull = B.to_dense();

    CHECK(A.data == Bfull.data);
}

//===============================================
// dense2x2/cholesky.rs and dense3x3/cholesky.rs tests
//===============================================

static void test_cholesky_2x2() {
    DenseMatrixSym2 As{{4.0, -2.0, 6.0}};

    std::vector<FloatT> xtrue{1.0, 2.0};
    std::array<FloatT, 2> b{};
    As.mul(b, xtrue);

    DenseMatrixSym2 L = DenseMatrixSym2::zeros();
    L.cholesky_2x2_explicit_factor(As);

    // solve
    std::array<FloatT, 2> xsolve{};
    L.cholesky_2x2_explicit_solve(xsolve, b);

    CHECK(vecmath::norm_inf_diff(xsolve, xtrue) < 1e-10);
}

static void test_cholesky_3x3() {
    DenseMatrixSym3 As{{4.0, -2.0, 6.0, 1.0, 2.0, 9.0}};

    std::vector<FloatT> xtrue{1.0, 2.0, 3.0};
    std::array<FloatT, 3> b{};
    As.mul(b, xtrue);

    DenseMatrixSym3 L = DenseMatrixSym3::zeros();
    L.cholesky_3x3_explicit_factor(As);

    // solve
    std::array<FloatT, 3> xsolve{};
    L.cholesky_3x3_explicit_solve(xsolve, b);

    CHECK(vecmath::norm_inf_diff(xsolve, xtrue) < 1e-10);
}

//===============================================
// dense3x3/eigen.rs tests
//===============================================

static void test_jacobi_rotation() {
    for (size_t idx : {1, 3, 4}) {
        auto [A, trueD] = matrix_example_nice();
        (void)trueD;

        // compute and apply a jacobi rotation and check
        // that the corresponding term has been zeroed
        auto [Apq, App, Aqq] = get_rotation_elements(A, idx);
        auto [c, s, t] = compute_jacobi_rotation(Apq, App, Aqq);
        apply_rotation(A, idx, c, s, t);
        CHECK(std::fabs(A.data[idx]) < 1e-14);
    }
}

static void test_sort3() {
    std::array<FloatT, 3> t{1.0, 2.0, 3.0};
    CHECK(sort3(1.0, 2.0, 3.0) == t);
    CHECK(sort3(1.0, 3.0, 2.0) == t);
    CHECK(sort3(2.0, 1.0, 3.0) == t);
    CHECK(sort3(2.0, 3.0, 1.0) == t);
    CHECK(sort3(3.0, 1.0, 2.0) == t);
    CHECK(sort3(3.0, 2.0, 1.0) == t);
}

static void test_eigen_nice() {
    DenseMatrix3 V = DenseMatrix3::zeros();

    // check the analytic eigenvalue function
    auto [A, trueD] = matrix_example_nice();
    std::array<FloatT, 3> D = eigvals_analytic(A);
    CHECK(check_eigvals3(D, trueD));
    CHECK(eigvecs_analytic(A, D, &V));

    // check the jacobi eigenvalue function
    D = eigen_jacobi(A, &V);
    CHECK(check_eigvals3(D, trueD));
    CHECK(check_eigvecs3(A, V, D));
}

static void test_eigen_degen() {
    DenseMatrix3 V = DenseMatrix3::zeros();

    // check the analytic eigenvalue function
    auto [A, trueD] = matrix_example_degen();
    std::array<FloatT, 3> D = eigvals_analytic(A);
    CHECK(check_eigvals3(D, trueD));
    // should fail since the eigenvectors are not unique
    CHECK(!eigvecs_analytic(A, D, &V));

    // check the hybrid method
    D = A.eigen(V);
    CHECK(check_eigvals3(D, trueD));
    CHECK(check_eigvecs3(A, V, D));

    // check the jacobi eigenvalue function
    D = eigen_jacobi(A, &V);
    CHECK(check_eigvals3(D, trueD));
    CHECK(check_eigvecs3(A, V, D));
}

static void test_eigvals_hard() {
    auto [A, trueD] = matrix_example_hard();

    // the analytic eigenvalue function fails on this example
    // (#[should_panic] test in the Rust crate)
    std::array<FloatT, 3> Da = eigvals_analytic(A);
    CHECK(!check_eigvals3(Da, trueD));

    // check the jacobi eigenvalue function
    DenseMatrix3 V = DenseMatrix3::zeros();
    std::array<FloatT, 3> D = eigen_jacobi(A, &V);
    CHECK(check_eigvals3(D, trueD));
    CHECK(check_eigvecs3(A, V, D));
}

//===============================================
// dense2x2/svd.rs and dense3x3/svd.rs tests
//===============================================

static void test_svd_2x2_nice() {
    DenseMatrix Amat{{1.0, 2.0}, {3.0, 4.0}};
    std::array<FloatT, 2> strue{5.464985704219043, 0.3659661906262575};

    DenseMatrix2 A = DenseMatrix2::from_matrix(Amat);
    DenseMatrix2 U = DenseMatrix2::zeros();
    DenseMatrix2 V = DenseMatrix2::zeros();

    std::array<FloatT, 2> s = A.svd(U, V);

    for (size_t i = 0; i < 2; ++i) {
        CHECK(std::fabs(s[i] - strue[i]) < 1e-10);
    }

    for (size_t i = 0; i < 2; ++i) {
        std::vector<FloatT> u(U.col_slice(i).begin(), U.col_slice(i).end());
        std::vector<FloatT> v(V.col_slice(i).begin(), V.col_slice(i).end());
        std::array<FloatT, 2> Av{};
        A.mul(Av, v);
        for (size_t j = 0; j < 2; ++j) {
            u[j] *= s[i];
        }
        CHECK(vecmath::norm_inf_diff(Av, u) < 1e-10);
    }
}

static void test_svd_3x3_nice() {
    DenseMatrix Amat{{1.0, 2.0, 3.0}, {4.0, 0.0, 2.0}, {-2.0, -8.0, -4.0}};

    std::array<FloatT, 3> strue{9.970195528775319, 4.087406544070054, 1.374157509706204};

    DenseMatrix3 A = DenseMatrix3::from_matrix(Amat);
    DenseMatrix3 U = DenseMatrix3::zeros();
    DenseMatrix3 V = DenseMatrix3::zeros();

    std::array<FloatT, 3> s = A.svd(U, V);

    for (size_t i = 0; i < 3; ++i) {
        CHECK(std::fabs(s[i] - strue[i]) < 1e-10);
    }

    for (size_t i = 0; i < 3; ++i) {
        std::vector<FloatT> u(U.col_slice(i).begin(), U.col_slice(i).end());
        std::vector<FloatT> v(V.col_slice(i).begin(), V.col_slice(i).end());
        std::array<FloatT, 3> Av{};
        A.mul(Av, v);
        for (size_t j = 0; j < 3; ++j) {
            u[j] *= s[i];
        }
        CHECK(vecmath::norm_inf_diff(Av, u) < 1e-10);
    }
}

static void test_svd_3x3_hard() {
    std::vector<FloatT> data{0.0001, 0.01, 1.0, 0.01, 1.0, 0.0001, 1.0, 0.0001, 0.01};
    DenseMatrix Amat = DenseMatrix::new_from_slice(3, 3, data);

    std::array<FloatT, 3> strue{1.0101, 0.9949869396127771, 0.9949869396127768};

    DenseMatrix3 A = DenseMatrix3::from_matrix(Amat);
    DenseMatrix3 U = DenseMatrix3::zeros();
    DenseMatrix3 V = DenseMatrix3::zeros();

    std::array<FloatT, 3> s = A.svd(U, V);

    for (size_t i = 0; i < 3; ++i) {
        CHECK(std::fabs(s[i] - strue[i]) < 1e-10);
    }

    for (size_t i = 0; i < 3; ++i) {
        std::vector<FloatT> u(U.col_slice(i).begin(), U.col_slice(i).end());
        std::vector<FloatT> v(V.col_slice(i).begin(), V.col_slice(i).end());
        std::array<FloatT, 3> Av{};
        A.mul(Av, v);
        for (size_t j = 0; j < 3; ++j) {
            u[j] *= s[i];
        }
        CHECK(vecmath::norm_inf_diff(Av, u) < 1e-10);
    }
}

//===============================================
// blas/syevr.rs tests
//===============================================

static void test_eigen() {
    // has to be 4x4 to avoid the special case
    DenseMatrix S{{3., 2., 4., 0.}, //
                  {2., 0., 2., 0.}, //
                  {4., 2., 3., 0.}, //
                  {0., 0., 0., 9.}};

    DenseMatrix Scopy = S; // S is corrupted after factorization

    EigEngine eng(4);
    eng.eigvals(S);
    std::vector<FloatT> sol{-1.0, -1.0, 8., 9.};
    CHECK(vecmath::norm_inf_diff(eng.lambda, sol) < 1e-6);

    S = Scopy;
    eng.eigen(S);
    CHECK(eng.V.has_value());
    CHECK(is_ascending(eng.lambda));

    // reconstruct S = V diag(λ) V'
    DenseMatrix Vs = *eng.V;
    scale_cols(Vs, eng.lambda);
    DenseMatrix M = DenseMatrix::zeros(4, 4);
    mul(M, Vs, adjoint(*eng.V), 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(M.data, Scopy.data) < 1e-11);
}

static void test_eig2() {
    // minimal test for debugging (2x2 special case)
    DenseMatrix S{{3., 2.}, //
                  {2., 0.}};

    EigEngine eng(2);
    eng.eigen(S);
    CHECK(eng.V.has_value());
    // eigenvalues of [[3,2],[2,0]] are -1 and 4
    std::vector<FloatT> sol{-1.0, 4.0};
    CHECK(vecmath::norm_inf_diff(eng.lambda, sol) < 1e-12);
}

//===============================================
// blas/cholesky.rs tests
//===============================================

static std::tuple<DenseMatrix, DenseMatrix, DenseMatrix> chol_test_data_2x2() {
    DenseMatrix S{{4.0, 1.0}, {1.0, 3.0}};
    DenseMatrix X{{2.0, 3.0}, {1.0, 2.0}};
    DenseMatrix B{{9.0, 14.0}, {5.0, 9.0}};
    return {S, X, B};
}

static std::tuple<DenseMatrix, DenseMatrix, DenseMatrix> chol_test_data_3x3() {
    DenseMatrix S{{8.0, -2.0, 4.0}, {-2.0, 12.0, 2.0}, {4.0, 2.0, 6.0}};
    DenseMatrix X{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}};
    DenseMatrix B{{22.0, 32.0}, {44.0, 56.0}, {40.0, 52.0}};
    return {S, X, B};
}

static std::tuple<DenseMatrix, DenseMatrix, DenseMatrix> chol_test_data_4x4() {
    DenseMatrix S{{10.0, 2.0, 3.0, 1.0},
                  {2.0, 8.0, 0.0, 3.0},
                  {3.0, 0.0, 6.0, 2.0},
                  {1.0, 3.0, 2.0, 9.0}};
    DenseMatrix X{{1.0, 2.0}, {2.0, 3.0}, {3.0, 1.0}, {4.0, 2.0}};
    DenseMatrix B{{27.0, 31.0}, {30.0, 34.0}, {29.0, 16.0}, {49.0, 31.0}};
    return {S, X, B};
}

static void run_cholesky_test(DenseMatrix &S, const DenseMatrix &X, DenseMatrix &B) {
    size_t n = S.nrows();
    DenseMatrix Scopy = S; // S is corrupted after factorization

    CholeskyEngine eng(n);
    eng.factor(S);

    DenseMatrix M = DenseMatrix::zeros(n, n);
    mul(M, eng.L, adjoint(eng.L), 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(M.data, Scopy.data) < 1e-8);

    eng.solve(B);
    CHECK(vecmath::norm_inf_diff(B.data, X.data) <= 1e-12);
}

static void test_cholesky() {
    {
        auto [S, X, B] = chol_test_data_2x2();
        run_cholesky_test(S, X, B);
    }
    {
        auto [S, X, B] = chol_test_data_3x3();
        run_cholesky_test(S, X, B);
    }
    {
        auto [S, X, B] = chol_test_data_4x4();
        run_cholesky_test(S, X, B);
    }
}

static void test_cholesky_logdet() {
    DenseMatrix S{{8., -2., 4.}, {-2., 12., 2.}, {4., 2., 6.}};

    CholeskyEngine eng(3);
    eng.factor(S);
    CHECK(std::fabs(eng.logdet() - 5.69035945432406) < 1e-10);
}

static void test_cholesky_not_pd() {
    // second leading minor is not positive definite
    DenseMatrix S{{1.0, 2.0}, {2.0, 1.0}};
    CholeskyEngine eng(2);
    bool threw = false;
    try {
        eng.factor(S);
    } catch (const DenseFactorizationError &e) {
        threw = true;
        CHECK(e.kind == DenseFactorizationErrorKind::Cholesky);
        CHECK(e.info == 2);
    }
    CHECK(threw);
}

//===============================================
// blas/svd.rs tests
//===============================================

static DenseMatrix svd_test_factor_data_2x4() {
    return DenseMatrix{{10.0, 2.0, 3.0, 1.0}, //
                       {2.0, 8.0, 0.0, 3.0}};
}

static DenseMatrix svd_test_factor_data_4x2() {
    return DenseMatrix{{10.0, 2.0}, //
                       {2.0, 8.0},  //
                       {3.0, 1.0},  //
                       {0.0, 3.0}};
}

static void run_svd_solve_test(const DenseMatrix &A, const DenseMatrix &X, const DenseMatrix &B) {
    // A and B are modified in place during factor/solve
    DenseMatrix thisA = A;
    DenseMatrix thisB = B;

    SVDEngine eng(thisA.size());
    eng.factor(thisA);
    eng.solve(thisB);

    CHECK(vecmath::norm_inf_diff(thisB.data, X.data) < 1e-10);
}

static void test_svd_solve() {
    {
        auto [A, X, B] = chol_test_data_2x2();
        run_svd_solve_test(A, X, B);
    }
    {
        auto [A, X, B] = chol_test_data_3x3();
        run_svd_solve_test(A, X, B);
    }
    {
        auto [A, X, B] = chol_test_data_4x4();
        run_svd_solve_test(A, X, B);
    }
}

static void run_svd_factor_test(DenseMatrix &A) {
    DenseMatrix Acopy = A; // A is corrupted after factorization

    SVDEngine eng(A.size());
    eng.factor(A);

    const DenseMatrix &U = eng.U;
    const std::vector<FloatT> &s = eng.s;
    const DenseMatrix &Vt = eng.Vt;

    CHECK(is_descending(s));

    // reconstruct matrix from SVD: M = U diag(s) Vt
    DenseMatrix Us = U;
    scale_cols(Us, s);
    DenseMatrix M = DenseMatrix::zeros(A.nrows(), A.ncols());
    mul(M, Us, Vt, 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(M.data, Acopy.data) < 1e-10);
}

static void test_svd_factor() {
    {
        auto [A, X, B] = chol_test_data_2x2();
        (void)X;
        (void)B;
        run_svd_factor_test(A);
    }
    {
        auto [A, X, B] = chol_test_data_3x3();
        (void)X;
        (void)B;
        run_svd_factor_test(A);
    }
    {
        auto [A, X, B] = chol_test_data_4x4();
        (void)X;
        (void)B;
        run_svd_factor_test(A);
    }
    {
        DenseMatrix A = svd_test_factor_data_2x4();
        run_svd_factor_test(A);
    }
    {
        DenseMatrix A = svd_test_factor_data_4x2();
        run_svd_factor_test(A);
    }
}

static void test_svd_1x1() {
    // trivial special case, including sign flip
    DenseMatrix A{{-3.0}};
    SVDEngine eng(A.size());
    eng.factor(A);
    CHECK(eng.s[0] == 3.0);
    CHECK(eng.U(0, 0) == -1.0);
    CHECK(eng.Vt(0, 0) == 1.0);

    // solve A x = 6 -> x = -2
    DenseMatrix B{{6.0}};
    eng.solve(B);
    CHECK(std::fabs(B(0, 0) - (-2.0)) < 1e-14);
}

//===============================================
// blas/lu.rs tests
//===============================================

static void test_lu() {
    DenseMatrix A{{3., 2., 4.}, //
                  {2., 0., 2.}, //
                  {4., 2., 3.}};

    DenseMatrix B{{-5., 13.}, //
                  {-2., 4.},  //
                  {-2., 9.}};

    DenseMatrix X{{1., -1.}, //
                  {0., 2.},  //
                  {-2., 3.}};

    LuSolver lu;
    lu.lusolve(A, B);
    CHECK(B == X);
}

//===============================================
// blas/gemm.rs tests
//===============================================

static void test_gemm() {
    size_t m = 2, n = 4, k = 3;
    std::vector<FloatT> a{1.0, 4.0, 2.0, 5.0, 3.0, 6.0};
    std::vector<FloatT> b{1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0};
    std::vector<FloatT> c{2.0, 7.0, 6.0, 2.0, 0.0, 7.0, 4.0, 2.0};

    DenseMatrix A = DenseMatrix::zeros(m, k);
    DenseMatrix B = DenseMatrix::zeros(k, n);
    DenseMatrix C = DenseMatrix::zeros(m, n);
    A.copy_from_slice(a);
    B.copy_from_slice(b);
    C.copy_from_slice(c);
    mul(C, A, B, 1.0, 1.0);

    CHECK((C.data == std::vector<FloatT>{40.0, 90.0, 50.0, 100.0, 50.0, 120.0, 60.0, 130.0}));

    // new from slice and transposed multiply
    A = DenseMatrix::new_from_slice(m, k, a);
    B = DenseMatrix::new_from_slice(k, n, b);
    C = DenseMatrix::zeros(n, m);
    mul(C, adjoint(B), adjoint(A), 1.0, 0.0);

    CHECK((C.data == std::vector<FloatT>{38.0, 44.0, 50.0, 56.0, 83.0, 98.0, 113.0, 128.0}));
}

//===============================================
// blas/gemv.rs tests
//===============================================

static void test_gemv() {
    DenseMatrix A{{1., 2., 3.}, //
                  {4., 5., 6.}};

    std::vector<FloatT> x{1., 2., 3.};
    std::vector<FloatT> y{-1., -2.};
    gemv(A, x, y, 2.0, 3.0);
    CHECK((y == std::vector<FloatT>{25.0, 58.0}));

    std::vector<FloatT> x2{1., 2.};
    std::vector<FloatT> y2{-1., -2., -3.};
    gemv(adjoint(A), x2, y2, 2.0, 3.0);
    CHECK((y2 == std::vector<FloatT>{15.0, 18.0, 21.0}));
}

//===============================================
// blas/symv.rs tests
//===============================================

static void test_gsymv() {
    DenseMatrix A{{1., 2., 4.}, //
                  {0., 3., 5.}, //
                  {0., 0., 6.}};

    std::vector<FloatT> x{1., -2., 3.};
    std::vector<FloatT> y{-4., -1., 3.};
    symv(symmetric(A, MatrixTriangle::Triu), x, y, 2.0, 3.0);
    CHECK((y == std::vector<FloatT>{6.0, 19.0, 33.0}));

    DenseMatrix B{{1., 0., 0.}, //
                  {2., 3., 0.}, //
                  {4., 5., 6.}};

    std::vector<FloatT> y2{-4., -1., 3.};
    symv(symmetric(B, MatrixTriangle::Tril), x, y2, 2.0, 3.0);
    CHECK((y2 == std::vector<FloatT>{6.0, 19.0, 33.0}));
}

//===============================================
// blas/syrk.rs tests
//===============================================

static void test_syrk() {
    size_t m = 2, n = 3;
    DenseMatrix A{{1., 2., 3.}, //
                  {4., 5., 6.}};

    DenseMatrix AAt = DenseMatrix::zeros(m, m);
    syrk(AAt, A, 1.0, 0.0, MatrixTriangle::Triu);

    // NB: wrote to upper triangle only
    DenseMatrix AAt_test{{14., 32.}, //
                         {0., 77.}};
    CHECK(AAt == AAt_test);

    DenseMatrix AtA = DenseMatrix::zeros(n, n);
    std::fill(AtA.data.begin(), AtA.data.end(), 1.0);
    syrk(AtA, adjoint(A), 2.0, 1.0, MatrixTriangle::Triu);

    // NB: writes to upper triangle only
    DenseMatrix AtA_test{{35., 45., 55.}, //
                         {1., 59., 73.},  //
                         {1., 1., 91.}};
    CHECK(AtA == AtA_test);
}

//===============================================
// blas/syr2k.rs tests
//===============================================

static void test_syr2k() {
    DenseMatrix A{{1., -5.}, //
                  {-4., 3.}, //
                  {2., 6.}};

    DenseMatrix B{{4., 5.},   //
                  {2., -2.},  //
                  {-3., -2.}};

    DenseMatrix C = DenseMatrix::identity(3);

    // NB: modifies upper triangle only
    syr2k(C, A, B, 2., 1., MatrixTriangle::Triu);

    DenseMatrix Ctest{{-83., 22., 90.}, //
                      {0., -55., -4.},  //
                      {0., 0., -71.}};

    CHECK(C == Ctest);
}

//===============================================
// n >= 4 coverage tests (self-contained eigensolver / SVD /
// Cholesky paths replacing LAPACK)
//===============================================

static DenseMatrix sym_test_matrix_5x5() {
    // random-ish symmetric 5x5
    return DenseMatrix{{4., 1., 2., 0., 1.}, //
                       {1., 5., 2., 1., 0.}, //
                       {2., 2., 6., 1., 1.}, //
                       {0., 1., 1., 7., 2.}, //
                       {1., 0., 1., 2., 8.}};
}

static void test_eigen_5x5() {
    DenseMatrix A = sym_test_matrix_5x5();
    DenseMatrix Acopy = A;

    EigEngine eng(5);
    eng.eigen(A);
    CHECK(eng.V.has_value());
    CHECK(is_ascending(eng.lambda));

    const DenseMatrix &V = *eng.V;

    // A*V ≈ V*diag(λ)
    DenseMatrix AV = DenseMatrix::zeros(5, 5);
    mul(AV, Acopy, V, 1.0, 0.0);
    DenseMatrix Vs = V;
    scale_cols(Vs, eng.lambda);
    CHECK(vecmath::norm_inf_diff(AV.data, Vs.data) < 1e-10);

    // V'*V ≈ I
    DenseMatrix VtV = DenseMatrix::zeros(5, 5);
    mul(VtV, adjoint(V), V, 1.0, 0.0);
    DenseMatrix I = DenseMatrix::identity(5);
    CHECK(vecmath::norm_inf_diff(VtV.data, I.data) < 1e-10);
}

static void test_svd_5x3() {
    // non-square 5x3
    DenseMatrix A{{1., 2., 3.},  //
                  {4., 5., 6.},  //
                  {7., 8., 10.}, //
                  {1., 3., 2.},  //
                  {2., 1., 5.}};
    DenseMatrix Acopy = A;

    SVDEngine eng(A.size());
    eng.factor(A);

    CHECK(eng.s.size() == 3);
    CHECK(eng.U.nrows() == 5 && eng.U.ncols() == 3);
    CHECK(eng.Vt.nrows() == 3 && eng.Vt.ncols() == 3);
    CHECK(is_descending(eng.s));

    // U*diag(s)*Vt ≈ A
    DenseMatrix Us = eng.U;
    scale_cols(Us, eng.s);
    DenseMatrix M = DenseMatrix::zeros(5, 3);
    mul(M, Us, eng.Vt, 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(M.data, Acopy.data) < 1e-9);
}

static void test_cholesky_5x5() {
    // diagonally dominant (hence PD) symmetric 5x5
    DenseMatrix A{{10., 2., 1., 0., 1.}, //
                  {2., 9., 1., 1., 0.},  //
                  {1., 1., 8., 2., 1.},  //
                  {0., 1., 2., 7., 1.},  //
                  {1., 0., 1., 1., 6.}};
    DenseMatrix Acopy = A;

    CholeskyEngine eng(5);
    eng.factor(A);

    // L*L' ≈ A
    DenseMatrix M = DenseMatrix::zeros(5, 5);
    mul(M, eng.L, adjoint(eng.L), 1.0, 0.0);
    CHECK(vecmath::norm_inf_diff(M.data, Acopy.data) < 1e-10);

    // solve against a known rhs: B = A * X
    DenseMatrix X{{1., 2.}, {0., 1.}, {3., 0.}, {2., 2.}, {1., 1.}};
    DenseMatrix B = DenseMatrix::zeros(5, 2);
    mul(B, Acopy, X, 1.0, 0.0);
    eng.solve(B);
    CHECK(vecmath::norm_inf_diff(B.data, X.data) < 1e-10);
}

//===============================================

int main() {
    // fixed 2x2/3x3 types (algebra/dense/fixed)
    test_3x3_sym_matrix_index();
    test_3x3_sym_index_linear();
    test_3x3_ops();
    test_3x3_transpose_in_place();
    test_3x3_from_sym();
    test_3x3_sym_into_matrix();
    test_cholesky_2x2();
    test_cholesky_3x3();
    test_jacobi_rotation();
    test_sort3();
    test_eigen_nice();
    test_eigen_degen();
    test_eigvals_hard();
    test_svd_2x2_nice();
    test_svd_3x3_nice();
    test_svd_3x3_hard();

    // factorization engines (algebra/dense/blas)
    test_eigen();
    test_eig2();
    test_cholesky();
    test_cholesky_logdet();
    test_cholesky_not_pd();
    test_svd_solve();
    test_svd_factor();
    test_svd_1x1();
    test_lu();

    // matrix multiply ops
    test_gemm();
    test_gemv();
    test_gsymv();
    test_syrk();
    test_syr2k();

    // n >= 4 coverage
    test_eigen_5x5();
    test_svd_5x3();
    test_cholesky_5x5();

    if (failures == 0) {
        std::printf("test_dense_factorizations: OK\n");
        return 0;
    }
    std::printf("test_dense_factorizations: %d FAILURES\n", failures);
    return 1;
}
