// Port of unit tests from Clarabel.rs src/algebra/dense/*
#include "clarabel/algebra/dense_matrix.hpp"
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

static void test_indexing() {
    DenseMatrix A{{1.0, 4.0, 7.0}, {2.0, 5.0, 8.0}, {3.0, 6.0, 9.0}};
    CHECK(A(0, 0) == 1.0);
    CHECK(A(1, 0) == 2.0);
    CHECK(A(2, 1) == 6.0);
    CHECK(A(2, 2) == 9.0);
    CHECK(A.index_linear(1, 2) == 7);

    auto adj = adjoint(A);
    CHECK(adj(0, 1) == 2.0);
    CHECK(adj(2, 0) == 7.0);
    CHECK(adj(2, 2) == 9.0);

    auto symU = symmetric(A, MatrixTriangle::Triu);
    CHECK(symU(1, 0) == 4.0);
    CHECK(symU(2, 0) == 7.0);

    auto symL = symmetric(A, MatrixTriangle::Tril);
    CHECK(symL(0, 1) == 2.0);
    CHECK(symL(0, 2) == 3.0);
}

static void test_triu_tril() {
    DenseMatrix A{{1., 2., 3.}, {0., 2., 0.}, {0., 0., 1.}};
    CHECK(A.is_triu());
    CHECK(!A.is_tril());
    DenseMatrix B{{1., 2., 3.}, {0., 2., 0.}, {1., 0., 1.}};
    CHECK(!B.is_triu());
    CHECK(!B.is_tril());
    DenseMatrix C{{1., 0., 0.}, {0., 2., 0.}, {1., 1., 1.}};
    CHECK(!C.is_triu());
    CHECK(C.is_tril());
}

static void test_from_slices() {
    DenseMatrix A(3, 2, {1., 3., 0., 2., 0., 4.});
    DenseMatrix B{{1., 2.}, {3., 0.}, {0., 4.}};
    CHECK(A == B);
}

static void test_subsref() {
    DenseMatrix A{{1., 4., 7.}, {2., 5., 8.}, {3., 6., 9.}};
    DenseMatrix Aperm{{8., 5., 2.}, {7., 4., 1.}, {9., 6., 3.}};
    DenseMatrix Ared2{{6., 4.}, {9., 7.}};
    DenseMatrix Aexpanded{{8., 0., 2.}, {0., 0., 0.}, {9., 0., 3.}};
    DenseMatrix Ared{{8., 2.}, {9., 3.}};

    DenseMatrix B = DenseMatrix::zeros(3, 3);
    std::vector<size_t> rows = {1, 0, 2};
    std::vector<size_t> cols = {2, 1, 0};
    subsref(B, A, rows, cols);
    CHECK(B == Aperm);

    DenseMatrix C = DenseMatrix::zeros(2, 2);
    std::vector<size_t> rows2 = {1, 2};
    std::vector<size_t> cols2 = {2, 0};
    subsref(C, adjoint(A), rows2, cols2);
    CHECK(C == Ared2);

    DenseMatrix D = DenseMatrix::zeros(3, 3);
    std::vector<size_t> rc = {0, 2};
    subsasgn(D, rc, rc, Ared);
    CHECK(D == Aexpanded);
}

static void test_row_col_sums_and_norms() {
    DenseMatrix A{{-1., 4., 6.}, {3., -8., 7.}, {0., 4., 9.}};

    std::vector<double> rsums(3), csums(3);
    A.row_sums(rsums);
    CHECK((rsums == std::vector<double>{9.0, 2.0, 13.0}));
    A.col_sums(csums);
    CHECK((csums == std::vector<double>{2.0, 0.0, 22.0}));

    std::vector<double> rnorms(3), cnorms(3);
    A.row_norms(rnorms);
    CHECK((rnorms == std::vector<double>{6.0, 8.0, 9.0}));
    A.col_norms(cnorms);
    CHECK((cnorms == std::vector<double>{3.0, 8.0, 9.0}));

    rnorms.assign(3, 0.0);
    cnorms.assign(3, 0.0);
    rnorms[2] = 100.;
    cnorms[2] = 100.;
    A.row_norms_no_reset(rnorms);
    CHECK((rnorms == std::vector<double>{6.0, 8.0, 100.0}));
    A.col_norms_no_reset(cnorms);
    CHECK((cnorms == std::vector<double>{3.0, 8.0, 100.0}));
}

static void test_scalings() {
    DenseMatrix A{{-1., 4., 6.}, {3., -8., 7.}, {0., 4., 9.}};
    std::vector<double> lscale = {1., -2., 3.};
    std::vector<double> rscale = {-2., 1., -3.};

    DenseMatrix B = A;
    B.rscale(rscale);
    CHECK((B == DenseMatrix{{2., 4., -18.}, {-6., -8., -21.}, {0., 4., -27.}}));

    B = A;
    B.lscale(lscale);
    CHECK((B == DenseMatrix{{-1., 4., 6.}, {-6., 16., -14.}, {0., 12., 27.}}));

    B = A;
    B.lrscale(lscale, rscale);
    CHECK((B == DenseMatrix{{2., 4., -18.}, {12., 16., 42.}, {0., 12., -81.}}));
}

static void test_symmetric_part() {
    DenseMatrix A{{-1., 4., 6.}, {2., -8., 8.}, {0., 4., 9.}};
    DenseMatrix B{{-1., 3., 3.}, {3., -8., 6.}, {3., 6., 9.}};
    A.symmetric_part();
    CHECK(A == B);
}

static void test_col_norms_sym() {
    DenseMatrix A{{-1., 4., 6.}, {2., -8., 8.}, {0., 4., 9.}};
    std::vector<double> v(3);
    A.col_norms_sym(v);
    CHECK((v == std::vector<double>{6.0, 8.0, 9.0}));
}

static void test_kron() {
    DenseMatrix A{{1., 2.}, {4., 5.}};
    DenseMatrix B{{1., 2.}};

    DenseMatrix K = DenseMatrix::zeros(2, 4);
    kron(K, A, B);
    CHECK((K == DenseMatrix{{1., 2., 2., 4.}, {4., 8., 5., 10.}}));

    K = DenseMatrix::zeros(2, 4);
    kron(K, adjoint(A), B);
    CHECK((K == DenseMatrix{{1., 2., 4., 8.}, {2., 4., 5., 10.}}));

    K = DenseMatrix::zeros(4, 2);
    kron(K, A, adjoint(B));
    CHECK((K == DenseMatrix{{1., 2.}, {2., 4.}, {4., 5.}, {8., 10.}}));

    K = DenseMatrix::zeros(4, 2);
    kron(K, adjoint(A), adjoint(B));
    CHECK((K == DenseMatrix{{1., 4.}, {2., 8.}, {2., 5.}, {4., 10.}}));
}

static void test_svec_conversions() {
    size_t n = 3;
    DenseMatrix X{{1., 3., -2.}, {3., -4., 7.}, {-2., 7., 5.}};
    DenseMatrix Y{{2., 5., -4.}, {5., 6., 2.}, {-4., 2., -3.}};
    DenseMatrix Z = DenseMatrix::zeros(3, 3);

    std::vector<double> x(triangular_number(n)), y(triangular_number(n));

    mat_to_svec(x, X);
    mat_to_svec(y, Y);

    CHECK(std::fabs(vecmath::dot(x, y) - vecmath::dot(X.data, Y.data)) < 1e-12);

    mat_to_svec(x, X);
    svec_to_mat(Z, x);
    CHECK(vecmath::norm_inf_diff(X.data, Z.data) < 1e-12);
}

static void test_concatenate() {
    DenseMatrix A{{1., 3.}, {2., 4.}};
    DenseMatrix B{{5., 7.}, {6., 8.}};

    CHECK((DenseMatrix::hcat(A, B) == DenseMatrix{{1., 3., 5., 7.}, {2., 4., 6., 8.}}));
    CHECK((DenseMatrix::vcat(A, B) == DenseMatrix{{1., 3.}, {2., 4.}, {5., 7.}, {6., 8.}}));
    CHECK((DenseMatrix::hvcat({{&A, &B}, {&B, &A}}) ==
           DenseMatrix{{1., 3., 5., 7.}, {2., 4., 6., 8.}, {5., 7., 1., 3.}, {6., 8., 2., 4.}}));
    CHECK((DenseMatrix::blockdiag({&A, &B}) ==
           DenseMatrix{{1., 3., 0., 0.}, {2., 4., 0., 0.}, {0., 0., 5., 7.}, {0., 0., 6., 8.}}));
}

int main() {
    test_indexing();
    test_triu_tril();
    test_from_slices();
    test_subsref();
    test_row_col_sums_and_norms();
    test_scalings();
    test_symmetric_part();
    test_col_norms_sym();
    test_kron();
    test_svec_conversions();
    test_concatenate();

    if (failures == 0) {
        std::printf("test_dense: OK\n");
        return 0;
    }
    std::printf("test_dense: %d FAILURES\n", failures);
    return 1;
}
