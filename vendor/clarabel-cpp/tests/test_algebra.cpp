// Port of unit tests from Clarabel.rs src/algebra (csc/core.rs, matrix_math.rs,
// block_concatenate.rs, scalarmath.rs, utils.rs)
#include "clarabel/algebra/csc_matrix.hpp"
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

static void test_scalarmath() {
    CHECK(triangular_number(1) == 1);
    CHECK(triangular_number(4) == 10);
    CHECK(triangular_number(7) == 28);
    CHECK(triangular_index(0) == 0);
    CHECK(triangular_index(1) == 2);
    CHECK(triangular_index(3) == 9);
    CHECK(triangular_index(6) == 27);
    CHECK(isqrt(0) == 0);
    CHECK(isqrt(9) == 3);
    CHECK(isqrt(8) == 2);

    // index/coord round trip
    std::vector<std::pair<size_t, size_t>> coords = {
        {0, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}, {2, 2}, {0, 3}, {1, 3}, {2, 3}, {3, 3}};
    for (size_t i = 0; i < coords.size(); ++i) {
        CHECK(coord_to_upper_triangular_index(coords[i]) == i);
        CHECK(upper_triangular_index_to_coord(i) == coords[i]);
    }
}

static void test_permute() {
    std::vector<double> x(5, 0);
    std::vector<double> b = {6, 7, 8, 9, 10};
    std::vector<size_t> p = {2, 4, 1, 3, 0};
    permute(x, b, p);
    CHECK((x == std::vector<double>{8, 10, 7, 9, 6}));
    ipermute(x, x, p);
    // NB: ipermute(x, x, p) would overwrite in place incorrectly; use fresh
    std::vector<double> y(5, 0);
    std::vector<double> b2 = {8, 10, 7, 9, 6};
    ipermute(y, b2, p);
    CHECK((y == std::vector<double>{6, 7, 8, 9, 10}));

    std::vector<size_t> sp(5);
    std::vector<int> v = {10, 4, -3, 8, -5};
    std::vector<int> vsorted = {-5, -3, 4, 8, 10};
    sortperm(sp, v);
    for (size_t i = 0; i < 5; ++i) {
        CHECK(v[sp[i]] == vsorted[i]);
    }

    // stable descending sortperm
    std::vector<size_t> p2(6);
    std::vector<int> v2 = {3, 1, 1, 5, 0, 6};
    std::vector<size_t> ptarg = {5, 3, 0, 1, 2, 4};
    sortperm_by(p2, v2, [](const int &a, const int &b) { return a > b ? -1 : (a < b ? 1 : 0); });
    CHECK(p2 == ptarg);
}

static void test_csc_basic() {
    CscMatrix A(3, 2, {0, 2, 4}, {0, 1, 0, 2}, {1., 3., 2., 4.});
    CscMatrix B{{1., 2.}, {3., 0.}, {0., 4.}};
    CHECK(A == B);

    // is_triu / is_tril
    CscMatrix T1{{1., 2., 3.}, {0., 2., 0.}, {0., 0., 1.}};
    CHECK(T1.is_triu());
    CHECK(!T1.is_tril());
    CscMatrix T2{{1., 2., 3.}, {0., 2., 0.}, {1., 0., 1.}};
    CHECK(!T2.is_triu());
    CHECK(!T2.is_tril());
    CscMatrix T3{{1., 0., 0.}, {0., 2., 0.}, {1., 1., 1.}};
    CHECK(!T3.is_triu());
    CHECK(T3.is_tril());
}

static void test_csc_get_set_entry() {
    CscMatrix A{{0.0, 4.0, 0.0, 0.0, 12.0}, {1.0, 5.0, 0.0, 0.0, 0.0}, {0.0, 6.0, 0.0, 0.0, 13.0},
                {2.0, 7.0, 10.0, 0.0, 0.0}, {0.0, 8.0, 11.0, 0.0, 14.0}, {3.0, 9.0, 0.0, 0.0, 0.0}};

    CHECK(A.get_entry(1, 0).value() == 1.);
    CHECK(A.get_entry(5, 0).value() == 3.);
    CHECK(A.get_entry(0, 1).value() == 4.);
    CHECK(A.get_entry(3, 1).value() == 7.);
    CHECK(A.get_entry(5, 1).value() == 9.);
    CHECK(A.get_entry(3, 2).value() == 10.);
    CHECK(A.get_entry(4, 2).value() == 11.);
    CHECK(A.get_entry(4, 4).value() == 14.);
    CHECK(!A.get_entry(0, 0).has_value());
    CHECK(!A.get_entry(4, 0).has_value());
    CHECK(!A.get_entry(2, 2).has_value());
    CHECK(!A.get_entry(1, 3).has_value());
    CHECK(!A.get_entry(2, 3).has_value());
    CHECK(!A.get_entry(4, 3).has_value());
    CHECK(!A.get_entry(3, 4).has_value());

    CscMatrix S{{0.0, 3.0, 6.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, {0.0, 4.0, 7.0, 8.0},
                {2.0, 5.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    CscMatrix B{{0.0, 3.0, -6.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, {0.0, 4.0, 7.0, -8.0},
                {2.0, 5.0, 10.0, 0.0}, {0.0, 0.0, 0.0, 11.0}};
    S.set_entry(0, 2, -6.0);
    S.set_entry(2, 3, -8.0);
    S.set_entry(3, 2, 10.0);
    S.set_entry(4, 3, 11.0);
    CHECK(S == B);
}

static void test_csc_index_to_coord() {
    CscMatrix A{{0.0, 4.0, 0.0, 0.0, 12.0}, {1.0, 5.0, 0.0, 0.0, 0.0}, {0.0, 6.0, 0.0, 0.0, 13.0},
                {2.0, 7.0, 10.0, 0.0, 0.0}, {0.0, 8.0, 11.0, 0.0, 14.0}, {3.0, 9.0, 0.0, 0.0, 0.0}};
    std::vector<std::pair<size_t, size_t>> expect = {
        {1, 0}, {3, 0}, {5, 0}, {0, 1}, {1, 1}, {2, 1}, {3, 1},
        {4, 1}, {5, 1}, {3, 2}, {4, 2}, {0, 4}, {2, 4}, {4, 4}};
    for (size_t i = 0; i < expect.size(); ++i) {
        CHECK(A.index_to_coord(i) == expect[i]);
    }
}

static void test_transpose() {
    CscMatrix A{{1., 0., 0.}, {2., 4., 0.}, {3., 5., 6.}};
    CscMatrix T{{1., 2., 3.}, {0., 4., 5.}, {0., 0., 6.}};
    CscMatrix B = A.transposed();
    CHECK(B == T);
}

static void test_triplets() {
    CscMatrix A{{1., 0., 0., 5.}, {0., 0., 3., 0.}, {2., 0., 4., 0.}};

    std::vector<size_t> cols = {0, 0, 2, 2, 3};
    std::vector<size_t> rows = {0, 2, 1, 2, 0};
    std::vector<double> vals = {1., 2., 3., 4., 5.};

    auto [I, J, V] = A.findnz();
    CHECK(I == rows);
    CHECK(J == cols);
    CHECK(V == vals);

    CscMatrix B = CscMatrix::new_from_triplets(3, 4, rows, cols, vals);
    CHECK(A == B);

    // wrong order
    std::vector<size_t> cols2 = {2, 0, 2, 0, 3};
    std::vector<size_t> rows2 = {2, 2, 1, 0, 0};
    std::vector<double> vals2 = {4., 2., 3., 1., 5.};
    CscMatrix B2 = CscMatrix::new_from_triplets(3, 4, rows2, cols2, vals2);
    CHECK(A == B2);

    // repeated entries, unsorted
    CscMatrix C{{0, 0, 0}, {-20, 0, 0}, {-20, -20, 0}};
    std::vector<size_t> rows3 = {1, 2, 2, 1, 2, 2};
    std::vector<size_t> cols3 = {0, 0, 1, 0, 0, 1};
    std::vector<double> vals3 = {-10, -10, -10, -10, -10, -10};
    CscMatrix B3 = CscMatrix::new_from_triplets(3, 3, rows3, cols3, vals3);
    CHECK(C == B3);
}

static void test_dropzeros() {
    CscMatrix A{{0.0, 3.0, 6.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, {0.0, 4.0, 7.0, 8.0},
                {2.0, 5.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    CscMatrix B{{0.0, 3.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, {0.0, 4.0, 0.0, 0.0},
                {0.0, 5.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}};
    int dropped[4] = {2, 6, 7, 8};
    for (int idx : dropped) {
        A.nzval[idx - 1] = 0.0;
    }
    size_t count = A.dropzeros();
    CHECK(count == 4);
    CHECK(A == B);
    CHECK(B.dropzeros() == 0);
}

static void test_sort_and_dedup() {
    {
        CscMatrix A(4, 3, {0, 2, 4, 5}, {3, 1, 4, 2, 2}, {2.0, 3.0, 1.0, 4.0, 5.0});
        A.canonicalize();
        CHECK((A.rowval == std::vector<size_t>{1, 3, 2, 4, 2}));
        CHECK((A.nzval == std::vector<double>{3.0, 2.0, 4.0, 1.0, 5.0}));
    }
    {
        CscMatrix A(4, 2, {0, 2, 4}, {1, 1, 2, 4}, {3.0, 2.0, 1.0, 4.0});
        A.canonicalize();
        CHECK((A.colptr == std::vector<size_t>{0, 1, 3}));
        CHECK((A.rowval == std::vector<size_t>{1, 2, 4}));
        CHECK((A.nzval == std::vector<double>{5.0, 1.0, 4.0}));
    }
    {
        CscMatrix A(4, 3, {0, 3, 4, 7}, {2, 1, 1, 4, 3, 4, 3}, {1., 2., 3., 4., 5., 6., 7.});
        A.canonicalize();
        CHECK((A.colptr == std::vector<size_t>{0, 2, 3, 5}));
        CHECK((A.rowval == std::vector<size_t>{1, 2, 4, 3, 4}));
        CHECK((A.nzval == std::vector<double>{5.0, 1.0, 4.0, 12.0, 6.0}));
    }
}

static void test_symv() {
    CscMatrix Aup{{4.0, -3.0, 7.0, 0.0}, {0.0, 8.0, -1.0, 0.0}, {0.0, 0.0, 2.0, -3.0}, {0.0, 0.0, 0.0, 1.0}};
    CscMatrix Alo = Aup.transposed();

    std::vector<double> x = {1., 2., -3., -4.};
    double a = -2., b = 3.;
    std::vector<double> expect = {46.0, -29.0, -25.0, -4.0};

    for (auto *M : {&Aup, &Alo}) {
        std::vector<double> y = {0., 1., -1., 2.};
        M->symv(M == &Aup ? MatrixTriangle::Triu : MatrixTriangle::Tril, y, x, a, b);
        CHECK(vecmath::norm_inf_diff(y, expect) == 0.0);
    }
}

static void test_quad_form() {
    // symmetric M = [[2,1,0],[1,2,1],[0,1,2]] stored triu
    CscMatrix M{{2., 1., 0.}, {0., 2., 1.}, {0., 0., 2.}};
    std::vector<double> xv = {1., 2., 3.};
    std::vector<double> yv = {4., 5., 6.};
    // y'Mx computed dense: Mx = [4, 8, 8]; y'Mx = 16+40+48 = 104
    double qf = M.quad_form(MatrixTriangle::Triu, yv, xv);
    CHECK(std::fabs(qf - 104.0) < 1e-12);
}

static void test_concatenate() {
    CscMatrix A{{1., 3.}, {2., 4.}};
    CscMatrix B{{5., 7.}, {6., 8.}};

    CscMatrix C = CscMatrix::hcat(A, B);
    CscMatrix Ctest{{1., 3., 5., 7.}, {2., 4., 6., 8.}};
    CHECK(C == Ctest);

    C = CscMatrix::vcat(A, B);
    Ctest = CscMatrix{{1., 3.}, {2., 4.}, {5., 7.}, {6., 8.}};
    CHECK(C == Ctest);

    C = CscMatrix::hvcat({{&A, &B}, {&B, &A}});
    Ctest = CscMatrix{{1., 3., 5., 7.}, {2., 4., 6., 8.}, {5., 7., 1., 3.}, {6., 8., 2., 4.}};
    CHECK(C == Ctest);

    C = CscMatrix::blockdiag({&A, &B});
    Ctest = CscMatrix{{1., 3., 0., 0.}, {2., 4., 0., 0.}, {0., 0., 5., 7.}, {0., 0., 6., 8.}};
    CHECK(C == Ctest);
}

static void test_count_diagonal_entries() {
    CscMatrix A1{{1., 2., 3.}, {0., 0., 4.}, {0., 0., 1.}};
    CHECK(A1.count_diagonal_entries(MatrixTriangle::Triu) == 2);
    CscMatrix A2{{1., 0., 3.}, {0., 4., 4.}, {0., 0., 1.}};
    CHECK(A2.count_diagonal_entries(MatrixTriangle::Triu) == 3);
    CscMatrix Z = CscMatrix::zeros(5, 5);
    CHECK(Z.count_diagonal_entries(MatrixTriangle::Triu) == 0);

    CscMatrix B1{{1., 0., 0.}, {2., 0., 0.}, {3., 4., 1.}};
    CHECK(B1.count_diagonal_entries(MatrixTriangle::Tril) == 2);
    CscMatrix B2{{1., 0., 0.}, {0., 4., 0.}, {3., 4., 1.}};
    CHECK(B2.count_diagonal_entries(MatrixTriangle::Tril) == 3);
}

int main() {
    test_scalarmath();
    test_permute();
    test_csc_basic();
    test_csc_get_set_entry();
    test_csc_index_to_coord();
    test_transpose();
    test_triplets();
    test_dropzeros();
    test_sort_and_dedup();
    test_symv();
    test_quad_form();
    test_concatenate();
    test_count_diagonal_entries();

    if (failures == 0) {
        std::printf("test_algebra: OK\n");
        return 0;
    }
    std::printf("test_algebra: %d FAILURES\n", failures);
    return 1;
}
