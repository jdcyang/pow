// Port of unit tests from Clarabel.rs src/qdldl/test.rs
#include "clarabel/qdldl.hpp"
#include "clarabel/qdldl_internal.hpp"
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

static CscMatrix test_matrix_4x4() {
    // A =
    //[ 8.0  -3.0   2.0    . ]
    //[  .    8.0  -1.0    . ]
    //[  .     .    8.0  -1.0]
    //[  .     .     .    1.0]
    return CscMatrix(4, 4, {0, 1, 3, 6, 8}, {0, 0, 1, 0, 1, 2, 2, 3},
                     {8., -3., 8., 2., -1., 8., -1., 1.});
}

static double inf_norm_diff(std::span<const double> a, std::span<const double> b) {
    return vecmath::norm_inf_diff(a, b);
}

static void test_invperm() {
    std::vector<size_t> perm = {3, 0, 2, 1};
    bool ok = true;
    try {
        qdldl_internal::invperm_checked(perm);
    } catch (...) {
        ok = false;
    }
    CHECK(ok);

    try {
        qdldl_internal::invperm_checked({3, 0, 2, 0}); // repeated index
        CHECK(false);
    } catch (const QDLDLError &) {
    }
    try {
        qdldl_internal::invperm_checked({4, 0, 2, 1}); // index too big
        CHECK(false);
    } catch (const QDLDLError &) {
    }
}

static void test_permute() {
    std::vector<size_t> perm = {3, 0, 2, 1};
    std::vector<double> b = {1., 2., 3., 4.};
    std::vector<double> x(4, 0.);
    std::vector<double> y(4, 0.);

    permute(x, b, perm);
    CHECK((x == std::vector<double>{4., 1., 3., 2.}));

    ipermute(y, x, perm);
    CHECK(y == b);
}

static void test_solve_from_factors() {
    // L =
    //[ .    .     .    . ]
    //[1.0   .     .    . ]
    //[2.0  1.0    .    . ]
    //[ .   7.0  -3.0   . ]
    std::vector<size_t> Lp = {0, 2, 4, 5, 5};
    std::vector<size_t> Li = {1, 2, 2, 3, 3};
    std::vector<double> Lx = {1., 2., 1., 7., -3.};
    std::vector<double> dinv = {0.25, -1.0, -0.5, 1.0};
    std::vector<double> x = {-3., 2., 1., 4.};

    std::vector<double> b = {-3., -1., -3., 15.};
    qdldl_internal::lsolve(Lp, Li, Lx, b);
    CHECK(b == x);

    b = {1., 31., -11., 4.};
    qdldl_internal::ltsolve(Lp, Li, Lx, b);
    CHECK(b == x);

    b = {4., -27., -1., -279.};
    qdldl_internal::solve(Lp, Li, Lx, dinv, b);
    CHECK(b == x);
}

static void test_etree() {
    size_t n = 4;
    CscMatrix A = test_matrix_4x4();
    std::vector<size_t> Lnz(n), iwork(3 * n), etree(n);
    qdldl_internal::etree(A.nrows(), A.colptr, A.rowval, iwork, Lnz, etree);
    const size_t UNKNOWN = std::numeric_limits<size_t>::max();
    CHECK((etree == std::vector<size_t>{1, 2, 3, UNKNOWN}));
}

static void test_permute_symmetric() {
    // no permutation at all
    CscMatrix A = test_matrix_4x4();
    std::vector<size_t> iperm = {0, 1, 2, 3};
    auto [P, AtoPAPt] = qdldl_internal::permute_symmetric(A, iperm);

    CHECK(A.colptr == P.colptr);
    CHECK(A.rowval == P.rowval);
    CHECK(A.nzval == P.nzval);
    std::vector<size_t> linearidx(AtoPAPt.size());
    std::iota(linearidx.begin(), linearidx.end(), size_t{0});
    CHECK(linearidx == AtoPAPt);

    // with a permutation.  NB: entries are not ordered by increasing
    // row number within each column
    CscMatrix A2 = test_matrix_4x4();
    for (size_t i = 0; i < A2.nzval.size(); ++i) {
        A2.nzval[i] = static_cast<double>(i) + 1.;
    }

    std::vector<size_t> perm = {2, 3, 0, 1};
    auto iperm2 = qdldl_internal::invperm_checked(perm);
    auto [P2, _] = qdldl_internal::permute_symmetric(A2, iperm2);

    CHECK((P2.colptr == std::vector<size_t>{0, 1, 3, 5, 8}));
    CHECK((P2.rowval == std::vector<size_t>{0, 0, 1, 2, 0, 2, 3, 0}));
    CHECK((P2.nzval == std::vector<double>{6.0, 7.0, 8.0, 1.0, 4.0, 2.0, 3.0, 5.0}));
}

static void test_solve_basic() {
    CscMatrix A = test_matrix_4x4();

    // no permutation
    QDLDLSettings opts;
    opts.perm = std::vector<size_t>{0, 1, 2, 3};
    QDLDLFactorisation factors(A, opts);
    std::vector<double> x = {1., -2., 3., -4.};
    std::vector<double> b = {20.0, -22.0, 32.0, -7.0};
    factors.solve(b);
    CHECK(inf_norm_diff(x, b) <= 1e-8);

    // all defaults, including amd
    QDLDLFactorisation factors2(A);
    b = {20.0, -22.0, 32.0, -7.0};
    factors2.solve(b);
    CHECK(inf_norm_diff(x, b) <= 1e-8);

    // user specified permutation
    QDLDLSettings opts2;
    opts2.perm = std::vector<size_t>{3, 0, 2, 1};
    QDLDLFactorisation factors3(A, opts2);
    b = {20.0, -22.0, 32.0, -7.0};
    factors3.solve(b);
    CHECK(inf_norm_diff(x, b) <= 1e-8);
}

static void test_solve_logical_refactor() {
    CscMatrix A = test_matrix_4x4();
    QDLDLSettings opts;
    opts.logical = true;
    QDLDLFactorisation factors(A, opts);
    CHECK(factors.symbolic());
    std::vector<double> x = {1., -2., 3., -4.};
    std::vector<double> b = {20.0, -22.0, 32.0, -7.0};
    bool ok = true;
    try {
        factors.refactor();
    } catch (...) {
        ok = false;
    }
    CHECK(ok);
    factors.solve(b);
    CHECK(inf_norm_diff(x, b) <= 1e-8);
}

static void test_bad_numeric_pivot() {
    QDLDLSettings opts;
    opts.regularize_enable = false;

    {
        CscMatrix A = test_matrix_4x4();
        A.nzval[0] = 0.;
        bool threw = false;
        try {
            QDLDLFactorisation f(A, opts);
        } catch (const QDLDLError &e) {
            threw = (e.kind == QDLDLErrorKind::ZeroPivot);
        }
        CHECK(threw);
    }
    {
        CscMatrix A = test_matrix_4x4();
        A.nzval.back() = 0.;
        bool threw = false;
        try {
            QDLDLFactorisation f(A, opts);
        } catch (const QDLDLError &e) {
            threw = (e.kind == QDLDLErrorKind::ZeroPivot);
        }
        CHECK(threw);
    }
}

static void test_lower_triangular_error() {
    QDLDLSettings opts;
    opts.logical = true;
    CscMatrix A{{1.0, 3.0, 5.0}, {2.0, 3.0, 6.0}, {1.0, 4.0, 7.0}};
    bool threw = false;
    try {
        QDLDLFactorisation f(A, opts);
    } catch (const QDLDLError &) {
        threw = true;
    }
    CHECK(threw);
}

static void test_zero_column_error() {
    QDLDLSettings opts;
    opts.logical = true;
    CscMatrix A{{1.0, 0.0, 5.0}, {0.0, 0.0, 6.0}, {1.0, 0.0, 7.0}};
    bool threw = false;
    try {
        QDLDLFactorisation f(A, opts);
    } catch (const QDLDLError &) {
        threw = true;
    }
    CHECK(threw);
}

int main() {
    test_invperm();
    test_permute();
    test_solve_from_factors();
    test_etree();
    test_permute_symmetric();
    test_solve_basic();
    test_solve_logical_refactor();
    test_bad_numeric_pivot();
    test_lower_triangular_error();
    test_zero_column_error();

    if (failures == 0) {
        std::printf("test_qdldl: OK\n");
        return 0;
    }
    std::printf("test_qdldl: %d FAILURES\n", failures);
    return 1;
}
