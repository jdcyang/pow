// Tests for the C++ port of the Rust `amd` crate (SuiteSparse AMD).
#include "clarabel/amd.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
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

static bool is_valid_perm(const std::vector<size_t>& p) {
    std::vector<size_t> seen(p.size(), 0);
    for (size_t v : p) {
        if (v >= p.size() || seen[v] != 0) {
            return false;
        }
        seen[v] = 1;
    }
    return true;
}

static void check_perm_pair(const std::vector<size_t>& perm, const std::vector<size_t>& iperm) {
    CHECK(perm.size() == iperm.size());
    CHECK(is_valid_perm(perm));
    CHECK(is_valid_perm(iperm));
    for (size_t k = 0; k < perm.size(); ++k) {
        CHECK(iperm[perm[k]] == k);
    }
    for (size_t j = 0; j < iperm.size(); ++j) {
        CHECK(perm[iperm[j]] == j);
    }
}

// The 4x4 QDLDL test matrix.
static void test_qdldl_4x4() {
    size_t n = 4;
    std::vector<size_t> Ap = {0, 1, 3, 6, 8};
    std::vector<size_t> Ai = {0, 0, 1, 0, 1, 2, 2, 3};
    amd::Control control{10.0 * 1.5, true};

    amd::OrderResult res = amd::order(n, Ap, Ai, control);

    CHECK(res.info.status == amd::Status::OK);
    CHECK((res.perm == std::vector<size_t>{3, 0, 1, 2}));
    CHECK((res.iperm == std::vector<size_t>{1, 2, 3, 0}));
}

// Port of src/bin/simple.rs from the Rust crate (expected output documented there).
static void test_simple_5x5() {
    size_t n = 5;
    std::vector<size_t> Ap = {0, 2, 6, 10, 12, 14};
    std::vector<size_t> Ai = {0, 1, 0, 1, 2, 4, 1, 2, 3, 4, 2, 3, 1, 4};
    amd::Control control; // default: dense = 10.0, aggressive = true

    amd::OrderResult res = amd::order(n, Ap, Ai, control);

    CHECK(res.info.status == amd::Status::OK);
    CHECK((res.perm == std::vector<size_t>{0, 3, 2, 4, 1}));
    CHECK((res.iperm == std::vector<size_t>{0, 4, 2, 1, 3}));
}

// The symmetric can_24 Harwell/Boeing matrix from src/bin/order.rs.
static const std::vector<size_t> can24_Ap = {
    0, 9, 15, 21, 27, 33, 39, 48, 57, 61, 70, 76, 82, 88, 94, 100, 106, 110, 119, 128, 137,
    143, 152, 156, 160};
static const std::vector<size_t> can24_Ai = {
    0, 5, 6, 12, 13, 17, 18, 19, 21, // column 0
    1, 8, 9, 13, 14, 17, // column 1
    2, 6, 11, 20, 21, 22, // column 2
    3, 7, 10, 15, 18, 19, // column 3
    4, 7, 9, 14, 15, 16, // column 4
    0, 5, 6, 12, 13, 17, // column 5
    0, 2, 5, 6, 11, 12, 19, 21, 23, // column 6
    3, 4, 7, 9, 14, 15, 16, 17, 18, // column 7
    1, 8, 9, 14, // column 8
    1, 4, 7, 8, 9, 13, 14, 17, 18, // column 9
    3, 10, 18, 19, 20, 21, // column 10
    2, 6, 11, 12, 21, 23, // column 11
    0, 5, 6, 11, 12, 23, // column 12
    0, 1, 5, 9, 13, 17, // column 13
    1, 4, 7, 8, 9, 14, // column 14
    3, 4, 7, 15, 16, 18, // column 15
    4, 7, 15, 16, // column 16
    0, 1, 5, 7, 9, 13, 17, 18, 19, // column 17
    0, 3, 7, 9, 10, 15, 17, 18, 19, // column 18
    0, 3, 6, 10, 17, 18, 19, 20, 21, // column 19
    2, 10, 19, 20, 21, 22, // column 20
    0, 2, 6, 10, 11, 19, 20, 21, 22, // column 21
    2, 20, 21, 22, // column 22
    6, 11, 12, 23, // column 23
};

static void test_can24() {
    amd::Control control;
    amd::OrderResult res = amd::order(24, can24_Ap, can24_Ai, control);

    CHECK(res.info.status == amd::Status::OK);
    CHECK(res.perm.size() == 24);
    CHECK(res.iperm.size() == 24);
    check_perm_pair(res.perm, res.iperm);
}

// The jumbled can_24 matrix from src/bin/jumbled.rs: unsorted columns with
// duplicate entries, same symmetrized pattern as can_24.
static void test_jumbled_can24() {
    size_t n = 24;
    std::vector<size_t> Ap = {0, 9, 14, 20, 28, 33, 37, 44, 53, 58, 63, 63, 66, 69, 72, 75, 78,
                              82, 86, 91, 97, 101, 112, 112, 116};
    std::vector<size_t> Ai = {
        0, 17, 18, 21, 5, 12, 5, 0, 13, // column: 0
        14, 1, 8, 13, 17, // column: 1
        2, 20, 11, 6, 11, 22, // column: 2
        3, 3, 10, 7, 18, 18, 15, 19, // column: 3
        7, 9, 15, 14, 16, // column: 4
        5, 13, 6, 17, // column: 5
        5, 0, 11, 6, 12, 6, 23, // column: 6
        3, 4, 9, 7, 14, 16, 15, 17, 18, // column: 7
        1, 9, 14, 14, 14, // column: 8
        7, 13, 8, 1, 17, // column: 9
        // column: 10 (empty)
        2, 12, 23, // column: 11
        5, 11, 12, // column: 12
        0, 13, 17, // column: 13
        1, 9, 14, // column: 14
        3, 15, 16, // column: 15
        16, 4, 4, 15, // column: 16
        13, 17, 19, 17, // column: 17
        15, 17, 19, 9, 10, // column: 18
        17, 19, 20, 0, 6, 10, // column: 19
        22, 10, 20, 21, // column: 20
        6, 2, 10, 19, 20, 11, 21, 22, 22, 22, 22, // column: 21
        // column: 22 (empty)
        12, 11, 12, 23, // column: 23
    };
    amd::Control control;

    amd::OrderResult res = amd::order(n, Ap, Ai, control);
    CHECK(res.info.status == amd::Status::OkButJumbled);
    check_perm_pair(res.perm, res.iperm);

    // Same symmetrized pattern as can_24: must produce the same permutation.
    amd::OrderResult sorted = amd::order(24, can24_Ap, can24_Ai, control);
    CHECK(res.perm == sorted.perm);
    CHECK(res.iperm == sorted.iperm);
}

// 10x10 2D grid graph Laplacian (100 nodes, 5-point stencil).
static void test_grid_laplacian() {
    const size_t m = 10;
    const size_t n = m * m;
    std::vector<size_t> Ap;
    std::vector<size_t> Ai;
    Ap.reserve(n + 1);
    Ap.push_back(0);
    for (size_t j = 0; j < n; ++j) {
        size_t r = j / m, c = j % m;
        std::vector<size_t> rows;
        rows.push_back(j); // diagonal
        if (c > 0) rows.push_back(j - 1);
        if (c + 1 < m) rows.push_back(j + 1);
        if (r > 0) rows.push_back(j - m);
        if (r + 1 < m) rows.push_back(j + m);
        std::sort(rows.begin(), rows.end());
        for (size_t i : rows) {
            Ai.push_back(i);
        }
        Ap.push_back(Ai.size());
    }

    amd::Control control;
    amd::OrderResult res = amd::order(n, Ap, Ai, control);

    CHECK(res.info.status == amd::Status::OK);
    CHECK(res.perm.size() == n);
    CHECK(res.iperm.size() == n);
    check_perm_pair(res.perm, res.iperm);
}

// Invalid input must throw std::runtime_error.
static void test_invalid() {
    amd::Control control;

    // Ap[0] != 0.
    {
        std::vector<size_t> Ap = {1, 1, 2};
        std::vector<size_t> Ai = {0};
        bool threw = false;
        try {
            amd::order(2, Ap, Ai, control);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    // Column pointers not ascending.
    {
        std::vector<size_t> Ap = {0, 2, 1};
        std::vector<size_t> Ai = {0, 1};
        bool threw = false;
        try {
            amd::order(2, Ap, Ai, control);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    // Row index out of range.
    {
        std::vector<size_t> Ap = {0, 1, 2};
        std::vector<size_t> Ai = {0, 5};
        bool threw = false;
        try {
            amd::order(2, Ap, Ai, control);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

// n = 0 is allowed and returns empty permutations.
static void test_empty() {
    amd::Control control;
    std::vector<size_t> Ap = {0};
    std::vector<size_t> Ai;
    amd::OrderResult res = amd::order(0, Ap, Ai, control);
    CHECK(res.perm.empty());
    CHECK(res.iperm.empty());
    CHECK(res.info.status == amd::Status::OK);
}

int main() {
    test_qdldl_4x4();
    test_simple_5x5();
    test_can24();
    test_jumbled_can24();
    test_grid_laplacian();
    test_invalid();
    test_empty();

    if (failures == 0) {
        std::printf("test_amd: OK\n");
        return 0;
    }
    std::printf("test_amd: %d FAILURES\n", failures);
    return 1;
}
