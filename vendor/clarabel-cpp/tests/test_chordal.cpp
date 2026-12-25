// Port of unit tests from Clarabel.rs src/solver/chordal (disjoint_set_union.rs,
// augment_compact.rs) plus graph-level tests of ChordalInfo decomposition,
// augmentation and reverse mapping on hand-built sparsity patterns and on
// the sample problem from Clarabel.rs tests/sdp_chordal.rs.
#include "clarabel/algebra/dense_factorizations.hpp"
#include "clarabel/solver/chordal/chordal_info.hpp"
#include "clarabel/solver/chordal/decomp_utils.hpp"
#include "clarabel/solver/chordal/merge.hpp"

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

#define CHECK_NEAR(a, b, tol)                                                                      \
    do {                                                                                           \
        if (std::fabs((a) - (b)) > (tol)) {                                                        \
            std::printf("FAIL %s:%d: |%s - %s| = %g > %g\n", __FILE__, __LINE__, #a, #b,           \
                        std::fabs((a) - (b)), static_cast<double>(tol));                           \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

// ------------------------------------------------------------------
// ported Rust unit tests
// ------------------------------------------------------------------

static void test_disjoint_set_union() {
    // basic union operations
    {
        DisjointSetUnion dsu(5);
        dsu.do_union(0, 1);
        dsu.do_union(2, 3);
        dsu.do_union(1, 2);
        CHECK(dsu.in_same_set(0, 2));
        CHECK(dsu.in_same_set(1, 3));
        CHECK(dsu.in_same_set(0, 3));
        CHECK(!dsu.in_same_set(4, 2));
    }
    // entry union with itself
    {
        DisjointSetUnion dsu(5);
        dsu.do_union(0, 0);
        CHECK(dsu.in_same_set(0, 0));
    }
    // union with larger set
    {
        DisjointSetUnion dsu(10);
        dsu.do_union(0, 1);
        dsu.do_union(2, 3);
        dsu.do_union(1, 2);
        dsu.do_union(0, 4);
        dsu.do_union(5, 6);
        dsu.do_union(7, 8);
        dsu.do_union(4, 6);
        dsu.do_union(3, 8);
        CHECK(dsu.in_same_set(0, 6));
        CHECK(dsu.in_same_set(2, 7));
        CHECK(dsu.in_same_set(3, 4));
    }
    // in_same_set on elements in / not in the same set
    {
        DisjointSetUnion dsu(5);
        dsu.do_union(0, 1);
        CHECK(dsu.in_same_set(0, 1));
        CHECK(dsu.in_same_set(1, 0));
        CHECK(!dsu.in_same_set(0, 2));
        CHECK(!dsu.in_same_set(3, 4));
    }
    // root finding
    {
        DisjointSetUnion dsu(5);
        dsu.do_union(0, 1);
        CHECK(dsu.root(1) == dsu.root(0));
        CHECK(dsu.root(3) == 3);

        DisjointSetUnion dsu2(10);
        dsu2.do_union(0, 1);
        dsu2.do_union(2, 3);
        dsu2.do_union(1, 2);
        size_t common = dsu2.root(2);
        CHECK(dsu2.root(0) == common);
        CHECK(dsu2.root(1) == common);
        CHECK(dsu2.root(2) == common);
        CHECK(dsu2.root(3) == common);
        CHECK(dsu2.root(4) == 4);
    }
}

static void test_alternating_sequence() {
    size_t Annz = 2;
    size_t n_overlaps = 2;
    size_t Aa_nnz = Annz + 2 * n_overlaps;
    auto Aa_V = chordal_internal::alternating_sequence(Aa_nnz, Annz);
    CHECK((Aa_V == std::vector<FloatT>{1., 1., 1., -1., 1., -1.}));
}

// ------------------------------------------------------------------
// block-arrow test problem
//
// Single NonnegativeCone(1) plus a 4x4 PSD cone whose aggregate sparsity
// pattern in [A;b] is a block arrow (dense diagonal, dense first row/col).
// The graph is a star with center vertex 0, which chordally decomposes into
// three 2x2 cliques {0, j}, j = 1..3, with overlaps {0} between them.
// ------------------------------------------------------------------

struct ArrowProblem {
    CscMatrix A; // 11 x 2
    std::vector<FloatT> b = std::vector<FloatT>(11, 0.0);
    std::vector<SupportedConeT> cones;
    CscMatrix P; // 2 x 2
    std::vector<FloatT> q = {1.0, 2.0};
    size_t n = 2;
    size_t m = 11;

    ArrowProblem()
        : A(11, 2, {0, 7, 8}, {1, 2, 3, 4, 6, 7, 10, 0},
            {-1., -1., -1., -1., -1., -1., -1., 1.}),
          P(CscMatrix::identity(2)) {
        b[0] = 1.0;
        cones = {SupportedConeT::NonnegativeConeT(1), SupportedConeT::PSDTriangleConeT(4)};
    }
};

static DefaultSettings arrow_settings(const std::string &merge_method, bool compact,
                                      bool complete_dual) {
    DefaultSettings settings;
    settings.chordal_decomposition_merge_method = merge_method;
    settings.chordal_decomposition_compact = compact;
    settings.chordal_decomposition_complete_dual = complete_dual;
    return settings;
}

static void test_arrow_counts() {
    ArrowProblem prob;

    for (const char *method : {"clique_graph", "none"}) {
        ChordalInfo ci(prob.A, prob.b, prob.cones, arrow_settings(method, true, true));
        CHECK(ci.is_decomposed());
        CHECK(ci.init_cone_count() == 2);
        CHECK(ci.init_psd_cone_count() == 1);
        CHECK(ci.decomposable_cone_count() == 1);
        // three 2x2 cliques {0,j}, no merges (cubic weights are negative)
        CHECK(ci.final_psd_cones_added() == 2);
        CHECK(ci.premerge_psd_cones_added() == 2);
        CHECK(ci.final_cone_count() == 4);
        CHECK(ci.final_psd_cone_count() == 3);
        CHECK(ci.premerge_psd_cone_count() == 3);
        // dim = 1 (NN) + 3*triangular_number(2); overlaps = 2*triangular_number(1)
        auto [dim, overlaps] = ci.get_decomposed_dim_and_overlaps();
        CHECK(dim == 10);
        CHECK(overlaps == 2);
    }

    // parent_child merging re-merges the whole star into one clique, so the
    // cone is not (usefully) decomposed
    {
        ChordalInfo ci(prob.A, prob.b, prob.cones, arrow_settings("parent_child", true, true));
        CHECK(!ci.is_decomposed());
    }
}

static void test_dense_not_decomposed() {
    // dense 4x4 PSD cone: all svec rows active
    std::vector<size_t> rowval(10);
    std::iota(rowval.begin(), rowval.end(), size_t{0});
    CscMatrix A(10, 1, {0, 10}, rowval, std::vector<FloatT>(10, -1.0));
    std::vector<FloatT> b(10, 0.0);
    std::vector<SupportedConeT> cones = {SupportedConeT::PSDTriangleConeT(4)};

    for (const char *method : {"clique_graph", "none", "parent_child"}) {
        ChordalInfo ci(A, b, cones, arrow_settings(method, true, true));
        CHECK(!ci.is_decomposed());
    }
}

static void test_arrow_augment_compact() {
    ArrowProblem prob;
    auto settings = arrow_settings("clique_graph", true, true);
    ChordalInfo ci(prob.A, prob.b, prob.cones, settings);
    CHECK(ci.is_decomposed());

    auto [P_new, q_new, A_new, b_new, cones_new] =
        ci.decomp_augment(prob.P, prob.q, prob.A, prob.b, settings);

    CHECK(P_new.nrows() == 4 && P_new.ncols() == 4);
    CHECK(q_new.size() == 4);
    CHECK(A_new.nrows() == 10);
    CHECK(A_new.ncols() == 4); // 2 original + 2 overlap columns
    CHECK(A_new.nnz() == prob.A.nnz() + 4);
    CHECK(b_new.size() == 10);
    CHECK(b_new[0] == 1.0);

    std::vector<SupportedConeT> expected = {
        SupportedConeT::NonnegativeConeT(1), SupportedConeT::PSDTriangleConeT(2),
        SupportedConeT::PSDTriangleConeT(2), SupportedConeT::PSDTriangleConeT(2)};
    CHECK(cones_new == expected);
}

static void test_arrow_augment_standard() {
    ArrowProblem prob;
    auto settings = arrow_settings("clique_graph", false, true);
    ChordalInfo ci(prob.A, prob.b, prob.cones, settings);
    CHECK(ci.is_decomposed());

    auto [P_new, q_new, A_new, b_new, cones_new] =
        ci.decomp_augment(prob.P, prob.q, prob.A, prob.b, settings);

    // H is (11 x 10): one column per decomposed svec entry
    CHECK(P_new.nrows() == 12 && P_new.ncols() == 12);
    CHECK(q_new.size() == 12);
    CHECK(A_new.nrows() == 21); // 11 + 10
    CHECK(A_new.ncols() == 12); // 2 + 10
    CHECK(b_new.size() == 21);

    std::vector<SupportedConeT> expected = {
        SupportedConeT::ZeroConeT(11), SupportedConeT::NonnegativeConeT(1),
        SupportedConeT::PSDTriangleConeT(2), SupportedConeT::PSDTriangleConeT(2),
        SupportedConeT::PSDTriangleConeT(2)};
    CHECK(cones_new == expected);
}

// probe the reverse map of a compact decomposition by
// feeding basis vectors e_k through decomp_reverse with complete_dual off
static std::vector<std::vector<FloatT>>
probe_reverse_map(const ChordalInfo &ci, const std::vector<SupportedConeT> &cones_new,
                  size_t n_init, size_t m_init, size_t m_dec, const DefaultSettings &settings) {
    std::vector<std::vector<FloatT>> R(m_init, std::vector<FloatT>(m_dec, 0.0));
    for (size_t k = 0; k < m_dec; ++k) {
        DefaultVariables old;
        old.x.assign(n_init, 0.0);
        old.s.assign(m_dec, 0.0);
        old.z.assign(m_dec, 0.0);
        old.s[k] = 1.0;
        DefaultVariables nv = ci.decomp_reverse(old, cones_new, settings);
        for (size_t r = 0; r < m_init; ++r) {
            R[r][k] = nv.s[r];
        }
    }
    return R;
}

// probe the reverse map of a standard decomposition (feeds e_k via s[m..])
static std::vector<std::vector<FloatT>>
probe_reverse_map_standard(const ChordalInfo &ci, size_t lenH, size_t n_init, size_t m_init,
                           const std::vector<SupportedConeT> &cones_std,
                           const DefaultSettings &settings) {
    std::vector<std::vector<FloatT>> R(m_init, std::vector<FloatT>(lenH, 0.0));
    for (size_t k = 0; k < lenH; ++k) {
        DefaultVariables old;
        old.x.assign(n_init, 0.0);
        old.s.assign(m_init + lenH, 0.0);
        old.z.assign(m_init + lenH, 0.0);
        old.s[m_init + k] = 1.0;
        DefaultVariables nv = ci.decomp_reverse(old, cones_std, settings);
        for (size_t r = 0; r < m_init; ++r) {
            R[r][k] = nv.s[r];
        }
    }
    return R;
}

// The compact and standard forms lay out the decomposed vector clique by
// clique in opposite (descending/ascending) topological order.  Match the
// columns of the two probed reverse maps; returns perm with perm[c] giving
// the standard-layout column of compact-layout column c.
static std::vector<size_t> match_columns(const std::vector<std::vector<FloatT>> &R_c,
                                         const std::vector<std::vector<FloatT>> &R_s) {
    size_t m = R_c.size();
    size_t ncol = R_c[0].size();
    std::vector<size_t> perm(ncol, SIZE_MAX);
    std::vector<char> used(R_s[0].size(), false);
    for (size_t c = 0; c < ncol; ++c) {
        for (size_t k = 0; k < R_s[0].size(); ++k) {
            if (used[k]) {
                continue;
            }
            bool eq = true;
            for (size_t r = 0; r < m; ++r) {
                if (R_c[r][c] != R_s[r][k]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                perm[c] = k;
                used[k] = true;
                break;
            }
        }
        CHECK(perm[c] != SIZE_MAX);
    }
    return perm;
}

static void test_arrow_reverse_structure() {
    ArrowProblem prob;
    auto settings = arrow_settings("clique_graph", true, false);
    ChordalInfo ci(prob.A, prob.b, prob.cones, settings);
    CHECK(ci.is_decomposed());
    auto [P_new, q_new, A_new, b_new, cones_new] =
        ci.decomp_augment(prob.P, prob.q, prob.A, prob.b, settings);

    auto R = probe_reverse_map(ci, cones_new, prob.n, prob.m, 10, settings);

    // every decomposed entry maps to exactly one original row
    for (size_t c = 0; c < 10; ++c) {
        FloatT colsum = 0.0;
        for (size_t r = 0; r < 11; ++r) {
            colsum += R[r][c];
        }
        CHECK_NEAR(colsum, 1.0, 1e-14);
    }
    // NN cone row: identity at column 0
    CHECK_NEAR(R[0][0], 1.0, 1e-14);
    // the (0,0) entry (global row 1) appears in all three cliques
    {
        FloatT rowsum = 0.0;
        for (size_t c = 0; c < 10; ++c) {
            rowsum += R[1][c];
        }
        CHECK_NEAR(rowsum, 3.0, 1e-14);
    }
    // other arrow pattern rows appear exactly once; fill rows are zero
    for (size_t r = 2; r < 11; ++r) {
        FloatT rowsum = 0.0;
        for (size_t c = 0; c < 10; ++c) {
            rowsum += R[r][c];
        }
        bool is_arrow_row = (r == 2 || r == 3 || r == 4 || r == 6 || r == 7 || r == 10);
        CHECK_NEAR(rowsum, is_arrow_row ? 1.0 : 0.0, 1e-14);
    }

    // cross-check compact vs standard reverse maps on a shared tail vector.
    // The standard form lays out cliques in ascending topological order, the
    // compact form in descending order, so map the layouts via a probe of
    // the standard reverse map.
    std::vector<FloatT> d = {0.7, 0.5, -1.0, 2.0, 0.25, 3.0, -0.75, 1.5, 0.125, -2.0};

    DefaultVariables old_c;
    old_c.x = {5.0, 6.0};
    old_c.s = d;
    old_c.z = d;
    DefaultVariables rev_c = ci.decomp_reverse(old_c, cones_new, settings);

    auto settings_std = arrow_settings("clique_graph", false, false);
    ChordalInfo ci_std(prob.A, prob.b, prob.cones, settings_std);
    auto [P2, q2, A2, b2, cones_std] =
        ci_std.decomp_augment(prob.P, prob.q, prob.A, prob.b, settings_std);

    auto R_std = probe_reverse_map_standard(ci_std, 10, prob.n, prob.m, cones_std, settings_std);
    auto perm = match_columns(R, R_std);
    std::vector<FloatT> d_std(10);
    for (size_t c = 0; c < 10; ++c) {
        d_std[perm[c]] = d[c];
    }

    DefaultVariables old_s;
    old_s.x = {5.0, 6.0};
    old_s.s.assign(11, 0.0);
    old_s.s.insert(old_s.s.end(), d_std.begin(), d_std.end());
    old_s.z = old_s.s;
    DefaultVariables rev_s = ci_std.decomp_reverse(old_s, cones_std, settings_std);

    // s maps agree completely between the two forms
    for (size_t r = 0; r < 11; ++r) {
        CHECK_NEAR(rev_c.s[r], rev_s.s[r], 1e-14);
    }
    CHECK((rev_c.x == std::vector<FloatT>{5.0, 6.0}));
    // z maps agree outside the overlap row (global row 1 = svec (0,0))
    for (size_t r = 0; r < 11; ++r) {
        if (r == 1) {
            continue;
        }
        CHECK_NEAR(rev_c.z[r], rev_s.z[r], 1e-14);
    }
    // standard form averages the three overlapping entries of z, while s
    // sums them; with s == z input tails we get z[1] == s[1]/3
    CHECK_NEAR(rev_s.z[1] * 3.0, rev_s.s[1], 1e-14);
    // compact form takes one of the clique values; it must equal the value
    // that one of the three contributing columns carries
    {
        // identify contributing columns from the probe (row 1 of R)
        std::vector<FloatT> contrib;
        for (size_t c = 0; c < 10; ++c) {
            if (R[1][c] == 1.0) {
                contrib.push_back(d[c]);
            }
        }
        CHECK(contrib.size() == 3);
        FloatT expect_s = contrib[0] + contrib[1] + contrib[2];
        CHECK_NEAR(rev_c.s[1], expect_s, 1e-14);
        CHECK_NEAR(rev_s.s[1], expect_s, 1e-14);
        CHECK_NEAR(rev_s.z[1], expect_s / 3.0, 1e-14);
        bool member = (rev_c.z[1] == contrib[0]) || (rev_c.z[1] == contrib[1]) ||
                      (rev_c.z[1] == contrib[2]);
        CHECK(member);
    }
}

static void test_arrow_psd_completion() {
    ArrowProblem prob;
    auto settings = arrow_settings("clique_graph", true, true);
    ChordalInfo ci(prob.A, prob.b, prob.cones, settings);
    auto [P_new, q_new, A_new, b_new, cones_new] =
        ci.decomp_augment(prob.P, prob.q, prob.A, prob.b, settings);

    // reverse map for lifting a consistent original z into decomposed form
    auto settings_probe = arrow_settings("clique_graph", true, false);
    auto R = probe_reverse_map(ci, cones_new, prob.n, prob.m, 10, settings_probe);

    // specified values on the arrow pattern: every 2x2 clique block
    // [[2, 0.5], [0.5, 2]] is positive definite
    std::vector<FloatT> z_orig(11, 0.0);
    z_orig[1] = 2.0;  // (0,0)
    z_orig[2] = 0.5;  // (0,1)
    z_orig[3] = 2.0;  // (1,1)
    z_orig[4] = 0.5;  // (0,2)
    z_orig[6] = 2.0;  // (2,2)
    z_orig[7] = 0.5;  // (0,3)
    z_orig[10] = 2.0; // (3,3)

    // lift: d[c] = z_orig[row(c)]
    std::vector<FloatT> d(10, 0.0);
    for (size_t c = 0; c < 10; ++c) {
        for (size_t r = 0; r < 11; ++r) {
            if (R[r][c] == 1.0) {
                d[c] = z_orig[r];
                break;
            }
        }
    }

    DefaultVariables old;
    old.x.assign(prob.n, 0.0);
    old.s.assign(10, 0.0);
    old.z = d;
    DefaultVariables nv = ci.decomp_reverse(old, cones_new, settings);

    // pattern entries are preserved by the completion
    for (size_t r : {1, 2, 3, 4, 6, 7, 10}) {
        CHECK_NEAR(nv.z[r], z_orig[r], 1e-10);
    }

    // the completed 4x4 matrix must be positive semidefinite
    DenseMatrix Z = DenseMatrix::zeros(4, 4);
    svec_to_mat(Z, std::span<const FloatT>(nv.z.data() + 1, 10));
    DenseMatrix Zcopy = Z;
    EigEngine eig(4);
    eig.eigvals(Zcopy);
    CHECK(eig.lambda.size() == 4);
    CHECK(eig.lambda.front() > -1e-9);
}


// ------------------------------------------------------------------
// merging behavior: two 4-cliques sharing 3 vertices plus a leaf clique
//
// graph on vertices 0..5: K4 on {0,1,2,3}, K4 on {1,2,3,4}, leaf edge
// {4,5}.  The cubic edge weight of the K4--K4 edge is 4^3+4^3-5^3 = 3 > 0,
// so clique_graph merging fuses them into a 5-clique; the remaining leaf
// clique {4,5} is not merged (weight 5^3+2^3-6^3 < 0).
// ------------------------------------------------------------------

static CscMatrix merge_test_A() {
    // svec indices of the graph edges + diagonal for a 6x6 matrix
    std::vector<size_t> svec_idx = {// diagonal
                                    0, 2, 5, 9, 14, 20,
                                    // K4 on {0,1,2,3}
                                    1, 3, 6, 4, 7, 8,
                                    // K4 on {1,2,3,4} (new edges only)
                                    10, 11, 12,
                                    // leaf edge {4,5}
                                    15};
    std::vector<size_t> rowval = svec_idx;
    return CscMatrix(21, 1, {0, svec_idx.size()}, rowval,
                     std::vector<FloatT>(svec_idx.size(), -1.0));
}

static void test_merge_clique_graph_counts() {
    CscMatrix A = merge_test_A();
    std::vector<FloatT> b(21, 0.0);
    std::vector<SupportedConeT> cones = {SupportedConeT::PSDTriangleConeT(6)};

    // clique_graph: K4 pair merges -> 2 cliques {0,1,2,3,4} and {4,5}
    {
        ChordalInfo ci(A, b, cones, arrow_settings("clique_graph", true, true));
        CHECK(ci.is_decomposed());
        CHECK(ci.decomposable_cone_count() == 1);
        CHECK(ci.final_psd_cones_added() == 1);    // 2 cliques - 1
        CHECK(ci.premerge_psd_cones_added() == 2); // 3 supernodes - 1
        auto [dim, overlaps] = ci.get_decomposed_dim_and_overlaps();
        CHECK(dim == 15 + 3); // triangular_number(5) + triangular_number(2)
        CHECK(overlaps == 1); // triangular_number(1)
        CHECK(ci.final_cone_count() == 2);
    }

    // no merging: 3 cliques {0,1,2,3}, {1,2,3,4}, {4,5}
    {
        ChordalInfo ci(A, b, cones, arrow_settings("none", true, true));
        CHECK(ci.is_decomposed());
        CHECK(ci.final_psd_cones_added() == 2); // 3 cliques - 1
        auto [dim, overlaps] = ci.get_decomposed_dim_and_overlaps();
        CHECK(dim == 10 + 10 + 3); // 2*triangular_number(4) + triangular_number(2)
        CHECK(overlaps == 6 + 1);  // triangular_number(3) + triangular_number(1)
    }
}

// ------------------------------------------------------------------
// sample problem from Clarabel.rs tests/sdp_chordal.rs
// ------------------------------------------------------------------

struct SdpChordalProblem {
    CscMatrix P;
    std::vector<FloatT> q;
    CscMatrix A;
    std::vector<FloatT> b;
    std::vector<SupportedConeT> cones;
    size_t n = 8;
    size_t m = 28;

    SdpChordalProblem()
        : P(CscMatrix::zeros(8, 8)),
          q{-1.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0},
          A(28, 8, {0, 1, 4, 5, 8, 9, 10, 13, 16},
            {24, 7, 10, 22, 8, 12, 15, 25, 9, 13, 18, 21, 26, 0, 23, 27},
            {-1.0, -std::sqrt(2.0), -1.0, -1.0, -std::sqrt(2.0), -std::sqrt(2.0), -1.0, -1.0,
             -std::sqrt(2.0), -std::sqrt(2.0), -std::sqrt(2.0), -1.0, -1.0, -1.0, -1.0, -1.0}),
          b{0.0,
            3.0,
            2.0 * std::sqrt(2.0),
            2.0,
            std::sqrt(2.0),
            std::sqrt(2.0),
            3.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0} {
        const double a = 1.0 / 3.0;
        cones = {SupportedConeT::NonnegativeConeT(1), SupportedConeT::PSDTriangleConeT(6),
                 SupportedConeT::PowerConeT(a), SupportedConeT::PowerConeT(0.5)};
    }
};

static void test_sdp_chordal() {
    SdpChordalProblem prob;
    auto settings = arrow_settings("clique_graph", true, false);

    ChordalInfo ci(prob.A, prob.b, prob.cones, settings);
    CHECK(ci.is_decomposed());
    if (!ci.is_decomposed()) {
        return;
    }

    auto [P_new, q_new, A_new, b_new, cones_new] =
        ci.decomp_augment(prob.P, prob.q, prob.A, prob.b, settings);
    size_t m_dec = A_new.nrows();

    // consistency of the compact/standard cone lists.  The clique cone
    // order can differ between the two forms (descending vs ascending
    // topological order), so compare them as multisets.
    auto settings_std = arrow_settings("clique_graph", false, false);
    ChordalInfo ci_std(prob.A, prob.b, prob.cones, settings_std);
    auto [P2, q2, A2, b2, cones_std] =
        ci_std.decomp_augment(prob.P, prob.q, prob.A, prob.b, settings_std);

    CHECK(cones_std.size() == cones_new.size() + 1);
    CHECK(cones_std[0].tag == SupportedConeTag::ZeroCone);
    {
        auto key = [](const SupportedConeT &c) {
            return std::make_tuple((int)c.tag, c.dim, c.alpha);
        };
        std::vector<SupportedConeT> a(cones_std.begin() + 1, cones_std.end());
        std::vector<SupportedConeT> bcopy = cones_new;
        std::sort(a.begin(), a.end(), [&](auto &x, auto &y) { return key(x) < key(y); });
        std::sort(bcopy.begin(), bcopy.end(), [&](auto &x, auto &y) { return key(x) < key(y); });
        CHECK(a == bcopy);
    }

    // reverse-map probes of both forms (compact and standard layouts differ
    // by clique order; match their columns)
    auto R = probe_reverse_map(ci, cones_new, prob.n, prob.m, m_dec, settings);
    size_t lenH = A2.ncols() - prob.n;
    auto R_std = probe_reverse_map_standard(ci_std, lenH, prob.n, prob.m, cones_std, settings_std);
    auto perm = match_columns(R, R_std);

    // cross-check the two reverse maps on a shared decomposed vector
    std::vector<FloatT> d(m_dec);
    for (size_t k = 0; k < m_dec; ++k) {
        d[k] = std::sin(0.7 * static_cast<double>(k)) * 2.0;
    }

    DefaultVariables old_c;
    old_c.x.assign(prob.n, 0.0);
    old_c.s = d;
    old_c.z = d;
    DefaultVariables rev_c = ci.decomp_reverse(old_c, cones_new, settings);

    std::vector<FloatT> d_std(m_dec);
    for (size_t c = 0; c < m_dec; ++c) {
        d_std[perm[c]] = d[c];
    }
    DefaultVariables old_s;
    old_s.x.assign(prob.n, 0.0);
    old_s.s.assign(prob.m, 0.0);
    old_s.s.insert(old_s.s.end(), d_std.begin(), d_std.end());
    old_s.z = old_s.s;
    DefaultVariables rev_s = ci_std.decomp_reverse(old_s, cones_std, settings_std);

    for (size_t r = 0; r < prob.m; ++r) {
        CHECK_NEAR(rev_c.s[r], rev_s.s[r], 1e-12);
    }
    // z agrees outside overlap rows; overlap rows average in the standard form
    for (size_t r = 0; r < prob.m; ++r) {
        FloatT rowsum = 0.0;
        for (size_t c = 0; c < m_dec; ++c) {
            rowsum += R[r][c];
        }
        if (rowsum > 1.5) {
            CHECK_NEAR(rev_s.z[r] * rowsum, rev_s.s[r], 1e-12);
        } else {
            CHECK_NEAR(rev_c.z[r], rev_s.z[r], 1e-12);
        }
    }

    // psd completion: lift a dense positive definite matrix on the PSD cone
    auto settings_comp = arrow_settings("clique_graph", true, true);

    std::vector<FloatT> z_orig(prob.m, 0.0);
    // svec of M = 4*I + 0.1*ones(6,6) into rows 1..21
    {
        size_t idx = 1;
        for (size_t col = 0; col < 6; ++col) {
            for (size_t row = 0; row <= col; ++row) {
                double v = (row == col) ? 4.1 : 0.1 * std::sqrt(2.0);
                z_orig[idx] = v;
                ++idx;
            }
        }
    }
    // lift into decomposed form
    std::vector<FloatT> dlift(m_dec, 0.0);
    for (size_t c = 0; c < m_dec; ++c) {
        for (size_t r = 0; r < prob.m; ++r) {
            if (R[r][c] == 1.0) {
                dlift[c] = z_orig[r];
                break;
            }
        }
    }

    DefaultVariables old2;
    old2.x.assign(prob.n, 0.0);
    old2.s.assign(m_dec, 0.0);
    old2.z = dlift;
    DefaultVariables rev2 = ci.decomp_reverse(old2, cones_new, settings_comp);

    // aggregate mask over the PSD cone rows (1..21), incl. forced diagonal
    std::vector<char> mask(22, false); // index = svec idx + 1
    for (size_t r : prob.A.rowval) {
        if (r >= 1 && r <= 21) {
            mask[r] = true;
        }
    }
    for (size_t r = 1; r <= 21; ++r) {
        if (prob.b[r] != 0.0) {
            mask[r] = true;
        }
    }
    for (size_t i = 0; i < 6; ++i) {
        mask[1 + triangular_index(i)] = true;
    }

    // pattern entries are preserved by the completion
    for (size_t r = 1; r <= 21; ++r) {
        if (mask[r]) {
            CHECK_NEAR(rev2.z[r], z_orig[r], 1e-8);
        }
    }

    // the completed 6x6 matrix must be positive semidefinite
    DenseMatrix Z = DenseMatrix::zeros(6, 6);
    svec_to_mat(Z, std::span<const FloatT>(rev2.z.data() + 1, 21));
    DenseMatrix Zcopy = Z;
    EigEngine eig(6);
    eig.eigvals(Zcopy);
    CHECK(eig.lambda.size() == 6);
    CHECK(eig.lambda.front() > -1e-8);
}

int main() {
    test_disjoint_set_union();
    test_alternating_sequence();
    test_arrow_counts();
    test_dense_not_decomposed();
    test_arrow_augment_compact();
    test_arrow_augment_standard();
    test_arrow_reverse_structure();
    test_arrow_psd_completion();
    test_merge_clique_graph_counts();
    test_sdp_chordal();

    if (failures == 0) {
        std::printf("test_chordal: OK\n");
        return 0;
    }
    std::printf("test_chordal: %d FAILURES\n", failures);
    return 1;
}
