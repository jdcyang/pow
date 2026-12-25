// C++ port of Clarabel.rs
//   src/solver/core/kktsolvers/direct/quasidef/{mod,datamaps,kkt_assembly,directldlkktsolver}.rs
//   src/solver/core/kktsolvers/direct/quasidef/ldlsolvers/{mod,config,auto,qdldl}.rs
//
// Quasidefinite KKT solver using a direct LDL factorisation.
// Only the QDLDL backend is compiled in this port ("auto" resolves
// to qdldl); faer and pardiso are not supported.
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/algebra/utils.hpp"
#include "clarabel/qdldl.hpp"
#include "clarabel/qdldl_f32.hpp"
#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/core/kktsolvers/linearsolverinfo.hpp"

#include <array>
#include <cstdint>
#include <variant>
#include <optional>
#include <span>
#include <vector>

namespace clarabel {

class SecondOrderCone;
class GenPowerCone;
struct DefaultSettings;

//---------------------------------------------------------
// datamaps.rs
//
// Sparse expansion maps track where the extra rows/columns of the
// sparse (rank-k expanded) cone representations live in the KKT
// matrix's nzval array.  Only the SecondOrderCone expansion is
// ported; the GenPowerCone expansion (GenPowExpansionMap) should be
// added here when its cone is ported.

struct SOCExpansionMap {
    std::vector<size_t> u;  // off diag dense columns u
    std::vector<size_t> v;  // off diag dense columns v
    std::array<size_t, 2> D; // diag D

    explicit SOCExpansionMap(size_t numel) : u(numel, 0), v(numel, 0), D{0, 0} {}

    size_t pdim() const { return 2; }
    size_t nnz_vec() const { return 2 * v.size(); }
    static std::span<const int8_t> Dsigns() {
        static constexpr std::array<int8_t, 2> signs{-1, 1};
        return signs;
    }
};

// Generalized power cone expansion map (datamaps.rs: GenPowExpansionMap)
struct GenPowExpansionMap {
    std::vector<size_t> p;  // off diag dense columns p
    std::vector<size_t> q;  // off diag dense columns q
    std::vector<size_t> r;  // off diag dense columns r
    std::array<size_t, 3> D; // diag D

    GenPowExpansionMap(size_t numel, size_t dim1, size_t dim2)
        : p(numel, 0), q(dim1, 0), r(dim2, 0), D{0, 0, 0} {}

    size_t pdim() const { return 3; }
    size_t nnz_vec() const { return p.size() + q.size() + r.size(); }
    static std::span<const int8_t> Dsigns() {
        static constexpr std::array<int8_t, 3> signs{-1, -1, 1};
        return signs;
    }
};

// sparse expansion maps are either SOC (rank-2) or GenPow (rank-3)
using SparseExpansionMap = std::variant<SOCExpansionMap, GenPowExpansionMap>;

inline size_t sparse_map_pdim(const SparseExpansionMap &map) {
    return std::visit([](const auto &m) { return m.pdim(); }, map);
}
inline size_t sparse_map_nnz_vec(const SparseExpansionMap &map) {
    return std::visit([](const auto &m) { return m.nnz_vec(); }, map);
}
inline std::span<const int8_t> sparse_map_Dsigns(const SparseExpansionMap &map) {
    return std::visit(
        [](const auto &m) -> std::span<const int8_t> {
            using M = std::decay_t<decltype(m)>;
            return M::Dsigns();
        },
        map);
}

// total extra rows/columns contributed by a set of expansion maps
size_t sparse_maps_pdim(const std::vector<SparseExpansionMap> &maps);
// total number of off-diagonal entries in the expansion columns
size_t sparse_maps_nnz_vec(const std::vector<SparseExpansionMap> &maps);

// indices mapping problem data into the KKT matrix nzval array.
// (Rust: LDLDataMap)
struct KKTDataMaps {
    std::vector<size_t> P;
    std::vector<size_t> A;
    std::vector<size_t> Hsblocks; // indices of the lower RHS blocks (by cone)
    std::vector<SparseExpansionMap> sparse_maps; // sparse cone expansion terms

    // all of the above terms are disjoint and their union covers all
    // of the user data in the KKT matrix.  These last two redundant
    // indices locate the whole diagonal, including structural zeros.
    std::vector<size_t> diagP;
    std::vector<size_t> diag_full;

    KKTDataMaps() = default;
    KKTDataMaps(const CscMatrix &Pmat, const CscMatrix &Amat, const CompositeCone &cones);
};

//---------------------------------------------------------
// kkt_assembly.rs

// allocate an index/value vector covering all Hs blocks of all cones
template <typename Z> std::vector<Z> allocate_kkt_Hsblocks(const CompositeCone &cones) {
    size_t nnz = 0;
    const auto &rng = cones.block_ranges();
    if (!rng.empty()) {
        nnz = rng.back().second;
    }
    return std::vector<Z>(nnz, Z{});
}

// assemble the quasidefinite KKT matrix [P+σI, A'; A, -δI] (+ sparse
// cone expansions) with the given triangular storage shape
std::pair<CscMatrix, KKTDataMaps> assemble_kkt_matrix(const CscMatrix &P, const CscMatrix &A,
                                                      const CompositeCone &cones,
                                                      MatrixTriangle shape);

//---------------------------------------------------------
// directldlkktsolver.rs + ldlsolvers/{config,auto,qdldl}.rs
//
// KKTSolver using a direct LDL factorisation.  In the Rust code the
// LDL subsolver is a boxed trait object (Box<dyn DirectLDLSolver>);
// here it is a concrete QDLDLFactorisation since QDLDL is the only
// supported backend.  QDLDL requires upper triangular (Triu) KKT
// storage; "auto" resolves to QDLDL.

class DirectLDLKKTSolver {
    // problem dimensions
    size_t m;
    size_t n;
    size_t p;

    // Left and right hand sides for solves
    std::vector<FloatT> x;
    std::vector<FloatT> b;

    // internal workspace for IR scheme
    // and static offsetting of KKT
    std::vector<FloatT> work1;
    std::vector<FloatT> work2;

    // KKT mapping from problem data to KKT
    KKTDataMaps map;

    // the expected signs of D in KKT = LDL^T
    std::vector<int8_t> dsigns;

    // a vector for storing the entries of Hs blocks
    // on the KKT matrix block diagonal
    std::vector<FloatT> Hsblocks;

    // unpermuted KKT matrix
    CscMatrix KKT;

    // triangular storage shape for KKT
    MatrixTriangle KKTuplo;

    // the direct linear LDL solver
    // LDL backend: full double QDLDL, or float32 factor + double
    // iterative refinement (mixed precision, mirrors CuClarabel's
    // CUDSSDirectLDLSolverMixed).  Selected via
    // settings.direct_solve_method ("qdldl" / "qdldl_mixed").
    std::optional<QDLDLFactorisation> ldlsolver;
    std::optional<QDLDLFactorisationF32> ldlsolver_f32;

    // dispatch fn onto the active backend (double or float32)
    template <typename F> decltype(auto) with_backend(F &&fn) {
        if (ldlsolver_f32) {
            return fn(*ldlsolver_f32);
        }
        return fn(*ldlsolver);
    }
    template <typename F> decltype(auto) with_backend(F &&fn) const {
        if (ldlsolver_f32) {
            return fn(*ldlsolver_f32);
        }
        return fn(*ldlsolver);
    }

    // the diagonal regularizer currently applied
    FloatT diagonal_regularizer;

public:
    DirectLDLKKTSolver(const CscMatrix &P, const CscMatrix &A, const CompositeCone &cones, size_t m,
                       size_t n, const DefaultSettings &settings);

    //--- KKTSolver trait (kktsolvers/mod.rs) ---

    // update the KKT matrix with new cone data and refactor;
    // returns true on success
    bool update(const CompositeCone &cones, const DefaultSettings &settings);

    // set the RHS of the KKT system from (x,z) parts
    void setrhs(std::span<const FloatT> rhsx, std::span<const FloatT> rhsz);

    // solve the KKT system set by setrhs; recovers the (x,z) parts
    // of the solution into lhsx/lhsz when provided.  Returns true
    // on success (finite result after optional iterative refinement)
    bool solve(std::optional<std::span<FloatT>> lhsx, std::optional<std::span<FloatT>> lhsz,
               const DefaultSettings &settings);

    // parametric update of the P / A block values
    void update_P(const CscMatrix &P);
    void update_A(const CscMatrix &A);

    //--- HasLinearSolverInfo ---
    LinearSolverInfo linear_solver_info() const;

    // read-only accessors (testing / debugging)
    const CscMatrix &kkt_matrix() const { return KKT; }
    const KKTDataMaps &data_maps() const { return map; }
    FloatT diagonal_regularizer_value() const { return diagonal_regularizer; }

private:
    void getlhs(std::optional<std::span<FloatT>> lhsx, std::optional<std::span<FloatT>> lhsz);
    bool regularize_and_refactor(const DefaultSettings &settings);
    bool iterative_refinement(const DefaultSettings &settings);
};

} // namespace clarabel
