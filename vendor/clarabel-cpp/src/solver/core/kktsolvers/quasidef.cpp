// C++ port of Clarabel.rs
//   src/solver/core/kktsolvers/direct/quasidef/{datamaps,kkt_assembly,directldlkktsolver}.rs
//   src/solver/core/kktsolvers/direct/quasidef/ldlsolvers/{config,auto,qdldl}.rs
#include "clarabel/solver/core/kktsolvers/quasidef.hpp"
#include "clarabel/solver/cones/genpowcone.hpp"

#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/cones/socone.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace clarabel {

//---------------------------------------------------------
// internal helpers (free functions from directldlkktsolver.rs /
// datamaps.rs / kkt_assembly.rs)

namespace {

// recover the SecondOrderCone for a sparse-expandable cone
const SecondOrderCone &as_second_order_cone(const Cone &cone) {
    const auto *soc = dynamic_cast<const SecondOrderCone *>(&cone);
    if (soc == nullptr) {
        throw std::logic_error("unsupported sparse expandable cone type");
    }
    return *soc;
}

// recover the GenPowerCone for a sparse-expandable cone
const GenPowerCone &as_genpower_cone(const Cone &cone) {
    const auto *gc = dynamic_cast<const GenPowerCone *>(&cone);
    if (gc == nullptr) {
        throw std::logic_error("unsupported sparse expandable cone type");
    }
    return *gc;
}

//--- SOC sparse expansion assembly (datamaps.rs: SparseExpansionConeTrait) ---

void soc_colcount_sparsecone(const SecondOrderCone &cone, const SOCExpansionMap &map, CscMatrix &K,
                             size_t row, size_t col, MatrixTriangle shape) {
    size_t nvars = cone.numel();

    if (shape == MatrixTriangle::Triu) {
        K.colcount_colvec(nvars, row, col);     // u column
        K.colcount_colvec(nvars, row, col + 1); // v column
    } else {
        K.colcount_rowvec(nvars, col, row);     // u row
        K.colcount_rowvec(nvars, col + 1, row); // v row
    }
    K.colcount_diag(col, map.pdim());
}

void soc_fill_sparsecone(SOCExpansionMap &map, CscMatrix &K, size_t row, size_t col,
                         MatrixTriangle shape) {
    // fill structural zeros for u and v columns for this cone
    // note v is the first extra row/column, u is second
    if (shape == MatrixTriangle::Triu) {
        K.fill_colvec(map.v, row, col);     // u
        K.fill_colvec(map.u, row, col + 1); // v
    } else {
        K.fill_rowvec(map.v, col, row);     // u
        K.fill_rowvec(map.u, col + 1, row); // v
    }
    K.fill_diag(map.D, col, map.pdim());
}

//--- value update/scale helpers (directldlkktsolver.rs) ---

// update entries of the KKT matrix using the given index into its CSC representation.
// applied to both the unpermuted matrix of the kktsolver and also to the ldlsolver
void update_values_KKT(CscMatrix &KKT, std::span<const size_t> index,
                       std::span<const FloatT> values) {
    for (size_t i = 0; i < index.size(); ++i) {
        KKT.nzval[index[i]] = values[i];
    }
}

template <typename LDL>
void update_values(LDL &ldlsolver, CscMatrix &KKT, std::span<const size_t> index,
                   std::span<const FloatT> values) {
    // update values in the KKT matrix K
    update_values_KKT(KKT, index, values);

    // give the LDL subsolver an opportunity to update the same
    // values if needed.   This latter is useful for QDLDL since
    // it stores its own permuted copy internally
    ldlsolver.update_values(index, values);
}

void scale_values_KKT(CscMatrix &KKT, std::span<const size_t> index, FloatT scale) {
    for (size_t idx : index) {
        KKT.nzval[idx] *= scale;
    }
}

template <typename LDL>
void scale_values(LDL &ldlsolver, CscMatrix &KKT, std::span<const size_t> index,
                  FloatT scale) {
    // update values in the KKT matrix K
    scale_values_KKT(KKT, index, scale);

    // ...and in the LDL subsolver if needed
    ldlsolver.scale_values(index, scale);
}

// update the sparse expansion terms of one cone in the KKT matrix
// (datamaps.rs: csc_update_sparsecone for SecondOrderCone)
template <typename LDL>
void soc_update_sparsecone(const SecondOrderCone &cone, const SOCExpansionMap &map,
                           LDL &ldl, CscMatrix &K) {
    const auto &sparse_data = *cone.sparse_data;
    FloatT eta2 = cone.eta * cone.eta;

    // off diagonal columns (or rows)
    update_values(ldl, K, map.u, sparse_data.u);
    update_values(ldl, K, map.v, sparse_data.v);
    scale_values(ldl, K, map.u, -eta2);
    scale_values(ldl, K, map.v, -eta2);

    // set diagonal to η^2*(-1,1) in the extended rows/cols
    std::array<FloatT, 2> dvals{-eta2, eta2};
    update_values(ldl, K, map.D, dvals);
}

//--- GenPow sparse expansion assembly (datamaps.rs) ---

void genpow_colcount_sparsecone(const GenPowerCone &cone, const GenPowExpansionMap &map,
                                CscMatrix &K, size_t row, size_t col, MatrixTriangle shape) {
    size_t nvars = cone.numel();
    size_t dim1 = cone.dim1();
    size_t dim2 = cone.dim2();

    if (shape == MatrixTriangle::Triu) {
        K.colcount_colvec(dim1, row, col);             // q column
        K.colcount_colvec(dim2, row + dim1, col + 1);  // r column
        K.colcount_colvec(nvars, row, col + 2);        // p column
    } else {
        K.colcount_rowvec(dim1, col, row);             // q row
        K.colcount_rowvec(dim2, col + 1, row + dim1);  // r row
        K.colcount_rowvec(nvars, col + 2, row);        // p row
    }
    K.colcount_diag(col, map.pdim());
}

void genpow_fill_sparsecone(GenPowExpansionMap &map, const GenPowerCone &cone, CscMatrix &K,
                            size_t row, size_t col, MatrixTriangle shape) {
    size_t dim1 = cone.dim1();

    if (shape == MatrixTriangle::Triu) {
        K.fill_colvec(map.q, row, col);            // q column
        K.fill_colvec(map.r, row + dim1, col + 1); // r column
        K.fill_colvec(map.p, row, col + 2);        // p column
    } else {
        K.fill_rowvec(map.q, col, row);            // q row
        K.fill_rowvec(map.r, col + 1, row + dim1); // r row
        K.fill_rowvec(map.p, col + 2, row);        // p row
    }
    K.fill_diag(map.D, col, map.pdim());
}

// update the sparse expansion terms of one GenPowerCone in the KKT matrix
// (datamaps.rs: csc_update_sparsecone for GenPowerCone)
template <typename LDL>
void genpow_update_sparsecone(const GenPowerCone &cone, const GenPowExpansionMap &map,
                              LDL &ldl, CscMatrix &K) {
    const auto &data = cone.cone_data();
    FloatT sqrt_mu = std::sqrt(data.mu);

    // off diagonal columns (or rows), distribute sqrt(mu) to off-diagonal terms
    update_values(ldl, K, map.q, data.q);
    update_values(ldl, K, map.r, data.r);
    update_values(ldl, K, map.p, data.p);
    scale_values(ldl, K, map.q, -sqrt_mu);
    scale_values(ldl, K, map.r, -sqrt_mu);
    scale_values(ldl, K, map.p, -sqrt_mu);

    // normalize diagonal terms to -1/-1/+1 in the extended rows/cols
    std::array<FloatT, 3> dvals{-1.0, -1.0, 1.0};
    update_values(ldl, K, map.D, dvals);
}

//--- kkt_assembly.rs internals ---

void kkt_assemble_colcounts(CscMatrix &K, const CscMatrix &P, const CscMatrix &A,
                            const CompositeCone &cones, const KKTDataMaps &map,
                            MatrixTriangle shape) {
    size_t m = A.nrows();
    size_t n = P.nrows();

    // use K.p to hold nnz entries in each
    // column of the KKT matrix
    std::fill(K.colptr.begin(), K.colptr.end(), size_t{0});

    if (shape == MatrixTriangle::Triu) {
        K.colcount_block(P, 0, MatrixShape::N);
        K.colcount_missing_diag(P, 0);
        K.colcount_block(A, n, MatrixShape::T);
    } else {
        K.colcount_missing_diag(P, 0);
        K.colcount_block(P, 0, MatrixShape::T);
        K.colcount_block(A, 0, MatrixShape::N);
    }

    // track the next sparse column to fill (assuming triu fill)
    size_t pcol = m + n; // next sparse column to fill
    size_t sparse_idx = 0;

    for (size_t i = 0; i < cones.size(); ++i) {
        const Cone &cone = cones[i];
        size_t row = cones.cone_ranges()[i].first + n;

        // add the Hs blocks in the lower right
        size_t blockdim = cone.numel();
        if (cone.Hs_is_diagonal()) {
            K.colcount_diag(row, blockdim);
        } else {
            K.colcount_dense_triangle(row, blockdim, shape);
        }

        // add sparse expansions columns for sparse cones
        if (cone.is_sparse_expandable()) {
            const SparseExpansionMap &thismap = map.sparse_maps[sparse_idx++];
            if (std::holds_alternative<SOCExpansionMap>(thismap)) {
                const SecondOrderCone &sc = as_second_order_cone(cone);
                soc_colcount_sparsecone(sc, std::get<SOCExpansionMap>(thismap), K, row, pcol,
                                        shape);
            } else {
                const GenPowerCone &gc = as_genpower_cone(cone);
                genpow_colcount_sparsecone(gc, std::get<GenPowExpansionMap>(thismap), K, row,
                                           pcol, shape);
            }
            pcol += sparse_map_pdim(thismap);
        }
    }
}

void kkt_assemble_fill(CscMatrix &K, const CscMatrix &P, const CscMatrix &A,
                       const CompositeCone &cones, KKTDataMaps &map, MatrixTriangle shape) {
    size_t m = A.nrows();
    size_t n = P.nrows();

    // cumsum total entries to convert to K.p
    K.colcount_to_colptr();

    if (shape == MatrixTriangle::Triu) {
        K.fill_block(P, map.P, 0, 0, MatrixShape::N);
        // after adding P, since triu form
        K.fill_missing_diag(P, 0);
        // fill in value for A, top right (transposed/rowwise)
        K.fill_block(A, map.A, 0, n, MatrixShape::T);
    } else {
        // before adding P, since tril form
        K.fill_missing_diag(P, 0);
        K.fill_block(P, map.P, 0, 0, MatrixShape::T);
        // fill in value for A, bottom left (not transposed)
        K.fill_block(A, map.A, n, 0, MatrixShape::N);
    }

    // track the next sparse column to fill (assuming triu fill)
    size_t pcol = m + n; // next sparse column to fill
    size_t sparse_idx = 0;

    for (size_t i = 0; i < cones.size(); ++i) {
        const Cone &cone = cones[i];
        size_t row = cones.cone_ranges()[i].first + n;

        // add the Hs blocks in the lower right
        size_t blockdim = cone.numel();
        auto [bf, bl] = cones.block_ranges()[i];
        std::span<size_t> block(map.Hsblocks.data() + bf, bl - bf);

        if (cone.Hs_is_diagonal()) {
            K.fill_diag(block, row, blockdim);
        } else {
            K.fill_dense_triangle(block, row, blockdim, shape);
        }

        // add sparse expansions columns for sparse cones
        if (cone.is_sparse_expandable()) {
            SparseExpansionMap &thismap = map.sparse_maps[sparse_idx++];
            if (std::holds_alternative<SOCExpansionMap>(thismap)) {
                soc_fill_sparsecone(std::get<SOCExpansionMap>(thismap), K, row, pcol, shape);
            } else {
                const GenPowerCone &gc = as_genpower_cone(cone);
                genpow_fill_sparsecone(std::get<GenPowExpansionMap>(thismap), gc, K, row, pcol,
                                       shape);
            }
            pcol += sparse_map_pdim(thismap);
        }
    }

    // backshift the colptrs to recover K.p again
    K.backshift_colptrs();

    // Now we can populate the index of the full diagonal.
    // We have filled in structural zeros on it everywhere.
    if (shape == MatrixTriangle::Triu) {
        // matrix is triu, so diagonal is last in each column
        for (size_t i = 0; i < map.diag_full.size(); ++i) {
            map.diag_full[i] = K.colptr[i + 1] - 1;
        }
        // and the diagonal of just the upper left
        for (size_t i = 0; i < n; ++i) {
            map.diagP[i] = K.colptr[i + 1] - 1;
        }
    } else {
        // matrix is tril, so diagonal is first in each column
        for (size_t i = 0; i < map.diag_full.size(); ++i) {
            map.diag_full[i] = K.colptr[i];
        }
        // and the diagonal of just the upper left
        for (size_t i = 0; i < n; ++i) {
            map.diagP[i] = K.colptr[i];
        }
    }
}

// _fill_signs from directldlkktsolver.rs
void fill_signs(std::vector<int8_t> &signs, size_t m, size_t n, const KKTDataMaps &map) {
    std::fill(signs.begin(), signs.end(), int8_t{1});

    // flip expected negative signs of D in LDL
    std::fill(signs.begin() + static_cast<std::ptrdiff_t>(n),
              signs.begin() + static_cast<std::ptrdiff_t>(n + m), int8_t{-1});

    size_t p = m + n;
    // assign D signs for sparse expansion cones
    for (const auto &thismap : map.sparse_maps) {
        size_t thisp = sparse_map_pdim(thismap);
        auto dsigns = sparse_map_Dsigns(thismap);
        std::copy(dsigns.begin(), dsigns.end(), signs.begin() + static_cast<std::ptrdiff_t>(p));
        p += thisp;
    }
}

FloatT compute_regularizer(std::span<const FloatT> diag_kkt, const DefaultSettings &settings) {
    FloatT maxdiag = vecmath::norm_inf(diag_kkt);

    // Compute a new regularizer
    return settings.static_regularization_constant +
           settings.static_regularization_proportional * maxdiag;
}

// computes e = b - Kξ, overwriting the first argument and returning its norm
FloatT get_refine_error(std::span<FloatT> e, std::span<const FloatT> b, const CscMatrix &KKT,
                        MatrixTriangle uplo, std::span<const FloatT> xi) {
    // Note that K is only triu data, so need to
    // be careful when computing the residual here
    vecmath::copy_from(e, b);
    KKT.symv(uplo, e, xi, -1.0, 1.0); // e = b - Kξ
    return vecmath::norm_inf(e);
}

} // namespace

//---------------------------------------------------------
// datamaps.rs

size_t sparse_maps_pdim(const std::vector<SparseExpansionMap> &maps) {
    size_t pdim = 0;
    for (const auto &map : maps) {
        pdim += sparse_map_pdim(map);
    }
    return pdim;
}

size_t sparse_maps_nnz_vec(const std::vector<SparseExpansionMap> &maps) {
    size_t nnz = 0;
    for (const auto &map : maps) {
        nnz += sparse_map_nnz_vec(map);
    }
    return nnz;
}

KKTDataMaps::KKTDataMaps(const CscMatrix &Pmat, const CscMatrix &Amat, const CompositeCone &cones) {
    size_t m = Amat.nrows();
    size_t n = Pmat.nrows();
    P.assign(Pmat.nnz(), 0);
    A.assign(Amat.nnz(), 0);

    // the diagonal of the ULHS KKT block P.
    // NB : we fill in structural zeros here even if the matrix
    // P is empty (e.g. as in an LP), so we can have entries in
    // index Pdiag that are not present in the index P
    diagP.assign(n, 0);

    // make an index for each of the Hs blocks for each cone
    Hsblocks = allocate_kkt_Hsblocks<size_t>(cones);

    // now do the sparse cone expansion pieces
    for (size_t i = 0; i < cones.size(); ++i) {
        if (cones[i].is_sparse_expandable()) {
            if (cones[i].tag() == SupportedConeTag::GenPowerCone) {
                const GenPowerCone &gc = as_genpower_cone(cones[i]);
                sparse_maps.emplace_back(
                    GenPowExpansionMap(gc.numel(), gc.dim1(), gc.dim2()));
            } else {
                const SecondOrderCone &sc = as_second_order_cone(cones[i]);
                sparse_maps.emplace_back(SOCExpansionMap(sc.numel()));
            }
        }
    }

    diag_full.assign(m + n + sparse_maps_pdim(sparse_maps), 0);
}

//---------------------------------------------------------
// kkt_assembly.rs

std::pair<CscMatrix, KKTDataMaps> assemble_kkt_matrix(const CscMatrix &P, const CscMatrix &A,
                                                      const CompositeCone &cones,
                                                      MatrixTriangle shape) {
    KKTDataMaps map(P, A, cones);
    size_t m = A.nrows();
    size_t n = P.nrows();
    size_t p = sparse_maps_pdim(map.sparse_maps);

    // entries actually on the diagonal of P.
    // NB: user provided P is always triu regardless
    // of the target shape of the KKT matrix
    size_t nnz_diagP = P.count_diagonal_entries(MatrixTriangle::Triu);

    // total entries in the Hs blocks
    size_t nnz_Hsblocks = map.Hsblocks.size();

    size_t nnzKKT = P.nnz() +                // Number of elements in P
                    n -                      // Number of elements in diagonal top left block
                    nnz_diagP +              // remove double count on the diagonal if P has entries
                    A.nnz() +                // Number of nonzeros in A
                    nnz_Hsblocks +           // Number of elements in diagonal below A'
                    sparse_maps_nnz_vec(map.sparse_maps) + // Number of elements in sparse cone off diagonals
                    p;                       // Number of elements in diagonal of sparse cones

    CscMatrix K = CscMatrix::spalloc(m + n + p, m + n + p, nnzKKT);

    kkt_assemble_colcounts(K, P, A, cones, map, shape);
    kkt_assemble_fill(K, P, A, cones, map, shape);

    return {std::move(K), std::move(map)};
}

//---------------------------------------------------------
// directldlkktsolver.rs

DirectLDLKKTSolver::DirectLDLKKTSolver(const CscMatrix &P, const CscMatrix &A,
                                       const CompositeCone &cones, size_t m_, size_t n_,
                                       const DefaultSettings &settings)
    : m(m_), n(n_), p(0), diagonal_regularizer(0.0) {
    // Resolve the LDL solver configuration (ldlsolvers/config.rs).
    // QDLDL is supported in full double, plus the "qdldl_mixed"
    // extension (float32 factor + double iterative refinement).
    // Both require upper triangular (Triu) KKT storage.
    bool mixed_f32 = false;
    if (settings.direct_solve_method == "qdldl_mixed") {
        mixed_f32 = true;
    } else if (settings.direct_solve_method != "auto" &&
               settings.direct_solve_method != "qdldl") {
        throw SettingsError(SettingsError::Kind::LinearSolverProblem, "direct_solve_method");
    }
    KKTuplo = MatrixTriangle::Triu;

    // construct a KKT matrix of the right shape
    auto assembled = assemble_kkt_matrix(P, A, cones, KKTuplo);
    KKT = std::move(assembled.first);
    map = std::move(assembled.second);

    // Need this many extra variables for sparse cones
    p = sparse_maps_pdim(map.sparse_maps);

    // LHS/RHS/work for iterative refinement
    x.assign(n + m + p, 0.0);
    b.assign(n + m + p, 0.0);
    work1.assign(n + m + p, 0.0);
    work2.assign(n + m + p, 0.0);

    // the expected signs of D in LDL
    dsigns.assign(n + m + p, int8_t{1});
    fill_signs(dsigns, m, n, map);

    // updates to the diagonal of KKT will be
    // assigned here before updating matrix entries
    Hsblocks = allocate_kkt_Hsblocks<FloatT>(cones);

    // now make the LDL linear solver engine (ldlsolvers/qdldl.rs)
    QDLDLSettings opts;
    opts.logical = true; // allocate memory only on init
    opts.Dsigns = dsigns;
    opts.regularize_enable = true;
    opts.regularize_eps = settings.dynamic_regularization_eps;
    opts.regularize_delta = settings.dynamic_regularization_delta;
    opts.amd_dense_scale = 1.5;
    opts.perm = std::nullopt;

    if (mixed_f32) {
        ldlsolver_f32.emplace(KKT, opts);
    } else {
        ldlsolver.emplace(KKT, opts);
    }
}



LinearSolverInfo DirectLDLKKTSolver::linear_solver_info() const {
    LinearSolverInfo info;
    info.name = "qdldl";
    info.threads = 1;
    info.direct = true;
    info.nnzA = with_backend([](auto &l) { return l.nnzA(); });
    info.nnzL = with_backend([](auto &l) { return l.nnzL(); });
    return info;
}

bool DirectLDLKKTSolver::update(const CompositeCone &cones, const DefaultSettings &settings) {
    // Set the elements the W^tW blocks in the KKT matrix.
    cones.get_Hs(Hsblocks);

    // change signs to get -W^TW
    vecmath::negate(Hsblocks);
    with_backend([&](auto &ldl) { update_values(ldl, KKT, map.Hsblocks, Hsblocks); });

    size_t sparse_idx = 0;
    for (size_t i = 0; i < cones.size(); ++i) {
        const Cone &cone = cones[i];
        if (cone.is_sparse_expandable()) {
            SparseExpansionMap &thismap = map.sparse_maps[sparse_idx++];
            if (std::holds_alternative<SOCExpansionMap>(thismap)) {
                const SecondOrderCone &sc = as_second_order_cone(cone);
                with_backend([&](auto &ldl) {
                    soc_update_sparsecone(sc, std::get<SOCExpansionMap>(thismap), ldl, KKT);
                });
            } else {
                const GenPowerCone &gc = as_genpower_cone(cone);
                with_backend([&](auto &ldl) {
                    genpow_update_sparsecone(gc, std::get<GenPowExpansionMap>(thismap), ldl, KKT);
                });
            }
        }
    }

    return regularize_and_refactor(settings);
}

void DirectLDLKKTSolver::setrhs(std::span<const FloatT> rhsx, std::span<const FloatT> rhsz) {
    std::copy(rhsx.begin(), rhsx.end(), b.begin());
    std::copy(rhsz.begin(), rhsz.end(), b.begin() + static_cast<std::ptrdiff_t>(n));
    std::fill(b.begin() + static_cast<std::ptrdiff_t>(n + m), b.end(), 0.0);
}

bool DirectLDLKKTSolver::solve(std::optional<std::span<FloatT>> lhsx,
                               std::optional<std::span<FloatT>> lhsz,
                               const DefaultSettings &settings) {
    // NB: QDLDL solves in place
    vecmath::copy_from(x, b);
    with_backend([&](auto &ldl) { ldl.solve(x); });

    bool is_success =
        settings.iterative_refinement_enable ? iterative_refinement(settings) : vecmath::is_finite(x);

    if (is_success) {
        getlhs(lhsx, lhsz);
    }

    return is_success;
}

void DirectLDLKKTSolver::update_P(const CscMatrix &P) {
    with_backend([&](auto &ldl) { update_values(ldl, KKT, map.P, P.nzval); });
}

void DirectLDLKKTSolver::update_A(const CscMatrix &A) {
    with_backend([&](auto &ldl) { update_values(ldl, KKT, map.A, A.nzval); });
}

void DirectLDLKKTSolver::getlhs(std::optional<std::span<FloatT>> lhsx,
                                std::optional<std::span<FloatT>> lhsz) {
    if (lhsx) {
        std::copy_n(x.begin(), n, lhsx->begin());
    }
    if (lhsz) {
        std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(n), m, lhsz->begin());
    }
}

bool DirectLDLKKTSolver::regularize_and_refactor(const DefaultSettings &settings) {
    std::span<FloatT> diag_kkt(work1);
    std::span<FloatT> diag_shifted(work2);

    if (settings.static_regularization_enable) {
        // hold a copy of the true KKT diagonal
        for (size_t i = 0; i < map.diag_full.size(); ++i) {
            diag_kkt[i] = KKT.nzval[map.diag_full[i]];
        }

        FloatT eps = compute_regularizer(diag_kkt, settings);

        // compute an offset version, accounting for signs
        vecmath::copy_from(diag_shifted, std::span<const FloatT>(diag_kkt));

        for (size_t i = 0; i < diag_shifted.size(); ++i) {
            if (dsigns[i] == 1) {
                diag_shifted[i] += eps;
            } else {
                diag_shifted[i] -= eps;
            }
        }

        // overwrite the diagonal of KKT and within the ldlsolver
        with_backend([&](auto &ldl) { update_values(ldl, KKT, map.diag_full, diag_shifted); });

        // remember the value we used.  Not needed,
        // but possibly useful for debugging
        diagonal_regularizer = eps;
    }

    // refactor with new data
    // QDLDL has maintained its own version of the permuted
    // KKT matrix through custom update/scale/offset methods,
    // so we ignore the KKT matrix provided by the caller
    with_backend([](auto &ldl) { ldl.refactor(); });
    bool is_success = with_backend([](auto &ldl) {
        if constexpr (std::is_same_v<std::decay_t<decltype(ldl)>, QDLDLFactorisationF32>) {
            return ldl.dinv_is_finite();
        } else {
            return vecmath::is_finite(ldl.Dinv);
        }
    });

    if (settings.static_regularization_enable) {
        // put our internal copy of the KKT matrix back the way
        // it was. Not necessary to fix the ldlsolver copy because
        // this is only needed for our post-factorization IR scheme
        update_values_KKT(KKT, map.diag_full, diag_kkt);
    }

    return is_success;
}

bool DirectLDLKKTSolver::iterative_refinement(const DefaultSettings &settings) {
    // NB: work1/work2 are re-wrapped in spans at each use since
    // std::swap(x, work2) below exchanges the underlying buffers.
    // (Rust: e and dx are &mut to work1/work2 throughout.)

    // iterative refinement params
    FloatT reltol = settings.iterative_refinement_reltol;
    FloatT abstol = settings.iterative_refinement_abstol;
    uint32_t maxiter = settings.iterative_refinement_max_iter;
    FloatT stopratio = settings.iterative_refinement_stop_ratio;

    FloatT normb = vecmath::norm_inf(b);

    // compute the initial error
    FloatT norme = get_refine_error(work1, b, KKT, KKTuplo, x);

    if (!std::isfinite(norme)) {
        return false;
    }

    for (uint32_t iter = 0; iter < maxiter; ++iter) {
        if (norme <= (abstol + reltol * normb)) {
            // within tolerance.  Exit
            break;
        }

        FloatT lastnorme = norme;

        // make a refinement (NB: QDLDL solves in place)
        vecmath::copy_from(std::span<FloatT>(work2), std::span<const FloatT>(work1));
        with_backend([&](auto &ldl) { ldl.solve(work2); });

        // prospective solution is x + dx.  Use dx space to
        // hold it for a check before applying to x
        vecmath::axpby(std::span<FloatT>(work2), 1.0, std::span<const FloatT>(x), 1.0);

        norme = get_refine_error(work1, b, KKT, KKTuplo, work2);

        if (!std::isfinite(norme)) {
            return false;
        }

        FloatT improved_ratio = lastnorme / norme;
        if (improved_ratio < stopratio) {
            // insufficient improvement.  Exit
            if (improved_ratio > 1.0) {
                std::swap(x, work2);
            }
            break;
        }
        std::swap(x, work2);
    }
    // NB: "success" means only that we had a finite valued result
    return true;
}

} // namespace clarabel
