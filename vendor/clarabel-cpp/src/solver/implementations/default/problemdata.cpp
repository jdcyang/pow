// C++ port of Clarabel.rs src/solver/implementations/default/problemdata.rs
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/solver.hpp"
#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/implementations/default/presolver.hpp"
#include "clarabel/solver/chordal/chordal_info.hpp"
#include "clarabel/utils/infbounds.hpp"

namespace clarabel {

DefaultProblemData::~DefaultProblemData() = default;
DefaultProblemData::DefaultProblemData(DefaultProblemData &&) noexcept = default;
DefaultProblemData &DefaultProblemData::operator=(DefaultProblemData &&) noexcept = default;

DefaultProblemData::DefaultProblemData(const CscMatrix &P_, std::span<const FloatT> q_,
                                       const CscMatrix &A_, std::span<const FloatT> b_,
                                       const std::vector<SupportedConeT> &cones_,
                                       const DefaultSettings &settings) {
    // clean up the cones by consolidating repeated NNs,
    // eliminate empty cones, transform singletons etc.
    // this makes a locally owned copy of the cones
    std::vector<SupportedConeT> cones = SupportedConeT::new_collapsed(cones_);

    // some caution is required to ensure we take a minimal,
    // but nonzero, number of data copies during presolve steps
    std::optional<CscMatrix> P_new;
    std::optional<std::vector<FloatT>> q_new;
    std::optional<CscMatrix> A_new;
    std::optional<std::vector<FloatT>> b_new;
    std::optional<std::vector<SupportedConeT>> cones_new;

    if (!P_.is_triu()) {
        P_new = P_.to_triu();
    }

    // presolve : return nothing if disabled or no reduction
    presolver = try_presolver(A_, b_, cones, settings);

    if (presolver) {
        auto [a, b, c] = presolver->presolve(A_, b_, cones);
        A_new = std::move(a);
        b_new = std::move(b);
        cones_new = std::move(c);
    }

    // chordal decomposition : return nothing if disabled or no decomp
    chordal_info = try_chordal_info(A_, b_, cones, settings);

    // GUARD (intentional divergence from the Rust 0.11.1 reference):
    // upstream builds ChordalInfo from the *pre-presolve* A/b/cones but
    // applies decomp_augment to the *post-presolve* data.  When presolve
    // actually eliminated rows, every row index inside ChordalInfo is
    // shifted — upstream then panics or silently solves garbage data.
    // Refuse the combination loudly instead (matches upstream whenever
    // presolve made no reduction, which is the only case that worked).
    if (chordal_info && presolver) {
        throw SolverError(
            "presolve and chordal decomposition cannot be combined: the "
            "presolver eliminated constraints, which invalidates the "
            "decomposition.  Set presolve_enable = false (recommended for "
            "SDP problems with infinite bounds) or chordal_decomposition_enable = false.");
    }

    if (chordal_info) {
        auto [p2, q2, a2, b2, c2] = chordal_info->decomp_augment(
            P_new ? *P_new : P_, q_new ? std::span<const FloatT>(*q_new) : q_,
            A_new ? *A_new : A_, b_new ? std::span<const FloatT>(*b_new) : b_, settings);
        P_new = std::move(p2);
        q_new = std::move(q2);
        A_new = std::move(a2);
        b_new = std::move(b2);
        cones_new = std::move(c2);
    }

    // cones was already copied, so can just pass through without cloning
    // now make sure we have a clean copy of everything if we
    // haven't made one already.  Necessary since we will scale
    // the internal copy and don't want to step on the user
    P = P_new ? std::move(*P_new) : P_;
    q = q_new ? std::move(*q_new) : std::vector<FloatT>(q_.begin(), q_.end());
    A = A_new ? std::move(*A_new) : A_;
    b = b_new ? std::move(*b_new) : std::vector<FloatT>(b_.begin(), b_.end());

    // cones was already copied, so can just pass through without cloning
    this->cones = cones_new ? std::move(*cones_new) : std::move(cones);

    // cap entries in b at INFINITY.  Important for inf values
    // that were not in a reduced cone.  Not considered part of
    // the "presolve", so always happens regardless of settings
    FloatT infbound = get_infinity();
    vecmath::scalarop(b, [infbound](FloatT x) { return std::min(x, infbound); });

    // this ensures m is the *reduced* size m
    m = A.m;
    n = A.n;

    // explicitly dropzeros on the copied data
    if (settings.input_sparse_dropzeros) {
        dropped_zeros += P.dropzeros() + A.dropzeros();
    }

    equilibration = DefaultEquilibrationData(n, m);

    normq = vecmath::norm_inf(q);
    normb = vecmath::norm_inf(b);
}

FloatT DefaultProblemData::get_normq() {
    if (normq) {
        return *normq;
    }
    FloatT cinv = 1.0 / equilibration.c;
    FloatT norm = vecmath::norm_inf_scaled(q, equilibration.dinv) * cinv;
    normq = norm;
    return norm;
}

FloatT DefaultProblemData::get_normb() {
    if (normb) {
        return *normb;
    }
    FloatT norm = vecmath::norm_inf_scaled(b, equilibration.einv);
    normb = norm;
    return norm;
}

//---------------
// utilities
//---------------

static void kkt_col_norms(const CscMatrix &P, const CscMatrix &A, std::span<FloatT> norm_LHS,
                          std::span<FloatT> norm_RHS) {
    P.col_norms_sym(norm_LHS);    // P can be triu
    A.col_norms_no_reset(norm_LHS); // incrementally from P norms
    A.row_norms(norm_RHS);        // same as column norms of A'
}

static void scale_data(CscMatrix &P, CscMatrix &A, std::span<FloatT> q, std::span<FloatT> b,
                       const std::vector<FloatT> *d, std::span<const FloatT> e) {
    if (d) {
        P.lrscale(*d, *d); // P[:,:] = Ds*P*Ds
        A.lrscale(e, *d);
        vecmath::hadamard(q, *d);
    } else {
        A.lscale(e); // A[:,:] = Es*A
    }
    vecmath::hadamard(b, e);
}

void DefaultProblemData::equilibrate(const CompositeCone &cones, const DefaultSettings &settings) {
    auto &equil = equilibration;

    // if equilibration is disabled, just return.  The default
    // equilibration structure initializes with identity scaling.
    if (!settings.equilibrate_enable) {
        return;
    }

    // references to scaling matrices from workspace
    auto &d = equil.d;
    auto &e = equil.e;

    // use the inverse scalings as work vectors
    auto &dwork = equil.dinv;
    auto &ework = equil.einv;

    FloatT scale_min = settings.equilibrate_min_scaling;
    FloatT scale_max = settings.equilibrate_max_scaling;

    // perform scaling operations for a fixed number of steps
    for (uint32_t iter = 0; iter < settings.equilibrate_max_iter; ++iter) {
        kkt_col_norms(P, A, dwork, ework);

        // zero rows or columns should not get scaled
        vecmath::scalarop(dwork, [](FloatT x) { return x == 0.0 ? 1.0 : x; });
        vecmath::scalarop(ework, [](FloatT x) { return x == 0.0 ? 1.0 : x; });

        vecmath::rsqrt(dwork);
        vecmath::rsqrt(ework);

        // bound the cumulative scaling
        for (size_t i = 0; i < dwork.size(); ++i) {
            dwork[i] = clip(dwork[i], scale_min / d[i], scale_max / d[i]);
        }
        for (size_t i = 0; i < ework.size(); ++i) {
            ework[i] = clip(ework[i], scale_min / e[i], scale_max / e[i]);
        }

        // scale the problem data and update the equilibration matrices
        scale_data(P, A, q, b, &dwork, ework);
        vecmath::hadamard(d, dwork);
        vecmath::hadamard(e, ework);

        // now use the dwork array to hold the column norms of the newly
        // scaled P so that we can compute the mean
        P.col_norms(dwork);
        FloatT mean_col_norm_P = vecmath::mean(dwork);
        FloatT inf_norm_q = vecmath::norm_inf(q);

        if (mean_col_norm_P != 0.0 && inf_norm_q != 0.0) {
            FloatT scale_cost = std::max(inf_norm_q, mean_col_norm_P);
            FloatT ctmp = 1.0 / scale_cost;
            ctmp = clip(ctmp, scale_min / equil.c, scale_max / equil.c);

            // scale the penalty terms and overall scaling
            P.scale(ctmp);
            vecmath::scale(q, ctmp);
            equil.c *= ctmp;
        }
    } // end Ruiz scaling loop

    // fix scalings in cones for which elementwise scaling can't be
    // applied.  Rectification should either do nothing or take a convex
    // combination of scalings over a cone
    if (cones.rectify_equilibration(ework, e)) {
        // only rescale again if some cones were rectified
        scale_data(P, A, q, b, nullptr, ework);
        vecmath::hadamard(e, ework);
    }

    // update the inverse scaling data
    vecmath::scalarop_from(equil.dinv, [](FloatT x) { return 1.0 / x; },
                           std::span<const FloatT>(d));
    vecmath::scalarop_from(equil.einv, [](FloatT x) { return 1.0 / x; },
                           std::span<const FloatT>(e));
}

std::unique_ptr<Presolver> try_presolver(const CscMatrix &A, std::span<const FloatT> b,
                                         const std::vector<SupportedConeT> &cones,
                                         const DefaultSettings &settings) {
    if (!settings.presolve_enable) {
        return nullptr;
    }
    auto presolver = std::make_unique<Presolver>(A, b, cones, settings);
    if (!presolver->is_reduced()) {
        return nullptr;
    }
    return presolver;
}

std::unique_ptr<ChordalInfo> try_chordal_info(const CscMatrix &A, std::span<const FloatT> b,
                                              const std::vector<SupportedConeT> &cones,
                                              const DefaultSettings &settings) {
    if (!settings.chordal_decomposition_enable) {
        return nullptr;
    }
    // nothing to do if there are no PSD cones or they are all small
    bool any_psd = false;
    for (const auto &c : cones) {
        if (c.tag == SupportedConeTag::PSDTriangleCone && c.dim > 3) {
            any_psd = true;
            break;
        }
    }
    if (!any_psd) {
        return nullptr;
    }

    auto chordal_info = std::make_unique<ChordalInfo>(A, b, cones, settings);
    if (!chordal_info->is_decomposed()) {
        return nullptr;
    }
    return chordal_info;
}

} // namespace clarabel
