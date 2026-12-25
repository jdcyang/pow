// C++ port of Clarabel.rs src/solver/core/cones/compositecone.rs
#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/cones/individual_cones.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <limits>

namespace clarabel {

CompositeCone::CompositeCone(const std::vector<SupportedConeT> &types) {
    cones.reserve(types.size());

    for (const auto &t : types) {
        ConePtr cone = make_cone(t);
        is_symmetric_ = is_symmetric_ && cone->is_symmetric();
        type_counts[cone->tag()] += 1;
        cones.push_back(std::move(cone));
    }

    for (const auto &c : cones) {
        numel_ += c->numel();
        degree_ += c->degree();
    }

    // ranges for the subvectors associated with each cone
    rng_cones.reserve(cones.size());
    size_t start = 0;
    for (const auto &c : cones) {
        size_t stop = start + c->numel();
        rng_cones.emplace_back(start, stop);
        start = stop;
    }

    // ranges for the corresponding entries in the Hs sparse block
    rng_blocks.reserve(cones.size());
    start = 0;
    for (const auto &c : cones) {
        size_t nvars = c->numel();
        size_t stop = start + (c->Hs_is_diagonal() ? nvars : triangular_number(nvars));
        rng_blocks.emplace_back(start, stop);
        start = stop;
    }
}

bool CompositeCone::is_sparse_expandable() const {
    // This should never be called on the composite cone
    throw std::logic_error("is_sparse_expandable called on CompositeCone");
}

bool CompositeCone::allows_primal_dual_scaling() const {
    for (const auto &c : cones) {
        if (!c->allows_primal_dual_scaling()) {
            return false;
        }
    }
    return true;
}

bool CompositeCone::rectify_equilibration(std::span<FloatT> delta,
                                          std::span<const FloatT> e) const {
    bool any_changed = false;

    // default: do nothing at all
    vecmath::set(delta, 1.0);
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        any_changed |=
            cones[i]->rectify_equilibration(subrng(delta, f, l), subrng(e, f, l));
    }
    return any_changed;
}

std::pair<FloatT, FloatT> CompositeCone::margins(std::span<FloatT> z, PrimalOrDualCone pd) {
    FloatT alpha = std::numeric_limits<FloatT>::max();
    FloatT beta = 0.0;
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        auto [ai, bi] = cones[i]->margins(subrng(z, f, l), pd);
        alpha = std::min(alpha, ai);
        beta += bi;
    }
    return {alpha, beta};
}

void CompositeCone::scaled_unit_shift(std::span<FloatT> z, FloatT alpha, PrimalOrDualCone pd) {
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        cones[i]->scaled_unit_shift(subrng(z, f, l), alpha, pd);
    }
}

void CompositeCone::unit_initialization(std::span<FloatT> z, std::span<FloatT> s) {
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        cones[i]->unit_initialization(subrng(z, f, l), subrng(s, f, l));
    }
}

void CompositeCone::set_identity_scaling() {
    for (auto &c : cones) {
        c->set_identity_scaling();
    }
}

bool CompositeCone::update_scaling(std::span<const FloatT> s, std::span<const FloatT> z,
                                   FloatT mu, ScalingStrategy scaling_strategy) {
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        bool ok = cones[i]->update_scaling(subrng(s, f, l), subrng(z, f, l), mu, scaling_strategy);
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool CompositeCone::Hs_is_diagonal() const {
    for (const auto &c : cones) {
        if (!c->Hs_is_diagonal()) {
            return false;
        }
    }
    return true;
}

void CompositeCone::get_Hs(std::span<FloatT> Hsblock) const {
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_blocks[i];
        cones[i]->get_Hs(subrng(Hsblock, f, l));
    }
}

void CompositeCone::mul_Hs(std::span<FloatT> y, std::span<const FloatT> x,
                           std::span<FloatT> work) {
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        cones[i]->mul_Hs(subrng(y, f, l), subrng(x, f, l), subrng(work, f, l));
    }
}

void CompositeCone::affine_ds(std::span<FloatT> ds, std::span<const FloatT> s) const {
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        cones[i]->affine_ds(subrng(ds, f, l), subrng(s, f, l));
    }
}

void CompositeCone::combined_ds_shift(std::span<FloatT> shift, std::span<FloatT> step_z,
                                      std::span<FloatT> step_s, FloatT sigma_mu) {
    // NB: mutates cone internal state for nonsymmetric cones
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        cones[i]->combined_ds_shift(subrng(shift, f, l), subrng(step_z, f, l),
                                    subrng(step_s, f, l), sigma_mu);
    }
}

void CompositeCone::ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT> ds,
                                      std::span<FloatT> work, std::span<const FloatT> z) {
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        cones[i]->ds_from_dz_offset(subrng(out, f, l), subrng(ds, f, l), subrng(work, f, l),
                                    subrng(z, f, l));
    }
}

std::pair<FloatT, FloatT> CompositeCone::step_length(std::span<const FloatT> dz,
                                                     std::span<const FloatT> ds,
                                                     std::span<const FloatT> z,
                                                     std::span<const FloatT> s,
                                                     const DefaultSettings &settings,
                                                     FloatT alpha_max) {
    FloatT alpha = alpha_max;
    bool all_symmetric = is_symmetric();

    auto innerfcn = [&](FloatT a, bool symcond) -> FloatT {
        for (size_t i = 0; i < cones.size(); ++i) {
            if (cones[i]->is_symmetric() != symcond) {
                continue;
            }
            auto [f, l] = rng_cones[i];
            auto [next_az, next_as] =
                cones[i]->step_length(subrng(dz, f, l), subrng(ds, f, l), subrng(z, f, l),
                                      subrng(s, f, l), settings, a);
            a = std::min(a, std::min(next_az, next_as));
        }
        return a;
    };

    // symmetric cones first
    alpha = innerfcn(alpha, true);

    // if any nonsymmetric cones, back off from full steps slightly so that
    // centrality checks and logarithms don't fail right at the boundaries
    if (!all_symmetric) {
        FloatT ceil = 1.0 - std::sqrt(std::numeric_limits<FloatT>::epsilon());
        alpha = std::min(alpha, ceil);
    }

    // asymmetric cones last
    alpha = innerfcn(alpha, false);

    return {alpha, alpha};
}

FloatT CompositeCone::compute_barrier(std::span<const FloatT> z, std::span<const FloatT> s,
                                      std::span<const FloatT> dz, std::span<const FloatT> ds,
                                      FloatT alpha) {
    FloatT barrier = 0.0;
    for (size_t i = 0; i < cones.size(); ++i) {
        auto [f, l] = rng_cones[i];
        barrier += cones[i]->compute_barrier(subrng(z, f, l), subrng(s, f, l), subrng(dz, f, l),
                                             subrng(ds, f, l), alpha);
    }
    return barrier;
}

SupportedConeTag CompositeCone::tag() const {
    // no tag for the composite cone; should not be called
    throw std::logic_error("tag called on CompositeCone");
}

} // namespace clarabel
