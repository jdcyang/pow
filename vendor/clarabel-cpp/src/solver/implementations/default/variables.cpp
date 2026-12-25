// C++ port of Clarabel.rs src/solver/implementations/default/variables.rs
#include "clarabel/solver/implementations/default/variables.hpp"
#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/residuals.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

namespace clarabel {

FloatT DefaultVariables::calc_mu(const DefaultResiduals &residuals,
                                 const CompositeCone &cones) const {
    FloatT denom = static_cast<FloatT>(cones.degree() + 1);
    return (residuals.dot_sz + tau * kappa) / denom;
}

void DefaultVariables::affine_step_rhs(const DefaultResiduals &residuals,
                                       const DefaultVariables &variables,
                                       const CompositeCone &cones) {
    vecmath::copy_from(x, std::span<const FloatT>(residuals.rx));
    vecmath::copy_from(z, std::span<const FloatT>(residuals.rz));
    cones.affine_ds(s, std::span<const FloatT>(variables.s));
    tau = residuals.rtau;
    kappa = variables.tau * variables.kappa;
}

void DefaultVariables::combined_step_rhs(const DefaultResiduals &residuals,
                                         const DefaultVariables &variables, CompositeCone &cones,
                                         DefaultVariables &step, FloatT sigma, FloatT mu,
                                         FloatT m) {
    FloatT dot_sigma_mu = sigma * mu;

    // x = (1-σ)·rx
    vecmath::axpby(x, 1.0 - sigma, std::span<const FloatT>(residuals.rx), 0.0);
    tau = (1.0 - sigma) * residuals.rtau;
    kappa = -dot_sigma_mu + m * step.tau * step.kappa + variables.tau * variables.kappa;

    // ds is different for symmetric and asymmetric cones:
    //   symmetric:  ds = λ∘λ + W⁻¹Δs ∘ WΔz − σμe
    //   asymmetric: ds = s + σμ·g(z)

    // scale the Mehrotra correction in the symmetric case by m
    if (m != 1.0) {
        vecmath::scale(step.z, m);
    }

    cones.combined_ds_shift(z, step.z, step.s, dot_sigma_mu);

    // we are relying on d.s = affine_ds already here
    vecmath::axpby(s, 1.0, std::span<const FloatT>(z), 1.0);

    // now we copy the scaled res for rz and d.z is no longer work
    vecmath::axpby(z, 1.0 - sigma, std::span<const FloatT>(residuals.rz), 0.0);
}

FloatT DefaultVariables::calc_step_length(const DefaultVariables &step, CompositeCone &cones,
                                          const DefaultSettings &settings,
                                          StepDirection step_direction) const {
    FloatT alpha_tau =
        (step.tau < 0.0) ? -tau / step.tau : std::numeric_limits<FloatT>::max();
    FloatT alpha_kappa =
        (step.kappa < 0.0) ? -kappa / step.kappa : std::numeric_limits<FloatT>::max();

    FloatT alpha = std::min({alpha_tau, alpha_kappa, 1.0});
    auto [alpha_z, alpha_s] = cones.step_length(step.z, step.s, z, s, settings, alpha);

    alpha = std::min(alpha_z, alpha_s);

    if (step_direction == StepDirection::Combined) {
        alpha *= settings.max_step_fraction;
    }

    return alpha;
}

void DefaultVariables::add_step(const DefaultVariables &step, FloatT alpha) {
    vecmath::axpby(x, alpha, std::span<const FloatT>(step.x), 1.0);
    vecmath::axpby(s, alpha, std::span<const FloatT>(step.s), 1.0);
    vecmath::axpby(z, alpha, std::span<const FloatT>(step.z), 1.0);
    tau += alpha * step.tau;
    kappa += alpha * step.kappa;
}

static void shift_to_cone_interior(std::span<FloatT> z, CompositeCone &cones,
                                   PrimalOrDualCone pd) {
    auto [min_margin, pos_margin] = cones.margins(z, pd);
    FloatT target =
        std::max(1.0, (pos_margin * 0.1) / static_cast<FloatT>(cones.degree()));

    if (min_margin <= 0.0) {
        // at least some component is outside its cone;
        // done in two stages since otherwise (1-α) = -α for
        // large α, which makes z exactly 0 (or worse, -0.0)
        cones.scaled_unit_shift(z, -min_margin, pd);
        cones.scaled_unit_shift(z, target, pd);
    } else if (min_margin < target) {
        // margin is positive but small
        cones.scaled_unit_shift(z, target - min_margin, pd);
    } else {
        // good margin, but still shift explicitly by zero to
        // catch any elements in the zero cone that need to be
        // forced to zero
        cones.scaled_unit_shift(z, 0.0, pd);
    }
}

void DefaultVariables::symmetric_initialization(CompositeCone &cones) {
    shift_to_cone_interior(s, cones, PrimalOrDualCone::PrimalCone);
    shift_to_cone_interior(z, cones, PrimalOrDualCone::DualCone);

    tau = 1.0;
    kappa = 1.0;
}

void DefaultVariables::unit_initialization(CompositeCone &cones) {
    cones.unit_initialization(z, s);

    vecmath::set(x, 0.0);
    tau = 1.0;
    kappa = 1.0;
}

void DefaultVariables::copy_from(const DefaultVariables &src) {
    vecmath::copy_from(x, std::span<const FloatT>(src.x));
    vecmath::copy_from(s, std::span<const FloatT>(src.s));
    vecmath::copy_from(z, std::span<const FloatT>(src.z));
    tau = src.tau;
    kappa = src.kappa;
}

bool DefaultVariables::scale_cones(CompositeCone &cones, FloatT mu,
                                   ScalingStrategy scaling_strategy) const {
    return cones.update_scaling(s, z, mu, scaling_strategy);
}

FloatT DefaultVariables::barrier(const DefaultVariables &step, FloatT alpha,
                                 CompositeCone &cones) const {
    FloatT central_coef = static_cast<FloatT>(cones.degree() + 1);

    FloatT cur_tau = tau + alpha * step.tau;
    FloatT cur_kappa = kappa + alpha * step.kappa;

    // compute current μ
    FloatT sz = vecmath::dot_shifted(z, s, step.z, step.s, alpha);
    FloatT mu = (sz + cur_tau * cur_kappa) / central_coef;

    // barrier terms from gap and scalars
    FloatT barrier = central_coef * logsafe(mu) - logsafe(cur_tau) - logsafe(cur_kappa);

    // barriers from the cones
    barrier += cones.compute_barrier(z, s, step.z, step.s, alpha);

    return barrier;
}

void DefaultVariables::rescale() {
    FloatT scale = std::max(tau, kappa);
    FloatT invscale = 1.0 / scale;

    vecmath::scale(x, invscale);
    vecmath::scale(z, invscale);
    vecmath::scale(s, invscale);
    tau *= invscale;
    kappa *= invscale;
}

void DefaultVariables::unscale(const DefaultProblemData &data, bool is_infeasible) {
    // if we have an infeasible problem, normalize using κ to get
    // an infeasibility certificate.  Otherwise use τ to get an
    // unscaled solution.
    FloatT scaleinv = is_infeasible ? 1.0 / kappa : 1.0 / tau;

    // also undo the equilibration
    const auto &d = data.equilibration.d;
    const auto &e = data.equilibration.e;
    const auto &einv = data.equilibration.einv;
    FloatT cinv = 1.0 / data.equilibration.c;

    vecmath::scale(vecmath::hadamard(x, d), scaleinv);
    vecmath::scale(vecmath::hadamard(z, e), scaleinv * cinv);
    vecmath::scale(vecmath::hadamard(s, einv), scaleinv);

    tau *= scaleinv;
    kappa *= scaleinv;
}

} // namespace clarabel
