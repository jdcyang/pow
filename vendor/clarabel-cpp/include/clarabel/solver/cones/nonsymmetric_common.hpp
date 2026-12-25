// C++ port of Clarabel.rs src/solver/core/cones/nonsymmetric_common.rs
//
// Shared machinery for the nonsymmetric cones (exponential, 3D power,
// generalized ND power cones).  The Rust traits NonsymmetricCone /
// Nonsymmetric3DCone / Nonsymmetric3DConeUtils (with its blanket impl)
// are realized here as a common base class for the 3D cones; the ND
// (generalized power) cone implements the corresponding pieces itself.
#pragma once

#include "clarabel/algebra/dense_fixed.hpp"
#include "clarabel/solver/cones/cone.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <span>

namespace clarabel {

namespace nonsymmetric_internal {

// find the maximum step length α≥0 so that q + α*dq stays in an
// exponential or power cone, or their respective dual cones.
template <typename F>
inline FloatT backtrack_search(std::span<const FloatT> dq, std::span<const FloatT> q,
                               FloatT alpha_init, FloatT alpha_min, FloatT step,
                               F &&is_in_cone_fcn, std::span<FloatT> work) {
    FloatT alpha = alpha_init;

    for (;;) {
        // work = q + α*dq
        vecmath::waxpby(work, 1.0, q, alpha, dq);

        if (is_in_cone_fcn(work)) {
            break;
        }
        alpha *= step;
        if (alpha < alpha_min) {
            alpha = 0.0;
            break;
        }
    }
    return alpha;
}

// implements NR method from a starting point assumed to be to the
// left of the true value.   Once a negative step is encountered
// this function will halt regardless of the calculated correction.
template <typename F0, typename F1>
inline FloatT newton_raphson_onesided(FloatT x0, F0 f0, F1 f1) {
    constexpr FloatT eps = std::numeric_limits<FloatT>::epsilon();

    FloatT x = x0;
    int iter = 0;

    while (iter < 100) {
        ++iter;
        FloatT dfdx = f1(x);
        FloatT dx = -f0(x) / dfdx;

        if (dx < eps || std::fabs(dx / x) < std::sqrt(eps) || std::fabs(dfdx) < eps) {
            break;
        }
        x += dx;
    }

    return x;
}

} // namespace nonsymmetric_internal

// --------------------------------------
// Base class for the 3D nonsymmetric cones (exponential and 3D power).
// Realizes the Rust Nonsymmetric3DConeUtils blanket implementation.
// --------------------------------------
class Nonsymmetric3DCone : public Cone {
  protected:
    // Hessian of the dual barrier at z
    DenseMatrixSym3 H_dual;
    // scaling matrix, i.e. μH(z)
    DenseMatrixSym3 Hs;
    // gradient of the dual barrier at z
    std::array<FloatT, 3> grad{};
    // holds copy of z at scaling point
    std::array<FloatT, 3> z{};

    // ---- NonsymmetricCone operations (per-cone implementations) ----

    // Returns true if s is primal feasible
    virtual bool is_primal_feasible(std::span<const FloatT> s) const = 0;
    // Returns true if z is dual feasible
    virtual bool is_dual_feasible(std::span<const FloatT> z) const = 0;

    virtual FloatT barrier_primal(std::span<const FloatT> s) = 0;
    virtual FloatT barrier_dual(std::span<const FloatT> z) = 0;

    virtual void higher_correction(std::span<FloatT> eta, std::span<const FloatT> ds,
                                   std::span<const FloatT> v) = 0;

    virtual void update_dual_grad_H(std::span<const FloatT> z) = 0;

    // ---- Nonsymmetric3DCone operation ----
    // Compute the primal gradient of f(s) at s
    virtual std::array<FloatT, 3> gradient_primal(std::span<const FloatT> s) const = 0;

    // ---- Nonsymmetric3DConeUtils (Rust blanket impl) ----

    void update_Hs(std::span<const FloatT> s, std::span<const FloatT> z, FloatT mu,
                   ScalingStrategy scaling_strategy) {
        // Choose the scaling strategy
        if (scaling_strategy == ScalingStrategy::Dual) {
            // Dual scaling: Hs = μ*H
            use_dual_scaling(mu);
        } else {
            use_primal_dual_scaling(s, z);
        }
    }

    // implements dual only scaling
    void use_dual_scaling(FloatT mu) { Hs.scaled_from(mu, H_dual); }

    void use_primal_dual_scaling(std::span<const FloatT> s, std::span<const FloatT> z) {
        constexpr FloatT three = 3.0;
        constexpr FloatT eps = std::numeric_limits<FloatT>::epsilon();

        // NB: zt,st have different sign convention wrt Mosek paper
        std::array<FloatT, 3> zt = gradient_primal(s);
        const std::array<FloatT, 3> &st = grad;

        std::array<FloatT, 3> ds{};  // δs
        std::array<FloatT, 3> tmp{}; // δz

        // compute zt,st,μt locally
        FloatT dot_sz = vecmath::dot(s, z);
        FloatT mu = dot_sz / three;
        FloatT mut = vecmath::dot(st, zt) / three;

        // δs = s + μ*st
        // δz = z + μ*zt
        for (size_t i = 0; i < 3; ++i) {
            ds[i] = s[i] + mu * st[i];
            tmp[i] = z[i] + mu * zt[i];
        }
        FloatT dot_dsz = vecmath::dot(ds, tmp);

        FloatT de1 = mu * mut - 1.0;
        FloatT de2 = H_dual.quad_form(zt, zt) - three * mut * mut;

        // use the primal-dual scaling
        if (std::fabs(de1) > std::sqrt(eps) && // too close to central path
            std::fabs(de2) > eps &&            // others for numerical stability
            dot_sz > 0.0 && dot_dsz > 0.0) {
            // compute t
            // tmp = μt*st - H*zt
            H_dual.mul(tmp, zt);
            for (size_t i = 0; i < 3; ++i) {
                tmp[i] = mut * st[i] - tmp[i];
            }

            // Hs as a workspace (only need to write the upper triangle)
            Hs.copy_from(H_dual);
            for (size_t i = 0; i < 3; ++i) {
                for (size_t j = i; j < 3; ++j) {
                    Hs(i, j) -= st[i] * st[j] / three + tmp[i] * tmp[j] / de2;
                }
            }
            FloatT t = mu * Hs.norm_fro(); // Frobenius norm

            // generate the remaining axis
            // axis_z = cross(z,zt)
            std::array<FloatT, 3> axis_z;
            axis_z[0] = z[1] * zt[2] - z[2] * zt[1];
            axis_z[1] = z[2] * zt[0] - z[0] * zt[2];
            axis_z[2] = z[0] * zt[1] - z[1] * zt[0];
            vecmath::normalize(std::span<FloatT>(axis_z));

            // Hs = s*s'/⟨s,z⟩ + δs*δs'/⟨δs,δz⟩ + t*axis_z*axis_z'
            // (only need to write the upper triangle)
            for (size_t i = 0; i < 3; ++i) {
                for (size_t j = i; j < 3; ++j) {
                    Hs(i, j) = s[i] * s[j] / dot_sz + ds[i] * ds[j] / dot_dsz +
                               t * axis_z[i] * axis_z[j];
                }
            }

        // use the dual scaling
        } else {
            // Hs = μH when s,z are on the central path
            use_dual_scaling(mu);
        }
    }

  public:
    // ---- shared Cone interface implementation ----

    size_t degree() const override { return 3; }
    size_t numel() const override { return 3; }
    bool is_symmetric() const override { return false; }
    bool is_sparse_expandable() const override { return false; }
    bool allows_primal_dual_scaling() const override { return true; }

    bool rectify_equilibration(std::span<FloatT> delta, std::span<const FloatT> e) const override {
        vecmath::copy_from(delta, e);
        vecmath::recip(delta);
        vecmath::scale(delta, vecmath::mean(e));
        return true; // scalar equilibration
    }

    std::pair<FloatT, FloatT> margins(std::span<FloatT>, PrimalOrDualCone) override {
        // We should never end up shifting to this cone, since
        // asymmetric problems should always use unit_initialization
        std::abort(); // unreachable!() in Rust
    }

    void scaled_unit_shift(std::span<FloatT>, FloatT, PrimalOrDualCone) override {
        // unreachable!() in Rust
        std::abort();
    }

    void set_identity_scaling() override {
        // We should never use identity scaling because
        // we never want to allow symmetric initialization
        std::abort(); // unreachable!() in Rust
    }

    bool update_scaling(std::span<const FloatT> s, std::span<const FloatT> z, FloatT mu,
                        ScalingStrategy scaling_strategy) override {
        // update both gradient and Hessian for function f*(z) at the point z
        update_dual_grad_H(z);

        // update the scaling matrix Hs
        update_Hs(s, z, mu, scaling_strategy);

        // K.z .= z
        vecmath::copy_from(std::span<FloatT>(this->z), z);

        return true;
    }

    bool Hs_is_diagonal() const override { return false; }

    void get_Hs(std::span<FloatT> Hsblock) const override {
        // Hs data is already in packed triu form, so just copy
        vecmath::copy_from(Hsblock, std::span<const FloatT>(Hs.data));
    }

    void mul_Hs(std::span<FloatT> y, std::span<const FloatT> x, std::span<FloatT>) override {
        Hs.mul(y, x);
    }

    void affine_ds(std::span<FloatT> ds, std::span<const FloatT> s) const override {
        vecmath::copy_from(ds, s);
    }

    void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT> step_z,
                           std::span<FloatT> step_s, FloatT sigma_mu) override {
        // 3rd order correction requires input variables.z
        std::array<FloatT, 3> eta{};
        higher_correction(eta, step_s, step_z);

        for (size_t i = 0; i < 3; ++i) {
            shift[i] = grad[i] * sigma_mu - eta[i];
        }
    }

    void ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT> ds, std::span<FloatT>,
                           std::span<const FloatT>) override {
        vecmath::copy_from(out, ds);
    }

    std::pair<FloatT, FloatT> step_length(std::span<const FloatT> dz, std::span<const FloatT> ds,
                                          std::span<const FloatT> z, std::span<const FloatT> s,
                                          const DefaultSettings &settings,
                                          FloatT alpha_max) override {
        FloatT step = settings.linesearch_backtrack_step;
        FloatT alpha_min = settings.min_terminate_step_length;
        std::array<FloatT, 3> work{};

        FloatT alpha_z = nonsymmetric_internal::backtrack_search(
            dz, z, alpha_max, alpha_min, step,
            [this](std::span<const FloatT> v) { return this->is_dual_feasible(v); }, work);
        FloatT alpha_s = nonsymmetric_internal::backtrack_search(
            ds, s, alpha_max, alpha_min, step,
            [this](std::span<const FloatT> v) { return this->is_primal_feasible(v); }, work);

        return {alpha_z, alpha_s};
    }

    FloatT compute_barrier(std::span<const FloatT> z, std::span<const FloatT> s,
                           std::span<const FloatT> dz, std::span<const FloatT> ds,
                           FloatT alpha) override {
        std::array<FloatT, 3> cur_z, cur_s;
        for (size_t i = 0; i < 3; ++i) {
            cur_z[i] = z[i] + alpha * dz[i];
            cur_s[i] = s[i] + alpha * ds[i];
        }

        FloatT barrier = 0.0;
        barrier += barrier_dual(cur_z);
        barrier += barrier_primal(cur_s);

        return barrier;
    }
};

} // namespace clarabel
