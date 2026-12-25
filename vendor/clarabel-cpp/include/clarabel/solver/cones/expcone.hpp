// C++ port of Clarabel.rs src/solver/core/cones/expcone.rs
#pragma once

#include "clarabel/solver/cones/nonsymmetric_common.hpp"

#include <array>
#include <cmath>
#include <span>

namespace clarabel {

namespace expcone_internal {

// ω(z) is the Wright-Omega function
// Computes the value ω(z) defined as the solution y to
// y+log(y) = z for reals z>=1.
//
// Follows Algorithm 4, §8.4 of thesis of Santiago Serrango:
//  Algorithms for Unsymmetric Cone Optimization and an
//  Implementation for Problems with the Exponential Cone
//  https://web.stanford.edu/group/SOL/dissertations/ThesisAkleAdobe-augmented.pdf
inline FloatT wright_omega(FloatT z) {
    if (z < 0.0) {
        std::abort(); // Rust: panic!("argument not in supported range")
    }

    FloatT p, w;
    if (z < 1.0 + constexprs::PI) {
        // Initialize with the taylor series
        FloatT zm1 = z - 1.0;
        p = zm1; // (z-1)
        w = 1.0 + p * 0.5;
        p *= zm1; // (z-1)^2
        w += p * (1.0 / 16.0);
        p *= zm1; // (z-1)^3
        w -= p * (1.0 / 192.0);
        p *= zm1; // (z-1)^4
        w -= p * (1.0 / 3072.0);
        p *= zm1; // (z-1)^5
        w += p * (13.0 / 61440.0);
    } else {
        // Initialize with:
        // w(z) = z - log(z) +
        //        log(z)/z +
        //        log(z)/z^2(log(z)/2-1) +
        //        log(z)/z^3(1/3log(z)^2-3/2log(z)+1)

        FloatT logz = logsafe(z);
        FloatT zinv = 1.0 / z;
        w = z - logz;

        // add log(z)/z
        FloatT q = logz * zinv; // log(z)/z
        w += q;

        // add log(z)/z^2(log(z)/2-1)
        q *= zinv; // log(z)/(z^2)
        w += q * (logz / 2.0 - 1.0);

        // add log(z)/z^3(1/3log(z)^2-3/2log(z)+1)
        q *= zinv; // log(z)/(z^3)
        w += q * (logz * logz / 3.0 - logz * 1.5 + 1.0);
    }

    // Initialize the residual
    FloatT r = z - w - logsafe(w);

    // Santiago suggests two refinement iterations only
    for (int i = 0; i < 2; ++i) {
        FloatT wp1 = w + 1.0;
        FloatT t = wp1 * (wp1 + (r * 2.0) / 3.0);
        w *= 1.0 + (r / wp1) * (t - r * 0.5) / (t - r);

        FloatT r_4th = r * r * r * r;
        FloatT wp1_6th = wp1 * wp1 * wp1 * wp1 * wp1 * wp1;
        r = (w * w * 2.0 - w * 8.0 - 1.0) / (wp1_6th * 72.0) * r_4th;
    }

    return w;
}

} // namespace expcone_internal

// -------------------------------------
// Exponential Cone
// -------------------------------------
class ExponentialCone : public Nonsymmetric3DCone {
  public:
    ExponentialCone() = default;

    SupportedConeTag tag() const override { return SupportedConeTag::ExponentialCone; }

    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override {
        s[0] = -1.051383945322714;
        s[1] = 0.556409619469370;
        s[2] = 1.258967884768947;

        z[0] = s[0];
        z[1] = s[1];
        z[2] = s[2];
    }

  protected:
    // -----------------------------------------
    // internal operations for exponential cones
    //
    // Primal exponential cone: s3 ≥ s2*e^(s1/s2), s3,s2 > 0
    // Dual exponential cone: z3 ≥ -z1*e^(z2/z1 - 1), z3 > 0, z1 < 0
    // ----------------------------------------

    // Returns true if s is primal feasible
    bool is_primal_feasible(std::span<const FloatT> s) const override {
        if (s[2] > 0.0 && s[1] > 0.0) {
            // feasible
            FloatT res = s[1] * logsafe(s[2] / s[1]) - s[0];
            if (res > 0.0) {
                return true;
            }
        }
        return false;
    }

    // Returns true if z is dual feasible
    bool is_dual_feasible(std::span<const FloatT> z) const override {
        if (z[2] > 0.0 && z[0] < 0.0) {
            FloatT res = z[1] - z[0] - z[0] * logsafe(-z[2] / z[0]);
            if (res > 0.0) {
                return true;
            }
        }
        return false;
    }

    FloatT barrier_primal(std::span<const FloatT> s) override {
        // Primal barrier:
        // f(s) = ⟨s,g(s)⟩ - f*(-g(s))
        //      = -2*log(s2) - log(s3) - log((1-barω)^2/barω) - 3,
        // where barω = ω(1 - s1/s2 - log(s2) - log(s3))
        // NB: ⟨s,g(s)⟩ = -3 = - ν

        FloatT w = expcone_internal::wright_omega(1.0 - s[0] / s[1] - logsafe(s[1] / s[2]));

        w = (w - 1.0) * (w - 1.0) / w;

        return -logsafe(w) - logsafe(s[1]) * 2.0 - logsafe(s[2]) - 3.0;
    }

    FloatT barrier_dual(std::span<const FloatT> z) override {
        // Dual barrier:
        // f*(z) = -log(z2 - z1 - z1*log(z3/-z1)) - log(-z1) - log(z3)
        // -----------------------------------------
        FloatT l = logsafe(-z[2] / z[0]);
        return -logsafe(-z[2] * z[0]) - logsafe(z[1] - z[0] - z[0] * l);
    }

    // 3rd-order correction at the point z.  Output is η.
    //
    // η = -0.5*[(dot(u,Hψ,v)*ψ - 2*dotψu*dotψv)/(ψ*ψ*ψ)*gψ +
    //      dotψu/(ψ*ψ)*Hψv + dotψv/(ψ*ψ)*Hψu - dotψuv/ψ + dothuv]
    //
    // where :
    // Hψ = [  1/z[1]    0   -1/z[3];
    //           0       0   0;
    //         -1/z[3]   0   z[1]/(z[3]*z[3]);]
    // dotψuv = [-u[1]*v[1]/(z[1]*z[1]) + u[3]*v[3]/(z[3]*z[3]);
    //            0;
    //           (u[3]*v[1]+u[1]*v[3])/(z[3]*z[3]) - 2*z[1]*u[3]*v[3]/(z[3]*z[3]*z[3])]
    //
    // dothuv = [-2*u[1]*v[1]/(z[1]*z[1]*z[1]) ;
    //            0;
    //           -2*u[3]*v[3]/(z[3]*z[3]*z[3])]
    // Hψv = Hψ*v
    // Hψu = Hψ*u
    // gψ is used inside η
    void higher_correction(std::span<FloatT> eta, std::span<const FloatT> ds,
                           std::span<const FloatT> v) override {
        // u for H^{-1}*Δs
        std::array<FloatT, 3> u{};
        const std::array<FloatT, 3> &z = this->z;

        // Fine to use symmetric here because the upper
        // triangle is ignored anyway
        DenseMatrixSym3 cholH;

        // solve H*u = ds
        bool is_success = true;
        try {
            cholH.cholesky_3x3_explicit_factor(H_dual);
        } catch (const DenseFactorizationError &) {
            is_success = false;
        }
        if (is_success) {
            cholH.cholesky_3x3_explicit_solve(u, ds);
        } else {
            vecmath::set(eta, 0.0);
            return;
        }

        eta[1] = 1.0;
        eta[2] = -z[0] / z[2]; // gradient of ψ
        eta[0] = logsafe(eta[2]);

        FloatT psi = z[0] * eta[0] - z[0] + z[1];

        FloatT dotpsi_u = vecmath::dot(std::span<const FloatT>(u), eta);
        FloatT dotpsi_v = vecmath::dot(v, eta);

        constexpr FloatT two = 2.0;
        FloatT coef =
            ((u[0] * (v[0] / z[0] - v[2] / z[2]) + u[2] * (z[0] * v[2] / z[2] - v[0]) / z[2]) *
                 psi -
             two * dotpsi_u * dotpsi_v) /
            (psi * psi * psi);

        vecmath::scale(eta, coef);

        FloatT inv_psi2 = 1.0 / (psi * psi);

        // efficient implementation for η above
        eta[0] += (1.0 / psi - two / z[0]) * u[0] * v[0] / (z[0] * z[0]) -
                  u[2] * v[2] / (z[2] * z[2]) / psi +
                  dotpsi_u * inv_psi2 * (v[0] / z[0] - v[2] / z[2]) +
                  dotpsi_v * inv_psi2 * (u[0] / z[0] - u[2] / z[2]);
        eta[2] += two * (z[0] / psi - 1.0) * u[2] * v[2] / (z[2] * z[2] * z[2]) -
                  (u[2] * v[0] + u[0] * v[2]) / (z[2] * z[2]) / psi +
                  dotpsi_u * inv_psi2 * (z[0] * v[2] / (z[2] * z[2]) - v[0] / z[2]) +
                  dotpsi_v * inv_psi2 * (z[0] * u[2] / (z[2] * z[2]) - u[0] / z[2]);

        vecmath::scale(eta, 0.5);
    }

    void update_dual_grad_H(std::span<const FloatT> z) override {
        std::array<FloatT, 3> &grad = this->grad;
        DenseMatrixSym3 &H = this->H_dual;

        // Hessian computation, compute μ locally
        FloatT l = logsafe(-z[2] / z[0]);
        FloatT r = -z[0] * l - z[0] + z[1];

        // compute the gradient at z
        FloatT c2 = 1.0 / r;

        grad[0] = c2 * l - 1.0 / z[0];
        grad[1] = -c2;
        grad[2] = (c2 * z[0] - 1.0) / z[2];

        // compute_Hessian(K,z,H).   Type is symmetric, so
        // only need to assign upper triangle.
        H(0, 0) = (r * r - z[0] * r + l * l * z[0] * z[0]) / (r * z[0] * z[0] * r);
        H(0, 1) = -l / (r * r);
        H(1, 1) = 1.0 / (r * r);
        H(0, 2) = (z[1] - z[0]) / (r * r * z[2]);
        H(1, 2) = -z[0] / (r * r * z[2]);
        H(2, 2) = (r * r - z[0] * r + z[0] * z[0]) / (r * r * z[2] * z[2]);
    }

    // Compute the primal gradient of f(s) at s
    std::array<FloatT, 3> gradient_primal(std::span<const FloatT> s) const override {
        std::array<FloatT, 3> g{};
        FloatT w = expcone_internal::wright_omega(1.0 - s[0] / s[1] - logsafe(s[1] / s[2]));

        g[0] = 1.0 / ((w - 1.0) * s[1]);
        g[1] = g[0] + g[0] * logsafe(w * s[1] / s[2]) - 1.0 / s[1];
        g[2] = w / ((1.0 - w) * s[2]);
        return g;
    }
};

} // namespace clarabel
