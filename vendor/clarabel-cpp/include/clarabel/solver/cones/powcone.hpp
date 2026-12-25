// C++ port of Clarabel.rs src/solver/core/cones/powcone.rs
#pragma once

#include "clarabel/solver/cones/nonsymmetric_common.hpp"

#include <array>
#include <cmath>
#include <span>

namespace clarabel {

namespace powcone_internal {

// ----------------------------------------------
//  internal operations for power cones
//
// Primal Power cone: s1^{α}s2^{1-α} ≥ s3, s1,s2 ≥ 0
// Dual Power cone: (z1/α)^{α} * (z2/(1-α))^{1-α} ≥ z3, z1,z2 ≥ 0

// Newton-Raphson method:
// solve a one-dimensional equation f(x) = 0
// x(k+1) = x(k) - f(x(k))/f'(x(k))
// When we initialize x0 such that 0 < x0 < x*,
// the Newton-Raphson method converges quadratically
inline FloatT newton_raphson_powcone(FloatT s3, FloatT phi, FloatT alpha) {
    constexpr FloatT two = 2.0;
    constexpr FloatT three = 3.0;

    // init point x0: since our dual barrier has an additional
    // shift -2α*log(α) - 2(1-α)*log(1-α) > 0 in f(x),
    // the previous selection is still feasible, i.e. f(x0) > 0

    FloatT x0 = -1.0 / s3 +
                (s3 * two + std::sqrt((phi * phi) / (s3 * s3) + phi * three)) / (phi - s3 * s3);

    // additional shift due to the choice of dual barrier
    FloatT t0 = -two * alpha * logsafe(alpha) - two * (1.0 - alpha) * logsafe(1.0 - alpha);

    // function for f(x) = 0
    auto f0 = [s3, phi, alpha, t0](FloatT x) -> FloatT {
        constexpr FloatT two = 2.0;
        FloatT t1 = x * x;
        FloatT t2 = (x * two) / s3;
        return two * alpha * logsafe(two * alpha * t1 + (1.0 + alpha) * t2) +
               two * (1.0 - alpha) * logsafe(two * (1.0 - alpha) * t1 + (2.0 - alpha) * t2) -
               logsafe(phi) - logsafe(t1 + t2) - two * logsafe(t2) + t0;
    };

    // first derivative
    auto f1 = [s3, alpha](FloatT x) -> FloatT {
        constexpr FloatT two = 2.0;
        FloatT t1 = x * x;
        FloatT t2 = (two * x) / s3;
        return (alpha * alpha * two) / (alpha * x + (1.0 + alpha) / s3) +
               ((1.0 - alpha) * two) * (1.0 - alpha) / ((1.0 - alpha) * x + (2.0 - alpha) / s3) -
               ((x + 1.0 / s3) * two) / (t1 + t2);
    };
    return nonsymmetric_internal::newton_raphson_onesided(x0, f0, f1);
}

} // namespace powcone_internal

// -------------------------------------
// Power Cone
// -------------------------------------
class PowerCone : public Nonsymmetric3DCone {
    // power defining the cone
    FloatT alpha;

  public:
    explicit PowerCone(FloatT alpha) : alpha(alpha) {}

    SupportedConeTag tag() const override { return SupportedConeTag::PowerCone; }

    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override {
        s[0] = std::sqrt(1.0 + alpha);
        s[1] = std::sqrt(1.0 + (1.0 - alpha));
        s[2] = 0.0;

        z[0] = s[0];
        z[1] = s[1];
        z[2] = s[2];
    }

  protected:
    // Returns true if s is primal feasible
    bool is_primal_feasible(std::span<const FloatT> s) const override {
        constexpr FloatT two = 2.0;
        if (s[0] > 0.0 && s[1] > 0.0) {
            FloatT res = std::exp(two * alpha * logsafe(s[0]) + two * (1.0 - alpha) * logsafe(s[1])) -
                         s[2] * s[2];
            if (res > 0.0) {
                return true;
            }
        }
        return false;
    }

    // Returns true if z is dual feasible
    bool is_dual_feasible(std::span<const FloatT> z) const override {
        constexpr FloatT two = 2.0;
        if (z[0] > 0.0 && z[1] > 0.0) {
            FloatT res = std::exp((alpha * two) * logsafe(z[0] / alpha) +
                                  (1.0 - alpha) * logsafe(z[1] / (1.0 - alpha)) * two) -
                         z[2] * z[2];
            if (res > 0.0) {
                return true;
            }
        }
        return false;
    }

    FloatT barrier_primal(std::span<const FloatT> s) override {
        // Primal barrier: f(s) = ⟨s,g(s)⟩ - f*(-g(s))
        // NB: ⟨s,g(s)⟩ = -3 = - ν

        constexpr FloatT two = 2.0;
        constexpr FloatT three = 3.0;

        std::array<FloatT, 3> g = gradient_primal(s);

        FloatT out = 0.0;

        out += logsafe(std::pow(-g[0] / alpha, two * alpha) *
                           std::pow(-g[1] / (1.0 - alpha), two - alpha * two) -
                       g[2] * g[2]);
        out += (1.0 - alpha) * logsafe(-g[0]);
        out += alpha * logsafe(-g[1]) - three;
        return out;
    }

    FloatT barrier_dual(std::span<const FloatT> z) override {
        // Dual barrier:
        // f*(z) = -log((z1/α)^{2α} * (z2/(1-α))^{2(1-α)} - z3*z3) - (1-α)*log(z1) - α*log(z2):
        constexpr FloatT two = 2.0;
        FloatT arg1 = std::pow(z[0] / alpha, two * alpha) *
                          std::pow(z[1] / (1.0 - alpha), two - two * alpha) -
                      z[2] * z[2];

        return -logsafe(arg1) - (1.0 - alpha) * logsafe(z[0]) - alpha * logsafe(z[1]);
    }

    // 3rd order correction:
    // η = -0.5*[(dot(u,Hψ,v)*ψ - 2*dotψu*dotψv)/(ψ*ψ*ψ)*gψ +
    //            dotψu/(ψ*ψ)*Hψv + dotψv/(ψ*ψ)*Hψu -
    //            dotψuv/ψ + dothuv]
    // where:
    // Hψ = [  2*α*(2*α-1)*ϕ/(z1*z1)     4*α*(1-α)*ϕ/(z1*z2)       0;
    //         4*α*(1-α)*ϕ/(z1*z2)     2*(1-α)*(1-2*α)*ϕ/(z2*z2)   0;
    //         0                       0                          -2;]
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

        constexpr FloatT two = 2.0;
        constexpr FloatT four = 4.0;

        FloatT phi = std::pow(z[0] / alpha, two * alpha) *
                     std::pow(z[1] / (1.0 - alpha), two - two * alpha);
        FloatT psi = phi - z[2] * z[2];

        // Reuse cholH memory for further computation
        DenseMatrixSym3 &Hpsi = cholH;

        eta[0] = two * alpha * phi / z[0];
        eta[1] = two * (1.0 - alpha) * phi / z[1];
        eta[2] = -two * z[2];

        // we only need to assign the upper triangle
        // for our 3x3 symmetric type
        Hpsi(0, 1) = four * alpha * (1.0 - alpha) * phi / (z[0] * z[1]);
        Hpsi(0, 0) = two * alpha * (two * alpha - 1.0) * phi / (z[0] * z[0]);
        Hpsi(0, 2) = 0.0;
        Hpsi(1, 1) = two * (1.0 - alpha) * (1.0 - two * alpha) * phi / (z[1] * z[1]);
        Hpsi(1, 2) = 0.0;
        Hpsi(2, 2) = -two;

        FloatT dotpsi_u = vecmath::dot(std::span<const FloatT>(u), eta);
        FloatT dotpsi_v = vecmath::dot(v, eta);

        std::array<FloatT, 3> Hpsi_v{};
        Hpsi.mul(Hpsi_v, v);

        FloatT coef =
            (vecmath::dot(std::span<const FloatT>(u), std::span<const FloatT>(Hpsi_v)) * psi -
             two * dotpsi_u * dotpsi_v) /
            (psi * psi * psi);
        FloatT coef2 = four * alpha * (two * alpha - 1.0) * (1.0 - alpha) * phi *
                       (u[0] / z[0] - u[1] / z[1]) * (v[0] / z[0] - v[1] / z[1]) / psi;
        FloatT inv_psi2 = 1.0 / (psi * psi);

        eta[0] = coef * eta[0] - two * (1.0 - alpha) * u[0] * v[0] / (z[0] * z[0] * z[0]) +
                 coef2 / z[0] + Hpsi_v[0] * dotpsi_u * inv_psi2;

        eta[1] = coef * eta[1] - two * alpha * u[1] * v[1] / (z[1] * z[1] * z[1]) -
                 coef2 / z[1] + Hpsi_v[1] * dotpsi_u * inv_psi2;

        eta[2] = coef * eta[2] + Hpsi_v[2] * dotpsi_u * inv_psi2;

        // reuse vector Hpsi_v
        std::array<FloatT, 3> &Hpsi_u = Hpsi_v;
        Hpsi.mul(Hpsi_u, std::span<const FloatT>(u));

        // η <= (η + Hψu*dotψv*inv_ψ2)/2
        vecmath::axpby(eta, dotpsi_v * inv_psi2, std::span<const FloatT>(Hpsi_u), 1.0);
        vecmath::scale(eta, 0.5);
    }

    void update_dual_grad_H(std::span<const FloatT> z) override {
        DenseMatrixSym3 &H = this->H_dual;
        constexpr FloatT two = 2.0;
        constexpr FloatT four = 4.0;

        FloatT phi = std::pow(z[0] / alpha, two * alpha) *
                     std::pow(z[1] / (1.0 - alpha), two - two * alpha);
        FloatT psi = phi - z[2] * z[2];

        // use K.grad as a temporary workspace
        std::array<FloatT, 3> &gpsi = this->grad;
        gpsi[0] = two * alpha * phi / (z[0] * psi);
        gpsi[1] = two * (1.0 - alpha) * phi / (z[1] * psi);
        gpsi[2] = -two * z[2] / psi;

        // compute_Hessian(K,z,H).   Type is symmetric, so
        // only need to assign upper triangle.
        H(0, 0) = gpsi[0] * gpsi[0] -
                  two * alpha * (two * alpha - 1.0) * phi / (z[0] * z[0] * psi) +
                  (1.0 - alpha) / (z[0] * z[0]);
        H(0, 1) = gpsi[0] * gpsi[1] - four * alpha * (1.0 - alpha) * phi / (z[0] * z[1] * psi);
        H(1, 1) = gpsi[1] * gpsi[1] -
                  two * (1.0 - alpha) * (1.0 - two * alpha) * phi / (z[1] * z[1] * psi) +
                  alpha / (z[1] * z[1]);
        H(0, 2) = gpsi[0] * gpsi[2];
        H(1, 2) = gpsi[1] * gpsi[2];
        H(2, 2) = gpsi[2] * gpsi[2] + two / psi;

        // compute the gradient at z
        std::array<FloatT, 3> &grad = this->grad;
        grad[0] = -two * alpha * phi / (z[0] * psi) - (1.0 - alpha) / z[0];
        grad[1] = -two * (1.0 - alpha) * phi / (z[1] * psi) - alpha / z[1];
        grad[2] = two * z[2] / psi;
    }

    // Compute the primal gradient of f(s) at s
    std::array<FloatT, 3> gradient_primal(std::span<const FloatT> s) const override {
        std::array<FloatT, 3> g{};
        constexpr FloatT two = 2.0;
        constexpr FloatT eps = std::numeric_limits<FloatT>::epsilon();

        // unscaled ϕ
        FloatT phi = std::pow(s[0], two * alpha) * std::pow(s[1], two - alpha * two);

        // obtain last element of g from the Newton-Raphson method
        FloatT abs_s = std::fabs(s[2]);
        if (abs_s > eps) {
            g[2] = powcone_internal::newton_raphson_powcone(abs_s, phi, alpha);
            if (s[2] < 0.0) {
                g[2] = -g[2];
            }
            g[0] = -(alpha * g[2] * s[2] + 1.0 + alpha) / s[0];
            g[1] = -((1.0 - alpha) * g[2] * s[2] + two - alpha) / s[1];
        } else {
            g[2] = 0.0;
            g[0] = -(1.0 + alpha) / s[0];
            g[1] = -(two - alpha) / s[1];
        }
        return g;
    }
};

} // namespace clarabel
