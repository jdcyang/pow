// C++ port of Clarabel.rs src/solver/core/cones/genpowcone.rs
#pragma once

#include "clarabel/solver/cones/nonsymmetric_common.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <span>
#include <vector>

namespace clarabel {

namespace genpowcone_internal {

// ----------------------------------------------
//  internal operations for generalized power cones

// Newton-Raphson method:
// solve a one-dimensional equation f(x) = 0
// x(k+1) = x(k) - f(x(k))/f'(x(k))
// When we initialize x0 such that 0 < x0 < x* and f(x0) > 0,
// the Newton-Raphson method converges quadratically
inline FloatT newton_raphson_genpowcone(FloatT norm_r, std::span<const FloatT> p, FloatT phi,
                                        std::span<const FloatT> alpha, FloatT psi) {
    // init point x0: f(x0) > 0
    FloatT x0 = -1.0 / norm_r +
                (psi * norm_r +
                 std::sqrt((phi / norm_r / norm_r + psi * psi - 1.0) * phi)) /
                    (phi - norm_r * norm_r);

    // function for f(x) = 0
    auto f0 = [norm_r, p, alpha](FloatT x) -> FloatT {
        constexpr FloatT two = 2.0;
        FloatT f = -logsafe(two * x / norm_r + x * x);
        for (size_t i = 0; i < alpha.size(); ++i) {
            f += two * alpha[i] *
                 (logsafe(x * norm_r + (1.0 + alpha[i]) / alpha[i]) - logsafe(p[i]));
        }
        return f;
    };

    // first derivative
    auto f1 = [norm_r, alpha](FloatT x) -> FloatT {
        constexpr FloatT two = 2.0;
        FloatT f = -(two * x + two / norm_r) / (x * x + two * x / norm_r);
        for (size_t i = 0; i < alpha.size(); ++i) {
            f += two * alpha[i] * norm_r / (norm_r * x + (1.0 + alpha[i]) / alpha[i]);
        }
        return f;
    };
    return nonsymmetric_internal::newton_raphson_onesided(x0, f0, f1);
}

} // namespace genpowcone_internal

// -------------------------------------
// Generalized Power Cone
// -------------------------------------
class GenPowerCone : public Cone {
  public:
    // internal data (GenPowerConeData in Rust)
    struct Data {
        // gradient of the dual barrier at z
        std::vector<FloatT> grad;
        // holds copy of z at scaling point
        std::vector<FloatT> z;

        // central path parameter
        FloatT mu = 1.0;

        // vectors for rank 3 update representation of Hs
        std::vector<FloatT> p;
        std::vector<FloatT> q;
        std::vector<FloatT> r;
        std::vector<FloatT> d1;

        // additional scalar terms for rank-2 rep
        FloatT d2 = 0.0;
        // additional constant for initialization in the Newton-Raphson method
        FloatT psi = 0.0;

        // work vector length dim, e.g. for line searches
        std::vector<FloatT> work;
        // work vector exclusively for computing the primal barrier function.
        std::vector<FloatT> work_pb;
    };

    std::vector<FloatT> alpha; // power defining the cone.  length determines dim1

  private:
    size_t dim2_; // dimension of w
    Data data;

  public:
    GenPowerCone(std::vector<FloatT> alpha, size_t dim2)
        : alpha(std::move(alpha)), dim2_(dim2) {
        size_t d1 = this->alpha.size();
        size_t dim = d1 + dim2;

        // checks ported from the Rust constructor
        assert(std::all_of(this->alpha.begin(), this->alpha.end(),
                           [](FloatT r) { return r > 0.0; }));
        assert(std::fabs(1.0 - vecmath::sum(std::span<const FloatT>(this->alpha))) <
               std::numeric_limits<FloatT>::epsilon() *
                   static_cast<FloatT>(this->alpha.size()) * 0.5);

        data.grad.assign(dim, 0.0);
        data.z.assign(dim, 0.0);
        data.p.assign(dim, 0.0);
        data.q.assign(d1, 0.0);
        data.r.assign(dim2, 0.0);
        data.d1.assign(d1, 0.0);
        data.psi = 1.0 / vecmath::sumsq(std::span<const FloatT>(this->alpha));
        data.work.assign(dim, 0.0);
        data.work_pb.assign(dim, 0.0);
    }

    // read-only access to internal data (used by KKT sparse expansion)
    const Data &cone_data() const { return data; }

    size_t dim1() const { return alpha.size(); }
    size_t dim2() const { return dim2_; }
    size_t dim() const { return dim1() + dim2(); }

    size_t degree() const override { return dim1() + 1; }
    size_t numel() const override { return dim(); }
    bool is_symmetric() const override { return false; }

    bool is_sparse_expandable() const override {
        // we do not currently have a way of representing
        // this cone in non-expanded form
        return true;
    }

    bool allows_primal_dual_scaling() const override { return false; }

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

    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override {
        size_t d1 = dim1();
        for (size_t i = 0; i < d1; ++i) {
            s[i] = std::sqrt(1.0 + alpha[i]);
        }
        vecmath::set(s.subspan(d1), 0.0);

        vecmath::copy_from(z, s);
    }

    void set_identity_scaling() override {
        // We should never use identity scaling because
        // we never want to allow symmetric initialization
        std::abort(); // unreachable!() in Rust
    }

    bool update_scaling(std::span<const FloatT>, std::span<const FloatT> z, FloatT mu,
                        ScalingStrategy) override {
        // update both gradient and Hessian for function f*(z) at the point z
        update_dual_grad_H(z);
        data.mu = mu;

        // K.z .= z
        vecmath::copy_from(std::span<FloatT>(data.z), z);

        return true;
    }

    bool Hs_is_diagonal() const override { return true; }

    void get_Hs(std::span<FloatT> Hsblock) const override {
        // we are returning here the diagonal D = [d1; d2] block
        size_t d1 = dim1();

        for (size_t i = 0; i < d1; ++i) {
            Hsblock[i] = data.mu * data.d1[i];
        }
        vecmath::set(Hsblock.subspan(d1), data.mu * data.d2);
    }

    void mul_Hs(std::span<FloatT> y, std::span<const FloatT> x, std::span<FloatT>) override {
        // Hs = μ*(D + pp' -qq' -rr')

        size_t d1 = dim1();

        FloatT coef_p = vecmath::dot(std::span<const FloatT>(data.p), x);
        FloatT coef_q = vecmath::dot(std::span<const FloatT>(data.q), x.first(d1));
        FloatT coef_r = vecmath::dot(std::span<const FloatT>(data.r), x.subspan(d1));

        // y1 .= K.d1 .* x1 - coef_q.*K.q
        // NB: d1 is a vector
        for (size_t i = 0; i < d1; ++i) {
            y[i] = data.d1[i] * x[i] - coef_q * data.q[i];
        }

        // y2 .= K.d2 .* x2 - coef_r.*K.r.
        // NB: d2 is a scalar
        for (size_t j = 0; j < dim2_; ++j) {
            y[d1 + j] = data.d2 * x[d1 + j] - coef_r * data.r[j];
        }

        vecmath::axpby(y, coef_p, std::span<const FloatT>(data.p), 1.0);
        vecmath::scale(y, data.mu);
    }

    void affine_ds(std::span<FloatT> ds, std::span<const FloatT> s) const override {
        vecmath::copy_from(ds, s);
    }

    void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT>, std::span<FloatT>,
                           FloatT sigma_mu) override {
        // YC: No 3rd order correction at present
        vecmath::scalarop_from(shift, [sigma_mu](FloatT g) { return g * sigma_mu; },
                               std::span<const FloatT>(data.grad));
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

        std::span<FloatT> work(data.work);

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
        FloatT barrier = 0.0;
        std::span<FloatT> work(data.work);

        vecmath::waxpby(work, 1.0, s, alpha, ds);
        barrier += barrier_primal(work);

        vecmath::waxpby(work, 1.0, z, alpha, dz);
        barrier += barrier_dual(work);

        return barrier;
    }

    SupportedConeTag tag() const override { return SupportedConeTag::GenPowerCone; }

    //---------------------------------------------
    // internal operations (NonsymmetricCone in Rust)

    // Returns true if s is primal feasible
    bool is_primal_feasible(std::span<const FloatT> s) const {
        constexpr FloatT two = 2.0;
        size_t d1 = dim1();

        bool all_positive = true;
        for (size_t i = 0; i < d1; ++i) {
            if (!(s[i] > 0.0)) {
                all_positive = false;
                break;
            }
        }
        if (all_positive) {
            FloatT res = 0.0;
            for (size_t i = 0; i < d1; ++i) {
                res += two * alpha[i] * logsafe(s[i]);
            }
            res = std::exp(res) - vecmath::sumsq(s.subspan(d1));

            if (res > 0.0) {
                return true;
            }
        }
        return false;
    }

    // Returns true if z is dual feasible
    bool is_dual_feasible(std::span<const FloatT> z) const {
        constexpr FloatT two = 2.0;
        size_t d1 = dim1();

        bool all_positive = true;
        for (size_t i = 0; i < d1; ++i) {
            if (!(z[i] > 0.0)) {
                all_positive = false;
                break;
            }
        }
        if (all_positive) {
            FloatT res = 0.0;
            for (size_t i = 0; i < d1; ++i) {
                res += two * alpha[i] * logsafe(z[i] / alpha[i]);
            }
            res = std::exp(res) - vecmath::sumsq(z.subspan(d1));

            if (res > 0.0) {
                return true;
            }
        }
        return false;
    }

    FloatT barrier_primal(std::span<const FloatT> s) {
        // Primal barrier: f(s) = ⟨s,g(s)⟩ - f*(-g(s))
        // NB: ⟨s,g(s)⟩ = -(dim1(K)+1) = - ν

        // can't use "work" here because it was already
        // used to construct the argument s in some cases
        std::span<FloatT> g(data.work_pb);

        gradient_primal(g, s);
        vecmath::negate(g); //-g(s)

        return -barrier_dual(std::span<const FloatT>(g)) - static_cast<FloatT>(degree());
    }

    FloatT barrier_dual(std::span<const FloatT> z) {
        // Dual barrier:
        constexpr FloatT two = 2.0;
        size_t d1 = dim1();

        FloatT res = 0.0;
        for (size_t i = 0; i < d1; ++i) {
            res += two * alpha[i] * logsafe(z[i] / alpha[i]);
        }
        res = std::exp(res) - vecmath::sumsq(z.subspan(d1));

        FloatT barrier = -logsafe(res);
        for (size_t i = 0; i < d1; ++i) {
            barrier -= logsafe(z[i]) * (1.0 - alpha[i]);
        }

        return barrier;
    }

    // NB: higher_correction is unimplemented!() in Rust
    // (no 3rd order correction for this cone).

    void update_dual_grad_H(std::span<const FloatT> z) {
        constexpr FloatT two = 2.0;
        size_t d1 = dim1();

        FloatT phi = 1.0;
        for (size_t i = 0; i < d1; ++i) {
            phi *= std::pow(z[i] / alpha[i], two * alpha[i]);
        }

        FloatT norm2w = vecmath::sumsq(z.subspan(d1));
        FloatT zeta = phi - norm2w;
        assert(zeta > 0.0);

        // compute the gradient at z; τ shares memory with q
        std::vector<FloatT> &tau = data.q;

        for (size_t i = 0; i < d1; ++i) {
            tau[i] = two * alpha[i] / z[i];
            data.grad[i] = -tau[i] * phi / zeta - (1.0 - alpha[i]) / z[i];
        }

        for (size_t j = 0; j < dim2_; ++j) {
            data.grad[d1 + j] = (two / zeta) * z[d1 + j];
        }

        // compute Hessian information at z
        FloatT p0 = std::sqrt(phi * (phi + norm2w) / two);
        FloatT p1 = -two * phi / p0;
        FloatT q0 = std::sqrt(zeta * phi / two);
        FloatT r1 = two * std::sqrt(zeta / (phi + norm2w));

        // compute the diagonal d1,d2
        for (size_t i = 0; i < d1; ++i) {
            data.d1[i] = tau[i] * phi / (zeta * z[i]) + (1.0 - alpha[i]) / (z[i] * z[i]);
        }
        data.d2 = two / zeta;

        // compute p, q, r where τ shares memory with q
        for (size_t i = 0; i < d1; ++i) {
            data.p[i] = (p0 / zeta) * tau[i];
        }
        for (size_t j = 0; j < dim2_; ++j) {
            data.p[d1 + j] = (p1 / zeta) * z[d1 + j];
        }

        vecmath::scale(std::span<FloatT>(data.q), q0 / zeta);
        for (size_t j = 0; j < dim2_; ++j) {
            data.r[j] = (r1 / zeta) * z[d1 + j];
        }
    }

    //---------------------------------------------
    // NonsymmetricNDCone operation

    // Compute the primal gradient of f(s) at s
    void gradient_primal(std::span<FloatT> g, std::span<const FloatT> s) const {
        size_t d1 = dim1();
        constexpr FloatT eps = std::numeric_limits<FloatT>::epsilon();

        // unscaled phi
        FloatT phi = 1.0;
        for (size_t i = 0; i < d1; ++i) {
            phi *= std::pow(s[i], 2.0 * alpha[i]);
        }

        // obtain g1 from the Newton-Raphson method
        std::span<const FloatT> p = s.first(d1);
        std::span<const FloatT> r = s.subspan(d1);
        std::span<FloatT> gp = g.first(d1);
        std::span<FloatT> gr = g.subspan(d1);
        FloatT norm_r = vecmath::norm(r);

        if (norm_r > eps) {
            FloatT g1 = genpowcone_internal::newton_raphson_genpowcone(
                norm_r, p, phi, std::span<const FloatT>(alpha), data.psi);

            // NB: this matches the Rust source, which scales data.r
            // here rather than the input r (= s[dim1..]).
            for (size_t j = 0; j < gr.size(); ++j) {
                gr[j] = (g1 / norm_r) * data.r[j];
            }

            for (size_t i = 0; i < d1; ++i) {
                gp[i] = -(1.0 + alpha[i] + alpha[i] * g1 * norm_r) / p[i];
            }
        } else {
            vecmath::set(gr, 0.0);

            for (size_t i = 0; i < d1; ++i) {
                gp[i] = -(1.0 + alpha[i]) / p[i];
            }
        }
    }
};

} // namespace clarabel
