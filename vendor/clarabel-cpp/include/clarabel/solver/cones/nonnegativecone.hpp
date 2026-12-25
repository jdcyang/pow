// C++ port of Clarabel.rs src/solver/core/cones/nonnegativecone.rs
#pragma once

#include "clarabel/solver/cones/cone.hpp"
#include "clarabel/solver/cones/symmetric_common.hpp"

#include <cmath>
#include <vector>

namespace clarabel {

class NonnegativeCone : public Cone {
    size_t dim;
    std::vector<FloatT> w;
    std::vector<FloatT> lambda;

public:
    explicit NonnegativeCone(size_t dim) : dim(dim), w(dim, 0.0), lambda(dim, 0.0) {}

    size_t degree() const override { return dim; }
    size_t numel() const override { return dim; }
    bool is_symmetric() const override { return true; }
    bool is_sparse_expandable() const override { return false; }
    bool allows_primal_dual_scaling() const override { return true; }

    bool rectify_equilibration(std::span<FloatT> delta, std::span<const FloatT>) const override {
        vecmath::set(delta, 1.0);
        return false;
    }

    std::pair<FloatT, FloatT> margins(std::span<FloatT> z, PrimalOrDualCone) override {
        FloatT alpha = vecmath::minimum(z);
        FloatT beta = 0.0;
        for (FloatT zi : z) {
            beta += std::max(zi, 0.0);
        }
        return {alpha, beta};
    }

    void scaled_unit_shift(std::span<FloatT> z, FloatT alpha, PrimalOrDualCone) override {
        vecmath::translate(z, alpha);
    }

    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override {
        vecmath::set(z, 1.0);
        vecmath::set(s, 1.0);
    }

    void set_identity_scaling() override { vecmath::set(w, 1.0); }

    bool update_scaling(std::span<const FloatT> s, std::span<const FloatT> z, FloatT,
                        ScalingStrategy) override {
        for (size_t i = 0; i < dim; ++i) {
            lambda[i] = std::sqrt(s[i] * z[i]);
            w[i] = std::sqrt(s[i] / z[i]);
        }
        return true;
    }

    bool Hs_is_diagonal() const override { return true; }

    void get_Hs(std::span<FloatT> Hsblock) const override {
        assert(w.size() == Hsblock.size());
        for (size_t i = 0; i < w.size(); ++i) {
            Hsblock[i] = w[i] * w[i];
        }
    }

    void mul_Hs(std::span<FloatT> y, std::span<const FloatT> x, std::span<FloatT>) override {
        // NB: seemingly sensitive to order of multiplication
        for (size_t i = 0; i < y.size(); ++i) {
            y[i] = w[i] * (w[i] * x[i]);
        }
    }

    void affine_ds(std::span<FloatT> ds, std::span<const FloatT>) const override {
        assert(lambda.size() == ds.size());
        for (size_t i = 0; i < lambda.size(); ++i) {
            ds[i] = lambda[i] * lambda[i];
        }
    }

    void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT> step_z,
                           std::span<FloatT> step_s, FloatT sigma_mu) override {
        combined_ds_shift_symmetric(*this, shift, step_z, step_s, sigma_mu);
    }

    void ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT> ds, std::span<FloatT>,
                           std::span<const FloatT> z) override {
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = ds[i] / z[i];
        }
    }

    std::pair<FloatT, FloatT> step_length(std::span<const FloatT> dz, std::span<const FloatT> ds,
                                          std::span<const FloatT> z, std::span<const FloatT> s,
                                          const DefaultSettings &,
                                          FloatT alpha_max) override {
        assert(z.size() == s.size());
        assert(dz.size() == z.size());
        assert(ds.size() == s.size());

        FloatT alpha_z = alpha_max;
        FloatT alpha_s = alpha_max;

        for (size_t i = 0; i < z.size(); ++i) {
            if (dz[i] < 0.0) {
                alpha_z = std::min(alpha_z, -z[i] / dz[i]);
            }
            if (ds[i] < 0.0) {
                alpha_s = std::min(alpha_s, -s[i] / ds[i]);
            }
        }
        return {alpha_z, alpha_s};
    }

    FloatT compute_barrier(std::span<const FloatT> z, std::span<const FloatT> s,
                           std::span<const FloatT> dz, std::span<const FloatT> ds,
                           FloatT alpha) override {
        FloatT barrier = 0.0;
        for (size_t i = 0; i < z.size(); ++i) {
            FloatT si = s[i] + alpha * ds[i];
            FloatT zi = z[i] + alpha * dz[i];
            barrier -= logsafe(si * zi);
        }
        return barrier;
    }

    SupportedConeTag tag() const override { return SupportedConeTag::NonnegativeCone; }

    //---------------------------------------------
    // operations supported by symmetric cones only

    // x = λ \ z
    void lambda_inv_circ_op(std::span<FloatT> x, std::span<const FloatT> z) {
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = z[i] / lambda[i];
        }
    }

    void mul_W(MatrixShape, std::span<FloatT> y, std::span<const FloatT> x, FloatT alpha,
               FloatT beta) {
        assert(y.size() == x.size());
        assert(y.size() == w.size());
        for (size_t i = 0; i < y.size(); ++i) {
            y[i] = alpha * (x[i] * w[i]) + beta * y[i];
        }
    }

    void mul_Winv(MatrixShape, std::span<FloatT> y, std::span<const FloatT> x, FloatT alpha,
                  FloatT beta) {
        assert(y.size() == x.size());
        assert(y.size() == w.size());
        for (size_t i = 0; i < y.size(); ++i) {
            y[i] = alpha * (x[i] / w[i]) + beta * y[i];
        }
    }

    // Jordan algebra operations
    void circ_op(std::span<FloatT> x, std::span<const FloatT> y, std::span<const FloatT> z) {
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = y[i] * z[i];
        }
    }

    void inv_circ_op(std::span<FloatT> x, std::span<const FloatT> y, std::span<const FloatT> z) {
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = z[i] / y[i];
        }
    }
};

} // namespace clarabel
