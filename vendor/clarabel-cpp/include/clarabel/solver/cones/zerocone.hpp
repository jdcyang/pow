// C++ port of Clarabel.rs src/solver/core/cones/zerocone.rs
#pragma once

#include "clarabel/solver/cones/cone.hpp"
#include "clarabel/solver/cones/symmetric_common.hpp"

#include <limits>

namespace clarabel {

class ZeroCone : public Cone {
    size_t dim;

public:
    explicit ZeroCone(size_t dim) : dim(dim) {}

    size_t degree() const override { return 0; }
    size_t numel() const override { return dim; }
    bool is_symmetric() const override { return true; }
    bool is_sparse_expandable() const override { return false; }
    bool allows_primal_dual_scaling() const override { return true; }

    bool rectify_equilibration(std::span<FloatT> delta, std::span<const FloatT>) const override {
        vecmath::set(delta, 1.0);
        return false;
    }

    std::pair<FloatT, FloatT> margins(std::span<FloatT>, PrimalOrDualCone) override {
        // infinite minimum margin and zero total margin
        return {std::numeric_limits<FloatT>::max(), 0.0};
    }

    void scaled_unit_shift(std::span<FloatT> z, FloatT, PrimalOrDualCone pd) override {
        if (pd == PrimalOrDualCone::PrimalCone) {
            vecmath::set(z, 0.0);
        }
        // else do nothing
    }

    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override {
        vecmath::set(s, 0.0);
        vecmath::set(z, 0.0);
    }

    void set_identity_scaling() override { /* nothing to do */ }

    bool update_scaling(std::span<const FloatT>, std::span<const FloatT>, FloatT,
                        ScalingStrategy) override {
        return true;
    }

    bool Hs_is_diagonal() const override { return true; }

    void get_Hs(std::span<FloatT> Hsblock) const override { vecmath::set(Hsblock, 0.0); }

    void mul_Hs(std::span<FloatT> y, std::span<const FloatT>, std::span<FloatT>) override {
        vecmath::set(y, 0.0);
    }

    void affine_ds(std::span<FloatT> ds, std::span<const FloatT>) const override {
        vecmath::set(ds, 0.0);
    }

    void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT>, std::span<FloatT>,
                           FloatT) override {
        vecmath::set(shift, 0.0);
    }

    void ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT>, std::span<FloatT>,
                           std::span<const FloatT>) override {
        vecmath::set(out, 0.0);
    }

    std::pair<FloatT, FloatT> step_length(std::span<const FloatT>, std::span<const FloatT>,
                                          std::span<const FloatT>, std::span<const FloatT>,
                                          const DefaultSettings &,
                                          FloatT alpha_max) override {
        // equality constraints allow arbitrary step length
        return {alpha_max, alpha_max};
    }

    FloatT compute_barrier(std::span<const FloatT>, std::span<const FloatT>,
                           std::span<const FloatT>, std::span<const FloatT>, FloatT) override {
        return 0.0;
    }

    SupportedConeTag tag() const override { return SupportedConeTag::ZeroCone; }
};

} // namespace clarabel
