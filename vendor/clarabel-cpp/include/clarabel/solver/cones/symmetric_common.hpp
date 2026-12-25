// C++ port of Clarabel.rs src/solver/core/cones/symmetric_common.rs
//
// Blanket helpers for all symmetric cones (NN, SOC, PSD, Zero).
// The cone type C must provide:
//   mul_W(MatrixShape, y, x, α, β)
//   mul_Winv(MatrixShape, y, x, α, β)
//   circ_op(x, y, z)
//   lambda_inv_circ_op(x, z)     // x = λ \ z
//   scaled_unit_shift(z, α, PrimalOrDualCone)
#pragma once

#include "clarabel/solver/cones/cone.hpp"

namespace clarabel {

// compute shift in the combined step:
//     λ ∘ (WΔz + W⁻ᵀΔs) = -(affine_ds + shift)
// The affine term (computed in affine_ds) is λ ∘ λ
// The shift term is W⁻¹Δs ∘ WΔz - σμe
template <typename C>
void combined_ds_shift_symmetric(C &cone, std::span<FloatT> shift, std::span<FloatT> step_z,
                                 std::span<FloatT> step_s, FloatT sigma_mu) {
    // The shift must be assembled carefully if we want to be economical
    // with allocated memory.  Modifies step_z and step_s in place since
    // they are from the affine step and not needed anymore.
    //
    // We can't have aliasing vector arguments to mul_W / mul_Winv, so
    // we need a temporary variable: Δz <= WΔz and Δs <= W⁻¹Δs.

    // shift vector used as workspace for a few steps
    auto tmp = shift;

    // Δz <- WΔz
    vecmath::copy_from(tmp, std::span<const FloatT>(step_z));
    cone.mul_W(MatrixShape::N, step_z, std::span<const FloatT>(tmp), 1.0, 0.0);

    // Δs <- W⁻¹Δs
    vecmath::copy_from(tmp, std::span<const FloatT>(step_s));
    cone.mul_Winv(MatrixShape::T, step_s, std::span<const FloatT>(tmp), 1.0, 0.0);

    // shift = W⁻¹Δs ∘ WΔz - σμe
    cone.circ_op(shift, std::span<const FloatT>(step_s), std::span<const FloatT>(step_z));

    // cone will be self dual, so Primal/Dual not important
    cone.scaled_unit_shift(shift, -sigma_mu, PrimalOrDualCone::PrimalCone);
}

// compute the constant part of Δs when written as a function of Δz
// in the solution of a KKT system
template <typename C>
void ds_from_dz_offset_symmetric(C &cone, std::span<FloatT> out, std::span<const FloatT> ds,
                                 std::span<FloatT> work) {
    // tmp = λ \ ds
    cone.lambda_inv_circ_op(work, ds);

    // out = Wᵀ(λ \ ds) = Wᵀ(work)
    cone.mul_W(MatrixShape::T, out, std::span<const FloatT>(work), 1.0, 0.0);
}

} // namespace clarabel
