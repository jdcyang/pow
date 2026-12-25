// C++ port of Clarabel.rs src/solver/core/cones/mod.rs (Cone trait)
#pragma once

#include "clarabel/algebra/utils.hpp"
#include "clarabel/algebra/vecmath.hpp"

#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace clarabel {

struct DefaultSettings; // CoreSettings alias target (implementations/default/settings.rs)

// marker for primal / dual distinctions
enum class PrimalOrDualCone { PrimalCone, DualCone };

// Scaling strategy for NT scaling updates (core/solver.rs)
enum class ScalingStrategy { PrimalDual, Dual };

// tags for the supported cone types
enum class SupportedConeTag : int {
    ZeroCone = 0,
    NonnegativeCone,
    SecondOrderCone,
    ExponentialCone,
    PowerCone,
    GenPowerCone,
    PSDTriangleCone,
};

inline const char *to_string(SupportedConeTag tag) {
    switch (tag) {
    case SupportedConeTag::ZeroCone:
        return "ZeroCone";
    case SupportedConeTag::NonnegativeCone:
        return "NonnegativeCone";
    case SupportedConeTag::SecondOrderCone:
        return "SecondOrderCone";
    case SupportedConeTag::ExponentialCone:
        return "ExponentialCone";
    case SupportedConeTag::PowerCone:
        return "PowerCone";
    case SupportedConeTag::GenPowerCone:
        return "GenPowerCone";
    case SupportedConeTag::PSDTriangleCone:
        return "PSDTriangleCone";
    }
    return "UnknownCone";
}

// helper: subspan over an index range [first, last)
template <typename T>
inline std::span<T> subrng(std::span<T> v, size_t first, size_t last) {
    return v.subspan(first, last - first);
}
template <typename T>
inline std::span<T> subrng(std::vector<T> &v, size_t first, size_t last) {
    return std::span<T>(v).subspan(first, last - first);
}
template <typename T>
inline std::span<const T> subrng(std::span<const T> v, size_t first, size_t last) {
    return v.subspan(first, last - first);
}
template <typename T>
inline std::span<const T> subrng(const std::vector<T> &v, size_t first, size_t last) {
    return std::span<const T>(v).subspan(first, last - first);
}

//---------------------------------------------------------
// Cone interface (port of the Cone<T> trait)
//
// Linearized centrality condition notes (from the Rust docs):
//
// For nonsymmetric cones:
//   centrality: s = -μg(z)
//   linearized: Δs + μH(z)Δz = -ds = -(affine_ds + combined_ds_shift)
//   affine term (affine_ds): s
//   shift term: μg(z) plus higher order corrections
//   recovery:  Δs = -(ds + μHΔz)  (offset = ds)
//
// For symmetric cones:
//   centrality: W(z + Δz) ∘ W⁻ᵀ(s + Δs) = μe
//   linearized: λ ∘ (WΔz + WᵀΔs) = -ds
//   affine term: λ ∘ λ
//   shift term: W⁻¹Δs_aff ∘ WΔz_aff - σμe  (Mehrotra correction)
//   recovery: Δs = -(Wᵀ(λ\ds) + WᵀWΔz)  (offset = Wᵀ(λ\ds))
//---------------------------------------------------------

class Cone {
public:
    virtual ~Cone() = default;

    // basic sizing
    virtual size_t degree() const = 0;
    virtual size_t numel() const = 0;

    // can the cone provide a sparse expanded representation?
    virtual bool is_sparse_expandable() const = 0;

    // is the cone symmetric?  NB: zero cone still reports true
    virtual bool is_symmetric() const = 0;

    // report false if only dual scaling is implemented (e.g. GenPowerCone)
    virtual bool allows_primal_dual_scaling() const = 0;

    // converts an elementwise scaling into a scaling that
    // preserves cone membership
    virtual bool rectify_equilibration(std::span<FloatT> delta,
                                       std::span<const FloatT> e) const = 0;

    // returns (α,β) such that z - α·e is just on the cone boundary.
    // α >= 0 indicates z ∈ cone.  β is the sum of the positive margins.
    virtual std::pair<FloatT, FloatT> margins(std::span<FloatT> z, PrimalOrDualCone pd) = 0;

    // unit vectors and cone initialization
    virtual void scaled_unit_shift(std::span<FloatT> z, FloatT alpha, PrimalOrDualCone pd) = 0;
    virtual void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) = 0;

    // scaling points
    virtual void set_identity_scaling() = 0;
    virtual bool update_scaling(std::span<const FloatT> s, std::span<const FloatT> z, FloatT mu,
                                ScalingStrategy scaling_strategy) = 0;

    // operations on the Hessian of the centrality condition:
    // W^TW for symmetric cones, μH(s) for nonsymmetric cones
    virtual bool Hs_is_diagonal() const = 0;
    virtual void get_Hs(std::span<FloatT> Hsblock) const = 0;
    virtual void mul_Hs(std::span<FloatT> y, std::span<const FloatT> x,
                        std::span<FloatT> work) = 0;

    // linearized centrality condition functions
    virtual void affine_ds(std::span<FloatT> ds, std::span<const FloatT> s) const = 0;
    virtual void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT> step_z,
                                   std::span<FloatT> step_s, FloatT sigma_mu) = 0;
    virtual void ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT> ds,
                                   std::span<FloatT> work, std::span<const FloatT> z) = 0;

    // maximum step length in a search direction, returns (αz, αs)
    virtual std::pair<FloatT, FloatT> step_length(std::span<const FloatT> dz,
                                                  std::span<const FloatT> ds,
                                                  std::span<const FloatT> z,
                                                  std::span<const FloatT> s,
                                                  const DefaultSettings &settings,
                                                  FloatT alpha_max) = 0;

    // barrier function at (z+αdz, s+αds)
    virtual FloatT compute_barrier(std::span<const FloatT> z, std::span<const FloatT> s,
                                   std::span<const FloatT> dz, std::span<const FloatT> ds,
                                   FloatT alpha) = 0;

    // tag of the concrete cone type
    virtual SupportedConeTag tag() const = 0;
};

using ConePtr = std::unique_ptr<Cone>;

} // namespace clarabel
