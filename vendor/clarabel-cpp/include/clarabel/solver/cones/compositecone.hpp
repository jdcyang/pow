// C++ port of Clarabel.rs src/solver/core/cones/compositecone.rs
#pragma once

#include "clarabel/solver/cones/supportedcone.hpp"

#include <unordered_map>

namespace clarabel {

class CompositeCone : public Cone {
    std::vector<ConePtr> cones;

    // type count for each cone type
    std::unordered_map<SupportedConeTag, size_t> type_counts;

    // overall size of the composite cone
    size_t numel_ = 0;
    size_t degree_ = 0;

    // ranges [first,last) for the indices of the constituent cones
    std::vector<std::pair<size_t, size_t>> rng_cones;

    // ranges for the indices of the constituent Hs blocks
    std::vector<std::pair<size_t, size_t>> rng_blocks;

    bool is_symmetric_ = true;

public:
    explicit CompositeCone(const std::vector<SupportedConeT> &types);

    size_t len() const { return cones.size(); }
    bool empty() const { return cones.empty(); }

    // access to constituent cones
    Cone &operator[](size_t i) { return *cones[i]; }
    const Cone &operator[](size_t i) const { return *cones[i]; }
    size_t size() const { return cones.size(); }

    size_t get_type_count(SupportedConeTag tag) const {
        auto it = type_counts.find(tag);
        return it == type_counts.end() ? 0 : it->second;
    }

    const std::vector<std::pair<size_t, size_t>> &cone_ranges() const { return rng_cones; }
    const std::vector<std::pair<size_t, size_t>> &block_ranges() const { return rng_blocks; }

    //--- Cone interface ---
    size_t degree() const override { return degree_; }
    size_t numel() const override { return numel_; }
    bool is_symmetric() const override { return is_symmetric_; }
    bool is_sparse_expandable() const override;
    bool allows_primal_dual_scaling() const override;
    bool rectify_equilibration(std::span<FloatT> delta, std::span<const FloatT> e) const override;
    std::pair<FloatT, FloatT> margins(std::span<FloatT> z, PrimalOrDualCone pd) override;
    void scaled_unit_shift(std::span<FloatT> z, FloatT alpha, PrimalOrDualCone pd) override;
    void unit_initialization(std::span<FloatT> z, std::span<FloatT> s) override;
    void set_identity_scaling() override;
    bool update_scaling(std::span<const FloatT> s, std::span<const FloatT> z, FloatT mu,
                        ScalingStrategy scaling_strategy) override;
    bool Hs_is_diagonal() const override;
    void get_Hs(std::span<FloatT> Hsblock) const override;
    void mul_Hs(std::span<FloatT> y, std::span<const FloatT> x, std::span<FloatT> work) override;
    void affine_ds(std::span<FloatT> ds, std::span<const FloatT> s) const override;
    void combined_ds_shift(std::span<FloatT> shift, std::span<FloatT> step_z,
                           std::span<FloatT> step_s, FloatT sigma_mu) override;
    void ds_from_dz_offset(std::span<FloatT> out, std::span<const FloatT> ds,
                           std::span<FloatT> work, std::span<const FloatT> z) override;
    std::pair<FloatT, FloatT> step_length(std::span<const FloatT> dz, std::span<const FloatT> ds,
                                          std::span<const FloatT> z, std::span<const FloatT> s,
                                          const DefaultSettings &settings,
                                          FloatT alpha_max) override;
    FloatT compute_barrier(std::span<const FloatT> z, std::span<const FloatT> s,
                           std::span<const FloatT> dz, std::span<const FloatT> ds,
                           FloatT alpha) override;
    SupportedConeTag tag() const override;
};

} // namespace clarabel
