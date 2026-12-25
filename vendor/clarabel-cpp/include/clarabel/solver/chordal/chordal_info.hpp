// C++ port of Clarabel.rs src/solver/chordal/chordal_info.rs (interface)
// Implementation in src/solver/chordal/.
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/solver/cones/supportedcone.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"
#include "clarabel/solver/implementations/default/variables.hpp"

#include <memory>
#include <tuple>
#include <vector>

namespace clarabel {

// Chordal decomposition information for PSD cones.
class ChordalInfo {
public:
    ChordalInfo(const CscMatrix &A, std::span<const FloatT> b,
                const std::vector<SupportedConeT> &cones, const DefaultSettings &settings);
    ~ChordalInfo();
    ChordalInfo(ChordalInfo &&) noexcept;
    ChordalInfo &operator=(ChordalInfo &&) noexcept;
    ChordalInfo(const ChordalInfo &) = delete;

    bool is_decomposed() const;

    size_t init_cone_count() const;
    size_t init_psd_cone_count() const;
    size_t final_cone_count() const;
    size_t final_psd_cone_count() const;
    size_t premerge_psd_cone_count() const;
    size_t decomposable_cone_count() const;
    size_t final_psd_cones_added() const;
    size_t premerge_psd_cones_added() const;
    std::pair<size_t, size_t> get_decomposed_dim_and_overlaps() const;

    // augment the problem data with the decomposed form
    std::tuple<CscMatrix, std::vector<FloatT>, CscMatrix, std::vector<FloatT>,
               std::vector<SupportedConeT>>
    decomp_augment(const CscMatrix &P, std::span<const FloatT> q, const CscMatrix &A,
                   std::span<const FloatT> b, const DefaultSettings &settings);

    // recover the solution of the original problem from the decomposed one
    DefaultVariables decomp_reverse(const DefaultVariables &variables,
                                    const std::vector<SupportedConeT> &cones,
                                    const DefaultSettings &settings) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace clarabel
