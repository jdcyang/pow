// C++ port of Clarabel.rs src/solver/implementations/default/presolver.rs
#pragma once

#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/solver/cones/supportedcone.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"
#include "clarabel/utils/infbounds.hpp"

#include <optional>
#include <vector>

namespace clarabel {

struct DefaultSolution;
struct DefaultVariables;

struct PresolverRowReductionIndex {
    // vector of length = original RHS.  Entries are false
    // for those rows that should be eliminated before solve
    std::vector<bool> keep_logical;
};

// Presolver data for the standard solver implementation
class Presolver {
    // original cones of the problem (for future presolver use)
    std::vector<SupportedConeT> init_cones;

    // record of reduced constraints for NN cones with inf bounds
    std::optional<PresolverRowReductionIndex> reduce_map;

    // size of original and reduced RHS, respectively
    size_t mfull;
    size_t mreduced;

    // inf bound that was taken from the module level and should be
    // applied throughout.  Held here so that any subsequent change
    // to the module's state won't mess up our solver mid-solve
    double infbound;

public:
    Presolver(const CscMatrix &A, std::span<const FloatT> b,
              const std::vector<SupportedConeT> &cones, const DefaultSettings &settings);

    // true if the presolver has reduced the problem
    bool is_reduced() const { return reduce_map.has_value(); }

    // returns number of constraints eliminated
    size_t count_reduced() const { return mfull - mreduced; }

    std::tuple<CscMatrix, std::vector<FloatT>, std::vector<SupportedConeT>>
    presolve(const CscMatrix &A, std::span<const FloatT> b,
             const std::vector<SupportedConeT> &cones) const;

    void reverse_presolve(DefaultSolution &solution, const DefaultVariables &variables) const;

private:
    std::pair<CscMatrix, std::vector<FloatT>> reduce_A_b(const CscMatrix &A,
                                                         std::span<const FloatT> b) const;
    std::vector<SupportedConeT> reduce_cones(const std::vector<SupportedConeT> &cones) const;
};

} // namespace clarabel
