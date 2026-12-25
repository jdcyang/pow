// C++ port of Clarabel.rs src/solver/implementations/default/equilibration.rs
#pragma once

#include "clarabel/algebra/vecmath.hpp"

#include <vector>

namespace clarabel {

// Data from the Ruiz equilibration procedure.
// Fields d,e,dinv,einv are vectors of scaling values to be
// treated as diagonal scaling data.
struct DefaultEquilibrationData {
    // vector of variable scaling terms
    std::vector<FloatT> d;
    // vector of inverse variable scaling terms
    std::vector<FloatT> dinv;
    // vector of constraint scaling terms
    std::vector<FloatT> e;
    // vector of inverse constraint scaling terms
    std::vector<FloatT> einv;
    // overall scaling for objective function
    FloatT c = 1.0;

    DefaultEquilibrationData() = default;
    DefaultEquilibrationData(size_t n, size_t m)
        : d(n, 1.0), dinv(n, 1.0), e(m, 1.0), einv(m, 1.0) {}
};

} // namespace clarabel
