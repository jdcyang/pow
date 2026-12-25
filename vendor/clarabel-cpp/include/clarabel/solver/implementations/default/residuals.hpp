// C++ port of Clarabel.rs src/solver/implementations/default/residuals.rs
#pragma once

#include "clarabel/algebra/vecmath.hpp"

#include <vector>

namespace clarabel {

struct DefaultProblemData;
struct DefaultVariables;

// Residuals type for the default problem format
struct DefaultResiduals {
    // the main KKT residuals
    std::vector<FloatT> rx;
    std::vector<FloatT> rz;
    FloatT rtau = 1.0;

    // partial residuals for infeasibility checks
    std::vector<FloatT> rx_inf;
    std::vector<FloatT> rz_inf;

    // various inner products.
    // NB: these are invariant w.r.t equilibration
    FloatT dot_qx = 0.0;
    FloatT dot_bz = 0.0;
    FloatT dot_sz = 0.0;
    FloatT dot_xPx = 0.0;

    // the product Px by itself. Required for infeasibility checks
    std::vector<FloatT> Px;

    DefaultResiduals() = default;
    DefaultResiduals(size_t n, size_t m) : rx(n, 0.0), rz(m, 0.0), rx_inf(n, 0.0),
                                           rz_inf(m, 0.0), Px(n, 0.0) {}

    void update(const DefaultVariables &variables, const DefaultProblemData &data);
};

} // namespace clarabel
