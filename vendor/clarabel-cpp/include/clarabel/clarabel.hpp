// Clarabel.cpp — C++ port of the Clarabel conic interior point solver
// (from Clarabel.jl / Clarabel.rs v0.11.1, Oxford Control, Apache-2.0).
//
// Solves convex optimization problems of the form
//
//   minimize    (1/2)x'Px + q'x
//   subject to  Ax + s = b
//               s ∈ K
//
// with K a composition of convex cones (Zero, Nonnegative, SecondOrder,
// Exponential, Power, Generalized Power, PSD Triangle).
//
// This port is self-contained (no BLAS/LAPACK or other third-party
// dependencies) and uses double precision throughout.
#pragma once

// algebra
#include "clarabel/algebra/csc_matrix.hpp"
#include "clarabel/algebra/dense_matrix.hpp"
#include "clarabel/algebra/vecmath.hpp"

// solver API
#include "clarabel/solver/cones/supportedcone.hpp"
#include "clarabel/solver/implementations/default/solver.hpp"
#include "clarabel/solver/statuscodes.hpp"

// misc user-facing utilities
#include "clarabel/utils/infbounds.hpp"

namespace clarabel {

// library version (matches the Clarabel.rs/.jl version this port tracks)
inline constexpr const char *VERSION = "0.11.1";

} // namespace clarabel
