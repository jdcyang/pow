// C++ port of Clarabel.rs src/utils/infbounds.rs
#pragma once

#include <atomic>

namespace clarabel {

// Constant indicating that an inequality bound is to be treated as
// infinite.  If presolve_enable is true, any such constraints are
// removed.  Bounds for all other cones with values greater than this
// are capped at this value.
inline constexpr double INFINITY_DEFAULT = 1e20;

inline std::atomic<double> &infinity_storage() {
    static std::atomic<double> value{INFINITY_DEFAULT};
    return value;
}

// revert internal infinity bound to its default value
inline void default_infinity() { infinity_storage().store(INFINITY_DEFAULT); }

// set the internal infinity bound to a new value
inline void set_infinity(double v) { infinity_storage().store(v); }

// get the current value of the internal infinity bound
inline double get_infinity() { return infinity_storage().load(); }

} // namespace clarabel
