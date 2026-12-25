// C++ port of Clarabel.rs src/algebra/{floats,scalarmath,vecmath}.rs
// FloatT is fixed to double in this port.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace clarabel {

using FloatT = double;

namespace constexprs {
constexpr FloatT PI = 3.14159265358979323846264338327950288;
constexpr FloatT FRAC_PI_2 = PI / 2.0;
constexpr FloatT INFINITY_D = std::numeric_limits<FloatT>::infinity();
} // namespace constexprs

//-----------------------------------------------
// ScalarMath (scalarmath.rs)

inline FloatT clip(FloatT x, FloatT min_thresh, FloatT max_thresh) {
    if (x < min_thresh) {
        return min_thresh;
    } else if (x > max_thresh) {
        return max_thresh;
    }
    return x;
}

// Safe calculation for log barriers: log(x) if x > 0, else -inf
inline FloatT logsafe(FloatT x) {
    if (x <= 0.0) {
        return -std::numeric_limits<FloatT>::infinity();
    }
    return std::log(x);
}

constexpr size_t triangular_number(size_t k) { return (k * (k + 1)) >> 1; }

// 0-based index into a packed triangle. Same as triangular_number(k+1) - 1
constexpr size_t triangular_index(size_t k) { return (k * (k + 3)) >> 1; }

// simple truncation isqrt, works for inputs < 2^53 or so
inline size_t isqrt(size_t v) { return static_cast<size_t>(std::sqrt(static_cast<double>(v))); }

// given an index into the upper triangular part of a matrix, return (row, col)
inline std::pair<size_t, size_t> upper_triangular_index_to_coord(size_t linearidx) {
    if (linearidx == 0) {
        return {0, 0};
    }
    size_t col = ((isqrt(8 * linearidx + 1) + 1) >> 1) - 1;
    size_t row = linearidx - triangular_index(col - 1) - 1;
    return {row, col};
}

// given (row, col), return the index into the upper triangular part
inline size_t coord_to_upper_triangular_index(std::pair<size_t, size_t> coord) {
    if (coord == std::pair<size_t, size_t>{0, 0}) {
        return 0;
    }
    auto [i, j] = coord;
    if (i <= j) {
        return triangular_index(j - 1) + i + 1;
    }
    return triangular_index(i - 1) + j + 1;
}

//-----------------------------------------------
// VectorMath (vecmath.rs), as free functions on spans.

namespace vecmath {

using Vec = std::span<FloatT>;
using CVec = std::span<const FloatT>;

inline void copy_from(Vec x, CVec src) { std::copy(src.begin(), src.end(), x.begin()); }

inline std::vector<FloatT> select(CVec x, const std::vector<bool> &index) {
    assert(x.size() == index.size());
    std::vector<FloatT> out;
    for (size_t i = 0; i < x.size(); ++i) {
        if (index[i]) {
            out.push_back(x[i]);
        }
    }
    return out;
}

template <typename F> inline Vec scalarop(Vec x, F op) {
    for (auto &v : x) {
        v = op(v);
    }
    return x;
}

template <typename F> inline Vec scalarop_from(Vec x, F op, CVec v) {
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = op(v[i]);
    }
    return x;
}

inline Vec translate(Vec x, FloatT c) { return scalarop(x, [c](FloatT v) { return v + c; }); }

inline Vec set(Vec x, FloatT c) {
    std::fill(x.begin(), x.end(), c);
    return x;
}

inline Vec scale(Vec x, FloatT c) { return scalarop(x, [c](FloatT v) { return v * c; }); }

inline Vec recip(Vec x) { return scalarop(x, [](FloatT v) { return 1.0 / v; }); }

inline Vec sqrt(Vec x) { return scalarop(x, [](FloatT v) { return std::sqrt(v); }); }

inline Vec rsqrt(Vec x) { return scalarop(x, [](FloatT v) { return 1.0 / std::sqrt(v); }); }

inline Vec negate(Vec x) { return scalarop(x, [](FloatT v) { return -v; }); }

inline Vec hadamard(Vec x, CVec y) {
    assert(x.size() == y.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] *= y[i];
    }
    return x;
}

inline Vec clip(Vec x, FloatT min_thresh, FloatT max_thresh) {
    return scalarop(x, [=](FloatT v) { return clarabel::clip(v, min_thresh, max_thresh); });
}

// numerically more stable 2-norm that avoids overflow/underflow
template <typename Iter> inline FloatT stable_norm(Iter first, Iter last) {
    FloatT scale = 0.0;
    FloatT sumsq = 1.0;
    for (Iter it = first; it != last; ++it) {
        FloatT xi = *it;
        if (xi == 0.0) {
            continue;
        }
        FloatT absxi = std::fabs(xi);
        if (scale < absxi) {
            FloatT r = scale / absxi;
            scale = absxi;
            sumsq = 1.0 + sumsq * r * r;
        } else {
            FloatT r = absxi / scale;
            sumsq += r * r;
        }
    }
    return scale * std::sqrt(sumsq);
}

inline FloatT norm(CVec x) { return stable_norm(x.begin(), x.end()); }

inline Vec normalize(Vec x, FloatT &norm_out) {
    FloatT nrm = norm(x);
    norm_out = nrm;
    if (nrm == 0.0) {
        return x;
    }
    scale(x, 1.0 / nrm);
    return x;
}

// Normalize, returning the norm. Do nothing if norm == 0.
inline FloatT normalize(Vec x) {
    FloatT nrm = norm(x);
    if (nrm == 0.0) {
        return 0.0;
    }
    scale(x, 1.0 / nrm);
    return nrm;
}

inline FloatT dot(CVec x, CVec y) {
    assert(x.size() == y.size());
    FloatT acc = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        acc += x[i] * y[i];
    }
    return acc;
}

// computes dot(z + αdz, s + αds) without intermediate allocation
inline FloatT dot_shifted(CVec z, CVec s, CVec dz, CVec ds, FloatT alpha) {
    assert(z.size() == s.size());
    assert(z.size() == dz.size());
    assert(s.size() == ds.size());
    FloatT out = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        FloatT si = s[i] + alpha * ds[i];
        FloatT zi = z[i] + alpha * dz[i];
        out += si * zi;
    }
    return out;
}

inline FloatT dist(CVec x, CVec y) {
    assert(x.size() == y.size());
    FloatT dist2 = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        FloatT d = x[i] - y[i];
        dist2 += d * d;
    }
    return std::sqrt(dist2);
}

inline FloatT sum(CVec x) {
    FloatT acc = 0.0;
    for (auto v : x) {
        acc += v;
    }
    return acc;
}

inline FloatT sumsq(CVec x) { return dot(x, x); }

// 2-norm of elementwise product x.*v
inline FloatT norm_scaled(CVec x, CVec v) {
    assert(x.size() == v.size());
    FloatT scale = 0.0;
    FloatT sumsq = 1.0;
    for (size_t i = 0; i < x.size(); ++i) {
        FloatT xi = x[i] * v[i];
        if (xi == 0.0) {
            continue;
        }
        FloatT absxi = std::fabs(xi);
        if (scale < absxi) {
            FloatT r = scale / absxi;
            scale = absxi;
            sumsq = 1.0 + sumsq * r * r;
        } else {
            FloatT r = absxi / scale;
            sumsq += r * r;
        }
    }
    return scale * std::sqrt(sumsq);
}

// 2-norm of (x + α·dz)
inline FloatT norm_shifted(CVec x, CVec dz, FloatT alpha) {
    assert(x.size() == dz.size());
    FloatT scale = 0.0;
    FloatT sumsq = 1.0;
    for (size_t i = 0; i < x.size(); ++i) {
        FloatT xi = x[i] + alpha * dz[i];
        if (xi == 0.0) {
            continue;
        }
        FloatT absxi = std::fabs(xi);
        if (scale < absxi) {
            FloatT r = scale / absxi;
            scale = absxi;
            sumsq = 1.0 + sumsq * r * r;
        } else {
            FloatT r = absxi / scale;
            sumsq += r * r;
        }
    }
    return scale * std::sqrt(sumsq);
}

inline FloatT norm_inf(CVec x) {
    FloatT out = 0.0;
    for (auto v : x) {
        if (std::isnan(v)) {
            return std::numeric_limits<FloatT>::quiet_NaN();
        }
        out = std::max(out, std::fabs(v));
    }
    return out;
}

inline FloatT norm_one(CVec x) {
    FloatT acc = 0.0;
    for (auto v : x) {
        acc += std::fabs(v);
    }
    return acc;
}

// inf-norm of elementwise product x.*v
inline FloatT norm_inf_scaled(CVec x, CVec v) {
    assert(x.size() == v.size());
    FloatT acc = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        acc = std::max(acc, std::fabs(x[i] * v[i]));
    }
    return acc;
}

inline FloatT norm_one_scaled(CVec x, CVec v) {
    assert(x.size() == v.size());
    FloatT acc = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        acc += std::fabs(x[i] * v[i]);
    }
    return acc;
}

// max absolute difference (used for unit testing)
inline FloatT norm_inf_diff(CVec x, CVec b) {
    assert(x.size() == b.size());
    FloatT acc = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        acc = std::max(acc, std::fabs(x[i] - b[i]));
    }
    return acc;
}

inline FloatT minimum(CVec x) {
    FloatT r = std::numeric_limits<FloatT>::infinity();
    for (auto v : x) {
        r = std::min(r, v);
    }
    return r;
}

inline FloatT maximum(CVec x) {
    FloatT r = -std::numeric_limits<FloatT>::infinity();
    for (auto v : x) {
        r = std::max(r, v);
    }
    return r;
}

inline FloatT mean(CVec x) {
    if (x.empty()) {
        return 0.0;
    }
    return sum(x) / static_cast<FloatT>(x.size());
}

inline bool is_finite(CVec x) {
    for (auto v : x) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

// BLAS-like shift and scale in place: x = a*xv + b*x
inline Vec axpby(Vec x, FloatT a, CVec xv, FloatT b) {
    assert(x.size() == xv.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = a * xv[i] + b * x[i];
    }
    return x;
}

// BLAS-like shift and scale, non in-place: w = a*x + b*y
inline Vec waxpby(Vec w, FloatT a, CVec x, FloatT b, CVec y) {
    assert(w.size() == x.size());
    assert(w.size() == y.size());
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = a * x[i] + b * y[i];
    }
    return w;
}

} // namespace vecmath
} // namespace clarabel
