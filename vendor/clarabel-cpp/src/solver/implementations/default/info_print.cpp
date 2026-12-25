// C++ port of Clarabel.rs src/solver/implementations/default/info_print.rs
#include "clarabel/solver/implementations/default/info.hpp"
#include "clarabel/solver/chordal/chordal_info.hpp"
#include "clarabel/solver/cones/compositecone.hpp"
#include "clarabel/solver/cones/individual_cones.hpp"
#include "clarabel/solver/implementations/default/presolver.hpp"
#include "clarabel/solver/implementations/default/problemdata.hpp"
#include "clarabel/solver/implementations/default/settings.hpp"

#include <cstdio>
#include <cstring>

namespace clarabel {

// convert a string in scientific format into one that
// 1) always has a sign after the exponent, and
// 2) has at least two digits in the exponent.
// This matches the Julia output formatting.
static std::string exp_str_reformat(std::string thestr) {
    size_t eidx = thestr.find('e');
    if (eidx == std::string::npos) {
        return thestr;
    }
    bool has_sign = (eidx + 1 < thestr.size()) && thestr[eidx + 1] == '-';
    bool has_short_exp = has_sign ? (thestr.size() == eidx + 3) : (thestr.size() == eidx + 2);

    const char *chars;
    if (!has_sign) {
        chars = has_short_exp ? "+0" : "+";
    } else if (has_short_exp) {
        chars = "0";
    } else {
        chars = "";
    }

    size_t shift = has_sign ? 2 : 1;
    thestr.insert(eidx + shift, chars);
    return thestr;
}

static std::string expformat(const char *fmt, FloatT val) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), fmt, val);
    std::string s(buf);
    if (std::isfinite(val)) {
        return exp_str_reformat(s);
    }
    return s;
}

static const char *bool_on_off(bool v) { return v ? "on" : "false"; }

static void print_conedims_by_type(std::ostream &out, const CompositeCone &cones,
                                   SupportedConeTag conetag) {
    const size_t maxlistlen = 5;

    size_t count = cones.get_type_count(conetag);

    // skip if there are none of this type
    if (count == 0) {
        return;
    }

    std::string name = to_string(conetag);
    // drop trailing "Cone" part of name
    name = name.substr(0, name.size() - 4);
    char namebuf[32];
    std::snprintf(namebuf, sizeof(namebuf), "%11s", name.c_str());

    std::vector<size_t> nvars;
    nvars.reserve(count);
    for (size_t i = 0; i < cones.size(); ++i) {
        if (cones[i].tag() == conetag) {
            nvars.push_back(cones[i].numel());
        }
    }

    out << "    : " << namebuf << " = " << count << ", ";

    if (count == 1) {
        out << " numel = " << nvars[0];
    } else if (count <= maxlistlen) {
        out << " numel = (";
        for (size_t i = 0; i + 1 < nvars.size(); ++i) {
            out << nvars[i] << ",";
        }
        out << nvars.back() << ")";
    } else {
        out << " numel = (";
        for (size_t i = 0; i < maxlistlen - 1; ++i) {
            out << nvars[i] << ",";
        }
        out << "...," << nvars.back() << ")";
    }

    out << "\n";
}

static void print_chordal_decomposition(std::ostream &out, const ChordalInfo &chordal_info,
                                        const DefaultSettings &settings) {
    out << "\nchordal decomposition:\n";
    out << "  compact format = " << bool_on_off(settings.chordal_decomposition_compact)
        << ", dual completion = " << bool_on_off(settings.chordal_decomposition_complete_dual)
        << "\n";
    out << "  merge method = " << settings.chordal_decomposition_merge_method << "\n";
    out << "  PSD cones initial             = " << chordal_info.init_psd_cone_count() << "\n";
    out << "  PSD cones decomposable        = " << chordal_info.decomposable_cone_count() << "\n";
    out << "  PSD cones after decomposition = " << chordal_info.premerge_psd_cone_count() << "\n";
    out << "  PSD cones after merges        = " << chordal_info.final_psd_cone_count() << "\n";
}

void DefaultInfo::print_configuration(const DefaultSettings &settings,
                                      const DefaultProblemData &data,
                                      const CompositeCone &cones) {
    if (!settings.verbose) {
        return;
    }

    auto &out = stream.out();

    if (data.presolver) {
        out << "\npresolve: removed " << data.presolver->count_reduced() << " constraints\n";
    }

    if (data.chordal_info) {
        print_chordal_decomposition(out, *data.chordal_info, settings);
    }

    out << "\nproblem:\n";
    out << "  variables     = " << data.n << "\n";
    out << "  constraints   = " << data.m << "\n";
    out << "  nnz(P)        = " << data.P.nnz() << "\n";
    out << "  nnz(A)        = " << data.A.nnz() << "\n";
    out << "  cones (total) = " << cones.size() << "\n";

    print_conedims_by_type(out, cones, SupportedConeTag::ZeroCone);
    print_conedims_by_type(out, cones, SupportedConeTag::NonnegativeCone);
    print_conedims_by_type(out, cones, SupportedConeTag::SecondOrderCone);
    print_conedims_by_type(out, cones, SupportedConeTag::ExponentialCone);
    print_conedims_by_type(out, cones, SupportedConeTag::PowerCone);
    print_conedims_by_type(out, cones, SupportedConeTag::GenPowerCone);
    print_conedims_by_type(out, cones, SupportedConeTag::PSDTriangleCone);

    out << "\n";

    print_settings(settings);
}

void DefaultInfo::print_status_header(const DefaultSettings &settings) {
    if (!settings.verbose) {
        return;
    }

    auto &out = stream.out();

    out << "iter    ";
    out << "pcost        ";
    out << "dcost       ";
    out << "gap       ";
    out << "pres      ";
    out << "dres      ";
    out << "k/t       ";
    out << " μ       ";
    out << "step      ";
    out << "\n";
    out << "----------------------------------------------------------------------------------------"
           "-----\n";
    out.flush();
}

void DefaultInfo::print_status(const DefaultSettings &settings) {
    if (!settings.verbose) {
        return;
    }

    auto &out = stream.out();

    char buf[96];

    std::snprintf(buf, sizeof(buf), "%3d  ", static_cast<int>(iterations));
    out << buf;
    out << expformat("%+9.4e", cost_primal) << "  ";
    out << expformat("%+9.4e", cost_dual) << "  ";
    FloatT gapprint = std::min(gap_abs, gap_rel);
    out << expformat("%7.2e", gapprint) << "  ";
    out << expformat("%7.2e", res_primal) << "  ";
    out << expformat("%7.2e", res_dual) << "  ";
    out << expformat("%7.2e", ktratio) << "  ";
    out << expformat("%7.2e", mu) << "  ";

    if (iterations > 0) {
        out << expformat("%.2e", step_length) << "  ";
    } else {
        out << " ------   ";
    }

    out << "\n";
}

void DefaultInfo::print_footer(const DefaultSettings &settings) {
    if (!settings.verbose) {
        return;
    }

    auto &out = stream.out();

    out << "--------------------------------------------------------------------------------------------"
           "-\n";
    out << "Terminated with status = " << to_string(status) << "\n";

    // format duration similar to Rust's Duration debug print
    double t = solve_time;
    std::string timestr;
    if (t < 1e-3) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2fµs", t * 1e6);
        timestr = buf;
    } else if (t < 1.0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2fms", t * 1e3);
        timestr = buf;
    } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2fs", t);
        timestr = buf;
    }
    out << "solve time = " << timestr << "\n";
}

void DefaultInfo::print_settings(const DefaultSettings &settings) {
    auto &out = stream.out();
    const DefaultSettings &set = settings;

    out << "settings:\n";

    out << "  linear algebra: ";
    if (linsolver.direct) {
        out << "direct / " << linsolver.name << ", ";
    } else {
        out << "indirect / " << linsolver.name << ", ";
    }

    out << "precision: " << (sizeof(FloatT) * 8) << " bit ";
    if (linsolver.threads == 1) {
        out << "(1 thread)";
    } else if (linsolver.threads > 1) {
        out << "(" << linsolver.threads << " threads)";
    }
    out << "\n";

    std::string time_lim_str;
    if (std::isinf(set.time_limit)) {
        time_lim_str = "Inf";
    } else {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%g", set.time_limit);
        time_lim_str = buf;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "  max iter = %u, time limit = %s,  max step = %.3f\n",
                  set.max_iter, time_lim_str.c_str(), set.max_step_fraction);
    out << buf;

    std::snprintf(buf, sizeof(buf), "  tol_feas = %.1e, tol_gap_abs = %.1e, tol_gap_rel = %.1e,\n",
                  set.tol_feas, set.tol_gap_abs, set.tol_gap_rel);
    out << buf;

    std::snprintf(buf, sizeof(buf), "  static reg : %s, ϵ1 = %.1e, ϵ2 = %.1e\n",
                  bool_on_off(set.static_regularization_enable),
                  set.static_regularization_constant, set.static_regularization_proportional);
    out << buf;

    std::snprintf(buf, sizeof(buf), "  dynamic reg: %s, ϵ = %.1e, δ = %.1e\n",
                  bool_on_off(set.dynamic_regularization_enable), set.dynamic_regularization_eps,
                  set.dynamic_regularization_delta);
    out << buf;

    std::snprintf(buf, sizeof(buf), "  iter refine: %s, reltol = %.1e, abstol = %.1e,\n",
                  bool_on_off(set.iterative_refinement_enable), set.iterative_refinement_reltol,
                  set.iterative_refinement_abstol);
    out << buf;

    std::snprintf(buf, sizeof(buf), "               max iter = %u, stop ratio = %.1f\n",
                  set.iterative_refinement_max_iter, set.iterative_refinement_stop_ratio);
    out << buf;

    std::snprintf(buf, sizeof(buf), "  equilibrate: %s, min_scale = %.1e, max_scale = %.1e\n",
                  bool_on_off(set.equilibrate_enable), set.equilibrate_min_scaling,
                  set.equilibrate_max_scaling);
    out << buf;

    std::snprintf(buf, sizeof(buf), "               max iter = %u\n", set.equilibrate_max_iter);
    out << buf;

    out << "\n";
}

} // namespace clarabel
