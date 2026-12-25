// C++ port of Clarabel.rs src/solver/implementations/default/json.rs
#include "clarabel/solver/implementations/default/solver.hpp"
#include "clarabel/io/json.hpp"

#include <fstream>
#include <sstream>

namespace clarabel {

namespace {

json::Value csc_to_json(const CscMatrix &M) {
    json::Array colptr, rowval, nzval;
    for (size_t v : M.colptr) {
        colptr.emplace_back(static_cast<double>(v));
    }
    for (size_t v : M.rowval) {
        rowval.emplace_back(static_cast<double>(v));
    }
    for (FloatT v : M.nzval) {
        nzval.emplace_back(v);
    }
    return json::Value(json::Object{{"m", json::Value(static_cast<double>(M.m))},
                                    {"n", json::Value(static_cast<double>(M.n))},
                                    {"colptr", json::Value(std::move(colptr))},
                                    {"rowval", json::Value(std::move(rowval))},
                                    {"nzval", json::Value(std::move(nzval))}});
}

CscMatrix csc_from_json(const json::Value &v) {
    std::vector<size_t> colptr, rowval;
    std::vector<FloatT> nzval;
    for (const auto &e : v["colptr"].as_array()) {
        colptr.push_back(e.as_size());
    }
    for (const auto &e : v["rowval"].as_array()) {
        rowval.push_back(e.as_size());
    }
    for (const auto &e : v["nzval"].as_array()) {
        nzval.push_back(e.as_number());
    }
    size_t m = v["m"].as_size();
    size_t n = v["n"].as_size();
    return CscMatrix(m, n, std::move(colptr), std::move(rowval), std::move(nzval));
}

json::Value vec_to_json(const std::vector<FloatT> &v) {
    json::Array arr;
    for (FloatT x : v) {
        arr.emplace_back(x);
    }
    return json::Value(std::move(arr));
}

std::vector<FloatT> vec_from_json(const json::Value &v) {
    std::vector<FloatT> out;
    for (const auto &e : v.as_array()) {
        out.push_back(e.as_number());
    }
    return out;
}

json::Value cone_to_json(const SupportedConeT &cone) {
    json::Object obj;
    switch (cone.tag) {
    case SupportedConeTag::ZeroCone:
        obj["ZeroConeT"] = json::Value(static_cast<double>(cone.dim));
        break;
    case SupportedConeTag::NonnegativeCone:
        obj["NonnegativeConeT"] = json::Value(static_cast<double>(cone.dim));
        break;
    case SupportedConeTag::SecondOrderCone:
        obj["SecondOrderConeT"] = json::Value(static_cast<double>(cone.dim));
        break;
    case SupportedConeTag::ExponentialCone:
        obj["ExponentialConeT"] = json::Value(json::Array{});
        break;
    case SupportedConeTag::PowerCone:
        obj["PowerConeT"] = json::Value(cone.alpha);
        break;
    case SupportedConeTag::GenPowerCone: {
        json::Array pair;
        pair.push_back(vec_to_json(cone.genpow_alpha));
        pair.emplace_back(static_cast<double>(cone.genpow_dim2));
        obj["GenPowerConeT"] = json::Value(std::move(pair));
        break;
    }
    case SupportedConeTag::PSDTriangleCone:
        obj["PSDTriangleConeT"] = json::Value(static_cast<double>(cone.dim));
        break;
    }
    return json::Value(std::move(obj));
}

SupportedConeT cone_from_json(const json::Value &v) {
    const auto &obj = v.as_object();
    if (obj.size() != 1) {
        throw SolverError("JSON error: malformed cone entry");
    }
    const auto &[name, payload] = *obj.begin();
    if (name == "ZeroConeT") {
        return SupportedConeT::ZeroConeT(payload.as_size());
    }
    if (name == "NonnegativeConeT") {
        return SupportedConeT::NonnegativeConeT(payload.as_size());
    }
    if (name == "SecondOrderConeT") {
        return SupportedConeT::SecondOrderConeT(payload.as_size());
    }
    if (name == "ExponentialConeT") {
        return SupportedConeT::ExponentialConeT();
    }
    if (name == "PowerConeT") {
        return SupportedConeT::PowerConeT(payload.as_number());
    }
    if (name == "GenPowerConeT") {
        const auto &pair = payload.as_array();
        if (pair.size() < 2) {
            throw SolverError("JSON error: malformed GenPowerConeT entry");
        }
        return SupportedConeT::GenPowerConeT(vec_from_json(pair[0]), pair[1].as_size());
    }
    if (name == "PSDTriangleConeT") {
        return SupportedConeT::PSDTriangleConeT(payload.as_size());
    }
    throw SolverError("JSON error: unknown cone type " + name);
}

json::Value settings_to_json(const DefaultSettings &s) {
    json::Object o;
    o["max_iter"] = json::Value(static_cast<double>(s.max_iter));
    o["time_limit"] = json::Value(s.time_limit);
    o["verbose"] = json::Value(s.verbose);
    o["max_step_fraction"] = json::Value(s.max_step_fraction);
    o["tol_gap_abs"] = json::Value(s.tol_gap_abs);
    o["tol_gap_rel"] = json::Value(s.tol_gap_rel);
    o["tol_feas"] = json::Value(s.tol_feas);
    o["tol_infeas_abs"] = json::Value(s.tol_infeas_abs);
    o["tol_infeas_rel"] = json::Value(s.tol_infeas_rel);
    o["tol_ktratio"] = json::Value(s.tol_ktratio);
    o["reduced_tol_gap_abs"] = json::Value(s.reduced_tol_gap_abs);
    o["reduced_tol_gap_rel"] = json::Value(s.reduced_tol_gap_rel);
    o["reduced_tol_feas"] = json::Value(s.reduced_tol_feas);
    o["reduced_tol_infeas_abs"] = json::Value(s.reduced_tol_infeas_abs);
    o["reduced_tol_infeas_rel"] = json::Value(s.reduced_tol_infeas_rel);
    o["reduced_tol_ktratio"] = json::Value(s.reduced_tol_ktratio);
    o["equilibrate_enable"] = json::Value(s.equilibrate_enable);
    o["equilibrate_max_iter"] = json::Value(static_cast<double>(s.equilibrate_max_iter));
    o["equilibrate_min_scaling"] = json::Value(s.equilibrate_min_scaling);
    o["equilibrate_max_scaling"] = json::Value(s.equilibrate_max_scaling);
    o["linesearch_backtrack_step"] = json::Value(s.linesearch_backtrack_step);
    o["min_switch_step_length"] = json::Value(s.min_switch_step_length);
    o["min_terminate_step_length"] = json::Value(s.min_terminate_step_length);
    o["max_threads"] = json::Value(static_cast<double>(s.max_threads));
    o["direct_kkt_solver"] = json::Value(s.direct_kkt_solver);
    o["direct_solve_method"] = json::Value(s.direct_solve_method);
    o["static_regularization_enable"] = json::Value(s.static_regularization_enable);
    o["static_regularization_constant"] = json::Value(s.static_regularization_constant);
    o["static_regularization_proportional"] = json::Value(s.static_regularization_proportional);
    o["dynamic_regularization_enable"] = json::Value(s.dynamic_regularization_enable);
    o["dynamic_regularization_eps"] = json::Value(s.dynamic_regularization_eps);
    o["dynamic_regularization_delta"] = json::Value(s.dynamic_regularization_delta);
    o["iterative_refinement_enable"] = json::Value(s.iterative_refinement_enable);
    o["iterative_refinement_reltol"] = json::Value(s.iterative_refinement_reltol);
    o["iterative_refinement_abstol"] = json::Value(s.iterative_refinement_abstol);
    o["iterative_refinement_max_iter"] =
        json::Value(static_cast<double>(s.iterative_refinement_max_iter));
    o["iterative_refinement_stop_ratio"] = json::Value(s.iterative_refinement_stop_ratio);
    o["presolve_enable"] = json::Value(s.presolve_enable);
    o["input_sparse_dropzeros"] = json::Value(s.input_sparse_dropzeros);
    o["chordal_decomposition_enable"] = json::Value(s.chordal_decomposition_enable);
    o["chordal_decomposition_merge_method"] =
        json::Value(s.chordal_decomposition_merge_method);
    o["chordal_decomposition_compact"] = json::Value(s.chordal_decomposition_compact);
    o["chordal_decomposition_complete_dual"] =
        json::Value(s.chordal_decomposition_complete_dual);
    return json::Value(std::move(o));
}

void settings_from_json(DefaultSettings &s, const json::Value &v) {
    const auto &o = v.as_object();
    auto num = [&](const char *key, FloatT &out) {
        auto it = o.find(key);
        if (it != o.end() && it->second.is_number()) {
            out = it->second.as_number();
        }
    };
    auto u32 = [&](const char *key, uint32_t &out) {
        auto it = o.find(key);
        if (it != o.end() && it->second.is_number()) {
            out = static_cast<uint32_t>(it->second.as_number());
        }
    };
    auto boolean = [&](const char *key, bool &out) {
        auto it = o.find(key);
        if (it != o.end() && std::holds_alternative<bool>(it->second.data)) {
            out = it->second.as_bool();
        }
    };
    auto str = [&](const char *key, std::string &out) {
        auto it = o.find(key);
        if (it != o.end() && std::holds_alternative<std::string>(it->second.data)) {
            out = it->second.as_string();
        }
    };

    u32("max_iter", s.max_iter);
    num("time_limit", s.time_limit);
    boolean("verbose", s.verbose);
    num("max_step_fraction", s.max_step_fraction);
    num("tol_gap_abs", s.tol_gap_abs);
    num("tol_gap_rel", s.tol_gap_rel);
    num("tol_feas", s.tol_feas);
    num("tol_infeas_abs", s.tol_infeas_abs);
    num("tol_infeas_rel", s.tol_infeas_rel);
    num("tol_ktratio", s.tol_ktratio);
    num("reduced_tol_gap_abs", s.reduced_tol_gap_abs);
    num("reduced_tol_gap_rel", s.reduced_tol_gap_rel);
    num("reduced_tol_feas", s.reduced_tol_feas);
    num("reduced_tol_infeas_abs", s.reduced_tol_infeas_abs);
    num("reduced_tol_infeas_rel", s.reduced_tol_infeas_rel);
    num("reduced_tol_ktratio", s.reduced_tol_ktratio);
    boolean("equilibrate_enable", s.equilibrate_enable);
    u32("equilibrate_max_iter", s.equilibrate_max_iter);
    num("equilibrate_min_scaling", s.equilibrate_min_scaling);
    num("equilibrate_max_scaling", s.equilibrate_max_scaling);
    num("linesearch_backtrack_step", s.linesearch_backtrack_step);
    num("min_switch_step_length", s.min_switch_step_length);
    num("min_terminate_step_length", s.min_terminate_step_length);
    u32("max_threads", s.max_threads);
    boolean("direct_kkt_solver", s.direct_kkt_solver);
    str("direct_solve_method", s.direct_solve_method);
    boolean("static_regularization_enable", s.static_regularization_enable);
    num("static_regularization_constant", s.static_regularization_constant);
    num("static_regularization_proportional", s.static_regularization_proportional);
    boolean("dynamic_regularization_enable", s.dynamic_regularization_enable);
    num("dynamic_regularization_eps", s.dynamic_regularization_eps);
    num("dynamic_regularization_delta", s.dynamic_regularization_delta);
    boolean("iterative_refinement_enable", s.iterative_refinement_enable);
    num("iterative_refinement_reltol", s.iterative_refinement_reltol);
    num("iterative_refinement_abstol", s.iterative_refinement_abstol);
    u32("iterative_refinement_max_iter", s.iterative_refinement_max_iter);
    num("iterative_refinement_stop_ratio", s.iterative_refinement_stop_ratio);
    boolean("presolve_enable", s.presolve_enable);
    boolean("input_sparse_dropzeros", s.input_sparse_dropzeros);
    boolean("chordal_decomposition_enable", s.chordal_decomposition_enable);
    str("chordal_decomposition_merge_method", s.chordal_decomposition_merge_method);
    boolean("chordal_decomposition_compact", s.chordal_decomposition_compact);
    boolean("chordal_decomposition_complete_dual", s.chordal_decomposition_complete_dual);
}

} // namespace

void DefaultSolver::save_to_file(const std::string &path) const {
    CscMatrix Pjson = data.P;
    std::vector<FloatT> qjson = data.q;
    CscMatrix Ajson = data.A;
    std::vector<FloatT> bjson = data.b;
    DefaultSettings settings_json = settings_;

    // restore scaling to original
    const auto &dinv = data.equilibration.dinv;
    const auto &einv = data.equilibration.einv;
    FloatT c = data.equilibration.c;

    Pjson.lrscale(dinv, dinv);
    vecmath::hadamard(qjson, dinv);
    Pjson.scale(1.0 / c);
    vecmath::scale(qjson, 1.0 / c);

    Ajson.lrscale(einv, dinv);
    vecmath::hadamard(bjson, einv);

    // sanitize settings to remove values that can't be serialized, i.e. infs
    if (std::isinf(settings_json.time_limit)) {
        settings_json.time_limit = std::numeric_limits<double>::max();
    }

    json::Array cones_json;
    for (const auto &cone : data.cones) {
        cones_json.push_back(cone_to_json(cone));
    }

    json::Value root(json::Object{
        {"P", csc_to_json(Pjson)},
        {"q", vec_to_json(qjson)},
        {"A", csc_to_json(Ajson)},
        {"b", vec_to_json(bjson)},
        {"cones", json::Value(std::move(cones_json))},
        {"settings", settings_to_json(settings_json)},
    });

    std::ofstream file(path, std::ios::trunc);
    if (!file) {
        throw SolverError("I/O error: cannot open file for writing: " + path);
    }
    file << json::write(root);
}

DefaultSolver DefaultSolver::load_from_file(const std::string &path,
                                            std::optional<DefaultSettings> settings) {
    std::ifstream file(path);
    if (!file) {
        throw SolverError("I/O error: cannot open file for reading: " + path);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();

    json::Value root;
    try {
        root = json::parse(buffer.str());
    } catch (const std::exception &e) {
        throw SolverError(std::string("JSON error: ") + e.what());
    }

    CscMatrix P;
    std::vector<FloatT> q;
    CscMatrix A;
    std::vector<FloatT> b;
    std::vector<SupportedConeT> cones;
    DefaultSettings file_settings;
    try {
        P = csc_from_json(root["P"]);
        q = vec_from_json(root["q"]);
        A = csc_from_json(root["A"]);
        b = vec_from_json(root["b"]);

        for (const auto &c : root["cones"].as_array()) {
            cones.push_back(cone_from_json(c));
        }

        // "settings" is optional, matching the Rust serde(default)
        if (!root["settings"].is_null()) {
            settings_from_json(file_settings, root["settings"]);
        }
    } catch (const SolverError &) {
        throw;
    } catch (const std::exception &e) {
        // structurally malformed (missing keys, wrong types)
        throw SolverError(std::string("JSON error: malformed problem data: ") + e.what());
    }

    // restore sanitized settings to their (likely) original values
    if (file_settings.time_limit == std::numeric_limits<double>::max()) {
        file_settings.time_limit = std::numeric_limits<double>::infinity();
    }

    DefaultSettings final_settings = settings.value_or(file_settings);
    return DefaultSolver(P, q, A, b, cones, final_settings);
}

} // namespace clarabel
