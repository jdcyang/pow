// C++ port of Clarabel.rs src/solver/implementations/default/settings.rs
#include "clarabel/solver/implementations/default/settings.hpp"

namespace clarabel {

static void validate_direct_solve_method(const std::string &method) {
    // NB: only qdldl is supported in this self-contained port ("auto"
    // resolves to qdldl); "qdldl_mixed" is the mixed-precision
    // extension (float32 factor + double iterative refinement);
    // faer/mkl/panua are not compiled in.
    if (method == "auto" || method == "qdldl" || method == "qdldl_mixed") {
        return;
    }
    throw SettingsError(SettingsError::Kind::BadFieldValue, "direct_solve_method");
}

static void validate_chordal_decomposition_merge_method(const std::string &method) {
    if (method == "none" || method == "parent_child" || method == "clique_graph") {
        return;
    }
    throw SettingsError(SettingsError::Kind::BadFieldValue,
                        "chordal_decomposition_merge_method");
}

void DefaultSettings::validate() const {
    if (!direct_kkt_solver) {
        throw SettingsError(SettingsError::Kind::BadFieldValue, "direct_kkt_solver");
    }
    validate_direct_solve_method(direct_solve_method);
    validate_chordal_decomposition_merge_method(chordal_decomposition_merge_method);
}

#define CHECK_IMMUTABLE(field)                                                                     \
    do {                                                                                           \
        if (field != prev.field) {                                                                 \
            throw SettingsError(SettingsError::Kind::ImmutableSetting, #field);                    \
        }                                                                                          \
    } while (0)

void DefaultSettings::validate_as_update(const DefaultSettings &prev) const {
    validate();

    CHECK_IMMUTABLE(equilibrate_enable);
    CHECK_IMMUTABLE(equilibrate_max_iter);
    CHECK_IMMUTABLE(equilibrate_min_scaling);
    CHECK_IMMUTABLE(equilibrate_max_scaling);
    CHECK_IMMUTABLE(max_threads);
    CHECK_IMMUTABLE(direct_kkt_solver);
    CHECK_IMMUTABLE(direct_solve_method);
    CHECK_IMMUTABLE(presolve_enable);
    CHECK_IMMUTABLE(input_sparse_dropzeros);
    CHECK_IMMUTABLE(chordal_decomposition_enable);
    CHECK_IMMUTABLE(chordal_decomposition_merge_method);
    CHECK_IMMUTABLE(chordal_decomposition_compact);
    CHECK_IMMUTABLE(chordal_decomposition_complete_dual);
}

} // namespace clarabel
