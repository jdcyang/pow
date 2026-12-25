// Minimal JSON value type + parser/writer for the solver's
// JSON read/write support (port of the serde-based json.rs).
#pragma once

#include "clarabel/algebra/vecmath.hpp"

#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace clarabel::json {

struct Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value>;

struct Value {
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data;

    Value() : data(nullptr) {}
    Value(std::nullptr_t) : data(nullptr) {}
    Value(bool b) : data(b) {}
    Value(double d) : data(d) {}
    Value(int i) : data(static_cast<double>(i)) {}
    Value(size_t i) : data(static_cast<double>(i)) {}
    Value(std::string s) : data(std::move(s)) {}
    Value(const char *s) : data(std::string(s)) {}
    Value(Array a) : data(std::move(a)) {}
    Value(Object o) : data(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    double as_number() const { return std::get<double>(data); }
    size_t as_size() const { return static_cast<size_t>(std::get<double>(data)); }
    bool as_bool() const { return std::get<bool>(data); }
    const std::string &as_string() const { return std::get<std::string>(data); }
    const Array &as_array() const { return std::get<Array>(data); }
    const Object &as_object() const { return std::get<Object>(data); }
    Array &as_array() { return std::get<Array>(data); }
    Object &as_object() { return std::get<Object>(data); }

    const Value &operator[](const std::string &key) const {
        static const Value null_value;
        const auto &obj = as_object();
        auto it = obj.find(key);
        return it == obj.end() ? null_value : it->second;
    }
};

// parse JSON text; throws std::runtime_error on malformed input
Value parse(const std::string &text);

// serialize with standard formatting
std::string write(const Value &v);

} // namespace clarabel::json
