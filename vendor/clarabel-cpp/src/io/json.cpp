// Minimal JSON parser/writer (self-contained, no dependencies).
#include "clarabel/io/json.hpp"

#include <cctype>
#include <cstdio>
#include <stdexcept>

namespace clarabel::json {

namespace {

struct Parser {
    const char *p;
    const char *end;

    [[noreturn]] void fail(const char *msg) {
        throw std::runtime_error(std::string("JSON parse error: ") + msg);
    }

    void skip_ws() {
        while (p != end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
            ++p;
        }
    }

    char peek() {
        skip_ws();
        if (p == end) {
            fail("unexpected end of input");
        }
        return *p;
    }

    void expect(char c) {
        if (peek() != c) {
            fail("unexpected character");
        }
        ++p;
    }

    bool consume(char c) {
        if (peek() == c) {
            ++p;
            return true;
        }
        return false;
    }

    void expect_literal(const char *lit) {
        while (*lit) {
            if (p == end || *p != *lit) {
                fail("bad literal");
            }
            ++p;
            ++lit;
        }
    }

    Value parse_value() {
        char c = peek();
        switch (c) {
        case 'n':
            expect_literal("null");
            return Value(nullptr);
        case 't':
            expect_literal("true");
            return Value(true);
        case 'f':
            expect_literal("false");
            return Value(false);
        case '"':
            return Value(parse_string());
        case '[':
            return Value(parse_array());
        case '{':
            return Value(parse_object());
        default:
            return Value(parse_number());
        }
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (p == end) {
                fail("unterminated string");
            }
            char c = *p++;
            if (c == '"') {
                break;
            }
            if (c == '\\') {
                if (p == end) {
                    fail("bad escape");
                }
                char e = *p++;
                switch (e) {
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                case '/':
                    out += '/';
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    // parse 4 hex digits; only BMP, no surrogate pairs
                    if (end - p < 4) {
                        fail("bad unicode escape");
                    }
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = *p++;
                        code <<= 4;
                        if (h >= '0' && h <= '9') {
                            code += h - '0';
                        } else if (h >= 'a' && h <= 'f') {
                            code += h - 'a' + 10;
                        } else if (h >= 'A' && h <= 'F') {
                            code += h - 'A' + 10;
                        } else {
                            fail("bad unicode escape");
                        }
                    }
                    // encode UTF-8
                    if (code < 0x80) {
                        out += static_cast<char>(code);
                    } else if (code < 0x800) {
                        out += static_cast<char>(0xC0 | (code >> 6));
                        out += static_cast<char>(0x80 | (code & 0x3F));
                    } else {
                        out += static_cast<char>(0xE0 | (code >> 12));
                        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                        out += static_cast<char>(0x80 | (code & 0x3F));
                    }
                    break;
                }
                default:
                    fail("bad escape");
                }
            } else {
                out += c;
            }
        }
        return out;
    }

    double parse_number() {
        const char *start = p;
        if (p != end && (*p == '-' || *p == '+')) {
            ++p;
        }
        bool any = false;
        while (p != end && (std::isdigit(*p) || *p == '.' || *p == 'e' || *p == 'E' ||
                            *p == '-' || *p == '+')) {
            ++p;
            any = true;
        }
        if (!any) {
            fail("bad number");
        }
        try {
            return std::stod(std::string(start, p));
        } catch (...) {
            fail("bad number");
        }
    }

    Array parse_array() {
        expect('[');
        Array arr;
        if (consume(']')) {
            return arr;
        }
        while (true) {
            arr.push_back(parse_value());
            if (consume(']')) {
                break;
            }
            expect(',');
        }
        return arr;
    }

    Object parse_object() {
        expect('{');
        Object obj;
        if (consume('}')) {
            return obj;
        }
        while (true) {
            std::string key = parse_string();
            expect(':');
            obj[std::move(key)] = parse_value();
            if (consume('}')) {
                break;
            }
            expect(',');
        }
        return obj;
    }
};

void write_value(const Value &v, std::string &out) {
    if (v.is_null()) {
        out += "null";
    } else if (std::holds_alternative<bool>(v.data)) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_number()) {
        double d = v.as_number();
        char buf[32];
        if (d == static_cast<double>(static_cast<long long>(d)) && std::fabs(d) < 1e15) {
            std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(d));
        } else {
            std::snprintf(buf, sizeof(buf), "%.17g", d);
        }
        out += buf;
    } else if (std::holds_alternative<std::string>(v.data)) {
        out += '"';
        for (char c : v.as_string()) {
            switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                out += c;
            }
        }
        out += '"';
    } else if (std::holds_alternative<Array>(v.data)) {
        out += '[';
        bool first = true;
        for (const auto &e : v.as_array()) {
            if (!first) {
                out += ',';
            }
            first = false;
            write_value(e, out);
        }
        out += ']';
    } else {
        out += '{';
        bool first = true;
        for (const auto &[k, val] : v.as_object()) {
            if (!first) {
                out += ',';
            }
            first = false;
            out += '"';
            out += k;
            out += "\":";
            write_value(val, out);
        }
        out += '}';
    }
}

} // namespace

Value parse(const std::string &text) {
    Parser parser{text.c_str(), text.c_str() + text.size()};
    Value v = parser.parse_value();
    parser.skip_ws();
    if (parser.p != parser.end) {
        throw std::runtime_error("JSON parse error: trailing characters");
    }
    return v;
}

std::string write(const Value &v) {
    std::string out;
    write_value(v, out);
    return out;
}

} // namespace clarabel::json
