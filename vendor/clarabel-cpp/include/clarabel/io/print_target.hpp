// C++ port of Clarabel.rs src/io/mod.rs (PrintTarget)
#pragma once

#include <iostream>
#include <memory>
#include <sstream>
#include <string>

namespace clarabel {

// Container for managing solver print targets.
// Stdout writes to std::cout, Buffer accumulates into a string,
// Stream writes to any user-supplied std::ostream,
// Sink discards everything.
class PrintTarget {
public:
    enum class Kind { Stdout, Buffer, Stream, Sink };

private:
    Kind kind = Kind::Stdout;
    std::ostream *stream = nullptr;              // for Stream kind (not owned)
    std::shared_ptr<std::ostringstream> buffer;  // for Buffer kind

public:
    PrintTarget() = default;

    static PrintTarget stdout() { return PrintTarget(); }
    static PrintTarget sink() {
        PrintTarget t;
        t.kind = Kind::Sink;
        return t;
    }
    static PrintTarget to_buffer(std::shared_ptr<std::ostringstream> buf) {
        PrintTarget t;
        t.kind = Kind::Buffer;
        t.buffer = std::move(buf);
        return t;
    }
    // NB: non-owning — the stream must outlive any solve() call
    // that might print through this target (Rust owns the stream;
    // C++ takes a reference, matching typical iostream usage).
    static PrintTarget to_stream(std::ostream &s) {
        PrintTarget t;
        t.kind = Kind::Stream;
        t.stream = &s;
        return t;
    }

    Kind get_kind() const { return kind; }

    // resolve to a writable stream (Sink resolves to a stateless null
    // stream, like Rust's std::io::sink)
    std::ostream &out() {
        // stateless null stream: accepts and discards everything
        static std::streambuf *null_buf = [] {
            struct NullBuf : std::streambuf {
                int overflow(int c) override { return c; }
            };
            static NullBuf buf;
            return &buf;
        }();
        static std::ostream null_stream(null_buf);
        switch (kind) {
        case Kind::Stdout:
            return std::cout;
        case Kind::Buffer:
            return *buffer;
        case Kind::Stream:
            return *stream;
        case Kind::Sink:
            return null_stream;
        }
        return std::cout;
    }

    // contents for Buffer kind
    std::string buffer_contents() const {
        return buffer ? buffer->str() : std::string{};
    }
};

} // namespace clarabel
