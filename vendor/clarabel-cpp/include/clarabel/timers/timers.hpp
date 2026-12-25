// C++ port of Clarabel.rs src/timers/timers.rs
#pragma once

#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace clarabel {

class Timers {
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    struct InnerTimer {
        bool running = false;
        TimePoint tstart;
        std::chrono::duration<double> elapsed{0.0};
        std::map<std::string, std::unique_ptr<InnerTimer>> subtimers;

        void reset() {
            running = false;
            elapsed = std::chrono::duration<double>{0.0};
            subtimers.clear();
        }
        void start() {
            tstart = Clock::now();
            running = true;
        }
        void stop() {
            elapsed += Clock::now() - tstart;
            running = false;
        }
        void suspend() {
            if (running) {
                elapsed += Clock::now() - tstart;
                for (auto &[k, t] : subtimers) {
                    t->suspend();
                }
            }
        }
        void resume() {
            if (running) {
                tstart = Clock::now();
                for (auto &[k, t] : subtimers) {
                    t->resume();
                }
            }
        }
    };

    std::vector<std::string> stack;
    std::map<std::string, std::unique_ptr<InnerTimer>> subtimers;

    InnerTimer *mut_active_timer() {
        if (stack.empty()) {
            return nullptr;
        }
        InnerTimer *t = subtimers[stack[0]].get();
        for (size_t i = 1; i < stack.size(); ++i) {
            if (t == nullptr) {
                return nullptr;
            }
            t = t->subtimers[stack[i]].get();
        }
        return t;
    }

public:
    void reset_timer(const std::string &key) {
        auto &t = subtimers[key];
        if (!t) {
            t = std::make_unique<InnerTimer>();
        }
        t->reset();
    }

    void start_as_current(const std::string &key) {
        InnerTimer *active = mut_active_timer();
        std::unique_ptr<InnerTimer> *slot;
        if (active) {
            slot = &active->subtimers[key];
        } else {
            slot = &subtimers[key];
        }
        if (!*slot) {
            *slot = std::make_unique<InnerTimer>();
        }
        (*slot)->start();
        stack.push_back(key);
    }

    void stop_current() {
        InnerTimer *active = mut_active_timer();
        if (active) {
            active->stop();
        }
        if (!stack.empty()) {
            stack.pop_back();
        }
    }

    // Discard the timer call stack (e.g. after an exception unwound
    // through a timed region); elapsed times are preserved.
    void abort_stack() { stack.clear(); }

    // RAII guard: clears the timer call stack on destruction, so an
    // exception escaping a timed region can't poison the Timers object
    // for subsequent runs (Rust avoids this via take/replace semantics).
    struct StackGuard {
        Timers &timers;
        explicit StackGuard(Timers &t) : timers(t) {}
        ~StackGuard() { timers.abort_stack(); }
        StackGuard(const StackGuard &) = delete;
        StackGuard &operator=(const StackGuard &) = delete;
    };

    void suspend() {
        for (auto &[k, t] : subtimers) {
            t->suspend();
        }
    }

    void resume() {
        for (auto &[k, t] : subtimers) {
            t->resume();
        }
    }

    // total elapsed time across all root timers, in seconds
    double total_time() const {
        double acc = 0.0;
        for (const auto &[k, t] : subtimers) {
            acc += t->elapsed.count();
        }
        return acc;
    }

    void print() const { print_depth(subtimers, 0); }

private:
    static void print_depth(const std::map<std::string, std::unique_ptr<InnerTimer>> &timers,
                            int depth) {
        for (const auto &[key, val] : timers) {
            std::printf("%*s%s : %fs\n", 4 * depth, "", key.c_str(), val->elapsed.count());
            print_depth(val->subtimers, depth + 1);
        }
    }
};

} // namespace clarabel
