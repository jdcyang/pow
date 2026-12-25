// Port of Clarabel.rs tests/print_streams.rs
#include "test_common.hpp"
#include <fstream>
#include <sstream>

using namespace clarabel;

static DefaultSolver test_print_solver() {
    CscMatrix P = CscMatrix::identity(1);
    std::vector<double> c = {0.};
    CscMatrix A = CscMatrix::identity(1);
    std::vector<double> b = {1.};
    std::vector<SupportedConeT> cones = {SupportedConeT::NonnegativeConeT(1)};
    DefaultSettings settings;
    return DefaultSolver(P, c, A, b, cones, settings);
}

static void test_print_to_stdout() {
    DefaultSolver solver = test_print_solver();
    solver.print_to_stdout();
    solver.solve();
    CHECK(true);
}

static void test_print_to_buffer() {
    DefaultSolver solver = test_print_solver();
    auto buf = std::make_shared<std::ostringstream>();
    solver.print_to_buffer(buf);
    solver.solve();
    CHECK(buf->str().find("Clarabel.cpp") != std::string::npos);
}

static void test_print_to_stream() {
    DefaultSolver solver = test_print_solver();
    std::string path = "/tmp/clarabel_test_print_stream.txt";
    {
        std::ofstream file(path, std::ios::trunc);
        solver.print_to_stream(file);
        solver.solve();
    }
    std::ifstream in(path);
    std::stringstream contents;
    contents << in.rdbuf();
    CHECK(contents.str().find("Clarabel.cpp") != std::string::npos);
}

static void test_print_to_sink() {
    DefaultSolver solver = test_print_solver();
    solver.print_to_sink();
    solver.solve();
    CHECK(true);
}

int main() {
    test_print_to_stdout();
    test_print_to_buffer();
    test_print_to_stream();
    test_print_to_sink();
    return testutil::report("test_print_streams");
}
