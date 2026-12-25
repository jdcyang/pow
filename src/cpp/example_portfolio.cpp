// Portfolio optimization example for clarabel-cpp.
//
// Markowitz mean-variance problem with a factor model (same formulation as
// the OSQP docs example and the ClarabelBenchmarks qp/portfolio problem):
//
//   min    x'Σx − (1/2γ) μᵀx,     Σ = D + FF'  (factor covariance)
//   s.t.   1ᵀx = 1,  x ≥ 0
//
// Solved in sparse factored form with auxiliary variables y = F'x:
//
//   min    x'Dx + y'y − (1/2γ) μᵀx
//   s.t.   F'x − y = 0        (k equalities)
//          1ᵀx     = 1        (1 equality)
//          x ≥ 0              (n bounds)
//
// i.e. Clarabel standard form with
//   P = 2·diag(d, 1),  q = [−μ/(2γ); 0],
//   A = [F'  −I;  1ᵀ  0;  −I  0],  b = [0; 1; 0],
//   cones = Zero(k+1) × Nonnegative(n).

#include "clarabel/clarabel.hpp"

#include <cstdio>
#include <random>
#include <vector>

using namespace clarabel;

int main() {
    const size_t n = 1000;                 // assets
    const size_t k = (n + 9) / 10;         // factors  (0.1 n, as in benchmark)
    const double gamma = 1.0;              // risk aversion
    const double density = 0.3;

    std::mt19937_64 rng(271324 + n);       // same seed convention as benchmark
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    // F: n x k sparse random (column-major triplets)
    std::vector<double> Fval;
    std::vector<size_t> Frow, Fcol;
    for (size_t j = 0; j < k; ++j)
        for (size_t i = 0; i < n; ++i)
            if (unif(rng) < density) {
                Frow.push_back(i);
                Fcol.push_back(j);
                Fval.push_back(gauss(rng));
            }

    // d_i ~ U(0,1)*sqrt(k);  mu_i ~ N(0,1)
    std::vector<double> d(n), mu(n);
    for (size_t i = 0; i < n; ++i) {
        d[i] = unif(rng) * std::sqrt((double)k);
        mu[i] = gauss(rng);
    }

    // P = 2*diag(d, 1_k)   (diagonal CSC, n+k x n+k)
    std::vector<size_t> P_colptr(n + k + 1), P_rowval(n + k);
    std::vector<double> P_nzval(n + k);
    for (size_t i = 0; i < n + k; ++i) {
        P_colptr[i] = i;
        P_rowval[i] = i;
        P_nzval[i] = (i < n) ? 2.0 * d[i] : 2.0;
    }
    P_colptr[n + k] = n + k;
    CscMatrix P(n + k, n + k, std::move(P_colptr), std::move(P_rowval),
                std::move(P_nzval));

    // q = [-mu/(2 gamma); 0]
    std::vector<double> q(n + k, 0.0);
    for (size_t i = 0; i < n; ++i)
        q[i] = -mu[i] / (2.0 * gamma);

    // A (m = k + 1 + n rows, n + k cols), built column by column:
    //   col i<n : F'x block (entries F(i,j) at row j), 1 at row k, -1 at row k+1+i
    //   col n+j : -1 at row j
    std::vector<size_t> A_colptr(n + k + 1, 0), A_rowval;
    std::vector<double> A_nzval;
    std::vector<std::vector<std::pair<size_t, double>>> colvals(Fcol.empty() ? 0 : 0);
    // scatter F into per-row lists for building x columns
    std::vector<std::vector<std::pair<size_t, double>>> Frows(n);
    for (size_t t = 0; t < Fval.size(); ++t)
        Frows[Frow[t]].emplace_back(Fcol[t], Fval[t]);

    for (size_t i = 0; i < n; ++i) {
        A_colptr[i] = A_rowval.size();
        for (auto &[j, v] : Frows[i]) { // F' entries: row j, value F(i,j)
            A_rowval.push_back(j);
            A_nzval.push_back(v);
        }
        A_rowval.push_back(k);         // budget row
        A_nzval.push_back(1.0);
        A_rowval.push_back(k + 1 + i); // -x_i bound row
        A_nzval.push_back(-1.0);
    }
    for (size_t j = 0; j < k; ++j) {
        A_colptr[n + j] = A_rowval.size();
        A_rowval.push_back(j); // -y_j
        A_nzval.push_back(-1.0);
    }
    A_colptr[n + k] = A_rowval.size();
    CscMatrix A(k + 1 + n, n + k, std::move(A_colptr), std::move(A_rowval),
                std::move(A_nzval));

    std::vector<double> b(k + 1 + n, 0.0);
    b[k] = 1.0;

    std::vector<SupportedConeT> cones = {SupportedConeT::ZeroConeT(k + 1),
                                         SupportedConeT::NonnegativeConeT(n)};

    DefaultSettings settings;
    settings.verbose = false;
    DefaultSolver solver(P, q, A, b, cones, settings);
    solver.solve();

    const auto &sol = solver.solution;
    std::printf("status      = %s\n", to_string(sol.status));
    std::printf("objective   = %.10e\n", (double)sol.obj_val);
    std::printf("iterations  = %u\n", sol.iterations);
    std::printf("solve time  = %.3f s\n", sol.solve_time);
    std::printf("sum(x)      = %.12f\n", [&] {
        double s = 0;
        for (size_t i = 0; i < n; ++i) s += sol.x[i];
        return s;
    }());
    std::printf("min(x)      = %.3e\n",
                *std::min_element(sol.x.begin(), sol.x.begin() + n));
    // top-5 holdings
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](size_t a, size_t c) { return sol.x[a] > sol.x[c]; });
    std::printf("top holdings:");
    for (int t = 0; t < 5; ++t)
        std::printf("  x[%zu]=%.4f", idx[t], sol.x[idx[t]]);
    std::printf("\n");

    solver.save_to_file("/tmp/portfolio_example.json");
    std::printf("problem written to /tmp/portfolio_example.json\n");
    return 0;
}
