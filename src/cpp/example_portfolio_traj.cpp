// Portfolio optimization example for clarabel-cpp with:
//   1) per-iteration solver trajectory capture (via termination callback)
//   2) efficient-frontier sweep over the risk aversion gamma
//
// Problem (same as OSQP docs / ClarabelBenchmarks portfolio example):
//   min    x'Σx − (1/2γ) μᵀx,     Σ = D + FF'
//   s.t.   1ᵀx = 1,  x ≥ 0
// solved in sparse factored form with y = F'x.
//
// Outputs (CSV):
//   /tmp/portfolio_traj.csv      per-iteration solver info at gamma = 1
//   /tmp/portfolio_frontier.csv  (gamma, return, risk, objective, ...) sweep
//   /tmp/portfolio_weights.csv   optimal weights at gamma = 1

#include "clarabel/clarabel.hpp"

#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace clarabel;

struct PortfolioData {
    size_t n, k;
    std::vector<double> d, mu;
    std::vector<double> Fval;
    std::vector<size_t> Frow, Fcol;
};

static PortfolioData make_data(size_t n, double density = 0.3) {
    PortfolioData pd;
    pd.n = n;
    pd.k = (n + 9) / 10;
    std::mt19937_64 rng(271324 + n);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    for (size_t j = 0; j < pd.k; ++j)
        for (size_t i = 0; i < n; ++i)
            if (unif(rng) < density) {
                pd.Frow.push_back(i);
                pd.Fcol.push_back(j);
                pd.Fval.push_back(gauss(rng));
            }
    pd.d.resize(n);
    pd.mu.resize(n);
    for (size_t i = 0; i < n; ++i) {
        pd.d[i] = unif(rng) * std::sqrt((double)pd.k);
        pd.mu[i] = gauss(rng);
    }
    return pd;
}

struct BuiltProblem {
    CscMatrix P;
    std::vector<double> q;
    CscMatrix A;
    std::vector<double> b;
    std::vector<SupportedConeT> cones;
};

static BuiltProblem build(const PortfolioData &pd, double gamma) {
    size_t n = pd.n, k = pd.k, N = n + k;
    // P = 2*diag(d, 1)
    std::vector<size_t> P_colptr(N + 1), P_rowval(N);
    std::vector<double> P_nzval(N);
    for (size_t i = 0; i < N; ++i) {
        P_colptr[i] = i;
        P_rowval[i] = i;
        P_nzval[i] = (i < n) ? 2.0 * pd.d[i] : 2.0;
    }
    P_colptr[N] = N;
    // q
    std::vector<double> q(N, 0.0);
    for (size_t i = 0; i < n; ++i)
        q[i] = -pd.mu[i] / (2.0 * gamma);
    // A
    std::vector<std::vector<std::pair<size_t, double>>> Frows(n);
    for (size_t t = 0; t < pd.Fval.size(); ++t)
        Frows[pd.Frow[t]].emplace_back(pd.Fcol[t], pd.Fval[t]);
    std::vector<size_t> A_colptr(N + 1), A_rowval;
    std::vector<double> A_nzval;
    for (size_t i = 0; i < n; ++i) {
        A_colptr[i] = A_rowval.size();
        for (auto &[j, v] : Frows[i]) {
            A_rowval.push_back(j);
            A_nzval.push_back(v);
        }
        A_rowval.push_back(k);
        A_nzval.push_back(1.0);
        A_rowval.push_back(k + 1 + i);
        A_nzval.push_back(-1.0);
    }
    for (size_t j = 0; j < k; ++j) {
        A_colptr[n + j] = A_rowval.size();
        A_rowval.push_back(j);
        A_nzval.push_back(-1.0);
    }
    A_colptr[N] = A_rowval.size();
    std::vector<double> b(k + 1 + n, 0.0);
    b[k] = 1.0;
    return {CscMatrix(N, N, std::move(P_colptr), std::move(P_rowval),
                      std::move(P_nzval)),
            std::move(q),
            CscMatrix(k + 1 + n, N, std::move(A_colptr), std::move(A_rowval),
                      std::move(A_nzval)),
            std::move(b),
            {SupportedConeT::ZeroConeT(k + 1),
             SupportedConeT::NonnegativeConeT(n)}};
}

// Σ = D + FF' applied to x:  Σx = d.*x + F*(F'*x)
static double quad_form(const PortfolioData &pd, const std::vector<double> &x) {
    size_t n = pd.n, k = pd.k;
    std::vector<double> Fx(k, 0.0);
    for (size_t t = 0; t < pd.Fval.size(); ++t)
        Fx[pd.Fcol[t]] += pd.Fval[t] * x[pd.Frow[t]];
    double out = 0.0;
    for (size_t i = 0; i < n; ++i)
        out += pd.d[i] * x[i] * x[i];
    for (size_t j = 0; j < k; ++j)
        out += Fx[j] * Fx[j];
    return out;
}

int main() {
    const size_t n = 1000;
    PortfolioData pd = make_data(n);

    // ---- 1) trajectory at gamma = 1 -------------------------------------
    {
        BuiltProblem bp = build(pd, 1.0);
        DefaultSettings settings;
        settings.verbose = false;
        DefaultSolver solver(bp.P, bp.q, bp.A, bp.b, bp.cones, settings);

        FILE *f = std::fopen("/tmp/portfolio_traj.csv", "w");
        std::fprintf(f, "iter,pcost,dcost,gap_abs,gap_rel,res_primal,res_dual,"
                        "ktratio,mu,sigma,step_length\n");
        solver.set_termination_callback([f](const DefaultInfo &info) {
            std::fprintf(f, "%u,%.10e,%.10e,%.3e,%.3e,%.3e,%.3e,%.6e,%.6e,%.4f,%.4f\n",
                         info.iterations, (double)info.cost_primal,
                         (double)info.cost_dual, (double)info.gap_abs,
                         (double)info.gap_rel, (double)info.res_primal,
                         (double)info.res_dual, (double)info.ktratio,
                         (double)info.mu, (double)info.sigma,
                         (double)info.step_length);
            return false;
        });
        solver.solve();
        std::fclose(f);

        const auto &sol = solver.solution;
        FILE *w = std::fopen("/tmp/portfolio_weights.csv", "w");
        std::fprintf(w, "i,x,mu,d\n");
        for (size_t i = 0; i < n; ++i)
            std::fprintf(w, "%zu,%.10e,%.6f,%.6f\n", i, sol.x[i], pd.mu[i],
                         pd.d[i]);
        std::fclose(w);
        std::printf("traj: status=%s obj=%.10e iters=%u time=%.4fs\n",
                    to_string(sol.status), (double)sol.obj_val, sol.iterations,
                    sol.solve_time);
    }

    // ---- 2) efficient frontier sweep ------------------------------------
    {
        FILE *f = std::fopen("/tmp/portfolio_frontier.csv", "w");
        std::fprintf(f, "gamma,ret,risk,objective,iterations,solve_time,status\n");
        for (double lg = -2.0; lg <= 2.0001; lg += 0.125) {
            double gamma = std::pow(10.0, lg);
            BuiltProblem bp = build(pd, gamma);
            DefaultSettings settings;
            settings.verbose = false;
            DefaultSolver solver(bp.P, bp.q, bp.A, bp.b, bp.cones, settings);
            solver.solve();
            const auto &sol = solver.solution;
            std::vector<double> x(sol.x.begin(), sol.x.begin() + n);
            double ret = 0.0;
            for (size_t i = 0; i < n; ++i)
                ret += pd.mu[i] * x[i];
            double risk = std::sqrt(quad_form(pd, x));
            std::fprintf(f, "%.6f,%.10e,%.10e,%.10e,%u,%.6f,%s\n", gamma, ret,
                         risk, (double)sol.obj_val, sol.iterations,
                         sol.solve_time, to_string(sol.status));
        }
        std::fclose(f);
        std::printf("frontier sweep done\n");
    }
    return 0;
}
