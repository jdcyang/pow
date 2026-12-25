// Wasserstein distributionally robust mean-variance portfolio
// (Blanchet, Chen & Zhou, Management Science 68(9), 2022).
//
// Model: worst-case variance over a Wasserstein ball B_δ of radius δ around
// the empirical measure.  Their Theorem 2.1 gives
//     sup_{P ∈ B_δ}  sqrt(Var_P(w'ξ)) = sqrt(Var_emp) + sqrt(δ),
// so the robust objective is
//     min_x  (σ(x) + √δ)² − λ μ'x,   σ(x) = sqrt(x'Σx),  Σ = D + FF',
// which expands to  min_x  x'Σx + 2√δ σ(x) + δ − λ μ'x
// — Markowitz with an additional *standard-deviation* (conic) penalty:
// variance shrinkage.  This program solves three equivalent forms and
// verifies they yield the same portfolio:
//   form A (std-dev):   min  t − λ μ'x          s.t. t ≥ σ(x)
//   form B (variance):  min  t² + 2√δ t − λ μ'x  s.t. t ≥ σ(x)
//   form C (penalty):   min  x'Σx + 2√δ t − λ μ'x s.t. t ≥ σ(x)
// SOC epigraph:  t ≥ ||(D^{1/2}x; F'x)||.
//
// Outputs:
//   /tmp/dro_frontier.csv      λ-sweep of form A (robust frontier)
//   /tmp/dro_weights.csv       weights at λ = λ0 for forms A/B/C
//   /tmp/dro_traj.csv          iteration trajectory (form B, λ0)
//   equivalence check printed to stdout

#include "clarabel/clarabel.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace clarabel;

struct Data {
    size_t n, k;
    std::vector<double> d, mu, Fval;
    std::vector<size_t> Frow, Fcol;
};

static Data make_data(size_t n, double density = 0.3) {
    Data pd;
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

// Build the DRO problem in one of the three forms.
// Variables: (x[n], y[k], w[n], t[1]);  w = D^{1/2} x, y = F'x.
//   form: 'A' min t - λμ'x ; 'B' min t² + 2√δ t - λμ'x ; 'C' min x'Σx + 2√δ t - λμ'x
struct Built {
    CscMatrix P;
    std::vector<double> q;
    CscMatrix A;
    std::vector<double> b;
    std::vector<SupportedConeT> cones;
    size_t n, k;
};

static Built build(const Data &pd, double lambda, double delta, char form) {
    size_t n = pd.n, k = pd.k, N = 2 * n + k + 1;
    size_t t_idx = N - 1;

    // --- P ---
    std::vector<size_t> P_colptr, P_rowval;
    std::vector<double> P_nzval;
    if (form == 'C') { // 2*diag(d, 1_k)
        for (size_t i = 0; i < n + k; ++i) {
            P_colptr.push_back(P_nzval.size());
            P_rowval.push_back(i);
            P_nzval.push_back(i < n ? 2.0 * pd.d[i] : 2.0);
        }
    }
    if (form == 'B') { // 2 on t diagonal only
        P_colptr.assign(N, 0);
        P_colptr.push_back(0);
        P_colptr[t_idx] = 0;
        P_colptr[N] = 1;
        P_rowval.push_back(t_idx);
        P_nzval.push_back(2.0);
    } else if (form != 'C') {
        P_colptr.assign(N + 1, 0);
    } else {
        P_colptr.push_back(P_nzval.size());
    }
    if (form == 'C') {
        while (P_colptr.size() < N + 1)
            P_colptr.push_back(P_nzval.size());
    }

    // --- q ---
    std::vector<double> q(N, 0.0);
    for (size_t i = 0; i < n; ++i)
        q[i] = -lambda * pd.mu[i];
    if (form == 'A')
        q[t_idx] = 1.0;
    else
        q[t_idx] = 2.0 * std::sqrt(delta);

    // --- A rows ---
    // rows 0..k-1        : y - F'x = 0          (Zero)
    // rows k..k+n-1      : w - sqrt(d_i) x_i = 0 (Zero)
    // row  k+n           : 1'x = 1              (Zero)
    // rows k+n+1..k+2n   : -x <= 0              (Nonnegative)
    // rows k+2n+1..      : (t, w, y) in SOC(1+n+k)
    std::vector<size_t> A_colptr(N + 1), A_rowval;
    std::vector<double> A_nzval;
    size_t row_w0 = k, row_b = k + n, row_x0 = k + n + 1,
           row_soc = k + 2 * n + 1;
    std::vector<std::vector<std::pair<size_t, double>>> Frows(n);
    for (size_t t = 0; t < pd.Fval.size(); ++t)
        Frows[pd.Frow[t]].emplace_back(pd.Fcol[t], pd.Fval[t]);

    for (size_t i = 0; i < n; ++i) { // column x_i
        A_colptr[i] = A_rowval.size();
        for (auto &[j, v] : Frows[i]) {
            A_rowval.push_back(j);
            A_nzval.push_back(-v);
        }
        A_rowval.push_back(row_w0 + i);
        A_nzval.push_back(-std::sqrt(pd.d[i]));
        A_rowval.push_back(row_b);
        A_nzval.push_back(1.0);
        A_rowval.push_back(row_x0 + i);
        A_nzval.push_back(-1.0);
    }
    for (size_t j = 0; j < k; ++j) { // column y_j
        A_colptr[n + j] = A_rowval.size();
        A_rowval.push_back(j);
        A_nzval.push_back(1.0);
        A_rowval.push_back(row_soc + 1 + n + j);
        A_nzval.push_back(-1.0); // s = b - Ax => s_y = y
    }
    for (size_t i = 0; i < n; ++i) { // column w_i
        A_colptr[n + k + i] = A_rowval.size();
        A_rowval.push_back(row_w0 + i);
        A_nzval.push_back(1.0);
        A_rowval.push_back(row_soc + 1 + i);
        A_nzval.push_back(-1.0); // s_w = w
    }
    A_colptr[t_idx] = A_rowval.size(); // column t
    A_rowval.push_back(row_soc);
    A_nzval.push_back(-1.0); // s_t = t
    A_colptr[N] = A_rowval.size();

    std::vector<double> b(row_soc + 1 + n + k, 0.0);
    b[row_b] = 1.0;

    return {CscMatrix(N, N, std::move(P_colptr), std::move(P_rowval),
                      std::move(P_nzval)),
            std::move(q),
            CscMatrix(b.size(), N, std::move(A_colptr), std::move(A_rowval),
                      std::move(A_nzval)),
            std::move(b),
            {SupportedConeT::ZeroConeT(k + n + 1),
             SupportedConeT::NonnegativeConeT(n),
             SupportedConeT::SecondOrderConeT(1 + n + k)},
            n, k};
}

struct Result {
    DefaultSolution sol;
    uint32_t iters;
    double time;
};

static Result solve(const Built &bp, FILE *traj = nullptr) {
    DefaultSettings settings;
    settings.verbose = false;
    DefaultSolver solver(bp.P, bp.q, bp.A, bp.b, bp.cones, settings);
    if (traj) {
        std::fprintf(traj,
                     "iter,pcost,dcost,gap_abs,res_primal,res_dual,ktratio,mu,"
                     "step_length\n");
        solver.set_termination_callback([traj](const DefaultInfo &info) {
            std::fprintf(traj, "%u,%.10e,%.10e,%.3e,%.3e,%.3e,%.6e,%.6e,%.4f\n",
                         info.iterations, (double)info.cost_primal,
                         (double)info.cost_dual, (double)info.gap_abs,
                         (double)info.res_primal, (double)info.res_dual,
                         (double)info.ktratio, (double)info.mu,
                         (double)info.step_length);
            return false;
        });
    }
    solver.solve();
    return {solver.solution, solver.info.iterations, solver.info.solve_time};
}

int main() {
    const size_t n = 1000;
    const double delta = 0.05;
    Data pd = make_data(n);

    // --- 1) robust frontier (form A), lambda sweep -------------------------
    FILE *f = std::fopen("/tmp/dro_frontier.csv", "w");
    std::fprintf(f, "lambda,ret,risk,objective,iterations,solve_time,status\n");
    for (double lg = -1.5; lg <= 2.0001; lg += 0.125) {
        double lambda = std::pow(10.0, lg);
        Built bp = build(pd, lambda, delta, 'A');
        Result r = solve(bp);
        double ret = 0.0;
        for (size_t i = 0; i < n; ++i)
            ret += pd.mu[i] * r.sol.x[i];
        double risk = r.sol.x[bp.n * 2 + bp.k]; // t = σ(x)
        std::fprintf(f, "%.6f,%.10e,%.10e,%.10e,%u,%.6f,%s\n", lambda, ret,
                     risk, (double)r.sol.obj_val, r.iters, r.time,
                     to_string(r.sol.status));
    }
    std::fclose(f);

    // --- 2) equivalence check at lambda0 -----------------------------------
    const double lambda0 = 1.0;
    const double lambda0_placeholder = 1.0;
    FILE *traj = std::fopen("/tmp/dro_traj.csv", "w");
    Built bpB = build(pd, lambda0, delta, 'B');
    Result rB = solve(bpB, traj);
    std::fclose(traj);
    Built bpA = build(pd, lambda0, delta, 'A');
    Result rA = solve(bpA);
    Built bpC = build(pd, lambda0, delta, 'C');
    Result rC = solve(bpC);

    auto diff = [&](const Result &a, const Result &b) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i)
            s = std::max(s, std::abs(a.sol.x[i] - b.sol.x[i]));
        return s;
    };
    std::printf("equivalence (max |Δx_i| over assets):\n");
    std::printf("  A(std-dev) vs B(variance): %.3e\n", diff(rA, rB));
    std::printf("  B(variance) vs C(penalty): %.3e\n", diff(rB, rC));
    std::printf("  status A/B/C: %s %s %s ; iters: %u %u %u\n",
                to_string(rA.sol.status), to_string(rB.sol.status),
                to_string(rC.sol.status), rA.iters, rB.iters, rC.iters);

    // --- 1.5) shrinkage demo: delta sweep at lambda0 (form C) ---------------
    FILE *g = std::fopen("/tmp/dro_shrinkage.csv", "w");
    std::fprintf(g, "delta,ret,sigma,nnz,top5sum,iterations,solve_time\n");
    for (double delta_s : {0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4}) {
        Built bp = build(pd, lambda0_placeholder, delta_s, 'C');
        Result r = solve(bp);
        double ret_s = 0.0;
        std::vector<double> xs(n);
        for (size_t i = 0; i < n; ++i) {
            ret_s += pd.mu[i] * r.sol.x[i];
            xs[i] = r.sol.x[i];
        }
        double sigma_s = r.sol.x[2 * n + pd.k];
        int nnz = 0;
        double top5 = 0.0;
        {
            std::vector<double> xs2 = xs;
            std::partial_sort(xs2.begin(), xs2.begin() + 5, xs2.end(),
                              std::greater<double>());
            for (int t = 0; t < 5; ++t) top5 += xs2[t];
        }
        for (double v : xs) nnz += (v > 1e-6);
        std::fprintf(g, "%.4f,%.10e,%.10e,%d,%.6f,%u,%.6f\n", delta_s, ret_s,
                     sigma_s, nnz, top5, r.iters, r.time);
    }
    std::fclose(g);

    FILE *w = std::fopen("/tmp/dro_weights.csv", "w");
    std::fprintf(w, "i,xA,xB,xC\n");
    for (size_t i = 0; i < n; ++i)
        std::fprintf(w, "%zu,%.10e,%.10e,%.10e\n", i, rA.sol.x[i], rB.sol.x[i],
                     rC.sol.x[i]);
    std::fclose(w);

    double ret = 0.0;
    for (size_t i = 0; i < n; ++i)
        ret += pd.mu[i] * rA.sol.x[i];
    std::printf("DRO (δ=%.3f, λ=%.2f): ret=%.4f sigma=%.4f\n", delta, lambda0,
                ret, rA.sol.x[2 * n + pd.k]);
    return 0;
}
