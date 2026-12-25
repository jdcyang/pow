// Rolling backtest of the Blanchet-Chen-Zhou (MS 2022) distributionally
// robust mean-variance (DRMV) strategy vs classical Markowitz, on the
// Fama-French 48 industry portfolios (monthly, value-weighted).
//
// Window: 120 months training, rebalanced monthly, 2000-01 .. 2017-12.
//
// Models (per window, mu_hat/Sigma_hat from training data):
//   mv       : min φ'Σφ      s.t. 1'φ=1, μ'φ = ρ          (QP)
//   drmvs(δ) : min t + u     s.t. t ≥ ||L'φ||  (Σ=LL'),
//                               u ≥ √δ||φ||,
//                               1'φ=1, μ'φ − u ≥ ᾱ         (SOCP)
// with ρ = mean(μ̂), ᾱ = ρ − √δ·||φ_mv|| (cf. paper §3.2).
//
// Usage: backtest_dro <returns.csv> <out.csv>
#include "clarabel/clarabel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace clarabel;

static std::vector<std::vector<double>> load_ff(const std::string &path,
                                                std::vector<int> &dates) {
    std::ifstream in(path);
    std::string line;
    bool in_data = false;
    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        if (!in_data) {
            if (line.size() > 5 && line[0] == ',')
                in_data = true; // header row ",Agric,Food,..."
            continue;
        }
        if (line.empty() || !std::isdigit(line[0]))
            break; // end of the monthly value-weighted section
        std::stringstream ss(line);
        std::string tok;
        std::getline(ss, tok, ',');
        int date = std::stoi(tok);
        std::vector<double> row;
        bool missing = false;
        while (std::getline(ss, tok, ',')) {
            double v = std::stod(tok);
            if (v <= -99.0)
                missing = true;
            row.push_back(v / 100.0);
        }
        if (!missing) {
            dates.push_back(date);
            rows.push_back(std::move(row));
        }
    }
    return rows;
}

static void mean_cov(const std::vector<std::vector<double>> &R, size_t t0,
                     size_t t1, std::vector<double> &mu,
                     std::vector<double> &cov) {
    size_t n = t1 - t0, d = R[0].size();
    mu.assign(d, 0.0);
    for (size_t t = t0; t < t1; ++t)
        for (size_t j = 0; j < d; ++j)
            mu[j] += R[t][j];
    for (auto &v : mu)
        v /= (double)n;
    cov.assign(d * d, 0.0);
    for (size_t t = t0; t < t1; ++t)
        for (size_t i = 0; i < d; ++i)
            for (size_t j = 0; j < d; ++j)
                cov[i * d + j] += (R[t][i] - mu[i]) * (R[t][j] - mu[j]);
    for (auto &v : cov)
        v /= (double)(n - 1);
}

// Cholesky with adaptive jitter: Σ + eps·I = L Lᵀ (lower, row-major)
static bool cholesky(std::vector<double> &L, const std::vector<double> &cov,
                     size_t d) {
    double avg = 0.0;
    for (size_t i = 0; i < d; ++i)
        avg += cov[i * d + i];
    avg /= (double)d;
    for (double jit = 0;; jit = jit == 0 ? 1e-10 : jit * 10) {
        if (jit > 1e-2)
            return false;
        std::vector<double> A(cov);
        for (size_t i = 0; i < d; ++i)
            A[i * d + i] += jit * avg;
        L.assign(d * d, 0.0);
        bool ok = true;
        for (size_t j = 0; j < d && ok; ++j) {
            for (size_t k = 0; k <= j; ++k) {
                double s = A[j * d + k];
                for (size_t m = 0; m < k; ++m)
                    s -= L[j * d + m] * L[k * d + m];
                if (j == k) {
                    if (s <= 0) {
                        ok = false;
                        break;
                    }
                    L[j * d + j] = std::sqrt(s);
                } else {
                    L[j * d + k] = s / L[k * d + k];
                }
            }
        }
        if (ok)
            return true;
    }
}

struct Sol {
    std::vector<double> x;
    SolverStatus status;
    uint32_t iters;
};

// classical Markowitz QP
static Sol solve_mv(const std::vector<double> &cov, const std::vector<double> &mu,
                    double rho) {
    size_t d = mu.size();
    // P = 2Σ (upper triangle CSC)
    std::vector<size_t> P_colptr, P_rowval;
    std::vector<double> P_nzval;
    for (size_t j = 0; j < d; ++j) {
        P_colptr.push_back(P_nzval.size());
        for (size_t i = 0; i <= j; ++i) {
            P_rowval.push_back(i);
            P_nzval.push_back(2.0 * cov[i * d + j]);
        }
    }
    P_colptr.push_back(P_nzval.size());
    // A = [1'; μ'], b = [1; ρ]
    std::vector<size_t> A_colptr(d + 1), A_rowval(2 * d);
    std::vector<double> A_nzval(2 * d);
    for (size_t j = 0; j < d; ++j) {
        A_colptr[j] = 2 * j;
        A_rowval[2 * j] = 0;
        A_nzval[2 * j] = 1.0;
        A_rowval[2 * j + 1] = 1;
        A_nzval[2 * j + 1] = mu[j];
    }
    A_colptr[d] = 2 * d;
    std::vector<double> q(d, 0.0), b = {1.0, rho};
    DefaultSettings settings;
    settings.verbose = false;
    DefaultSolver solver(
        CscMatrix(d, d, std::move(P_colptr), std::move(P_rowval),
                  std::move(P_nzval)),
        q,
        CscMatrix(2, d, std::move(A_colptr), std::move(A_rowval),
                  std::move(A_nzval)),
        b, {SupportedConeT::ZeroConeT(2)}, settings);
    solver.solve();
    return {solver.solution.x, solver.solution.status,
            solver.info.iterations};
}

// DRMV SOCP: variables (φ[d], t, u)
static Sol solve_drmv(const std::vector<double> &L,
                      const std::vector<double> &mu, double rho, double sqrt_delta,
                      double alpha_bar) {
    size_t d = mu.size(), N = d + 2;
    size_t t_idx = d, u_idx = d + 1;
    // rows: 0: 1'φ=1 ; 1: -μ'φ + u ≤ -ᾱ (Nonneg) ;
    // SOC1 rows 2..d+2: (t, L'φ) ; SOC2 rows d+3..2d+3: (u, √δ φ)
    size_t m = 2 + (d + 1) + (d + 1);
    std::vector<size_t> A_colptr, A_rowval;
    std::vector<double> A_nzval;
    for (size_t j = 0; j < d; ++j) { // column φ_j
        A_colptr.push_back(A_rowval.size());
        A_rowval.push_back(0);
        A_nzval.push_back(1.0);
        A_rowval.push_back(1);
        A_nzval.push_back(-mu[j]);
        for (size_t i = 0; i <= j; ++i) { // L' has (i,j) = L[j*d+i]
            if (L[j * d + i] != 0.0) {
                A_rowval.push_back(2 + 1 + i);
                A_nzval.push_back(-L[j * d + i]);
            }
        }
        A_rowval.push_back(2 + (d + 1) + 1 + j);
        A_nzval.push_back(-sqrt_delta);
    }
    A_colptr.push_back(A_rowval.size()); // t column
    A_rowval.push_back(2);
    A_nzval.push_back(-1.0);
    A_colptr.push_back(A_rowval.size()); // u column
    A_rowval.push_back(1);
    A_nzval.push_back(1.0);
    A_rowval.push_back(2 + (d + 1));
    A_nzval.push_back(-1.0);
    A_colptr.push_back(A_rowval.size());

    std::vector<size_t> P_colptr(N + 1, 0);
    std::vector<double> q(N, 0.0);
    q[t_idx] = 1.0;
    q[u_idx] = 1.0;
    std::vector<double> b(m, 0.0);
    b[0] = 1.0;
    b[1] = -alpha_bar;

    DefaultSettings settings;
    settings.verbose = false;
    DefaultSolver solver(
        CscMatrix(N, N, std::move(P_colptr), {}, {}), q,
        CscMatrix(m, N, std::move(A_colptr), std::move(A_rowval),
                  std::move(A_nzval)),
        b,
        {SupportedConeT::ZeroConeT(1), SupportedConeT::NonnegativeConeT(1),
         SupportedConeT::SecondOrderConeT(d + 1),
         SupportedConeT::SecondOrderConeT(d + 1)},
        settings);
    solver.solve();
    std::vector<double> x(solver.solution.x.begin(),
                          solver.solution.x.begin() + d);
    return {x, solver.solution.status, solver.info.iterations};
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s returns.csv out.csv\n", argv[0]);
        return 1;
    }
    std::vector<int> dates;
    auto R = load_ff(argv[1], dates);
    size_t T = R.size(), d = R[0].size();
    std::fprintf(stderr, "loaded %zu months x %zu assets (%d..%d)\n", T, d,
                 dates.front(), dates.back());

    const size_t W = 120; // training window
    const int d0 = 200001, d1 = 201712; // test period
    const double sqrts[] = {0.0, 0.002, 0.005, 0.01, 0.02, 0.04};

    FILE *out = std::fopen(argv[2], "w");
    std::fprintf(out, "date,model,sqrt_delta,ret,turnover,norm2,status\n");

    std::vector<double> prev_mv(d, 0.0);
    std::vector<std::vector<double>> prev_dr(std::size(sqrts),
                                             std::vector<double>(d, 0.0));

    for (size_t t = W; t < T; ++t) {
        if (dates[t] < d0)
            continue;
        if (dates[t] > d1)
            break;
        std::vector<double> mu, cov;
        mean_cov(R, t - W, t, mu, cov);
        double rho = 0.0;
        for (double v : mu)
            rho += v;
        rho /= (double)d;
        std::vector<double> L;
        if (!cholesky(L, cov, d)) {
            std::fprintf(stderr, "cholesky failed at %d\n", dates[t]);
            continue;
        }

        // classical MV
        Sol mv;
        try {
            mv = solve_mv(cov, mu, rho);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "solve_mv failed at %d: %s\n", dates[t],
                         e.what());
            return 2;
        }
        double ret = 0.0;
        for (size_t j = 0; j < d; ++j)
            ret += R[t][j] * mv.x[j];
        double turn = 0.0, nrm = 0.0;
        for (size_t j = 0; j < d; ++j) {
            turn += std::abs(mv.x[j] - prev_mv[j]);
            nrm += mv.x[j] * mv.x[j];
        }
        nrm = std::sqrt(nrm);
        std::fprintf(out, "%d,mv,0,%.10e,%.6f,%.6f,%s\n", dates[t], ret, turn,
                     nrm, to_string(mv.status));
        prev_mv = mv.x;

        // DRMVs
        double norm_mv = nrm;
        for (size_t k = 0; k < std::size(sqrts); ++k) {
            double sd = sqrts[k];
            if (sd == 0.0)
                continue; // δ=0 is just mv
            double abar = rho - sd * norm_mv;
            Sol dr;
            try {
                dr = solve_drmv(L, mu, rho, sd, abar);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "solve_drmv(sd=%.4f) failed at %d: %s\n",
                             sd, dates[t], e.what());
                return 3;
            }
            double r = 0.0, tu = 0.0, nr = 0.0;
            for (size_t j = 0; j < d; ++j) {
                r += R[t][j] * dr.x[j];
                tu += std::abs(dr.x[j] - prev_dr[k][j]);
                nr += dr.x[j] * dr.x[j];
            }
            nr = std::sqrt(nr);
            std::fprintf(out, "%d,drmv,%.4f,%.10e,%.6f,%.6f,%s\n", dates[t], sd,
                         r, tu, nr, to_string(dr.status));
            prev_dr[k] = dr.x;
        }
        std::fflush(out);
        if (dates[t] % 10000 == 12)
            std::fprintf(stderr, "year %d done\n", dates[t] / 10000);
    }
    std::fclose(out);
    std::fprintf(stderr, "wrote %s\n", argv[2]);
    return 0;
}
