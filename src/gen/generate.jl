# Problem generation for the Clarabel paper reproduction.
# Replicates the problem construction of oxfordcontrol/ClarabelBenchmarks
# (the code behind the paper's numerical results) and dumps each problem
# to a Clarabel JSON file (serde-compatible with Clarabel.rs / clarabel-cpp).
#
# Usage:
#   julia --project=. generate.jl SET [only_regex]
# SET ∈ {maros, sslsq, netlib_feasible, netlib_infeasible, cblib_exp,
#        opf_lp, opf_socp, sdplib, mpc}

using JuMP, Clarabel, MAT, Printf, SparseArrays, LinearAlgebra, PowerModels
using MathOptInterface
const MOI = MathOptInterface

const BENCH_ROOT = get(ENV, "BENCH_ROOT", "/home/yang/potf/paper_bench/ClarabelBenchmarks/src/problem_sets")
const OUT_ROOT   = "/home/yang/potf/paper_bench/problems"

# ---------------------------------------------------------------------------
# core dump helper: copy the JuMP model into a Clarabel.Optimizer configured
# WITHOUT presolve and chordal decomposition, so that the saved JSON contains
# the original (unreduced, undecomposed) problem; solvers then apply their
# own defaults when benchmarking.  Mirrors tools.jl's solve_generic(solve=false).
# ---------------------------------------------------------------------------
function dump_problem(model::Model, outpath::String)
    opt = Clarabel.Optimizer(presolve_enable = false,
                             chordal_decomposition_enable = false,
                             verbose = false)
    set_optimizer(model, () -> opt)
    MOI.Utilities.attach_optimizer(model)
    inner = model.moi_backend.optimizer.model.optimizer  # Clarabel.Optimizer
    MOI.copy_to(inner, model.moi_backend.optimizer.model)
    Clarabel.save_to_file(inner.solver, outpath)
    return nothing
end

function dump_problem(f::Function, outdir::String, name::String)
    model = Model()
    set_silent(model)
    f(model)
    mkpath(outdir)
    out = joinpath(outdir, name * ".json")
    dump_problem(model, out)
    println("wrote ", out)
    flush(stdout)
end

# drop rows with infinite RHS (from ClarabelBenchmarks tools.jl)
function dropinfs(A, b; thresh = 5e19)
    b = b[:]
    finidx = abs.(b) .< thresh
    return A[finidx, :], b[finidx]
end

# ---------------------------------------------------------------------------
# Maros-Meszaros QP set
# ---------------------------------------------------------------------------
function maros_load(dir, test_name)
    vars = matread(joinpath(dir, "mat", test_name * ".mat"))
    n = Int(vars["n"]); m = Int(vars["m"])
    A = vars["A"]; P = vars["P"]; c = vars["q"][:]
    l = vars["l"][:]; u = vars["u"][:]
    A = (A' .* 1.0)' .* 1.0   # force sorted columns (as in repo)
    P = (P' .* 1.0)' .* 1.0
    eqidx = l .== u
    Aeq = A[eqidx, :]; beq = l[eqidx]
    Aineq = A[.!eqidx, :]
    Aineq = [Aineq; -Aineq]
    bineq = [u[.!eqidx]; -l[.!eqidx]]
    Aineq, bineq = dropinfs(Aineq, bineq; thresh = 1e20 * (1 - eps(Float64)))
    return P, c, Aineq, bineq, Aeq, beq
end

function gen_maros(only)
    dir = joinpath(BENCH_ROOT, "maros", "targets")
    names = [splitext(f)[1] for f in filter(endswith(".mat"), readdir(joinpath(dir, "mat")))]
    for name in sort(names)
        occursin(only, name) || continue
        dump_problem(joinpath(OUT_ROOT, "maros"), name) do model
            P, c, Aineq, bineq, Aeq, beq = maros_load(dir, name)
            @variable(model, x[1:length(c)])
            @constraint(model, Aineq * x .<= bineq)
            @constraint(model, Aeq * x .== beq)
            @objective(model, Min, sum(c .* x) + (1 / 2) * x' * P * x)
        end
    end
end

# ---------------------------------------------------------------------------
# SuiteSparse least squares: Huber and LASSO QPs
# ---------------------------------------------------------------------------
function sslsq_load(dir, name)
    vars = matread(joinpath(dir, "targets", name * ".mat"))
    A = vars["A"]; b = vars["b"][:]
    return A, b
end

function gen_sslsq(only)
    dir = joinpath(BENCH_ROOT, "sslsq")
    names = [splitext(f)[1] for f in filter(endswith(".mat"), readdir(joinpath(dir, "targets")))]
    for name in sort(names)
        # LASSO
        occursin(only, name * "_lasso") || occursin(only, name) || continue
        dump_problem(joinpath(OUT_ROOT, "sslsq"), name * "_lasso") do model
            A, b = sslsq_load(dir, name)
            (m, n) = size(A)
            λ = norm(A' * b, Inf)
            @variable(model, y[1:m])
            @variable(model, t[1:n])
            @variable(model, x[1:n])
            @constraint(model, x .<= t)
            @constraint(model, -t .<= x)
            @constraint(model, y .== A * x - b)
            @objective(model, Min, y' * y + λ * sum(t))
        end
        # Huber
        dump_problem(joinpath(OUT_ROOT, "sslsq"), name * "_huber") do model
            A, b = sslsq_load(dir, name)
            (m, n) = size(A)
            M = 1
            @variable(model, x[1:n])
            @variable(model, u[1:m])
            @variable(model, r[1:m])
            @variable(model, s[1:m])
            @constraint(model, r .>= 0)
            @constraint(model, s .>= 0)
            @constraint(model, A * x - b - u .== r - s)
            @objective(model, Min, u' * u + 2 * M * sum(r + s))
        end
    end
end

# ---------------------------------------------------------------------------
# NETLIB LPs
# ---------------------------------------------------------------------------
function netlib_load_file(file; infeasible = false)
    vars = matread(file)
    if infeasible
        vars = vars["Problem"]
    end
    A = vars["A"]; b = vars["b"][:]
    l = vars["lo"][:]; u = vars["hi"][:]; c = vars["c"][:]
    n = size(A, 2)
    Ai = spdiagm(0 => ones(n))
    eqidx = l .== u
    Aeq = [A; Ai[eqidx, :]]; beq = [b; l[eqidx]]
    Aineq = Ai[.!eqidx, :]
    Aineq = [Aineq; -Aineq]
    bineq = [u[.!eqidx]; -l[.!eqidx]]
    Aineq, bineq = dropinfs(Aineq, bineq)
    return c, Aineq, bineq, Aeq, beq
end

function gen_netlib(group, sub, infeasible, only)
    dir = joinpath(BENCH_ROOT, "netlib")
    # files may live in subdirectories (e.g. feasibleLP/large/)
    files = String[]
    for (root, _, fs) in walkdir(joinpath(dir, sub))
        for f in filter(endswith(".mat"), fs)
            push!(files, joinpath(root, f))
        end
    end
    for file in sort(files)
        name = splitext(basename(file))[1]
        occursin(only, name) || continue
        dump_problem(joinpath(OUT_ROOT, group), name) do model
            c, Aineq, bineq, Aeq, beq = netlib_load_file(file; infeasible = infeasible)
            @variable(model, x[1:length(c)])
            @constraint(model, Aineq * x .<= bineq)
            @constraint(model, Aeq * x .== beq)
            @objective(model, Min, sum(c .* x))
        end
    end
end

# ---------------------------------------------------------------------------
# CBLIB exponential cone problems (CBF format)
# ---------------------------------------------------------------------------
function gen_cblib_exp(only)
    dir = joinpath(BENCH_ROOT, "cblib", "targets", "exp")
    names = [splitext(splitext(f)[1])[1] for f in filter(endswith(".cbf.gz"), readdir(dir))]
    for name in sort(names)
        out_name = replace(name, "-" => "_")
        occursin(only, out_name) || continue
        file = joinpath(dir, name * ".cbf.gz")
        model = Model()
        set_silent(model)
        MOI.read_from_file(backend(model), file)
        mkpath(joinpath(OUT_ROOT, "cblib_exp"))
        out = joinpath(OUT_ROOT, "cblib_exp", out_name * ".json")
        dump_problem(model, out)
        println("wrote ", out)
        flush(stdout)
    end
end

# ---------------------------------------------------------------------------
# SDPLIB (sparse SDPA format)
# ---------------------------------------------------------------------------
function gen_sdplib(only)
    dir = joinpath(BENCH_ROOT, "sdplib", "targets")
    names = [splitext(f)[1] for f in filter(endswith(".dat-s"), readdir(dir))]
    for name in sort(names)
        out_name = replace(name, "-" => "_")
        occursin(only, out_name) || continue
        file = joinpath(dir, name * ".dat-s")
        model = Model()
        set_silent(model)
        src = MOI.FileFormats.Model(format = MOI.FileFormats.FORMAT_SDPA)
        MOI.read_from_file(src, file)
        MOI.copy_to(backend(model), src)
        mkpath(joinpath(OUT_ROOT, "sdplib"))
        out = joinpath(OUT_ROOT, "sdplib", out_name * ".json")
        dump_problem(model, out)
        println("wrote ", out)
        flush(stdout)
    end
end

# ---------------------------------------------------------------------------
# PGLib optimal power flow via PowerModels
# ---------------------------------------------------------------------------
function powermodels_get_tests(pglib)
    paths = filter(!contains("."), readdir(pglib))
    paths = filter(!contains("LICENSE"), paths)
    push!(paths, "")
    tests = Dict{String,String}()
    for path in paths
        srcpath = joinpath(pglib, path)
        for f in filter(endswith(".m"), readdir(srcpath))
            key = String(split(f, ".")[1])
            key = String(split(key, "pglib_opf_")[2])
            tests[key] = joinpath(srcpath, f)
        end
    end
    return tests
end

function gen_opf(kind, only)
    PowerModels.silence()
    pglib = "/home/yang/potf/paper_bench/data/pglib-opf"
    groups = Dict("lp" => PowerModels.DCPPowerModel,
                  "socp" => PowerModels.SOCWRConicPowerModel)
    maxnodes = Dict("lp" => typemax(Int), "socp" => 19000)
    opf_type = groups[kind]
    tests = powermodels_get_tests(pglib)
    for name in sort(collect(keys(tests)))
        occursin(only, name) || continue
        m = match(r"case[0-9]+", name)
        m !== nothing && parse(Int, m.match[5:end]) > maxnodes[kind] && continue
        dump_problem(joinpath(OUT_ROOT, "opf_" * kind), name) do model
            PowerModels.instantiate_model(PowerModels.parse_file(tests[name]),
                                          opf_type, PowerModels.build_opf;
                                          jump_model = model)
        end
    end
end

# ---------------------------------------------------------------------------
# MPC problems (Kouzoupis et al. benchmark collection)
# ---------------------------------------------------------------------------
include(joinpath(@__DIR__, "mpc_build.jl"))

function gen_mpc(only)
    Base.invokelatest(gen_mpc_impl, only, joinpath(BENCH_ROOT, "mpc", "targets"),
                 joinpath(OUT_ROOT, "mpc"), dump_problem)
end

# ---------------------------------------------------------------------------
const SET = ARGS[1]
const ONLY = length(ARGS) > 1 ? Regex(ARGS[2]) : r"."
t0 = time()
if SET == "maros"
    gen_maros(ONLY)
elseif SET == "sslsq"
    gen_sslsq(ONLY)
elseif SET == "netlib_feasible"
    gen_netlib("netlib_feasible", "feasibleLP", false, ONLY)
elseif SET == "netlib_infeasible"
    gen_netlib("netlib_infeasible", "infeasibleLP", true, ONLY)
elseif SET == "cblib_exp"
    gen_cblib_exp(ONLY)
elseif SET == "sdplib"
    gen_sdplib(ONLY)
elseif SET == "opf_lp"
    gen_opf("lp", ONLY)
elseif SET == "opf_socp"
    gen_opf("socp", ONLY)
elseif SET == "mpc"
    gen_mpc(ONLY)
else
    error("unknown set $SET")
end
println("set $SET done in $(round(time() - t0, digits = 1))s")
