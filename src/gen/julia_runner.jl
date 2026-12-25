# Julia benchmark runner: solves clarabel JSON problem files with
# Clarabel.jl and prints CSV rows identical to the C++ bench_runner.
#
# Usage:
#   julia julia_runner.jl OUT.csv TIME_LIMIT file1.json [file2.json ...]

using Clarabel, Printf

out_csv   = ARGS[1]
time_limit = parse(Float64, ARGS[2])
files     = ARGS[3:end]

open(out_csv, "w") do io
    println(io, "name,n,m,nnzP,nnzA,status,obj_val,obj_val_dual,solve_time,iterations,r_prim,r_dual")
    for f in files
        name = splitext(basename(f))[1]
        try
            kws = Pair{Symbol,Any}[:verbose => false, :time_limit => time_limit]
            # workaround: v0.11.1 chordal dual-completion bug (arch8-class
            # problems fail in solution post-processing).  C++ port solves
            # these fine; disable dual completion for comparability.
            if get(ENV, "JL_NO_COMPLETE_DUAL", "") == "1"
                push!(kws, :chordal_decomposition_complete_dual => false)
            end
            settings = Clarabel.Settings(; kws...)
            solver = Clarabel.load_from_file(f, settings)
            Clarabel.solve!(solver)
            sol  = solver.solution
            info = solver.info
            n = length(sol.x); m = length(sol.z)
            @printf(io, "%s,%d,%d,0,0,%s,%.10e,%.10e,%.6f,%d,%.3e,%.3e\n",
                    name, n, m, string(sol.status),
                    sol.obj_val, sol.obj_val_dual,
                    info.solve_time, info.iterations,
                    info.res_primal, info.res_dual)
        catch e
            println(stderr, "ERROR ", name, ": ", e)
            @printf(io, "%s,0,0,0,0,Error,nan,nan,%.6f,0,nan,nan\n", name, time_limit)
        end
        flush(io)
    end
end
