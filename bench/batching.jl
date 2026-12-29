# One native batched solve `ApxChol.solve(S, B)` against the column loop that
# ApxChol.jl 0.4 ran (`solve!` once per column), on the same solver and
# right-hand sides. Reports the median wall time of each over interleaved
# repetitions and the ratio. A diagnostic of the binding: run it alone on an
# otherwise idle machine. Compare ratios, not absolute times, across runs.
#
#     julia --project=. bench/batching.jl [side] [num_threads]
using ApxChol, LinearAlgebra, SparseArrays

function grid_laplacian(rows, cols; shift)
    id(r, c) = (r - 1) * cols + c
    I = Int[]; J = Int[]
    edge(u, v) = (append!(I, (u, v)); append!(J, (v, u)))
    for r in 1:rows, c in 1:cols
        r < rows && edge(id(r, c), id(r + 1, c))
        c < cols && edge(id(r, c), id(r, c + 1))
    end
    A = sparse(I, J, -1.0, rows * cols, rows * cols)
    return A - spdiagm(0 => vec(sum(A; dims=2)) .- shift)
end

median(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2 + 1] + s[n ÷ 2]) / 2)

function loop!(X, S, B)
    for j in axes(B, 2)
        ApxChol.solve!(view(X, :, j), S, view(B, :, j))
    end
    return X
end

# Alternate the two variants run by run, so a change in machine load affects
# both alike, and report the median of each.
function timed(f, g, repetitions)
    f(); g()                                             # warm up
    tf = Float64[]; tg = Float64[]
    for _ in 1:repetitions
        t = time_ns(); f(); push!(tf, (time_ns() - t) / 1e9)
        t = time_ns(); g(); push!(tg, (time_ns() - t) / 1e9)
    end
    return median(tf), median(tg)
end

side = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 300
threads = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0
A = grid_laplacian(side, side; shift=0.01)
n = size(A, 1)
S = ApxCholSolver(A; backend=:cpu, num_threads=threads)
println("ApxChol ", pkgversion(ApxChol), ", apxchol ", ApxChol.version(), ", Julia ", VERSION,
        ", ", Sys.cpu_info()[1].model, ", ", n, " rows, num_threads=", threads,
        " (0: OpenMP default, ", ApxChol.max_threads(), ")")
println("columns  loop median (ms)  batched median (ms)  loop / batched  batched iterations")
for k in (1, 8, 32, 128)
    B = reduce(hcat, (normalize!(sin.(j .* (1:n) ./ n)) for j in 1:k))
    X = zeros(n, k)
    repetitions = k >= 32 ? 5 : 15
    loop, batched = timed(() -> loop!(X, S, B), () -> ApxChol.solve!(X, S, B), repetitions)
    its = ApxChol.solve!(X, S, B).iterations
    println(rpad(k, 9), rpad(round(1e3 * loop; digits=2), 18), rpad(round(1e3 * batched; digits=2), 21),
            rpad(round(loop / batched; digits=2), 16), extrema(its))
end
close(S)
