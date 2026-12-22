# Solves, LinearAlgebra integration and the preconditioner.

"""
    ApxChol.SolveResult

One solve: the solution `x`, PCG `iterations`, `residual` (the relative
residual ‖b − A x‖/‖b‖ of `x`, which apxchol recomputes in FP64 against the
original operator on every backend), `converged` (`residual` below `rtol`) and
`solve_seconds`. A solve that does not converge still returns its final
iterate.
"""
struct SolveResult{V<:AbstractVector{Float64}}
    x::V
    iterations::Int
    residual::Float64
    converged::Bool
    solve_seconds::Float64
end

"""
    ApxChol.BatchSolveResult

A solve of several right-hand sides in one native batched call: the solutions
`X`, one column per right-hand side, per column `iterations`, `residual` and
`converged`, and `solve_seconds` for the whole batch.
"""
struct BatchSolveResult{M<:AbstractMatrix{Float64}}
    X::M
    iterations::Vector{Int}
    residual::Vector{Float64}
    converged::Vector{Bool}
    solve_seconds::Float64
end

"""
    NotConvergedError(result)

Thrown by `\\` and `ldiv!`, which have no convergence flag to return, when a
solve did not reach its tolerance. `result` holds the final iterate.
"""
struct NotConvergedError <: Exception
    result::Union{SolveResult,BatchSolveResult}
end
function Base.showerror(io::IO, e::NotConvergedError)
    r = e.result
    if r isa SolveResult
        print(io, "NotConvergedError: relative residual ", r.residual, " after ",
              r.iterations, " iterations")
    else
        print(io, "NotConvergedError: ", count(!, r.converged), " of ", length(r.converged),
              " columns did not converge")
    end
end

# ── Memory apxchol reads and writes in place ─────────────────────────────────

# Dense Float64 storage apxchol addresses directly: unit stride down a column
# (any column stride for a matrix, as apxchol's matrix views take it).
native(v::AbstractVector) = v isa StridedVector{Float64} && stride(v, 1) == 1
native(M::AbstractMatrix) =
    M isa StridedMatrix{Float64} && stride(M, 1) == 1 && stride(M, 2) >= max(1, size(M, 1))

leading(M::AbstractMatrix) = max(stride(M, 2), size(M, 1), 1)

# The bytes an array spans in memory.
span(v::AbstractVector) = (p = UInt(pointer(v)); (p, p + UInt(sizeof(Float64) * length(v))))
function span(M::AbstractMatrix)
    p = UInt(pointer(M))
    return (p, p + UInt(sizeof(Float64) * (size(M, 2) == 0 ? 0 :
                                           (size(M, 2) - 1) * leading(M) + size(M, 1))))
end
# apxchol's outputs must be disjoint from its inputs.
function overlaps(a, b)
    b === nothing && return false
    (a0, a1), (b0, b1) = span(a), span(b)
    return a0 < b1 && b0 < a1
end

# The input as storage apxchol can read: itself, or a converted copy.
readable(::Nothing) = nothing
readable(v::AbstractVector) = native(v) ? v : Vector{Float64}(v)
readable(M::AbstractMatrix) = native(M) ? M : Matrix{Float64}(M)

pointer_or_null(::Nothing) = Ptr{Float64}(C_NULL)
pointer_or_null(v) = pointer(v)

# The array that owns the memory of `v` (a view's parent): what a native call
# keeps rooted. Preserving the owner rather than the view avoids boxing it.
owner(v::AbstractArray) = (p = parent(v); p === v ? v : owner(p))
owner(::Nothing) = nothing

call_tol(rtol) = rtol === nothing ? Native.default_tol() : checked(Float64, rtol, "rtol")
call_maxiter(maxiter) = maxiter === nothing ? Native.default_max_iter() :
                        checked(Int32, maxiter, "maxiter")

function check_length(v, n, what)
    length(v) == n || throw(DimensionMismatch("$what has length $(length(v)), expected $n"))
    return nothing
end

function scratch!(S::ApxCholSolver)
    length(S.scratch) == S.n || (S.scratch = Vector{Float64}(undef, S.n))
    return S.scratch
end

# ── Solves ───────────────────────────────────────────────────────────────────

# A function barrier: `out` is either the caller's array or the solver's
# scratch vector, and each gets its own specialization, so no union is boxed.
# Returns the call's seconds, iterations, residual and convergence, read from
# the solver's result fields while its lock is still held.
function native_solve!(out, ptr, S, rhs, guess, tol, iters)
    out_owner, rhs_owner, guess_owner = owner(out), owner(rhs), owner(guess)
    seconds = GC.@preserve out_owner rhs_owner guess_owner @native Native.solve(
        ptr, pointer(rhs), pointer(out), pointer_or_null(guess), tol, iters,
        pointer(S.iterations), pointer(S.residual), pointer(S.converged))
    return seconds, Int(S.iterations[1]), S.residual[1], S.converged[1] == 1
end

"""
    ApxChol.solve!(x, S::ApxCholSolver, b; x0=nothing, rtol=nothing, maxiter=nothing) -> SolveResult
    ApxChol.solve!(X, S::ApxCholSolver, B; x0=nothing, rtol=nothing, maxiter=nothing) -> BatchSolveResult

Solve `A x = b` into `x`, or every column of `A X = B` into `X` with one native
batched solve, optionally from the initial guess `x0` (a matrix for `B`).
`rtol` and `maxiter` default to apxchol's (`ApxChol.default_options()`). A
solve stops at the tolerance, the iteration budget or a numerical breakdown.
Non-convergence is reported in the result, not thrown. `x` may be `b` itself.

Dense `Float64` arrays with unit stride down each column, views included, are
passed to apxchol in place, and a warmed-up vector `solve!` on them allocates
nothing. Other arrays are converted.
"""
function solve!(x::AbstractVector{Float64}, S::ApxCholSolver, b::AbstractVector{<:Real};
                x0::Union{Nothing,AbstractVector{<:Real}}=nothing, rtol=nothing, maxiter=nothing)
    check_length(b, S.n, "b"); check_length(x, S.n, "x")
    x0 === nothing || check_length(x0, S.n, "x0")
    tol, iters = call_tol(rtol), call_maxiter(maxiter)
    rhs, guess = readable(b), readable(x0)
    direct = native(x) && !overlaps(x, rhs) && !overlaps(x, guess)
    seconds, iterations, residual, converged = locked(S) do ptr
        direct && return native_solve!(x, ptr, S, rhs, guess, tol, iters)
        outcome = native_solve!(scratch!(S), ptr, S, rhs, guess, tol, iters)
        copyto!(x, S.scratch)
        outcome
    end
    return SolveResult(x, iterations, residual, converged, seconds)
end

function solve!(X::AbstractMatrix{Float64}, S::ApxCholSolver, B::AbstractMatrix{<:Real};
                x0::Union{Nothing,AbstractMatrix{<:Real}}=nothing, rtol=nothing, maxiter=nothing)
    size(B, 1) == S.n || throw(DimensionMismatch("B has $(size(B, 1)) rows, expected $(S.n)"))
    size(X) == size(B) || throw(DimensionMismatch("X has size $(size(X)), expected $(size(B))"))
    x0 === nothing || size(x0) == size(B) ||
        throw(DimensionMismatch("x0 has size $(size(x0)), expected $(size(B))"))
    k = size(B, 2)
    tol, iters = call_tol(rtol), call_maxiter(maxiter)
    iterations = Vector{Int64}(undef, k)
    residual = Vector{Float64}(undef, k)
    converged = Vector{Int32}(undef, k)
    k == 0 && return BatchSolveResult(X, Int[], residual, Bool[], 0.0)
    rhs, guess = readable(B), readable(x0)
    direct = native(X) && !overlaps(X, rhs) && !overlaps(X, guess)
    out = direct ? X : Matrix{Float64}(undef, size(X))
    out_owner, rhs_owner, guess_owner = owner(out), owner(rhs), owner(guess)
    seconds = locked(S) do ptr
        GC.@preserve out_owner rhs_owner guess_owner iterations residual converged @native(
            Native.solve_batch(ptr, k, pointer(rhs), leading(rhs), pointer(out), leading(out),
                               pointer_or_null(guess), guess === nothing ? 0 : leading(guess),
                               tol, iters, pointer(iterations), pointer(residual),
                               pointer(converged)))
    end
    direct || copyto!(X, out)
    return BatchSolveResult(X, Vector{Int}(iterations), residual, Vector{Bool}(converged .== 1), seconds)
end

"""
    ApxChol.solve(S::ApxCholSolver, b; x0, rtol, maxiter) -> SolveResult
    ApxChol.solve(S::ApxCholSolver, B::AbstractMatrix; x0, rtol, maxiter) -> BatchSolveResult
    ApxChol.solve(A, b; x0, rtol, maxiter, kwargs...) -> SolveResult or BatchSolveResult

Solve with an existing solver, or factorize `A` for one solve with the
keywords of [`ApxCholSolver`](@ref). Non-convergence is reported, not thrown.

A one-call solve with a vector `b` is apxchol's one-shot C++ `apxchol::solve`.
On CPU-only builds, without `x0`, it can first eliminate the vertices with at
most five neighbors from a Laplacian and solve the smaller system. apxchol
checks the recovered solution against the original equations, and that
solution can meet the tolerance without any PCG iterations.

A one-call solve with a matrix `B` follows apxchol's rule for one-call entry
points (Python `apxchol.solve`, MATLAB/Octave `apxchol_solve`, the CLI's
`--rhs`): with many right-hand-side columns the factor uses the trace-cycle
sampler, which costs more setup but fewer iterations per column. That is from
16 columns when the backend predicted before the matrix is checked is the CPU
or CUDA, and from 8 on Metal. An `experimental=(; sampler=...)` keyword
overrides it.
"""
solve(S::ApxCholSolver, b::AbstractVector{<:Real}; kwargs...) =
    solve!(Vector{Float64}(undef, S.n), S, b; kwargs...)
solve(S::ApxCholSolver, B::AbstractMatrix{<:Real}; kwargs...) =
    solve!(Matrix{Float64}(undef, size(B)), S, B; kwargs...)
function solve(A::Operator, b::AbstractVector{<:Real}; x0=nothing, rtol=nothing,
               maxiter=nothing, kwargs...)
    o = make_options(; kwargs...)
    M = csc_arrays(A)
    check_length(b, M.n, "b")
    x0 === nothing || check_length(x0, M.n, "x0")
    tol, iters = call_tol(rtol), call_maxiter(maxiter)
    rhs, guess = readable(b), readable(x0)
    x = Vector{Float64}(undef, M.n)
    iterations, residual, converged = zeros(Int64, 1), zeros(1), zeros(Int32, 1)
    rhs_owner, guess_owner = owner(rhs), owner(guess)
    seconds = with_csc(M) do n, nnz, colptr, rowval, nzval
        GC.@preserve x rhs_owner guess_owner @native Native.solve_once(
            n, nnz, colptr, rowval, nzval, pointer(rhs), pointer(x), pointer_or_null(guess),
            tol, iters, o.native, pointer(iterations), pointer(residual), pointer(converged))
    end
    return SolveResult(x, Int(iterations[1]), residual[1], converged[1] == 1, seconds)
end
function solve(A::Operator, B::AbstractMatrix{<:Real}; x0=nothing, rtol=nothing,
               maxiter=nothing, kwargs...)
    o = make_options(; kwargs...)
    haskey(o.experimental, :sampler) || @native Native.choose_sampler!(o.native, size(B, 2))
    S = create_solver(A, NO_FACTOR, o)
    try
        return solve(S, B; x0, rtol, maxiter)
    finally
        close(S)
    end
end

function converged_or_throw(result)
    (result isa SolveResult ? result.converged : all(result.converged)) ||
        throw(NotConvergedError(result))
    return result
end

Base.:\(S::ApxCholSolver, b::AbstractVector{<:Real}) = converged_or_throw(solve(S, b)).x
Base.:\(S::ApxCholSolver, B::AbstractMatrix{<:Real}) = converged_or_throw(solve(S, B)).X

"""
    ldiv!(x, S::ApxCholSolver, b; rtol, maxiter)
    ldiv!(S::ApxCholSolver, b; rtol, maxiter)

Solve into `x` (or into `b`), vector or matrix, throwing
[`NotConvergedError`](@ref) when a column does not converge.
"""
function LinearAlgebra.ldiv!(x::AbstractVecOrMat{Float64}, S::ApxCholSolver,
                             b::AbstractVecOrMat{<:Real}; kwargs...)
    converged_or_throw(solve!(x, S, b; kwargs...))
    return x
end
LinearAlgebra.ldiv!(S::ApxCholSolver, b::AbstractVecOrMat{Float64}; kwargs...) =
    ldiv!(b, S, b; kwargs...)

# ── Preconditioner ───────────────────────────────────────────────────────────

"""
    ApxChol.apply!(z, S::ApxCholSolver, r) -> z

Preconditioner applications `z = M⁻¹ r`, the forward and backward triangular
solves with the installed factor, for a vector or every column of a matrix
(one native call). `z` may be `r` itself. On dense `Float64` vectors a
warmed-up call allocates nothing.

It is a fixed linear map on every backend. With a Laplacian factor
(`!ApxChol.stats(S).sddm`) every application centers its input and output, so
`z` has mean zero. apxchol rejects non-finite input.
"""
function apply!(z::AbstractVector{Float64}, S::ApxCholSolver, r::AbstractVector{<:Real})
    check_length(r, S.n, "r"); check_length(z, S.n, "z")
    rin = readable(r)
    direct = native(z) && !overlaps(z, rin)
    locked(S) do ptr
        if direct
            native_apply!(z, ptr, S, rin)
        else
            native_apply!(scratch!(S), ptr, S, rin)
            copyto!(z, S.scratch)
        end
    end
    return z
end

function native_apply!(out, ptr, S, rin)
    out_owner, r_owner = owner(out), owner(rin)
    GC.@preserve out_owner r_owner @native Native.apply(ptr, 1, pointer(rin), S.n,
                                                        pointer(out), S.n)
    return nothing
end

function apply!(Z::AbstractMatrix{Float64}, S::ApxCholSolver, R::AbstractMatrix{<:Real})
    size(R, 1) == S.n || throw(DimensionMismatch("R has $(size(R, 1)) rows, expected $(S.n)"))
    size(Z) == size(R) || throw(DimensionMismatch("Z has size $(size(Z)), expected $(size(R))"))
    size(R, 2) == 0 && return Z
    rin = readable(R)
    direct = native(Z) && !overlaps(Z, rin)
    out = direct ? Z : Matrix{Float64}(undef, size(Z))
    out_owner, r_owner = owner(out), owner(rin)
    locked(S) do ptr
        GC.@preserve out_owner r_owner @native Native.apply(
            ptr, size(R, 2), pointer(rin), leading(rin), pointer(out), leading(out))
    end
    direct || copyto!(Z, out)
    return Z
end

"""
    ApxChol.ApxCholPreconditioner

The preconditioner `M ≈ A` of an [`ApxCholSolver`](@ref): `ldiv!(y, P, x)`,
`ldiv!(P, x)` and `P \\ x` apply `M⁻¹` once ([`ApxChol.apply!`](@ref)), to a
vector or every column of a matrix. Use it as
`Krylov.cg(A, b; M=P, ldiv=true)` or `IterativeSolvers.cg(A, b; Pl=P)`.
"""
struct ApxCholPreconditioner
    solver::ApxCholSolver
end

"""
    ApxChol.aspreconditioner(S::ApxCholSolver) -> ApxCholPreconditioner
"""
aspreconditioner(S::ApxCholSolver) = ApxCholPreconditioner(S)

Base.size(P::ApxCholPreconditioner, d...) = size(P.solver, d...)
Base.eltype(::Type{ApxCholPreconditioner}) = Float64
LinearAlgebra.ldiv!(y::AbstractVector{Float64}, P::ApxCholPreconditioner,
                    x::AbstractVector{<:Real}) = apply!(y, P.solver, x)
LinearAlgebra.ldiv!(Y::AbstractMatrix{Float64}, P::ApxCholPreconditioner,
                    X::AbstractMatrix{<:Real}) = apply!(Y, P.solver, X)
LinearAlgebra.ldiv!(P::ApxCholPreconditioner, x::AbstractVector{Float64}) = apply!(x, P.solver, x)
LinearAlgebra.ldiv!(P::ApxCholPreconditioner, X::AbstractMatrix{Float64}) = apply!(X, P.solver, X)
Base.:\(P::ApxCholPreconditioner, x::AbstractVector{<:Real}) =
    apply!(Vector{Float64}(undef, length(x)), P.solver, x)
Base.:\(P::ApxCholPreconditioner, X::AbstractMatrix{<:Real}) =
    apply!(Matrix{Float64}(undef, size(X)), P.solver, X)

# ── Graph input ──────────────────────────────────────────────────────────────

"""
    ApxChol.as_operator(M) -> SparseMatrixCSC

The operator for `M` by apxchol's rule (the CLI's `--convert-input`, Python's
`apxchol.as_operator`, MATLAB/Octave's `apxchol_as_operator`): a graph
adjacency matrix (off-diagonal entries, none negative) becomes its graph
Laplacian `D - M`, in which self-loops cancel. Any other matrix is returned
unchanged for the solver to validate. A Boolean pattern is read as unit
weights. `M` must be square, finite and symmetric (`ArgumentError` otherwise).
"""
function as_operator(M::Union{SparseMatrixCSC{<:Real,<:Union{Int32,Int64}},
                              Symmetric{<:Real,<:RealCSC},Hermitian{<:Real,<:RealCSC}})
    W = M isa SparseMatrixCSC ? M : sparse(M)
    eltype(W) === Bool && (W = SparseMatrixCSC{Float64}(W))
    L = with_csc(csc_arrays(W)) do n, nnz, colptr, rowval, nzval
        @native Native.as_operator(n, nnz, colptr, rowval, nzval)
    end
    L.cpp_object == C_NULL && return M
    try
        n, nnz = Native.laplacian_size(L)
        colptr = Vector{Int64}(undef, n + 1)
        rowval = Vector{Int64}(undef, nnz)
        nzval = Vector{Float64}(undef, nnz)
        GC.@preserve colptr rowval nzval Native.export_laplacian(
            L, pointer(colptr), pointer(rowval), pointer(nzval))
        return SparseMatrixCSC(Int(n), Int(n), colptr, rowval, nzval)
    finally
        Native.destroy_laplacian(L)
    end
end
