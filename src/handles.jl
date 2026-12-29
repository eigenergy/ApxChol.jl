# Solver and factor handles: inputs, construction, lifetime, copies, archives
# and introspection.

# ── Inputs ───────────────────────────────────────────────────────────────────

const RealCSC = SparseMatrixCSC{<:Real,<:Union{Int32,Int64}}
const Operator = Union{RealCSC,Symmetric{<:Real,<:RealCSC},Hermitian{<:Real,<:RealCSC}}

"""
The CSC arrays apxchol borrows for one call: 0-based indices of the input's
width (Int32 or Int64) and Float64 values (the input's own when it has them).
"""
struct CSCArrays{Ti<:Union{Int32,Int64}}
    n::Int
    nnz::Int
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    nzval::Vector{Float64}
end

csc_arrays(A::Union{Symmetric,Hermitian}) = csc_arrays(sparse(A))
function csc_arrays(A::SparseMatrixCSC{Tv,Ti}) where {Tv<:Real,Ti<:Union{Int32,Int64}}
    Tv === Bool && throw(ArgumentError("A is a Boolean pattern, not an operator. Convert a " *
                                       "graph pattern with ApxChol.as_operator(A) first"))
    n = LinearAlgebra.checksquare(A)
    n >= 1 || throw(ArgumentError("A must have at least one row"))
    length(A.colptr) == n + 1 || throw(ArgumentError("A.colptr must have n + 1 entries"))
    A.colptr[1] == 1 || throw(ArgumentError("A.colptr must start at 1"))
    nnz = Int(A.colptr[end]) - 1
    0 <= nnz <= min(length(A.rowval), length(A.nzval)) ||
        throw(ArgumentError("A.colptr exceeds A's row and value storage"))
    colptr = A.colptr .- one(Ti)
    rowval = Vector{Ti}(undef, nnz)
    @inbounds for p in 1:nnz
        rowval[p] = A.rowval[p] - one(Ti)
    end
    nzval = Tv === Float64 ? A.nzval : Vector{Float64}(view(A.nzval, 1:nnz))
    return CSCArrays{Ti}(n, nnz, colptr, rowval, nzval)
end

# f(n, nnz, colptr, rowval, nzval) with the arrays rooted.
with_csc(f, M::CSCArrays) =
    GC.@preserve M f(M.n, M.nnz, pointer(M.colptr), pointer(M.rowval), pointer(M.nzval))

# ── Handles ──────────────────────────────────────────────────────────────────

"""
    ApxCholSolver(A; backend=:auto, num_threads=0, seed, factor_storage=:auto,
                  drop_tolerance, positive_offdiag_tolerance, verbose,
                  experimental=(;))
    ApxCholSolver(A, F::ApxCholFactor; backend=:auto, num_threads=0,
                  factor_storage=:auto, drop_tolerance, positive_offdiag_tolerance,
                  verbose, experimental=(;))

Factorize `A` once for any number of solves with apxchol's `apxchol::solver`.
`A` is a `SparseMatrixCSC` with real values and `Int32` or `Int64` indices, or
a `Symmetric`/`Hermitian` wrapper of one: a graph Laplacian, an SDDM matrix or
an M-matrix with small positive off-diagonals (lumped onto the diagonal for the
preconditioner only). apxchol validates it, and an invalid operator throws
`ArgumentError`. A Laplacian system returns the min-norm solution and needs a
right-hand side compatible with every connected component.

Unset keywords take apxchol's defaults ([`ApxChol.default_options`](@ref)):
- `backend`: `:auto`, `:cpu` or `:gpu`. apxchol selects one complete route at
  setup and never falls back. `S.backend` reports the route taken (`:cpu` or
  `:gpu`), and [`ApxChol.device`](@ref) the GPU kind of this build.
- `num_threads`: the ceiling on apxchol's OpenMP threads in setup and every
  call on this solver. 0 inherits the calling thread's OpenMP setting.
- `seed`: the factorization's random seed.
- `factor_storage`: the triangular solves' storage, `:auto` (the backend's
  default), `:float16`/`Float16` or `:float32`/`Float32`.
- `drop_tolerance`: the relative off-diagonal drop threshold in [0, 1]. 0 keeps
  every entry.
- `positive_offdiag_tolerance`: the positive off-diagonal mass fraction in
  [0, 1] that M-matrix lumping accepts. 0 rejects every positive off-diagonal.
- `verbose`: print apxchol's setup and solve diagnostics to stderr.
- `experimental`: a `NamedTuple` of apxchol's research controls (`partitioner`,
  `sampler`, `cpu_schedule`, `degree_quantile`, `degree_multiplier`,
  `min_is_fraction`, `omp_threshold`, `parallel_residual_threshold`,
  `exact_core_max_h`, `double_cycle_min_h`). They are outside the
  compatibility promise of apxchol 1.x and of this package, and may change or
  disappear in any release.

The tolerance and iteration budget are arguments of every solve, never solver
options.

The second form adopts the factorization `F` instead of factorizing. `A` may
differ from the matrix `F` was built from but must have its size. apxchol
decides whether `F` can precondition `A`. Convergence on another operator
depends on its distance from the factor's, so check `converged`.

The solver owns native memory, released by `close` or its finalizer. Calls on
one solver are serialized by its lock. For concurrent solves, give each task a
`copy(S)`: copies share the factor and the operator.
"""
mutable struct ApxCholSolver
    ptr::SolverPtr
    const n::Int
    const backend::Symbol            # the route taken, :cpu or :gpu
    const options::NamedTuple        # as requested, with apxchol's defaults filled in
    const lock::ReentrantLock        # held for every native call
    # One solve's iterations, residual and convergence, written only under `lock`.
    const iterations::Vector{Int64}
    const residual::Vector{Float64}
    const converged::Vector{Int32}
    # Output storage for in-place solves and applications, created on first use.
    scratch::Vector{Float64}
    # The installed factor's sizes and flags, read once on demand.
    factor_stats::Union{Nothing,NamedTuple}
end

"""
    ApxCholFactor(A; seed, positive_offdiag_tolerance, verbose, num_threads=0,
                  experimental=(;))
    ApxCholFactor(S::ApxCholSolver)

One approximate factorization, without a solver, for any number of
[`ApxCholSolver(A, F)`](@ref ApxCholSolver) to adopt.

The first form runs apxchol's `factorize` on the CPU with the factorization
keywords of `ApxCholSolver`. The result is a construction factor: a solver
that adopts it applies its own `drop_tolerance` and `factor_storage`. The
second form copies the factor a solver installed (after dropping, in its
storage), which an adopting solver uses exactly.

A factor is immutable. Solvers adopt their own copy, so a factor and its
solvers can be closed in any order. Reads of one factor run concurrently, and
`close` waits for them.
"""
mutable struct ApxCholFactor
    ptr::FactorPtr
    const n::Int
    const options::NamedTuple
    const state::Threads.Condition   # guards ptr and readers
    readers::Int
end

const Handle = Union{ApxCholSolver,ApxCholFactor}

closed_error(H::Handle) = InvalidStateException("the $(nameof(typeof(H))) has been closed", :closed)

function solver_handle(ptr::SolverPtr, options::NamedTuple)
    rows, _, backend, _, _ = @native Native.solver_info(ptr)
    route = symbol(BACKENDS, backend)
    return finalizer(destroy!, ApxCholSolver(ptr, Int(rows), route, options, ReentrantLock(),
                                             zeros(Int64, 1), zeros(1), zeros(Int32, 1),
                                             Float64[], nothing))
end
factor_handle(ptr::FactorPtr, n::Int, options::NamedTuple) =
    finalizer(destroy!, ApxCholFactor(ptr, n, options, Threads.Condition(), 0))

function create_solver(A::Operator, factor, o::Options)
    M = csc_arrays(A)
    ptr = with_csc(M) do n, nnz, colptr, rowval, nzval
        @native Native.create_solver(n, nnz, colptr, rowval, nzval, factor, o.native)
    end
    return solver_handle(ptr, report(o))
end

ApxCholSolver(A::Operator; kwargs...) = create_solver(A, NO_FACTOR, make_options(; kwargs...))

function ApxCholSolver(A::Operator, F::ApxCholFactor; backend::Symbol=:auto,
                       num_threads::Integer=0, factor_storage=:auto, drop_tolerance=nothing,
                       positive_offdiag_tolerance=nothing, verbose=nothing,
                       experimental::NamedTuple=(;))
    size(A, 1) == F.n ||
        throw(DimensionMismatch("A is $(size(A, 1))×$(size(A, 2)), the factor $(F.n)×$(F.n)"))
    o = make_options(; backend, num_threads, factor_storage, drop_tolerance,
                     positive_offdiag_tolerance, verbose, experimental)
    return reading(fptr -> create_solver(A, fptr, o), F)
end

function ApxCholFactor(A::Operator; seed=nothing, positive_offdiag_tolerance=nothing,
                       verbose=nothing, num_threads::Integer=0, experimental::NamedTuple=(;))
    o = make_options(; seed, positive_offdiag_tolerance, verbose, num_threads, experimental)
    M = csc_arrays(A)
    ptr = with_csc(M) do n, nnz, colptr, rowval, nzval
        @native Native.factorize(n, nnz, colptr, rowval, nzval, o.native)
    end
    r = report(o)
    return factor_handle(ptr, M.n, (num_threads=r.num_threads, seed=r.seed,
                                    positive_offdiag_tolerance=r.positive_offdiag_tolerance,
                                    verbose=r.verbose, experimental=r.experimental))
end

ApxCholFactor(S::ApxCholSolver) =
    factor_handle(locked(ptr -> @native(Native.solver_factor(ptr)), S), S.n, (;))

"""
    copy(S::ApxCholSolver) -> ApxCholSolver

A solver that shares `S`'s factor and operator (on a GPU, in device memory)
and owns only its own workspace, as apxchol's solver copies do. Solve on
copies from concurrent tasks. A copy stays valid after `S` is closed.
"""
Base.copy(S::ApxCholSolver) =
    solver_handle(locked(ptr -> @native(Native.copy_solver(ptr)), S), S.options)

"""
    ApxChol.save(path, S::ApxCholSolver) -> path

Save `S`'s operator and installed factor in apxchol's portable solver archive.
apxchol writes `path * ".tmp"` and renames it onto `path`, so an existing file
is replaced atomically. Any later 1.x apxchol reads the archive.
"""
function save(path::AbstractString, S::ApxCholSolver)
    locked(ptr -> @native(Native.save_solver(ptr, String(path))), S)
    return path
end

"""
    ApxChol.load(path; backend=:auto, num_threads=0, positive_offdiag_tolerance,
                 verbose, experimental=(;)) -> ApxCholSolver

Restore a solver saved by [`ApxChol.save`](@ref) (or by apxchol in C++,
Python or MATLAB/Octave) without factorizing again. Factor storage and dropping
come from the file. `:auto` adopts the saved factor on the CPU.
"""
function load(path::AbstractString; backend::Symbol=:auto, num_threads::Integer=0,
              positive_offdiag_tolerance=nothing, verbose=nothing,
              experimental::NamedTuple=(;))
    o = make_options(; backend, num_threads, positive_offdiag_tolerance, verbose, experimental)
    return solver_handle(@native(Native.load_solver(String(path), o.native)), report(o))
end

# ── Lifetime ─────────────────────────────────────────────────────────────────

# Called by close (which excludes every in-flight call) and by the finalizer
# (which runs only once the handle is unreachable, so no call is in flight).
function destroy!(S::ApxCholSolver)
    ptr, S.ptr = S.ptr, SolverPtr(C_NULL)
    isnull(ptr) || Native.destroy_solver(ptr)
    return nothing
end
function destroy!(F::ApxCholFactor)
    ptr, F.ptr = F.ptr, FactorPtr(C_NULL)
    isnull(ptr) || Native.destroy_factor(ptr)
    return nothing
end

"""
    close(S::ApxCholSolver)
    close(F::ApxCholFactor)

Release the handle's native memory now, after any call in flight on it. Later
calls throw `InvalidStateException`, and closing twice does nothing. Solvers
that adopted a factor, and copies of a solver, keep working.
"""
Base.close(S::ApxCholSolver) = lock(() -> destroy!(S), S.lock)
function Base.close(F::ApxCholFactor)
    lock(F.state) do
        while F.readers > 0
            wait(F.state)
        end
        destroy!(F)
    end
end
Base.isopen(H::Handle) = !isnull(H.ptr)

# f(ptr) under the solver's lock, with the solver rooted. Inlined, so the
# closures of allocation-free calls are not heap-allocated.
@inline function locked(f, S::ApxCholSolver)
    lock(S.lock)
    try
        isnull(S.ptr) && throw(closed_error(S))
        return GC.@preserve S f(S.ptr)
    finally
        unlock(S.lock)
    end
end

# f(ptr) as one of the factor's concurrent readers.
function reading(f, F::ApxCholFactor)
    ptr = lock(F.state) do
        isnull(F.ptr) && throw(closed_error(F))
        F.readers += 1
        F.ptr
    end
    try
        return GC.@preserve F f(ptr)
    finally
        lock(F.state) do
            F.readers -= 1
            F.readers == 0 && notify(F.state)
        end
    end
end

Base.size(H::Handle) = (H.n, H.n)
Base.size(H::Handle, d::Integer) = d < 1 ? throw(ArgumentError("dimension must be ≥ 1")) :
                                   d <= 2 ? H.n : 1
Base.eltype(::Type{<:Handle}) = Float64

Base.show(io::IO, S::ApxCholSolver) =
    print(io, "ApxCholSolver(", S.n, "×", S.n, ", ", S.backend, isopen(S) ? "" : ", closed", ")")
Base.show(io::IO, F::ApxCholFactor) =
    print(io, "ApxCholFactor(", F.n, "×", F.n, isopen(F) ? "" : ", closed", ")")

# ── Introspection ────────────────────────────────────────────────────────────

function factor_stats(ptr::FactorPtr)
    n, nnz, sddm, lumped, rounds, storage = Native.factor_info(ptr)
    return (n=Int(n), factor_nnz=Int(nnz), rounds=Int(rounds), lumped_offdiag=Int(lumped),
            sddm=Bool(sddm), factor_storage=symbol(STORAGES, storage))
end

# The installed factor's stats, from one copy of it, cached: the factor never
# changes after setup.
function installed_stats(S::ApxCholSolver, ptr::SolverPtr)
    S.factor_stats === nothing || return S.factor_stats
    F = @native Native.solver_factor(ptr)
    try
        S.factor_stats = factor_stats(F)
    finally
        Native.destroy_factor(F)
    end
    return S.factor_stats
end

"""
    ApxChol.stats(S::ApxCholSolver) -> NamedTuple
    ApxChol.stats(F::ApxCholFactor) -> NamedTuple

- `backend` (solvers only): the route taken, `:cpu` or `:gpu`.
- `n`, `operator_nnz` (solvers only: stored entries of the operator after
  canonicalization), `factor_nnz` (entries of the factor, diagonal included),
  `rounds`.
- `lumped_offdiag`: positive off-diagonals lumped onto the diagonal (two per
  symmetric pair) for the preconditioner.
- `sddm`: `false` for a Laplacian factor, whose solves center their input and
  output.
- `factor_storage`: `:float16` or `:float32` for an installed factor, `:auto`
  for a construction factor from [`ApxCholFactor(A)`](@ref ApxCholFactor).
- `setup_seconds` (solvers only): apxchol's wall-clock setup time, including
  reading the file after [`ApxChol.load`](@ref). Copies keep the original's.

The first call on a solver reads its installed factor once (from the device,
on a GPU route).
"""
stats(S::ApxCholSolver) = locked(S) do ptr
    rows, operator_nnz, backend, storage, setup = @native Native.solver_info(ptr)
    f = installed_stats(S, ptr)
    (backend=symbol(BACKENDS, backend), n=Int(rows), operator_nnz=Int(operator_nnz),
     factor_nnz=f.factor_nnz, rounds=f.rounds, lumped_offdiag=f.lumped_offdiag, sddm=f.sddm,
     factor_storage=symbol(STORAGES, storage), setup_seconds=setup)
end
stats(F::ApxCholFactor) = reading(factor_stats, F)

"""
    ApxChol.options(S::ApxCholSolver) -> NamedTuple
    ApxChol.options(F::ApxCholFactor) -> NamedTuple

The options a solver was created with, as apxchol holds them (`backend` as
requested), or a factor's factorization options. A factor copied from a
solver reports none.
"""
options(H::Handle) = H.options

"""
    ApxChol.ExportedFactor

The approximate factor of [`ApxChol.factor`](@ref): `G`, lower triangular with
the diagonal first in each column (`SparseMatrixCSC{Float64,Int64}`, exact in
Float64), the elimination order `p`, with `A[p, p] ≈ G * G'`, and `storage`,
the factor's form. `storage` is `:float32` or `:float16` for an installed
factor (`G = L S` with apxchol's column scales `S`), or `:auto` for a
construction factor. For a Laplacian, an installed factor's last row and
column are empty.
"""
struct ExportedFactor
    G::SparseMatrixCSC{Float64,Int64}
    p::Vector{Int}
    storage::Symbol
end

Base.:(==)(a::ExportedFactor, b::ExportedFactor) =
    a.p == b.p && a.G == b.G && a.storage == b.storage
Base.hash(f::ExportedFactor, h::UInt) =
    hash(f.G, hash(f.p, hash(f.storage, hash(ExportedFactor, h))))

function export_factor(ptr::FactorPtr)
    s = factor_stats(ptr)
    colptr = Vector{Int64}(undef, s.n + 1)
    rowval = Vector{Int64}(undef, s.factor_nnz)
    nzval = Vector{Float64}(undef, s.factor_nnz)
    perm = Vector{Int64}(undef, s.n)
    GC.@preserve colptr rowval nzval perm @native Native.export_factor(
        ptr, pointer(colptr), pointer(rowval), pointer(nzval), pointer(perm))
    return ExportedFactor(SparseMatrixCSC(s.n, s.n, colptr, rowval, nzval), invperm(perm),
                          s.factor_storage)
end

"""
    ApxChol.factor(S::ApxCholSolver) -> ExportedFactor
    ApxChol.factor(F::ApxCholFactor) -> ExportedFactor

The factor `G` and elimination order `p` with `A[p, p] ≈ G * G'` (see
[`ApxChol.ExportedFactor`](@ref)). For a solver this is the installed
preconditioner the solves use (read from the device on a GPU route).
"""
function factor(S::ApxCholSolver)
    F = locked(ptr -> @native(Native.solver_factor(ptr)), S)
    try
        return export_factor(F)
    finally
        Native.destroy_factor(F)
    end
end
factor(F::ApxCholFactor) = reading(export_factor, F)
