"""
    ApxChol

Julia bindings for [apxchol](https://github.com/AlgOptGroup/apxchol), the
parallel approximate-Cholesky preconditioner and PCG solver for graph
Laplacian, SDDM and lumpable M-matrix systems developed by Oleksandr Kulkov,
Yves Baumann and Rasmus Kyng at ETH Zürich. The package calls apxchol's
`apxchol::solver` through a CxxWrap module. The solver, its numerics and its
CPU and GPU backends are apxchol's. Please cite apxchol and its method papers
(see the README) in work that uses this package.

Factor once with [`ApxCholSolver`](@ref), then solve any number of right-hand
sides with `S \\ b`, `S \\ B` (one native batched solve), `ldiv!` or
[`ApxChol.solve!`](@ref). [`ApxChol.aspreconditioner`](@ref) exposes one
preconditioner application for Krylov solvers. An [`ApxCholFactor`](@ref)
carries one factorization to any number of solvers, and
[`ApxChol.save`](@ref)/[`ApxChol.load`](@ref) keep a solver in apxchol's
portable archive format.
"""
module ApxChol

using CxxWrap: CxxWrap, CxxPtr
using LLVMOpenMP_jll: LLVMOpenMP_jll
using Libdl: Libdl
using LinearAlgebra
using SparseArrays

export ApxCholSolver, ApxCholFactor, ApxCholError, NotConvergedError

include("native.jl")
include("options.jl")
include("handles.jl")
include("solve.jl")

@static if VERSION >= v"1.11"
    eval(Expr(:public, :solve, :solve!, :apply!, :aspreconditioner, :as_operator, :factor,
              :stats, :options, :default_options, :save, :load, :version, :device,
              :build_info, :backend_available, :max_threads, :SolveResult, :BatchSolveResult,
              :ExportedFactor, :ApxCholPreconditioner))
end

"""
    ApxChol.version() -> VersionNumber

The version of apxchol the native library was built from. `ApxChol.build_info()`
has its git revision.
"""
version() = VersionNumber(String(Native.version()))

"""
    ApxChol.device() -> Symbol

The GPU route of this build: `:metal`, `:cuda` or `:none`. Whether a device is
usable is [`ApxChol.backend_available(:gpu)`](@ref).
"""
device() = Symbol(String(Native.device()))

"""
    ApxChol.max_threads() -> Int

The calling thread's OpenMP limit, which solvers created with `num_threads=0`
use.
"""
max_threads() = Int(Native.max_threads())

"""
    ApxChol.backend_available(backend::Symbol) -> Bool

Whether this build and machine support `backend`: always for `:cpu` and
`:auto` (checked without touching a GPU), and for `:gpu` when the build has a
GPU route and a usable device. Options and inputs can still be unsupported.
"""
backend_available(backend::Symbol) =
    haskey(BACKENDS, backend) && Bool(@native(Native.backend_available(Int32(BACKENDS[backend]))))

end
