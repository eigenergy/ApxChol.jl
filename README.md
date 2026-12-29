# ApxChol.jl

Julia bindings for [apxchol](https://github.com/AlgOptGroup/apxchol), a
parallel approximate-Cholesky preconditioned conjugate-gradient solver for
graph-Laplacian, SDDM and lumpable M-matrix systems `A x = b`.

## apxchol, the solver this package binds

Every numerical result this package returns comes from apxchol. ApxChol.jl
converts Julia arrays to apxchol's borrowed views, calls apxchol's public C++
API (`apxchol::solver`) through a
[CxxWrap.jl](https://github.com/JuliaInterop/CxxWrap.jl) module, and maps
results and errors back to Julia. The factorization, the triangular solves,
the PCG iteration, the CPU, CUDA and Metal routes, the archive format and the
correctness checks are apxchol's work.

apxchol is developed by **Oleksandr Kulkov, Yves Baumann and Rasmus Kyng** at
the [Algorithms and Optimization group](https://github.com/AlgOptGroup), ETH
Zürich, with the apxchol contributors. Its approximate elimination follows
Kyng and Sachdeva (FOCS 2016), its default clique sampler is from Gao, Kyng
and Spielman (2023), and its parallel elimination follows Baumann and Kyng
(SPAA 2024). apxchol's own documentation is at
<https://algoptgroup.github.io/apxchol/>. Read it for the method, the options
and the guarantees this package passes through.

ApxChol.jl is an independent binding, maintained at eigenergy. It is not part
of apxchol, and the apxchol authors and ETH Zürich do not endorse it. Report
problems with the binding here and problems with the solver upstream.

### Citing

If you use ApxChol.jl in published work, please cite **apxchol and the method
papers it implements**, as apxchol's
[citing guide](https://github.com/AlgOptGroup/apxchol/blob/main/docs/citing.md)
asks. `ApxChol.version()` gives the apxchol version to cite.

```bibtex
@software{apxchol,
  author  = {Kulkov, Oleksandr and Baumann, Yves and Kyng, Rasmus},
  title   = {{apxchol}: scalable approximate Cholesky preconditioning for Laplacian and SDDM systems},
  url     = {https://github.com/AlgOptGroup/apxchol},
  version = {X.Y.Z},
  license = {BSD-3-Clause},
}

@inproceedings{kyng2016approximate,
  author    = {Kyng, Rasmus and Sachdeva, Sushant},
  title     = {Approximate {G}aussian Elimination for {L}aplacians: Fast, Sparse, and Simple},
  booktitle = {2016 IEEE 57th Annual Symposium on Foundations of Computer Science (FOCS)},
  pages     = {573--582},
  year      = {2016},
  doi       = {10.1109/FOCS.2016.68},
}

@misc{gao2023robust,
  author        = {Gao, Yuan and Kyng, Rasmus and Spielman, Daniel A.},
  title         = {Robust and Practical Solution of {L}aplacian Equations by Approximate Elimination},
  year          = {2023},
  eprint        = {2303.00709},
  archivePrefix = {arXiv},
}

@inproceedings{baumann2024parallel,
  author    = {Baumann, Yves and Kyng, Rasmus},
  title     = {A Framework for Parallelizing Approximate {G}aussian Elimination},
  booktitle = {Proceedings of the 36th ACM Symposium on Parallelism in Algorithms and Architectures (SPAA)},
  pages     = {195--206},
  year      = {2024},
  doi       = {10.1145/3626183.3659987},
}
```

[`CITATION.cff`](CITATION.cff) carries the same references for GitHub's "Cite
this repository" button.

### Related Julia packages

[Laplacians.jl](https://github.com/danspielman/Laplacians.jl) implements
approximate Cholesky (`approxchol_lap`, `approxchol_sddm`) in pure Julia. Use
it for a dependency-free solver or to study the method in Julia. ApxChol.jl
gives Julia apxchol's parallel factorization, its GPU routes and its archive
format, and returns results identical to apxchol's own C++ for the same
options.

## Install

ApxChol.jl is not yet in Julia's General registry. Registration will follow
apxchol 1.0.0, with binaries from Yggdrasil. Until then `Pkg.build` compiles
apxchol from the revision in `deps/apxchol.pin`. It needs Julia 1.12 or later,
Linux or macOS, CMake 3.20 or later and a C++23 compiler (Apple Clang from
Xcode 16, GCC 14 or later, or Clang 18 or later).

```julia
import Pkg
Pkg.add(url="https://github.com/eigenergy/ApxChol.jl")   # builds apxchol and the module
Pkg.test("ApxChol")
```

The build installs apxchol's shared core (`cmake/core`) into `deps/usr`
against `LLVMOpenMP_jll`'s OpenMP runtime, with apxchol's Metal route on Apple
silicon, then builds the CxxWrap module in `wrapper/` against it. The module
links the running Julia's `libjulia`, so after switching Julia versions or
updating CxxWrap, run `Pkg.build("ApxChol")` again. Loading a mismatched build
fails with that instruction.

Build controls:

- `ENV["APXCHOL_SOURCE_DIR"]` builds a local apxchol checkout instead of the
  pin.
- `ENV["APXCHOL_NATIVE_ARCH"] = "ON"` tunes apxchol for the build machine, as
  apxchol's own standalone builds do. The default is portable code.
- `CXX` selects the compiler.

## Use

```julia
using ApxChol, LinearAlgebra, SparseArrays

S = ApxCholSolver(A)                     # factorize once
x = S \ b                                # throws NotConvergedError if not converged
ldiv!(x, S, b)                           # into x
X = S \ B                                # every column of B, in one apxchol call

r = ApxChol.solve!(x, S, b; rtol=1e-10, maxiter=500, x0=x)   # never throws on non-convergence
r.converged, r.iterations, r.residual, r.solve_seconds

R = ApxChol.solve(S, B)                  # BatchSolveResult, one entry per column
R.X, R.converged, R.iterations, R.residual

x = ApxChol.solve(A, b)                  # factorize and solve once
```

`A` is a `SparseMatrixCSC` with real values and `Int32` or `Int64` indices, or
a `Symmetric`/`Hermitian` wrapper of one. It must be a graph Laplacian, an
SDDM matrix or an M-matrix with small positive off-diagonals, which apxchol
lumps onto the diagonal for the preconditioner only. A Laplacian system
returns the min-norm solution and needs a right-hand side compatible with
every connected component. For a graph adjacency matrix, form its Laplacian
first with `ApxChol.as_operator(Adj)`, which follows the same rule as
apxchol's Python and MATLAB `as_operator`.

`residual` is ‖b − A x‖/‖b‖ of the returned `x`, recomputed in FP64 from the
original operator on every backend. `converged` means it is below `rtol`. The
tolerance (`rtol`, default `1e-8`) and the iteration budget (`maxiter`, default
`200`) are arguments of each solve, never solver options, as in apxchol.

A matrix right-hand side goes to apxchol's batched solve in one call, which
shares the factor across columns and splits them into panels. Each column
converges on its own.

Contiguous `Float64` vectors, matrices with unit row stride and views of them
are passed to apxchol without copies. Warmed `solve!`, `ldiv!` and `apply!`
calls allocate nothing in Julia.

A one-call `ApxChol.solve(A, B)` follows apxchol's rule for one-call entry
points: with 16 or more right-hand-side columns (8 on Metal) the factor uses
apxchol's trace-cycle sampler, which costs more setup but fewer iterations per
column.

## Options

`ApxCholSolver(A; kwargs...)` and `ApxChol.solve(A, b; kwargs...)` take
apxchol's stable solver options. `ApxChol.default_options()` reports the
defaults of the linked apxchol, and `ApxChol.options(S)` the options of a
solver.

| keyword | default | meaning |
|---|---|---|
| `backend` | `:auto` | `:auto`, `:cpu` or `:gpu`. apxchol fixes one complete route at setup and never falls back. |
| `num_threads` | `0` | ceiling on apxchol's OpenMP threads for setup and every call. 0 inherits the calling thread's OpenMP setting. |
| `seed` | `42` | the factorization's random seed |
| `factor_storage` | `:auto` | triangular-solve storage: `:auto` (the backend's default), `Float16` or `Float32` |
| `drop_tolerance` | `1e-4` | relative off-diagonal drop threshold in [0, 1] |
| `positive_offdiag_tolerance` | `0.25` | positive off-diagonal mass fraction in [0, 1] that M-matrix lumping accepts |
| `verbose` | `false` | print apxchol's setup and solve diagnostics |

`experimental=(; sampler=:trace_cycle, partitioner=:priority_greedy, ...)`
passes apxchol's research controls (`partitioner`, `sampler`, `cpu_schedule`,
`degree_quantile`, `degree_multiplier`, `min_is_fraction`, `omp_threshold`,
`parallel_residual_threshold`, `exact_core_max_h`, `double_cycle_min_h`).
apxchol keeps them outside its 1.x compatibility promise, and so does this
package. They may change or disappear in any release.

`ApxChol.stats(S)` reports the route taken, the operator and factor sizes,
elimination rounds, lumped entries, the installed storage and the setup time.

## Factors, copies and archives

```julia
F = ApxCholFactor(A; seed=7)             # factorize on the CPU, without a solver
S1 = ApxCholSolver(A, F)                 # A preconditioned by F
S2 = ApxCholSolver(A2, F)                # another operator of the same size
F2 = ApxCholFactor(S)                    # the factor a solver installed

f = ApxChol.factor(S)                    # f.G, f.p, f.storage with A[f.p, f.p] ≈ f.G * f.G'

C = copy(S)                              # shares the factor and operator
ApxChol.save("A.apxchol", S)             # apxchol's portable archive
S3 = ApxChol.load("A.apxchol"; num_threads=4)
```

`ApxChol.factor(S)` is the factor the solves use, after dropping and storage
rounding, exported exactly in Float64. apxchol decides whether a factor can
precondition another operator. Convergence then depends on the distance
between the two, so check `converged`.

A copy shares the factor and the operator, in device memory on a GPU, and has
its own workspace. Calls on one solver are serialized by its lock. For
concurrent solves, give each Julia task its own copy.

An archive stores the original operator and the installed factor, and loading
it reinstalls that factor without factorizing again. CPU solves after a reload
are bit-identical at the same thread count. See apxchol's
[serialization guide](https://github.com/AlgOptGroup/apxchol/blob/main/docs/serialization.md)
for the format and its guarantees on GPUs.

## Preconditioner

```julia
using Krylov
P = ApxChol.aspreconditioner(S)          # ldiv!(y, P, x) applies M⁻¹, allocation-free
x, stats = Krylov.cg(A, b; M=P, ldiv=true)
Z = ApxChol.apply!(Z, S, R)              # every column of R in one apxchol call
```

`P` is a fixed linear map on every backend. With a Laplacian factor every
application centres its input and output.

## GPUs

`ApxChol.device()` names the GPU route of this build (`:metal` on Apple
silicon, `:cuda` in a CUDA build, otherwise `:none`), and
`ApxChol.backend_available(:gpu)` reports whether a device is usable.

- `backend=:auto` selects the CPU for operators up to 32,768 rows, for adopted
  factors and for inputs or options the GPU route cannot take. Otherwise it
  selects the GPU when one is usable.
- `backend=:gpu` builds the factor on the device, so it differs from the
  CPU's for the same seed. Unsupported inputs or options throw
  `ArgumentError` and name the CPU backend as the fix.
- `ApxCholSolver(A, F; backend=:gpu)` uploads a factor built on the CPU.

Solutions are copied between host and device inside apxchol. This package
needs no Julia GPU packages. The local build compiles apxchol's Metal route on
Apple silicon. CUDA binaries will come with the Yggdrasil release.

## Errors and safety

- `ArgumentError`: invalid input or options, or an unsupported request. The
  message is apxchol's own.
- `ApxCholError`: an execution failure inside apxchol, including an unavailable
  device or exhausted memory.
- `NotConvergedError`: thrown by `\` and `ldiv!` when the solve stops before
  `rtol`. `ApxChol.solve` and `solve!` report non-convergence in the result
  instead.

A solver or factor owns native memory, released by `close` or its finalizer.
Calls after `close` throw `InvalidStateException`. Every native call keeps its
handle and arrays rooted and checks array lengths first. Construction, solves,
preconditioner applications and factor exports are GC-safe, so garbage
collection on other Julia threads does not wait for them. Do not mutate `A`
or the right-hand side during a call.

## Testing

The test suite includes a C++ program compiled against the same apxchol
install, without the CxxWrap module. Its factor digests, single, batched and
reloaded solutions, preconditioner applications and saved archive must match
Julia's byte for byte.

## Limits

This build uses apxchol's default 32-bit vertex and offset indices, so `n`
and `nnz(A)` are at most 2³¹ − 1.

On the CPU, apxchol supports `factor_storage=Float16` on x86 with F16C and on
Apple silicon. Elsewhere, including Linux aarch64, it throws `ApxCholError`. Larger systems need an apxchol build with
`APXCHOL_INDEX_WIDTH=64_EDGES` or `64`, which this package does not make yet.

## License

ApxChol.jl is under the BSD 3-Clause license ([LICENSE](LICENSE)), the same
license as apxchol. apxchol itself is copyright ETH Zürich and the apxchol
contributors under its own
[BSD 3-Clause license](https://github.com/AlgOptGroup/apxchol/blob/main/LICENSE),
which every apxchol build installs in `share/licenses/apxchol`. Its other
native dependencies, the OpenMP runtime and CxxWrap's `libcxxwrap_julia`, keep
their own licenses.
