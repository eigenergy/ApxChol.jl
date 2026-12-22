# Changelog

ApxChol.jl follows [semantic versioning](https://semver.org). Before 1.0, a
minor release can break the API. Each entry marks breaking changes.

## Unreleased (0.5.0)

ApxChol.jl 0.5 binds apxchol `main` (e498de6, apxchol 0.3.0 before its 1.0
release) through apxchol's public C++ API, and mirrors apxchol's stable options
and its result names.

### Added

- Matrix right-hand sides go to apxchol's native batched solve in one call:
  `S \ B`, `ldiv!(X, S, B)`, `ApxChol.solve(S, B)` and `solve!(X, S, B)`.
  `ApxChol.solve` returns a `BatchSolveResult` with per-column `iterations`,
  `residual` and `converged`, as adamant-pwn suggested in AlgOptGroup/apxchol#3.
- `ApxChol.apply!(Z, S, R)` and the preconditioner `ldiv!` apply apxchol's
  preconditioner to every column of a matrix in one call.
- `copy(S)` makes a solver that shares the factor and operator, for
  concurrent solves from several Julia tasks.
- `ApxChol.save(path, S)` and `ApxChol.load(path; ...)` use apxchol's
  portable solver archive.
- `ApxChol.as_operator(Adj)` forms the Laplacian of a graph adjacency matrix
  with apxchol's rule. Bool input is accepted only here.
- The one-call `ApxChol.solve(A, B)` uses apxchol's trace-cycle sampler from
  16 right-hand-side columns (8 on Metal), as apxchol's other one-call entry
  points do.
- The one-call `ApxChol.solve(A, b)` with a vector `b` is apxchol's one-shot
  C++ solve. On CPU-only builds, without an initial guess, it can first
  eliminate the vertices of a Laplacian with at most five neighbors
  (AlgOptGroup/apxchol#199).
- New keywords `drop_tolerance`, `positive_offdiag_tolerance` and `verbose`,
  and `experimental=(; ...)` for apxchol's research controls.
- `ApxChol.default_options()`, `ApxChol.device()` and
  `ApxChol.backend_available(:gpu)`.
- A Documenter site with the README, a doctested example and the API
  reference. CI runs JET, and TagBot and CompatHelper workflows prepare
  registration in the General registry.
- `CITATION.cff`, and a README section that credits apxchol and its authors
  and shows how to cite them.

### Changed

- **Breaking:** ApxChol.jl needs Julia 1.12 or later. apxchol needs the C++
  runtime of GCC 14, which Julia bundles from 1.12. Julia 1.10 and 1.11 bundle
  GCC 13's, so on Linux systems without a newer libstdc++ they cannot load
  apxchol.
- **Breaking:** `threads` is now `num_threads`, as in apxchol.
- **Breaking:** `backend=:metal` is now `backend=:gpu`, as in apxchol.
  `ApxChol.device()` reports whether the GPU route is Metal or CUDA.
- **Breaking:** `rtol` and `maxiter` are arguments of each solve, not solver
  options, as in apxchol. Pass them to `ApxChol.solve`, `solve!` or `ldiv!`.
- **Breaking:** `sampler`, `partitioner`, `degree_quantile` and
  `omp_threshold` move into `experimental=(; ...)`. apxchol keeps them outside
  its compatibility promise, and so does this package.
- **Breaking:** apxchol now drops small off-diagonal factor entries by default
  (`drop_tolerance=1e-4`). Factors, iteration counts and solutions differ from
  0.4 for the same seed. Pass `drop_tolerance=0` to keep every entry.
- **Breaking:** `SolveResult.relative_residual` is now `residual`, as in
  apxchol.
- **Breaking:** `ApxChol.factor` returns the installed factor exactly in
  Float64 as `f.G` (with `A[f.p, f.p] ≈ f.G * f.G'`) and its storage as
  `f.storage`, in place of `f.L::SparseMatrixCSC{Float32}`.
- **Breaking:** invalid input, options and unsupported requests throw
  `ArgumentError`. Execution failures throw `ApxCholError(message)`. Both carry
  apxchol's message. `ApxCholError` no longer has a status field.
- **Breaking:** `ApxChol.options(S)` reports only the options given and
  apxchol's stable defaults, without sentinel values.
- `factor_storage` takes `:auto`, `:float16`, `:float32`, `Float16` or
  `Float32`.
- The native module moved from `deps/` to `wrapper/` and is named
  `libjlapxchol`. The build no longer downloads Eigen.
- ApxChol.jl moves from the MIT license to the BSD 3-Clause license, the
  license apxchol uses. `THIRD_PARTY_NOTICES.md` is gone, and apxchol's own
  license ships with every apxchol build.

### Removed

- **Breaking:** `keep_factor`. `ApxChol.factor(S)` and `ApxCholFactor(S)` work
  on every solver.
- **Breaking:** `ApxChol.ordering(S)`. Use `ApxChol.factor(S).p`.
- **Breaking:** `exact_clique_max_degree`, which apxchol removed.

## 0.4.0

The CxxWrap module over `apxchol::solver`, pinned to apxchol 84dd0ac. See the
git history for earlier releases.
