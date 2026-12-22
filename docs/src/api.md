# API

```@docs
ApxChol
```

Solvers and factors:

```@docs
ApxCholSolver
ApxCholFactor
Base.copy(::ApxCholSolver)
ApxChol.save
ApxChol.load
```

Solves and the preconditioner:

```@docs
ApxChol.solve
ApxChol.solve!
ApxChol.SolveResult
ApxChol.BatchSolveResult
ApxChol.apply!
ApxChol.aspreconditioner
ApxChol.ApxCholPreconditioner
ApxChol.as_operator
```

Factors and introspection:

```@docs
ApxChol.factor
ApxChol.ExportedFactor
ApxChol.stats
ApxChol.options
ApxChol.default_options
```

The build:

```@docs
ApxChol.version
ApxChol.device
ApxChol.backend_available
ApxChol.max_threads
ApxChol.build_info
```

Errors:

```@docs
ApxCholError
NotConvergedError
```
