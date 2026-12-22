# Example

A 2D grid Laplacian with 10,000 rows, factorized once by apxchol and solved
for 1 and then 4 right-hand sides.

```jldoctest grid
julia> using ApxChol, LinearAlgebra, SparseArrays

julia> side = 100; n = side^2;

julia> id(r, c) = (r - 1) * side + c;

julia> edges = [(id(r, c), id(r, c + 1)) for r in 1:side for c in 1:side-1] ∪
               [(id(r, c), id(r + 1, c)) for r in 1:side-1 for c in 1:side];

julia> I = [first.(edges); last.(edges)]; J = [last.(edges); first.(edges)];

julia> W = sparse(I, J, 1.0, n, n);

julia> A = spdiagm(vec(sum(W; dims=2))) - W;   # the grid's Laplacian

julia> S = ApxCholSolver(A; seed=1);

julia> b = randn(n); b .-= sum(b) / n;          # orthogonal to the constant vector

julia> r = ApxChol.solve(S, b; rtol=1e-8);

julia> r.converged, norm(A * r.x - b) / norm(b) < 1e-8
(true, true)

julia> B = randn(n, 4); B .-= sum(B; dims=1) ./ n;

julia> R = ApxChol.solve(S, B);                  # one batched apxchol call

julia> all(R.converged), size(R.X)
(true, (10000, 4))
```

The same factor preconditions Krylov methods from other packages through
[`ApxChol.aspreconditioner`](@ref).
