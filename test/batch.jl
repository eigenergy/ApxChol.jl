@testset "Native batched solves" begin
    A = grid_laplacian(18, 17; shift=0.0)
    n = size(A, 1)
    B = hcat(compatible_rhs(n), zeros(n), compatible_rhs(n; salt=5), 1e-9 .* compatible_rhs(n; salt=7),
             (compatible_rhs(n; salt=k) for k in 8:16)...)
    k = size(B, 2)
    S = ApxCholSolver(A; num_threads=1)

    @testset "every column converges on the original system" begin
        R = ApxChol.solve(S, B)
        @test R isa BatchSolveResult && size(R.X) == size(B)
        @test all(R.converged) && length(R.iterations) == k && R.solve_seconds > 0
        @test R.iterations[2] == 0 && iszero(R.X[:, 2]) && R.residual[2] == 0.0
        for j in axes(B, 2)
            j == 2 && continue
            @test abs(R.residual[j] - relres(A, R.X[:, j], B[:, j])) <=
                  residual_rounding(A, R.X[:, j], B[:, j])
            single = ApxChol.solve(S, B[:, j])
            @test norm(R.X[:, j] - single.x) <= 1e-6 * norm(single.x)
            @test abs(R.iterations[j] - single.iterations) <= 2
        end
        @test S \ B == R.X
        @test bits(ApxChol.solve(S, B).X) == bits(R.X)               # deterministic
    end

    @testset "strided columns are passed in place; overlap is copied" begin
        R = ApxChol.solve(S, B)
        padded = zeros(n + 5, k); padded[1:n, :] .= B
        Bv = view(padded, 1:n, :)
        @test ApxChol.native(Bv) && ApxChol.leading(Bv) == n + 5
        @test bits(ApxChol.solve(S, Bv).X) == bits(R.X)
        out = fill(NaN, n + 3, k)
        ApxChol.solve!(view(out, 1:n, :), S, B)
        @test bits(out[1:n, :]) == bits(R.X) && all(isnan, out[n+1:end, :])
        Y = copy(B); ldiv!(S, Y)                                     # X is B itself
        @test bits(Y) == bits(R.X)
        X = zeros(n, k); ldiv!(X, S, B)
        @test bits(X) == bits(R.X)
        @test bits(ApxChol.solve(S, Float32.(B)).X) == bits(ApxChol.solve(S, Matrix{Float64}(Float32.(B))).X)
        @test size(ApxChol.solve(S, zeros(n, 0)).X) == (n, 0)
    end

    @testset "batched initial guesses" begin
        R = ApxChol.solve(S, B)
        W = ApxChol.solve(S, B; x0=R.X, rtol=1e-6)
        @test all(W.converged) && all(iszero, W.iterations)
        @test_throws DimensionMismatch ApxChol.solve(S, B; x0=zeros(n, k - 1))
    end

    @testset "matrix preconditioner applications" begin
        P = ApxChol.aspreconditioner(S)
        Z = P \ B
        @test all(j -> bits(Z[:, j]) == bits(P \ B[:, j]) || norm(Z[:, j] - P \ B[:, j]) <=
                       1e-6 * norm(Z[:, j]), axes(B, 2))
        Y = copy(B); ldiv!(P, Y)
        @test bits(Y) == bits(Z)
        W = similar(B); ApxChol.apply!(W, S, B)
        @test bits(W) == bits(Z)
    end

    @testset "one-call solves choose the sampler as apxchol's one-call entry points do" begin
        few, many = B[:, 1:3], hcat(B, B)
        r_few = ApxChol.solve(A, few; num_threads=1)
        r_many = ApxChol.solve(A, many; num_threads=1)
        @test all(r_few.converged) && all(r_many.converged)
        # Trace-cycle from 16 columns on the CPU: the many-column factor differs
        # from the reusable solver's GKS factor; the few-column one does not.
        G = ApxCholSolver(A; num_threads=1)
        @test bits(r_few.X) == bits(ApxChol.solve(G, few).X)
        @test bits(r_many.X) != bits(ApxChol.solve(G, many).X)
        T = ApxCholSolver(A; num_threads=1, experimental=(sampler=:trace_cycle,))
        @test bits(r_many.X) == bits(ApxChol.solve(T, many).X)
        # An explicit sampler wins.
        @test bits(ApxChol.solve(A, many; num_threads=1, experimental=(sampler=:gks,)).X) ==
              bits(ApxChol.solve(G, many).X)
    end
end
