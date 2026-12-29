@testset "Factors" begin
    @testset "export: G and p with A[p, p] ≈ G G'" begin
        A = grid_laplacian(9, 7; shift=0.05)
        n = size(A, 1)
        S = ApxCholSolver(A)
        f = ApxChol.factor(S)
        @test f isa ExportedFactor && f.storage == :float32 && sort(f.p) == 1:n
        @test f.G isa SparseMatrixCSC{Float64,Int64} && istril(f.G) && size(f.G) == (n, n)
        @test nnz(f.G) == ApxChol.stats(S).factor_nnz
        @test all(f.G.rowval[f.G.colptr[j]] == j for j in 1:n)     # diagonal first
        @test all(v -> Float64(Float32(v)) == v, f.G.nzval)       # FP32 storage, exact
        # The approximation is spectral: G G' preconditions A[p, p] well, which the
        # inverse permutation (apxchol's perm) does not.
        M = f.G * f.G'
        spread(P) = (λ = eigvals(Symmetric(Matrix(P)), Symmetric(Matrix(M))); maximum(λ) / minimum(λ))
        @test spread(A[f.p, f.p]) < 10
        @test spread(A[f.p, f.p]) < spread(A[invperm(f.p), invperm(f.p)]) / 10
    end

    @testset "construction factors: stats and adoption" begin
        for shift in (0.0, 0.05)
            A = grid_laplacian(24, 19; shift)
            n = size(A, 1)
            F = ApxCholFactor(A; num_threads=1, seed=7)
            @test size(F) == (n, n) && isopen(F)
            sf = ApxChol.stats(F)
            @test sf.n == n && sf.sddm == (shift > 0) && sf.factor_storage == :auto
            @test ApxChol.factor(F).storage == :auto
            @test ApxChol.options(F) == (num_threads=1, seed=7, positive_offdiag_tolerance=0.25,
                                         verbose=false, experimental=(;))
            # Adopting F and factorizing A with the same seed install the same factor.
            T = ApxCholSolver(A, F; num_threads=1)
            U = ApxCholSolver(A; num_threads=1, seed=7)
            @test ApxChol.factor(T) == ApxChol.factor(U)
            @test ApxChol.stats(T).factor_nnz == ApxChol.stats(U).factor_nnz && T.backend == :cpu
            b = compatible_rhs(n) .+ shift
            for x0 in (nothing, 0.1 .* compatible_rhs(n; salt=3))
                rt, ru = ApxChol.solve(T, b; x0, rtol=1e-10), ApxChol.solve(U, b; x0, rtol=1e-10)
                @test rt.converged && bits(rt.x) == bits(ru.x)
                @test rt.iterations == ru.iterations && rt.residual == ru.residual
            end
            @test bits(ApxChol.aspreconditioner(T) \ b) == bits(ApxChol.aspreconditioner(U) \ b)
            # A construction factor takes the adopting solver's dropping.
            K = ApxCholSolver(A, F; num_threads=1, drop_tolerance=0.0)
            @test ApxChol.stats(K).factor_nnz >= ApxChol.stats(T).factor_nnz
            foreach(close, (F, T, U, K))
        end
    end

    @testset "installed factors are adopted exactly" begin
        A = grid_laplacian(16, 21; shift=0.03)
        S = ApxCholSolver(A; num_threads=1, experimental=(sampler=:trace_cycle,))
        F = ApxCholFactor(S)
        @test ApxChol.factor(F) == ApxChol.factor(S) && ApxChol.stats(F).factor_storage == :float32
        @test ApxChol.options(F) == (;)
        T = ApxCholSolver(A, F; num_threads=1, drop_tolerance=0.9)     # ignored: installed
        @test ApxChol.factor(T) == ApxChol.factor(S)
        b = collect(range(-1.0, 2.0; length=size(A, 1)))
        @test bits(ApxChol.solve(T, b).x) == bits(ApxChol.solve(S, b).x)
        @test ApxChol.factor(ApxCholFactor(T)) == ApxChol.factor(S)
    end

    @testset "factor reuse on another operator of the same size" begin
        for shift in (0.0, 0.05)
            A = grid_laplacian(26, 20; shift)
            B = reweighted(A; shift)
            @test B != A && issymmetric(B)
            F = ApxCholFactor(A)
            S = ApxCholSolver(B, F)
            b = compatible_rhs(size(B, 1); salt=4)
            r = ApxChol.solve(S, b; rtol=1e-10, maxiter=1000)
            @test r.converged && relres(B, r.x, b) < 1e-9
            shift == 0 && @test abs(sum(r.x)) < 1e-10 * norm(r.x, 1)
            own = ApxChol.solve(ApxCholSolver(B), b; rtol=1e-10, maxiter=1000)
            @test norm(r.x - own.x) / norm(own.x) < 1e-6
        end
        # An SDDM factor on a Laplacian: a solution, not the min-norm one.
        A = grid_laplacian(18, 18)
        S = ApxCholSolver(A, ApxCholFactor(grid_laplacian(18, 18; shift=0.02)))
        b = compatible_rhs(size(A, 1); salt=2)
        r = ApxChol.solve(S, b; rtol=1e-10)
        @test r.converged && relres(A, r.x, b) < 1e-9
    end

    @testset "factor handles: errors" begin
        A = grid_laplacian(6, 5)
        F = ApxCholFactor(A)
        @test_throws DimensionMismatch ApxCholSolver(grid_laplacian(5, 5), F)
        @test_throws MethodError ApxCholSolver(A, F; seed=1)          # no factorization keywords
        @test_throws MethodError ApxCholFactor(A; drop_tolerance=0.1)  # applied by solvers
        @test_throws ArgumentError ApxCholFactor(A; experimental=(omp_threshold=-1,))
        e = caught(() -> ApxCholSolver(grid_laplacian(6, 5; shift=0.1), F))
        @test e isa ArgumentError && occursin("Laplacian", e.msg)
        adjacency = abs.(A - spdiagm(0 => diag(A)))
        for make in (() -> ApxCholSolver(adjacency, F), () -> ApxCholFactor(adjacency))
            @test caught(make) isa ArgumentError
        end
        close(F); close(F)
        @test !isopen(F) && sprint(show, F) == "ApxCholFactor(30×30, closed)"
        for use in (() -> ApxCholSolver(A, F), () -> ApxChol.stats(F), () -> ApxChol.factor(F))
            e = caught(use)
            @test e isa InvalidStateException && e.state == :closed
        end
    end

    @testset "omp_threshold reaches the factorization" begin
        A = clique_ring(40, 30)
        default = ApxChol.stats(ApxCholFactor(A; num_threads=1))
        one = ApxChol.stats(ApxCholFactor(A; num_threads=1, experimental=(omp_threshold=1,)))
        @test one.rounds > default.rounds              # the low-yield first round is kept
        S = ApxCholSolver(A; num_threads=1, experimental=(omp_threshold=1,))
        @test ApxChol.options(S).experimental.omp_threshold == 1
        @test ApxChol.stats(S).rounds == one.rounds
    end
end
