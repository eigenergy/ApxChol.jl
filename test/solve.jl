@testset "Solves" begin
    @testset "defaults; AUTO resolves to the CPU for small inputs" begin
        S = ApxCholSolver(grid_laplacian(4, 4))
        o = ApxChol.options(S)
        @test o == Base.structdiff(ApxChol.default_options(), (rtol=0, maxiter=0))
        s = ApxChol.stats(S)
        @test s.backend == :cpu && S.backend == :cpu
        @test s.factor_storage == :float32 && s.n == 16 && s.operator_nnz == nnz(grid_laplacian(4, 4))
        @test s.setup_seconds > 0
        @test sprint(show, S) == "ApxCholSolver(16×16, cpu)"
        close(S)
    end

    @testset "every option reaches apxchol and is reported" begin
        A = grid_laplacian(14, 13; shift=0.01)
        experimental = (sampler=:trace_cycle, partitioner=:priority_greedy, degree_quantile=0.5,
                        omp_threshold=100, cpu_schedule=:levels, min_is_fraction=0.1,
                        degree_multiplier=3.0, parallel_residual_threshold=200,
                        exact_core_max_h=2, double_cycle_min_h=3)
        kw = (backend=:cpu, num_threads=2, seed=9, factor_storage=Float32, drop_tolerance=0.0,
              positive_offdiag_tolerance=0.1, verbose=false)
        S = ApxCholSolver(A; kw..., experimental)
        @test ApxChol.options(S) == (; kw..., factor_storage=:float32, experimental)
        r = ApxChol.solve(S, ones(size(A, 1)); rtol=1e-6)
        @test r.converged && r.residual < 1e-6
        B = ApxCholSolver(A; experimental=(partitioner=:baumann_kyng,))
        @test ApxChol.solve(B, ones(size(A, 1))).converged
        # Dropping changes the factor: no dropping keeps every entry.
        kept = ApxChol.stats(ApxCholSolver(A; drop_tolerance=0.0)).factor_nnz
        @test ApxChol.stats(ApxCholSolver(A; drop_tolerance=0.5)).factor_nnz < kept
    end

    @testset "Laplacian: min-norm solution, num_threads $threads" for threads in
            unique((1, min(4, Sys.CPU_THREADS)))
        A = grid_laplacian(30, 30)
        b = compatible_rhs(size(A, 1))
        S = ApxCholSolver(A; num_threads=threads, seed=7)
        r = ApxChol.solve(S, b; rtol=1e-10)
        @test r.converged && r.residual < 1e-10
        @test abs(r.residual - relres(A, r.x, b)) <= residual_rounding(A, r.x, b)
        @test abs(sum(r.x)) < 1e-10 * norm(r.x, 1)
        @test r.iterations >= 1 && r.solve_seconds > 0
        @test !ApxChol.stats(S).sddm
    end

    @testset "SDDM agrees with a direct solve" begin
        A = sparse([3.0 -1.0; -1.0 2.0])
        b = [1.0, 4.0]
        r = ApxChol.solve(A, b; rtol=1e-12, num_threads=2)
        @test r.converged
        @test r.x ≈ A \ b rtol = 1e-10
        @test ApxCholSolver(A) \ b ≈ A \ b rtol = 1e-7
    end

    @testset "one-call Laplacian solve (apxchol's one-shot)" begin
        # On CPU-only builds apxchol can first eliminate the grid's vertices
        # with at most five neighbors, so PCG may take no iterations at all.
        A = grid_laplacian(40, 30)
        b = compatible_rhs(size(A, 1))
        r = ApxChol.solve(A, b; rtol=1e-8, num_threads=2)
        @test r.converged && r.residual < 1e-8
        @test abs(r.residual - relres(A, r.x, b)) <= residual_rounding(A, r.x, b)
        @test abs(sum(r.x)) < 1e-10 * norm(r.x, 1)
        @test ApxChol.solve(A, b; rtol=1e-8, x0=zeros(size(A, 1))).converged
        @test_throws DimensionMismatch ApxChol.solve(A, b[1:end-1])
    end

    @testset "input types: Int32 indices, Float32 values, symmetric wrappers" begin
        A = grid_laplacian(17, 11; shift=0.02)
        b = compatible_rhs(size(A, 1)) .+ 0.1
        reference = ApxChol.solve(ApxCholSolver(A; num_threads=1), b).x
        A32 = SparseMatrixCSC{Float64,Int32}(A)
        @test ApxChol.csc_arrays(A32).colptr isa Vector{Int32}       # passed as csc_view
        @test ApxChol.csc_arrays(A).nzval === A.nzval                # values borrowed
        for M in (A32, Symmetric(triu(A)), Symmetric(tril(A), :L), Hermitian(triu(A)))
            @test bits(ApxChol.solve(ApxCholSolver(M; num_threads=1), b).x) == bits(reference)
        end
        F32 = SparseMatrixCSC{Float32,Int64}(A)        # different values: a different operator
        @test ApxChol.solve(ApxCholSolver(F32), b).converged
        @test_throws MethodError ApxCholSolver(complex.(A))
        e = caught(() -> ApxCholSolver(A .!= 0))
        @test e isa ArgumentError && occursin("as_operator", e.msg)
    end

    @testset "repeated solves, initial guesses, views and in-place solves" begin
        A = grid_laplacian(20, 20; shift=0.01)
        n = size(A, 1)
        b = collect(range(-1.0, 3.0; length=n))
        S = ApxCholSolver(A; num_threads=1)
        r1 = ApxChol.solve(S, b); r2 = ApxChol.solve(S, b)
        @test bits(r1.x) == bits(r2.x) && r1.iterations == r2.iterations
        w = ApxChol.solve(S, b; x0=r1.x, rtol=1e-6)
        @test w.converged && w.iterations == 0
        x = zeros(n)
        @test ApxChol.solve!(x, S, b).x === x && bits(x) == bits(r1.x)
        @test ApxChol.solve(S, Float32.(b)).converged
        # Contiguous views go to apxchol in place; strided ones are converted.
        B = hcat(b, b); X = zeros(n, 3)
        r = ApxChol.solve!(view(X, :, 2), S, view(B, :, 1))
        @test r.x isa SubArray && bits(X[:, 2]) == bits(r1.x) && iszero(X[:, [1, 3]])
        long = repeat(b; inner=2)
        @test bits(ApxChol.solve(S, view(long, 1:2:2n)).x) == bits(r1.x)
        # In place: x is b itself; ldiv!(S, b) overwrites b.
        y = copy(b)
        @test bits(ApxChol.solve!(y, S, y).x) == bits(r1.x)
        y = copy(b); ldiv!(S, y)
        @test bits(y) == bits(r1.x)
        y = copy(b)
        @test bits(ApxChol.solve!(y, S, b; x0=y).x) == bits(ApxChol.solve(S, b; x0=b).x)
    end

    @testset "non-convergence is reported, not thrown" begin
        A = grid_laplacian(5, 5; shift=0.05)
        b = collect(range(1.0, 2.0; length=size(A, 1)))
        S = ApxCholSolver(A)
        r = ApxChol.solve(S, b; rtol=1e-300, maxiter=1)
        @test !r.converged && r.iterations == 1 && r.residual > 0 && norm(r.x) > 0
        e = caught(() -> ldiv!(zeros(size(A, 1)), S, b; rtol=1e-300, maxiter=1))
        @test e isa NotConvergedError && occursin("after 1 iterations", sprint(showerror, e))
        @test !any(ApxChol.solve(S, hcat(b, b); rtol=1e-300, maxiter=1).converged)
        e = caught(() -> ldiv!(S, hcat(b, b); rtol=1e-300, maxiter=1))
        @test e isa NotConvergedError && occursin("2 of 2 columns", sprint(showerror, e))
    end

    @testset "argument and operator errors" begin
        @test_throws DimensionMismatch ApxCholSolver(spzeros(2, 3))
        S = ApxCholSolver(grid_laplacian(3, 3))
        @test_throws DimensionMismatch ApxChol.solve(S, zeros(4))
        @test_throws DimensionMismatch ApxChol.solve(S, zeros(9); x0=zeros(2))
        @test_throws DimensionMismatch ApxChol.solve!(zeros(8), S, zeros(9))
        for kw in ((maxiter=-1,), (rtol=0.0,), (rtol=NaN,), (maxiter=2^40,))
            @test_throws ArgumentError ApxChol.solve(S, ones(9); kw...)
        end
        L = grid_laplacian(3, 3)
        for kw in ((backend=:cuda,), (backend=:metal,), (factor_storage=Float64,),
                   (factor_storage=:half,), (seed=-1,), (num_threads=-1,),
                   (drop_tolerance=2.0,), (positive_offdiag_tolerance=-1.0,),
                   (experimental=(sampler=:nope,),), (experimental=(degree_quantile=2.0,),),
                   (experimental=(no_such_option=1,),))
            @test_throws ArgumentError ApxCholSolver(L; kw...)
        end
        @test occursin(":gpu", caught(() -> ApxCholSolver(L; backend=:metal)).msg)
        @test_throws MethodError ApxCholSolver(L; rtol=1e-6)        # a solve argument
        @test_throws MethodError ApxCholSolver(L; threads=2)        # now num_threads
        e = caught(() -> ApxChol.solve(S, fill(NaN, 9)))
        @test e isa ArgumentError && occursin("finite", e.msg)
        adjacency = sparse([0.0 1.0 0.0; 1.0 0.0 1.0; 0.0 1.0 0.0])
        e = caught(() -> ApxCholSolver(adjacency))
        @test e isa ArgumentError && occursin("positive diagonal", e.msg)
    end

    @testset "factor storage" begin
        A = grid_laplacian(15, 15; shift=0.01)
        b = ones(size(A, 1))
        S = ApxCholSolver(A; factor_storage=:float32)
        @test ApxChol.stats(S).factor_storage == :float32
        @test ApxChol.options(S).factor_storage == :float32
        half = caught(() -> ApxCholSolver(A; factor_storage=Float16, backend=:cpu))
        if half === nothing
            H = ApxCholSolver(A; factor_storage=Float16, backend=:cpu)
            @test ApxChol.stats(H).factor_storage == :float16
            @test ApxChol.factor(H).storage == :float16
            @test ApxChol.solve(H, b).converged
        else
            # No FP16 on this CPU (Linux aarch64, or x86 without F16C). apxchol
            # e498de6 reports it as an execution failure, not invalid_argument.
            @test half isa Union{ArgumentError,ApxCholError} && occursin("FP16", sprint(showerror, half))
        end
        withenv("APXCHOL_FACTOR_STORAGE" => "half") do      # not read by apxchol
            @test ApxChol.stats(ApxCholSolver(A)).factor_storage == :float32
        end
    end

    @testset "lumping of positive off-diagonals" begin
        A = grid_laplacian(4, 4; shift=0.5)
        A[2, 1] = -A[2, 1]; A[1, 2] = -A[1, 2]
        S = ApxCholSolver(A)
        s = ApxChol.stats(S)
        @test s.lumped_offdiag == 2 && s.sddm
        b = ones(size(A, 1))
        r = ApxChol.solve(S, b; rtol=1e-10)
        @test r.converged && relres(A, r.x, b) < 1e-9          # against the original A
        @test_throws ArgumentError ApxCholSolver(A; positive_offdiag_tolerance=0.0)
    end

    @testset "extreme scales are solved as their scaled problem" begin
        for shift in (0.0, 0.05)
            A = grid_laplacian(12, 12; shift)
            b = compatible_rhs(size(A, 1); salt=2)
            S = ApxCholSolver(A; backend=:cpu, num_threads=1)
            ref = ApxChol.solve(S, b)
            for e in (-700, 700)
                r = ApxChol.solve(S, ldexp.(b, e))
                @test r.converged && r.iterations == ref.iterations
                @test bits(r.x) == bits(ldexp.(ref.x, e))
                @test r.residual ≈ ref.residual rtol = 4eps()
            end
        end
    end

    @testset "the reported residual is the original system's" begin
        for shift in (0.0, 0.05)
            A = grid_laplacian(16, 15; shift)
            b = compatible_rhs(size(A, 1); salt=4)
            S = ApxCholSolver(A)
            r = ApxChol.solve(S, b)
            @test abs(r.residual - relres(A, r.x, b)) <= residual_rounding(A, r.x, b)
            @test ApxChol.solve(S, b; maxiter=0).residual == 1.0
            @test ApxChol.solve(S, zeros(size(A, 1))).residual == 0.0
        end
    end

    @testset "preconditioner for Krylov.jl" begin
        A = grid_laplacian(40, 40; shift=1e-3)
        b = compatible_rhs(size(A, 1)) .+ 0.5
        S = ApxCholSolver(A)
        P = ApxChol.aspreconditioner(S)
        @test P isa ApxCholPreconditioner && size(P) == size(A) && eltype(P) == Float64
        z = P \ b
        y = zeros(length(b)); ldiv!(y, P, b)
        @test y == z
        w = copy(b); ldiv!(P, w)
        @test w == z
        x, stats = Krylov.cg(A, b; M=P, ldiv=true, rtol=1e-10, atol=0.0)
        @test stats.solved && relres(A, x, b) < 1e-8
        _, plain = Krylov.cg(A, b; rtol=1e-10, atol=0.0)
        @test stats.niter < plain.niter
    end

    @testset "apply: a fixed map; centred for a Laplacian" begin
        r = compatible_rhs(144; salt=3)
        for shift in (0.1, 0.0)
            S = ApxCholSolver(grid_laplacian(12, 12; shift))
            P = ApxChol.aspreconditioner(S)
            z = [P \ r for _ in 1:12]
            @test all(zi -> bits(zi) == bits(z[1]), z)
            ApxChol.solve(S, r)                            # solves do not change it
            @test bits(P \ r) == bits(z[1])
            shift == 0 && @test abs(sum(z[1])) <= 1e-12 * norm(z[1], 1)
        end
    end

    @testset "graph input: as_operator follows apxchol's rule" begin
        adjacency = sparse([0.0 2.0 0.0; 2.0 0.0 1.0; 0.0 1.0 0.0])
        L = ApxChol.as_operator(adjacency)
        @test L == sparse([2.0 -2.0 0.0; -2.0 3.0 -1.0; 0.0 -1.0 1.0])
        @test ApxChol.as_operator(adjacency .!= 0) == ApxChol.as_operator(LinearAlgebra.fillstored!(copy(adjacency), 1))
        @test ApxChol.as_operator(Symmetric(triu(adjacency))) == L
        A = grid_laplacian(3, 3)
        @test ApxChol.as_operator(A) === A                 # already an operator: unchanged
        @test_throws ArgumentError ApxChol.as_operator(sparse([0.0 1.0; 2.0 0.0]))   # not symmetric
        @test_throws DimensionMismatch ApxChol.as_operator(spzeros(2, 3))
        @test ApxChol.solve(ApxCholSolver(L), [1.0, 0.0, -1.0]).converged
    end

    @testset "backends" begin
        if !ApxChol.backend_available(:gpu)
            @test caught(() -> ApxCholSolver(grid_laplacian(3, 3); backend=:gpu)) isa
                  Union{ArgumentError,ApxCholError}
        end
        @test ApxChol.stats(ApxCholSolver(grid_laplacian(3, 3); backend=:cpu)).backend == :cpu
    end
end
