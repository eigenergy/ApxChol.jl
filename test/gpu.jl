# GPU route (Metal on Apple silicon builds with a usable device), included by
# runtests.jl when ApxChol.backend_available(:gpu).

@testset "GPU route ($(ApxChol.device()))" begin
    @testset "Laplacian converges on the original operator; agrees with the CPU" begin
        A = grid_laplacian(40, 40)
        b = compatible_rhs(size(A, 1))
        G = ApxCholSolver(A; backend=:gpu)
        C = ApxCholSolver(A; backend=:cpu)
        @test ApxChol.options(G).backend == :gpu && G.backend == :gpu
        @test ApxChol.stats(G).backend == :gpu && !ApxChol.stats(G).sddm
        g = ApxChol.solve(G, b; rtol=1e-10); c = ApxChol.solve(C, b; rtol=1e-10)
        @test g.converged && c.converged && g.residual < 1e-10
        @test relres(A, g.x, b) ≈ g.residual rtol = 1e-6
        @test abs(sum(g.x)) < 1e-10 * norm(g.x, 1)
        @test norm(g.x - c.x) / norm(c.x) < 1e-6
    end

    @testset "AUTO: the GPU above 32,768 rows, the CPU for adoptions and small inputs" begin
        A = grid_laplacian(182, 182)                     # 33,124 rows
        b = compatible_rhs(size(A, 1))
        S = ApxCholSolver(A)
        @test S.backend == :gpu && ApxChol.solve(S, b).converged
        @test ApxCholSolver(A, ApxCholFactor(A)).backend == :cpu
        @test ApxCholSolver(grid_laplacian(30, 30)).backend == :cpu
        # Options the GPU setup cannot take: AUTO keeps the CPU, explicit GPU is an error.
        unsupported = (partitioner=:priority_greedy,)
        @test ApxCholSolver(A; experimental=unsupported).backend == :cpu
        e = caught(() -> ApxCholSolver(A; backend=:gpu, experimental=unsupported))
        @test e isa ArgumentError && occursin("CPU", e.msg)
    end

    @testset "SDDM with a non-fp32-exact operator; extreme scales" begin
        A = grid_laplacian(25, 25; shift=0.1) * (1 + 1e-9)
        b = collect(range(-1.0, 2.0; length=size(A, 1)))
        G = ApxCholSolver(A; backend=:gpu)
        r = ApxChol.solve(G, b; rtol=1e-10)
        @test r.converged && relres(A, r.x, b) < 1e-10
        @test r.x ≈ A \ b rtol = 1e-8
        for e in (-700, 700)
            s = ApxChol.solve(G, ldexp.(b, e); rtol=1e-10)
            @test s.converged && norm(ldexp.(s.x, -e) - r.x) <= 1e-9 * norm(r.x)
        end
    end

    @testset "native batched solves on the GPU" begin
        A = grid_laplacian(20, 20)
        n = size(A, 1)
        B = hcat(compatible_rhs(n), zeros(n), 1e6 .* compatible_rhs(n; salt=3),
                 1e-12 .* compatible_rhs(n; salt=5), (compatible_rhs(n; salt=k) for k in 6:12)...)
        G = ApxCholSolver(A; backend=:gpu)
        R = ApxChol.solve(G, B)
        @test all(R.converged) && R.iterations[2] == 0 && iszero(R.X[:, 2])
        @test bits(ApxChol.solve(G, B).X) == bits(R.X)
        for k in axes(B, 2)
            k == 2 && continue
            @test relres(A, R.X[:, k], B[:, k]) ≈ R.residual[k] rtol = 1e-6
        end
        Z = ApxChol.aspreconditioner(G) \ B
        @test size(Z) == size(B) && all(isfinite, Z)
    end

    @testset "preconditioner: a fixed map on the GPU; an adopted host factor" begin
        A = grid_laplacian(30, 30; shift=0.05)
        b = compatible_rhs(size(A, 1)) .+ 0.3
        G = ApxCholSolver(A; seed=11, backend=:gpu)
        P = ApxChol.aspreconditioner(G)
        @test bits(P \ b) == bits(P \ b)
        x, st = Krylov.cg(A, b; M=P, ldiv=true, rtol=1e-10, atol=0.0)
        @test st.solved && relres(A, x, b) < 1e-8
        _, plain = Krylov.cg(A, b; rtol=1e-10, atol=0.0)
        @test st.niter < plain.niter
        F = ApxCholFactor(A; seed=11, num_threads=1)
        C = ApxCholSolver(A, F; num_threads=1)
        H = ApxCholSolver(A, F; backend=:gpu)
        @test H.backend == :gpu && ApxChol.factor(H).p == ApxChol.factor(C).p
        zc = ApxChol.aspreconditioner(C) \ b
        zh = ApxChol.aspreconditioner(H) \ b
        @test norm(zh - zc) / norm(zc) < 1e-5
    end

    @testset "GPU factors round-trip through factors, copies and archives" begin
        for shift in (0.0, 0.05)
            A = grid_laplacian(30, 30; shift)
            n = size(A, 1)
            B = hcat(compatible_rhs(n), compatible_rhs(n; salt=3) .+ shift, zeros(n))
            G = ApxCholSolver(A; backend=:gpu, seed=11)
            fG = ApxChol.factor(G)
            @test ApxChol.stats(G).factor_nnz == nnz(fG.G)
            M = ApxCholSolver(A, ApxCholFactor(G); backend=:gpu)
            @test M.backend == :gpu && ApxChol.factor(M) == fG
            # Adopting a device-built factor can move the right-hand-side scaling
            # reference from the operator's diagonal to the factor's
            # (apxchol docs/serialization.md), so solutions agree to the tolerance
            # rather than bit for bit. Copies share the factor and stay bitwise.
            XM, XG = ApxChol.solve(M, B), ApxChol.solve(G, B)
            @test all(XM.converged) && all(XG.converged)
            @test norm(XM.X - XG.X) <= 1e-6 * norm(XG.X)
            C = copy(G)
            @test C.backend == :gpu && bits(ApxChol.solve(C, B).X) == bits(ApxChol.solve(G, B).X)
            path = joinpath(mktempdir(), "gpu.apxchol")
            ApxChol.save(path, G)
            L = ApxChol.load(path; backend=:gpu)
            @test L.backend == :gpu && ApxChol.factor(L) == fG
            @test ApxChol.load(path).backend == :cpu          # AUTO adopts on the CPU
            @test bits(ApxChol.solve(L, B).X) == bits(XM.X)          # same adopted factor
            foreach(close, (G, M, C, L))
        end
    end

    @testset "factor storage and honest non-convergence" begin
        A = grid_laplacian(10, 10; shift=0.05)
        b = ones(size(A, 1))
        H = ApxCholSolver(A; backend=:gpu, factor_storage=Float16)
        @test ApxChol.stats(H).factor_storage == :float16 && ApxChol.solve(H, b).converged
        G = ApxCholSolver(A; backend=:gpu)
        r = ApxChol.solve(G, b; rtol=1e-30, maxiter=3)
        @test !r.converged && r.iterations == 3
        @test_throws NotConvergedError ldiv!(similar(b), G, b; rtol=1e-30, maxiter=3)
        for _ in 1:20
            close(ApxCholSolver(A; backend=:gpu))
        end
        GC.gc()
        @test ApxChol.solve(G, b).converged
    end
end
