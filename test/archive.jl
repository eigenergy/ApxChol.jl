@testset "Archives and copies" begin
    @testset "save and load reinstall the factor exactly" begin
        for shift in (0.0, 0.04)
            A = grid_laplacian(21, 19; shift)
            n = size(A, 1)
            S = ApxCholSolver(A; num_threads=1, seed=5)
            path = joinpath(mktempdir(), "solver.apxchol")
            @test ApxChol.save(path, S) == path && isfile(path) && !isfile(path * ".tmp")
            L = ApxChol.load(path; num_threads=1)
            @test L.backend == :cpu && size(L) == (n, n)
            @test ApxChol.factor(L) == ApxChol.factor(S)
            sL, sS = ApxChol.stats(L), ApxChol.stats(S)
            @test (sL.operator_nnz, sL.factor_nnz, sL.sddm, sL.factor_storage) ==
                  (sS.operator_nnz, sS.factor_nnz, sS.sddm, sS.factor_storage)
            @test sL.setup_seconds > 0
            B = hcat(compatible_rhs(n), compatible_rhs(n; salt=3) .+ shift)
            @test bits(ApxChol.solve(L, B[:, 1]).x) == bits(ApxChol.solve(S, B[:, 1]).x)
            @test bits(ApxChol.solve(L, B).X) == bits(ApxChol.solve(S, B).X)
            ApxChol.save(path, L)                          # replaces the file atomically
            @test ApxChol.factor(ApxChol.load(path)) == ApxChol.factor(S)
            foreach(close, (S, L))
        end
    end

    @testset "archive errors" begin
        dir = mktempdir()
        @test caught(() -> ApxChol.load(joinpath(dir, "missing.apxchol"))) isa
              Union{ArgumentError,ApxCholError}
        bad = joinpath(dir, "bad.apxchol")
        write(bad, "not an archive")
        @test caught(() -> ApxChol.load(bad)) isa Union{ArgumentError,ApxCholError}
        @test_throws MethodError ApxChol.load(bad; seed=1)        # comes from the file
        S = ApxCholSolver(grid_laplacian(4, 4))
        close(S)
        @test caught(() -> ApxChol.save(joinpath(dir, "x"), S)) isa InvalidStateException
    end

    @testset "copies share the factor and solve independently" begin
        A = grid_laplacian(30, 28; shift=0.01)
        n = size(A, 1)
        S = ApxCholSolver(A; num_threads=1)
        C = copy(S)
        @test C !== S && C.ptr != S.ptr && C.backend == S.backend
        @test ApxChol.options(C) == ApxChol.options(S)
        @test ApxChol.stats(C).setup_seconds == ApxChol.stats(S).setup_seconds
        b = compatible_rhs(n) .+ 0.2
        reference = ApxChol.solve(S, b).x
        close(S)                                           # a copy outlives the original
        @test bits(ApxChol.solve(C, b).x) == bits(reference)
        copies = [copy(C) for _ in 1:4]
        solved = fetch.(map(enumerate(copies)) do (t, D)
            Threads.@spawn [bits(ApxChol.solve(D, b).x) for _ in 1:5]
        end)
        @test all(s -> all(==(bits(reference)), s), solved)
        foreach(close, copies)
    end
end
