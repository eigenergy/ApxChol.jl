@testset "Boundary contracts" begin
    @testset "malformed CSC never reaches native memory unchecked" begin
        # Lengths are checked in Julia; index values, order and duplicates by apxchol.
        for T in (Float64, Float32), mutate in (
                A -> pop!(A.colptr), A -> push!(A.colptr, A.colptr[end]),
                A -> (A.colptr[1] = 0), A -> (A.colptr[2] = 0),
                A -> (A.colptr[end] += 1), A -> empty!(A.rowval),
                A -> empty!(A.nzval), A -> (A.rowval[1] = 0),
                A -> (A.rowval[1] = 3), A -> (A.colptr[end] = typemax(Int64)),
                A -> (A.rowval[1:2] .= A.rowval[2:-1:1]),         # unsorted column
                A -> (A.rowval[2] = A.rowval[1]))                 # duplicate row
            A = SparseMatrixCSC{T,Int64}(sparse([3.0 -1.0; -1.0 2.0]))
            mutate(A)
            @test caught(() -> ApxCholSolver(A)) isa ArgumentError
            @test caught(() -> ApxCholFactor(A)) isa ArgumentError
        end
        # Spare capacity past colptr[end] is ignored.
        A = sparse([3.0 -1.0; -1.0 2.0])
        append!(A.rowval, [1, 1]); append!(A.nzval, [NaN, NaN])
        @test ApxChol.solve(ApxCholSolver(A), [1.0, 4.0]).x ≈ [3.0 -1.0; -1.0 2.0] \ [1.0, 4.0] rtol = 1e-7
    end

    @testset "right-hand sides at any scale; honest residuals" begin
        A = sparse([3.0 -1.0; -1.0 2.0])
        S = ApxCholSolver(A; num_threads=1)
        b = [1.0, 4.0]
        for scale in (1e-300, 1e-200, 1.0, 1e200, 1e300)
            r = ApxChol.solve(S, scale .* b)
            @test r.converged
            @test r.x ≈ scale .* (A \ b) rtol = 1e-8
            @test ApxChol.solve(S, scale .* b; maxiter=0).residual == 1.0
        end
        # Subnormal entries: the returned x is subnormal too, and its residual says so.
        r = ApxChol.solve(S, 1e-320 .* b)
        @test norm(r.x) > 0 && r.converged == (r.residual < 1e-8)
        @test ApxChol.solve(S, zeros(2)).residual == 0.0
        x = copy(b)
        r = ApxChol.solve!(x, S, x; x0=x)
        @test r.residual ≈ norm(b - A * x) / norm(b) atol = 1e-15
        B = hcat(1e-200 .* b, b, zeros(2), 1e200 .* b); X = copy(B)
        R = ApxChol.solve!(X, S, X; maxiter=0)
        @test R.residual == [1.0, 1.0, 0.0, 1.0] && R.converged == [false, false, true, false]
        @test all(ApxChol.solve(S, B).converged)
        @test_throws ArgumentError ApxChol.solve(S, [NaN, 0.0])
        @test_throws ArgumentError ApxChol.solve(S, [NaN 0.0; 1.0 2.0])
        @test_throws ArgumentError ApxChol.apply!(zeros(2), S, [Inf, 0.0])
        # A huge initial guess on a normal b is solved with a finite checked
        # residual; a pair that cannot share one scale is rejected.
        r = ApxChol.solve(S, b; x0=fill(0x1p300, 2))
        @test all(isfinite, r.x) && isfinite(r.residual)
        @test r.converged == (r.residual < 1e-8)
        @test r.residual ≈ norm(b - A * r.x) / norm(b) rtol = 1e-12
        @test caught(() -> ApxChol.solve(S, 1e-200 .* b; x0=1e200 .* b)) isa
              Union{ArgumentError,ApxCholError}
        close(S)
    end

    @testset "unrepresentable solutions are errors" begin
        for d in (1e-30, 1e30)
            A = sparse(d * I, 4, 4)
            S = ApxCholSolver(A; backend=:cpu, num_threads=1)
            b = fill(d < 1 ? 1e300 : 1e-300, 4)             # x = b / d is not finite or is zero
            e = caught(() -> ApxChol.solve(S, b))
            @test e isa Union{ArgumentError,ApxCholError} && !isempty(sprint(showerror, e))
            @test caught(() -> S \ b) isa Union{ArgumentError,ApxCholError}
            @test ApxChol.solve(S, fill(d, 4)).x ≈ ones(4) rtol = 1e-8
            close(S)
        end
    end
end
