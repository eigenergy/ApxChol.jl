function fnv1a(v::AbstractArray)
    h = 0xcbf29ce484222325
    for byte in reinterpret(UInt8, vec(v))
        h = (h ⊻ byte) * 0x00000100000001b3
    end
    return h
end
hex(x::Unsigned) = string(x; base=16, pad=16)

# test/digest/digest.cpp against the installed core in deps/usr, with the
# compiler and OpenMP runtime the module was built with.
function build_digest(dir)
    cmake = Sys.which("cmake")
    info = ApxChol.build_info()
    cmake === nothing && return nothing
    omp = Sys.isapple() ? "-Xclang -fopenmp" : "-fopenmp"
    build = joinpath(dir, "build")
    run(pipeline(`$cmake -S $(joinpath(@__DIR__, "digest")) -B $build -DCMAKE_BUILD_TYPE=Release
                  -DCMAKE_CXX_COMPILER=$(info["compiler"])
                  -DCMAKE_PREFIX_PATH=$(dirname(dirname(ApxChol.libapxchol_julia)))
                  -DOpenMP_CXX_FLAGS=$omp -DOpenMP_CXX_LIB_NAMES=omp
                  -DOpenMP_omp_LIBRARY=$(LLVMOpenMP_jll.libomp_path)
                  -DOpenMP_CXX_INCLUDE_DIR=$(joinpath(LLVMOpenMP_jll.artifact_dir, "include"))`;
                 stdout=devnull))
    run(pipeline(`$cmake --build $build`; stdout=devnull))
    return joinpath(build, "digest")
end

@testset "Julia and apxchol's own C++ agree byte for byte" begin
    dir = mktempdir()
    exe = build_digest(dir)
    if exe === nothing
        @warn "No CMake, so the C++ comparison did not run"
        @test_broken false
    else
        for shift in (0.0, 0.03)
            A = grid_laplacian(23, 17; shift)
            n, k = size(A, 1), 11
            B = reduce(hcat, (compatible_rhs(n; salt=j) .+ shift for j in 1:k))
            input = joinpath(dir, "system.bin")
            open(io -> write(io, Int64[n, nnz(A), k], A.colptr, A.rowval, A.nzval, B), input, "w")
            S = ApxCholSolver(A; backend=:cpu, num_threads=1, seed=7, factor_storage=Float32)
            f = ApxChol.factor(S)
            r = ApxChol.solve(S, B[:, 1])
            R = ApxChol.solve(S, B)
            Z = ApxChol.aspreconditioner(S) \ B
            path = joinpath(dir, "julia.apxchol")
            ApxChol.save(path, S)
            loaded = ApxChol.solve(ApxChol.load(path; backend=:cpu, num_threads=1), B[:, 1]).x
            copied = ApxChol.solve(copy(S), B[:, 1]).x
            once = ApxChol.solve(A, B[:, 1]; backend=:cpu, num_threads=1, seed=7,
                                 factor_storage=Float32)
            @info "One-shot solve: $(once.iterations) iterations, the solver's $(r.iterations)" shift
            julia = join(["colptr $(hex(fnv1a(f.G.colptr)))", "rowval $(hex(fnv1a(f.G.rowval)))",
                          "nzval $(hex(fnv1a(f.G.nzval)))", "perm $(hex(fnv1a(invperm(f.p))))",
                          "x $(hex(fnv1a(r.x)))", "iterations $(r.iterations)",
                          "residual $(hex(reinterpret(UInt64, r.residual)))",
                          "batch_X $(hex(fnv1a(R.X)))",
                          "batch_iterations $(hex(fnv1a(Vector{Int64}(R.iterations))))",
                          "batch_residual $(hex(fnv1a(R.residual)))",
                          "apply_Z $(hex(fnv1a(Z)))", "loaded_x $(hex(fnv1a(loaded)))",
                          "copy_x $(hex(fnv1a(copied)))", "once_x $(hex(fnv1a(once.x)))",
                          "once_iterations $(once.iterations)",
                          "once_residual $(hex(reinterpret(UInt64, once.residual)))"], "\n")
            # The shared core records libomp by name only. Julia preloads the
            # JLL's copy, and the C++ program finds it on its library path.
            cmd = `$exe $input $(joinpath(dir, "cpp.apxchol"))`
            Sys.islinux() && (cmd = addenv(cmd, "LD_LIBRARY_PATH" =>
                join(filter(!isempty, [dirname(LLVMOpenMP_jll.libomp_path),
                                       get(ENV, "LD_LIBRARY_PATH", "")]), ':')))
            cpp = readchomp(cmd)
            @test length(split(julia, '\n')) == length(split(cpp, '\n'))
            for (j, c) in zip(split(julia, '\n'), split(cpp, '\n'))
                @test j == c
            end
            # The two archives hold the same solver.
            @test read(path) == read(joinpath(dir, "cpp.apxchol"))
            close(S)
        end
    end
end
