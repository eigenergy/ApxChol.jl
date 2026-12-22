@testset "CxxWrap module and build checks" begin
    @test ApxChol.BACKENDS == (auto=0, cpu=1, gpu=2)
    @test ApxChol.STORAGES == (auto=0, float16=16, float32=32)
    @test ApxChol.SAMPLERS == (gks=0, trace_cycle=1)
    @test ApxChol.PARTITIONERS == (block_greedy=0, priority_greedy=1, baumann_kyng=2)
    @test map(ApxChol.storage_code, (:auto, :float16, :float32, Float16, Float32)) ==
          (0, 16, 32, 16, 32)

    # apxchol's own defaults, read from a default-constructed solve_options.
    d = ApxChol.default_options()
    @test d == (backend=:auto, num_threads=0, seed=42, factor_storage=:auto,
                drop_tolerance=1e-4, positive_offdiag_tolerance=0.25, verbose=false,
                experimental=(;), rtol=1e-8, maxiter=200)

    # apxchol's two error classes; CxxWrap's own errors pass through.
    e = ApxChol.native_error(ErrorException("[invalid_argument] apxchol: bad"))
    @test e isa ArgumentError && e.msg == "apxchol: bad"
    e = ApxChol.native_error(ErrorException("[runtime_error] device lost\nsecond line"))
    @test e isa ApxCholError && e.message == "device lost\nsecond line"
    other = ErrorException("C++ object of type Solver was deleted")
    @test ApxChol.native_error(other) === other
    @test sprint(showerror, ApxCholError("x")) == "ApxCholError: x"

    info = ApxChol.build_info()
    @test ApxChol.version() isa VersionNumber
    @test ApxChol.version() == VersionNumber(String(ApxChol.Native.version()))
    @test info["apxchol_source"] != "pin" || info["apxchol_revision"] == ApxChol.pin_revision()
    @test startswith(info["apxchol_revision"], String(ApxChol.Native.git_sha()))
    @test info["julia"] == "$(VERSION.major).$(VERSION.minor)"
    @test ApxChol.Native.index_bits() == (32, 32)
    @test ApxChol.check_build() === nothing
    @test ApxChol.device() in (:metal, :cuda, :none)
    @test ApxChol.backend_available(:cpu) === true && ApxChol.backend_available(:auto) === true
    @test ApxChol.backend_available(:gpu) isa Bool
    @test ApxChol.device() != :none || !ApxChol.backend_available(:gpu)
    @test !ApxChol.backend_available(:metal) && !ApxChol.backend_available(:cuda)
    if VERSION >= v"1.11"
        @test all(s -> Base.ispublic(ApxChol, s),
                  (:solve, :solve!, :apply!, :factor, :stats, :options, :save, :load,
                   :as_operator, :default_options, :version, :device))
        @test !Base.isexported(ApxChol, :solve) && !Base.isexported(ApxChol, :load)
    end
end
