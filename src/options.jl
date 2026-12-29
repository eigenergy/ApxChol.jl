# Setup options: apxchol::solve_options, built from keywords. Every unset
# keyword keeps apxchol's own default (a default-constructed solve_options),
# and apxchol validates every value at setup.

const BACKENDS = (auto=0, cpu=1, gpu=2)
const STORAGES = (auto=0, float16=16, float32=32)
const PARTITIONERS = (block_greedy=0, priority_greedy=1, baumann_kyng=2)
const SAMPLERS = (gks=0, trace_cycle=1)
const CPU_SCHEDULES = (auto=0, levels=1)

function code(table::NamedTuple, value, what)
    value isa Symbol && haskey(table, value) && return Int32(table[value])
    throw(ArgumentError("$what must be one of :$(join(keys(table), ", :")), got $(repr(value))"))
end
function symbol(table::NamedTuple, c::Integer)
    i = findfirst(==(c), values(table))
    i === nothing && throw(ArgumentError("apxchol returned the unknown code $c"))
    return keys(table)[i]
end

backend_code(b) = b === :metal ?
    throw(ArgumentError("backend :metal is now :gpu, apxchol's name for the GPU route " *
                        "(Metal in this build when ApxChol.device() == :metal)")) :
    code(BACKENDS, b, "backend")

storage_code(s::Symbol) = code(STORAGES, s, "factor_storage")
storage_code(::Type{Float16}) = Int32(16)
storage_code(::Type{Float32}) = Int32(32)
storage_code(s) = throw(ArgumentError("factor_storage must be :auto, :float16, :float32, " *
                                      "Float16 or Float32, got $(repr(s))"))

function checked(::Type{T}, value, what) where {T<:Integer}
    value isa Integer && typemin(T) <= value <= typemax(T) && return T(value)
    throw(ArgumentError("$what must be an integer in [$(typemin(T)), $(typemax(T))], got $(repr(value))"))
end
checked(::Type{Float64}, value, what) = value isa Real ? Float64(value) :
    throw(ArgumentError("$what must be a real number, got $(repr(value))"))
checked(::Type{Bool}, value, what) = value isa Bool ? value :
    throw(ArgumentError("$what must be true or false, got $(repr(value))"))

# The research controls of apxchol's factor_options::experimental, outside its
# 1.x compatibility promise: each key, its setter and how its value is read.
const EXPERIMENTAL = (
    partitioner=(Native.set_partitioner!, v -> code(PARTITIONERS, v, "partitioner")),
    sampler=(Native.set_sampler!, v -> code(SAMPLERS, v, "sampler")),
    cpu_schedule=(Native.set_cpu_schedule!, v -> code(CPU_SCHEDULES, v, "cpu_schedule")),
    degree_quantile=(Native.set_degree_quantile!, v -> checked(Float64, v, "degree_quantile")),
    degree_multiplier=(Native.set_degree_multiplier!, v -> checked(Float64, v, "degree_multiplier")),
    min_is_fraction=(Native.set_min_is_fraction!, v -> checked(Float64, v, "min_is_fraction")),
    omp_threshold=(Native.set_omp_threshold!, v -> checked(UInt64, v, "omp_threshold")),
    parallel_residual_threshold=(Native.set_parallel_residual_threshold!,
                                 v -> checked(UInt64, v, "parallel_residual_threshold")),
    exact_core_max_h=(Native.set_exact_core_max_h!, v -> checked(UInt64, v, "exact_core_max_h")),
    double_cycle_min_h=(Native.set_double_cycle_min_h!, v -> checked(UInt64, v, "double_cycle_min_h")),
)

"""
    Options

apxchol's `solve_options` for one setup (a CxxWrap object), and the keywords
it was made from.
"""
struct Options
    native::Native.SolveOptions
    experimental::NamedTuple
end

function make_options(; backend::Symbol=:auto, num_threads::Integer=0, seed=nothing,
                      factor_storage=:auto, drop_tolerance=nothing,
                      positive_offdiag_tolerance=nothing, verbose=nothing,
                      experimental::NamedTuple=(;))
    o = Native.SolveOptions()
    @native Native.set_backend!(o, backend_code(backend))
    Native.set_num_threads!(o, checked(Int32, num_threads, "num_threads"))
    seed === nothing || Native.set_seed!(o, checked(UInt32, seed, "seed"))
    @native Native.set_factor_storage!(o, storage_code(factor_storage))
    drop_tolerance === nothing ||
        Native.set_drop_tolerance!(o, checked(Float64, drop_tolerance, "drop_tolerance"))
    positive_offdiag_tolerance === nothing ||
        Native.set_positive_offdiag_tolerance!(
            o, checked(Float64, positive_offdiag_tolerance, "positive_offdiag_tolerance"))
    verbose === nothing || Native.set_verbose!(o, checked(Bool, verbose, "verbose"))
    for (key, value) in pairs(experimental)
        haskey(EXPERIMENTAL, key) ||
            throw(ArgumentError("unknown experimental option :$key; valid keys: " *
                                join(keys(EXPERIMENTAL), ", ")))
        set!, read = EXPERIMENTAL[key]
        @native set!(o, read(value))
    end
    return Options(o, experimental)
end

"""
    ApxChol.default_options() -> NamedTuple

apxchol's setup defaults, read from its C++ `solve_options`, and the solve
defaults `rtol` and `maxiter`. Unset keywords of [`ApxCholSolver`](@ref) take
these values.
"""
default_options() = (report(make_options())..., rtol=Native.default_tol(),
                     maxiter=Int(Native.default_max_iter()))

# The stable options as apxchol holds them, and the experimental keywords given.
function report(o::Options)
    backend, threads, seed, storage, drop, positive, verbose = Native.stable_options(o.native)
    return (backend=symbol(BACKENDS, backend), num_threads=Int(threads), seed=Int(seed),
            factor_storage=symbol(STORAGES, storage), drop_tolerance=drop,
            positive_offdiag_tolerance=positive, verbose=Bool(verbose), experimental=o.experimental)
end
