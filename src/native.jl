# The CxxWrap module wrapper/ builds, checked against this Julia and the
# runtimes it was built with, and apxchol's two error classes.

const libapxchol_julia = normpath(joinpath(@__DIR__, "..", "deps", "usr", "lib",
                                           Sys.isapple() ? "libapxchol_julia.dylib" :
                                                           "libapxchol_julia.so"))
const build_info_path = normpath(joinpath(@__DIR__, "..", "deps", "usr", "build_info.txt"))

"""
    ApxChol.build_info() -> Dict{String,String}

How the native library was built: apxchol's source and revision, the device,
whether it was tuned for the build machine, the compiler, the Julia minor
version and the CxxWrap and OpenMP runtimes.
"""
function build_info()
    info = Dict{String,String}()
    isfile(build_info_path) || return info
    for line in eachline(build_info_path)
        key, value = split(line, '='; limit=2)
        info[key] = value
    end
    return info
end

pin_revision() =
    only(m.captures[1] for m in eachmatch(r"^revision=(\w+)"m,
                                          read(joinpath(@__DIR__, "..", "deps", "apxchol.pin"), String)))

same_file(a, b) = ispath(a) && ispath(b) && realpath(a) == realpath(b)

# The module links libjulia and libcxxwrap_julia, so it loads only into the
# Julia minor version and CxxWrap runtime it was built for. Checked before
# CxxWrap opens it, when precompiling and at load.
function check_build()
    rebuild = "run `import Pkg; Pkg.build(\"ApxChol\")`"
    isfile(libapxchol_julia) || error("ApxChol is not built; $rebuild")
    info = build_info()
    built_julia, julia = get(info, "julia", "unknown"), "$(VERSION.major).$(VERSION.minor)"
    built_julia == julia ||
        error("ApxChol was built for Julia $built_julia, not this Julia $julia. Each Julia " *
              "minor version needs its own build: $rebuild")
    for (key, provided) in ("libcxxwrap_julia" => CxxWrap.prefix_path(),
                            "libomp" => LLVMOpenMP_jll.libomp_path)
        built = get(info, key, "unknown")
        same_file(built, provided) ||
            error("ApxChol was built against $key $built, but this environment provides " *
                  "$provided: $rebuild")
    end
    if get(info, "apxchol_source", "") == "pin" && get(info, "apxchol_revision", "") != pin_revision()
        error("ApxChol was built from apxchol $(info["apxchol_revision"]), but deps/apxchol.pin " *
              "names $(pin_revision()): $rebuild")
    end
    return nothing
end

function load_openmp()
    # While few threads exist, libomp identifies the calling thread by its stack
    # address. Julia tasks run on their own stacks, so concurrent solves on Julia
    # threads could share one OpenMP thread identity and crash. Keyed
    # thread-local lookup (mode 2) does not depend on the stack, and it must be
    # chosen before libomp's first OpenMP call. A caller's setting wins.
    haskey(ENV, "KMP_GTID_MODE") || (ENV["KMP_GTID_MODE"] = "2")
    # The library's OpenMP runtime goes in first: two OpenMP runtimes in one
    # process can crash once a parallel region starts.
    path = LLVMOpenMP_jll.libomp_path
    path === nothing && error("LLVMOpenMP_jll has no libomp for this platform")
    Libdl.dlopen(path, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
    return nothing
end

# The functions and types of wrapper/apxchol_jl.cpp and wrapper/detail.cpp. Every
# call takes raw pointers to arrays its caller has checked and roots. Long calls
# let other Julia threads collect garbage meanwhile.
module Native

using Libdl
using CxxWrap
import ..ApxChol

ApxChol.check_build()
# Resolve CxxWrap template caches from the already-loaded runtime. Deep binding
# makes a Clang-built ELF module prefer its own, uninitialized weak definitions.
@wrapmodule(() -> ApxChol.libapxchol_julia, :define_julia_module, Libdl.RTLD_LAZY)

function __init__()
    ApxChol.check_build()
    ApxChol.load_openmp()
    @initcxx
end

end

const SolverPtr = CxxPtr{Native.Solver}
const FactorPtr = CxxPtr{Native.Factorization}
const NO_FACTOR = CxxWrap.ConstCxxPtr{Native.Factorization}(C_NULL)
isnull(p::CxxPtr) = p.cpp_object == C_NULL

"""
    ApxCholError(message)

An execution failure reported by apxchol, such as an unavailable GPU, a
device running out of memory, or a solution outside the finite range. Invalid
input, options and unsupported requests throw `ArgumentError` instead. The
message is apxchol's own.
"""
struct ApxCholError <: Exception
    message::String
end
Base.showerror(io::IO, e::ApxCholError) = print(io, "ApxCholError: ", e.message)

# wrapper/guarded.h rethrows every C++ exception as "[invalid_argument] message"
# or "[runtime_error] message", which CxxWrap raises as an ErrorException.
# Anything else is CxxWrap's own.
function native_error(e::ErrorException)
    m = match(r"^\[(invalid_argument|runtime_error)\] "s, e.msg)
    m === nothing && return e
    message = e.msg[ncodeunits(m.match)+1:end]
    return m.captures[1] == "invalid_argument" ? ArgumentError(message) : ApxCholError(message)
end

"""
    @native Native.f(args...)

A call into the module, with apxchol's errors as `ArgumentError` or
[`ApxCholError`](@ref).
"""
macro native(call)
    return quote
        try
            $(esc(call))
        catch e
            e isa ErrorException ? throw(native_error(e)) : rethrow()
        end
    end
end
