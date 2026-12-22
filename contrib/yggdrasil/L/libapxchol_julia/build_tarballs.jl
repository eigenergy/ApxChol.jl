# Note that this script can accept some limited command-line arguments, run
# `julia build_tarballs.jl --help` to see a usage message.
using BinaryBuilder, Pkg

# needed for libjulia_platforms and julia_versions
include("../../L/libjulia/common.jl")
const YGGDRASIL_DIR = "../.."
include(joinpath(YGGDRASIL_DIR, "platforms", "macos_sdks.jl"))

# The CxxWrap module of ApxChol.jl (its wrapper/ directory) over apxchol's
# public C++ API, built per Julia version against libcxxwrap_julia.
name = "libapxchol_julia"
version = v"0.5.0"

sources = [
    # The ApxChol.jl release commit. jll.yml substitutes the commit it tests.
    GitSource("https://github.com/eigenergy/ApxChol.jl.git",
              "0000000000000000000000000000000000000000"),
]

script = raw"""
cd ${WORKSPACE}/srcdir/ApxChol.jl
apk del cmake

OPENMP_ARGS=()
if [[ "${target}" == *-apple-darwin* ]]; then
    OPENMP_ARGS=(-DOpenMP_CXX_FLAGS="-Xclang -fopenmp" -DOpenMP_CXX_LIB_NAMES=omp
                 -DOpenMP_omp_LIBRARY=${libdir}/libomp.dylib
                 -DOpenMP_CXX_INCLUDE_DIR=${includedir})
fi

cmake -S wrapper -B build \
    -DCMAKE_INSTALL_PREFIX=${prefix} \
    -DCMAKE_FIND_ROOT_PATH=${prefix} \
    -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TARGET_TOOLCHAIN} \
    -DCMAKE_BUILD_TYPE=Release \
    -DJulia_PREFIX=${prefix} \
    "${OPENMP_ARGS[@]}"
cmake --build build --parallel ${nproc}
cmake --install build
install_license LICENSE
"""

sources, script = require_macos_sdk("15.0", sources, script; deployment_target="15.0")

supported_julia_versions = filter(>=(v"1.10"), julia_versions)
platforms = vcat(libjulia_platforms.(supported_julia_versions)...)
filter!(p -> (Sys.islinux(p) && libc(p) == "glibc" && arch(p) in ("x86_64", "aarch64")) ||
             (Sys.isapple(p) && arch(p) == "aarch64"), platforms)
platforms = filter(p -> cxxstring_abi(p) != "cxx03", expand_cxxstring_abis(platforms))

products = [
    LibraryProduct("libapxchol_julia", :libapxchol_julia),
]

dependencies = [
    BuildDependency("libjulia_jll"),
    Dependency("libcxxwrap_julia_jll"; compat="0.14.14"),
    # apxchol has no stable C++ ABI: pin the exact build.
    Dependency("apxchol_jll"; compat="=0.3.0"),
    Dependency(PackageSpec(name="CompilerSupportLibraries_jll",
                           uuid="e66e0078-7015-5450-92f7-15fbd957f2ae");
               platforms=filter(!Sys.isapple, platforms)),
    Dependency(PackageSpec(name="LLVMOpenMP_jll", uuid="1d63c593-3942-5779-bab2-d838dc0a180e");
               platforms=filter(Sys.isapple, platforms)),
    HostBuildDependency("CMake_jll"),
]

build_tarballs(ARGS, name, version, sources, script, platforms, products, dependencies;
               julia_compat=libjulia_julia_compat(supported_julia_versions),
               preferred_gcc_version=v"14", preferred_llvm_version=v"17")
