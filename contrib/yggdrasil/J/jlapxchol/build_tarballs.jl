# Note that this script can accept some limited command-line arguments, run
# `julia build_tarballs.jl --help` to see a usage message.
using BinaryBuilder, Pkg

# needed for libjulia_platforms, julia_versions and require_macos_sdk
include("../../L/libjulia/common.jl")

# The CxxWrap module of ApxChol.jl (its wrapper/ directory) and the C++ library
# it binds: apxchol, parallel approximate-Cholesky PCG for Laplacian and SDDM
# systems, by Oleksandr Kulkov, Yves Baumann and Rasmus Kyng (ETH Zürich).
# apxchol has no stable C++ binary ABI and ApxChol.jl is its only Julia
# consumer, so both are built here together, as OpenSpiel's recipe does with
# its CxxWrap module.
name = "jlapxchol"
version = v"0.5.0"

sources = [
    # apxchol 0.3.0 (DRAFT: becomes the v1.0.0 tag's commit). jll.yml
    # substitutes the revision in deps/apxchol.pin.
    GitSource("https://github.com/AlgOptGroup/apxchol.git",
              "e498de62e6b80d82e2f6e22c1ea78e33149c41d7"),
    # The ApxChol.jl release commit. jll.yml substitutes the commit it tests.
    GitSource("https://github.com/eigenergy/ApxChol.jl.git",
              "0000000000000000000000000000000000000000"),
]

script = raw"""
# apxchol needs CMake 3.20 or later: use the JLL's.
apk del cmake

OPENMP_ARGS=()
DEVICE=CPU
if [[ "${target}" == *-apple-darwin* ]]; then
    # LLVMOpenMP_jll's libomp, as apxchol's macOS SDK uses. Metal on Apple
    # silicon: apxchol compiles its shaders at runtime, so no metallib here.
    OPENMP_ARGS=(-DOpenMP_CXX_FLAGS="-Xclang -fopenmp" -DOpenMP_CXX_LIB_NAMES=omp
                 -DOpenMP_omp_LIBRARY=${libdir}/libomp.dylib
                 -DOpenMP_CXX_INCLUDE_DIR=${includedir})
    [[ "${target}" == aarch64-* ]] && DEVICE=METAL
fi

# apxchol's shared C++ core (cmake/core): portable code, default 32-bit
# indices. It installs its license to share/licenses/apxchol.
cd ${WORKSPACE}/srcdir/apxchol
# BinaryBuilder's compiler wrappers refuse -march. apxchol's portable x86_64
# baseline is -march=x86-64-v2: pass the same features one by one.
if [[ "${target}" == x86_64-* ]]; then
    sed -i 's/set(_APXCHOL_ARCH_FLAG "-march=x86-64-v2")/set(_APXCHOL_ARCH_FLAG "-mcx16;-msahf;-mpopcnt;-msse3;-msse4.1;-msse4.2;-mssse3")/' \
        cmake/apxchol_arch.cmake
    grep -q 'mssse3' cmake/apxchol_arch.cmake
fi
cmake -S cmake/core -B build \
    -DCMAKE_INSTALL_PREFIX=${prefix} \
    -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TARGET_TOOLCHAIN} \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DAPXCHOL_NATIVE_ARCH=OFF \
    -DAPXCHOL_DEVICE=${DEVICE} \
    "${OPENMP_ARGS[@]}"
cmake --build build --parallel ${nproc}
cmake --install build

# The CxxWrap module, built against that core and this platform's Julia.
cd ${WORKSPACE}/srcdir/ApxChol.jl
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

# apxchol's macOS archives target macOS 15.0. It uses std::atomic_ref, which
# needs the libc++ headers of the macOS 26 SDK.
sources, script = require_macos_sdk("26.0", sources, script; deployment_target="15.0")

# Linux x86_64/aarch64 (glibc) and Apple silicon first. apxchol is C++23 and
# builds with GCC 14, as its own CI and SDK archives do, so only the cxx11
# string ABI applies. The library then needs GCC 14's libstdc++
# (CXXABI_1.3.15), which Julia bundles from 1.12.
supported_julia_versions = filter(>=(v"1.12"), julia_versions)
platforms = vcat(libjulia_platforms.(supported_julia_versions)...)
filter!(p -> (Sys.islinux(p) && libc(p) == "glibc" && arch(p) in ("x86_64", "aarch64")) ||
             (Sys.isapple(p) && arch(p) == "aarch64"), platforms)
platforms = filter(p -> cxxstring_abi(p) != "cxx03", expand_cxxstring_abis(platforms))

products = [
    LibraryProduct("libapxchol_core", :libapxchol_core),
    LibraryProduct("libjlapxchol", :libjlapxchol),
]

dependencies = [
    BuildDependency("libjulia_jll"),
    Dependency("libcxxwrap_julia_jll"; compat="0.14.14"),
    # libgomp on Linux, as apxchol's Linux SDK (GCC 14) uses.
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
