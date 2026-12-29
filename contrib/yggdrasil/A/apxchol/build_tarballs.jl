# Note that this script can accept some limited command-line arguments, run
# `julia build_tarballs.jl --help` to see a usage message.
using BinaryBuilder, Pkg

const YGGDRASIL_DIR = "../.."
include(joinpath(YGGDRASIL_DIR, "platforms", "macos_sdks.jl"))

# apxchol: parallel approximate-Cholesky PCG for Laplacian and SDDM systems,
# by Oleksandr Kulkov, Yves Baumann and Rasmus Kyng (ETH Zürich).
# The shared C++ core (cmake/core), portable code, default 32-bit indices.
# It has a C++ API only, so consumers (jlapxchol_jll) pin the exact
# version.
name = "apxchol"
version = v"0.3.0"    # DRAFT: becomes v"1.0.0" with the v1.0.0 tag's commit

sources = [
    # jll.yml substitutes the revision in deps/apxchol.pin.
    GitSource("https://github.com/AlgOptGroup/apxchol.git",
              "e498de62e6b80d82e2f6e22c1ea78e33149c41d7"),
]

script = raw"""
cd ${WORKSPACE}/srcdir/apxchol
# apxchol needs CMake 3.20 or later: use the JLL's.
apk del cmake

# BinaryBuilder's compiler wrappers refuse -march. apxchol's portable x86_64
# baseline is -march=x86-64-v2: pass the same features one by one.
if [[ "${target}" == x86_64-* ]]; then
    sed -i 's/set(_APXCHOL_ARCH_FLAG "-march=x86-64-v2")/set(_APXCHOL_ARCH_FLAG "-mcx16;-msahf;-mpopcnt;-msse3;-msse4.1;-msse4.2;-mssse3")/' \
        cmake/apxchol_arch.cmake
    grep -q 'mssse3' cmake/apxchol_arch.cmake
fi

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
install_license LICENSE
"""

# apxchol's macOS archives target macOS 15.0. It uses std::atomic_ref, which
# needs the libc++ headers of the macOS 26 SDK.
sources, script = require_macos_sdk("26.0", sources, script; deployment_target="15.0")

# Linux x86_64/aarch64 (glibc) and Apple silicon first. apxchol needs C++23
# (GCC 14), so only the cxx11 string ABI applies.
platforms = [
    Platform("x86_64", "linux"; libc="glibc"),
    Platform("aarch64", "linux"; libc="glibc"),
    Platform("aarch64", "macos"),
]
platforms = filter(p -> cxxstring_abi(p) != "cxx03", expand_cxxstring_abis(platforms))

products = [
    LibraryProduct("libapxchol_core", :libapxchol_core),
]

dependencies = [
    # libgomp on Linux, as apxchol's Linux SDK (GCC 14) uses.
    Dependency(PackageSpec(name="CompilerSupportLibraries_jll",
                           uuid="e66e0078-7015-5450-92f7-15fbd957f2ae");
               platforms=filter(!Sys.isapple, platforms)),
    Dependency(PackageSpec(name="LLVMOpenMP_jll", uuid="1d63c593-3942-5779-bab2-d838dc0a180e");
               platforms=filter(Sys.isapple, platforms)),
    HostBuildDependency("CMake_jll"),
]

# apxchol is C++23 and builds with GCC 14, as its own CI and SDK archives do.
# The library then needs GCC 14's libstdc++ (CXXABI_1.3.15), which Julia
# bundles from 1.12.
build_tarballs(ARGS, name, version, sources, script, platforms, products, dependencies;
               julia_compat="1.12", preferred_gcc_version=v"14", preferred_llvm_version=v"17")
