// Reads the system test/digest.jl writes, solves it with apxchol::solver (the
// installed C++ core, without ApxChol.jl's module) and the options the Julia
// test uses, and prints FNV-1a digests of the installed factor (structure and
// values), of a single solve, a native batched solve, a matrix preconditioner
// application, a solve after save and load, a solve on a solver copy and
// apxchol's one-shot solve, so the Julia binding can be compared with
// apxchol's own C++ byte for byte.
#include <apxchol/solver/solve.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <vector>

namespace {

std::uint64_t fnv1a(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

template <class T>
std::vector<T> read(std::ifstream& in, std::int64_t count) {
    std::vector<T> v(static_cast<std::size_t>(count));
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    return v;
}

template <class T>
void print_digest(const char* name, const std::vector<T>& v) {
    std::printf("%s %016llx\n", name,
                static_cast<unsigned long long>(fnv1a(v.data(), v.size() * sizeof(T))));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::ifstream in(argv[1], std::ios::binary);
    const auto header = read<std::int64_t>(in, 3);
    const std::int64_t n = header[0], nnz = header[1], k = header[2];
    auto colptr = read<std::int64_t>(in, n + 1);
    auto rowval = read<std::int64_t>(in, nnz);
    const auto nzval = read<double>(in, nnz);
    const auto B = read<double>(in, n * k);
    if (!in) return 2;
    for (auto& p : colptr) --p;   // Julia's 1-based CSC
    for (auto& i : rowval) --i;

    apxchol::solve_options so;
    so.backend = apxchol::solve_backend::cpu;
    so.num_threads = 1;
    so.factor_opts.seed = 7;
    so.factor_opts.factor_storage = apxchol::factor_storage_type::fp32;
    apxchol::solver s(apxchol::csc_view64{n, colptr, rowval, nzval}, so);

    // The installed factor as ApxChol.factor exports it: 1-based, G = L S.
    const apxchol::factorization F = s.factor();
    std::vector<std::int64_t> gcolptr, growval, perm;
    std::vector<double> gnzval;
    const auto outer = F.L.col_ptrs();
    const auto inner = F.L.row_indices();
    const auto vals = F.L.values();
    for (auto p : outer) gcolptr.push_back(static_cast<std::int64_t>(p) + 1);
    for (std::size_t j = 0; j + 1 < outer.size(); ++j)
        for (auto p = outer[j]; p < outer[j + 1]; ++p) {
            growval.push_back(static_cast<std::int64_t>(inner[p]) + 1);
            gnzval.push_back(static_cast<double>(vals[p]) *
                             (F.scale.empty() ? 1.0 : static_cast<double>(F.scale[j])));
        }
    for (auto v : F.perm) perm.push_back(static_cast<std::int64_t>(v) + 1);
    print_digest("colptr", gcolptr);
    print_digest("rowval", growval);
    print_digest("nzval", gnzval);
    print_digest("perm", perm);

    const std::span<const double> b(B.data(), static_cast<std::size_t>(n));
    const apxchol::solve_result r = s.solve(b);
    std::uint64_t residual;
    std::memcpy(&residual, &r.residual, sizeof residual);
    print_digest("x", r.x);
    std::printf("iterations %lld\nresidual %016llx\n", static_cast<long long>(r.iterations),
                static_cast<unsigned long long>(residual));

    std::vector<double> X(static_cast<std::size_t>(n * k)), Z(X.size());
    const apxchol::batch_solve_result R =
        s.solve(apxchol::const_matrix_view{B.data(), n, k, n}, apxchol::matrix_view{X.data(), n, k, n});
    std::vector<std::int64_t> iterations;
    std::vector<double> residuals;
    for (const auto& c : R.columns) {
        iterations.push_back(c.iterations);
        residuals.push_back(c.residual);
    }
    print_digest("batch_X", X);
    print_digest("batch_iterations", iterations);
    print_digest("batch_residual", residuals);

    s.apply(apxchol::const_matrix_view{B.data(), n, k, n}, apxchol::matrix_view{Z.data(), n, k, n});
    print_digest("apply_Z", Z);

    s.save(argv[2]);
    apxchol::solve_options lo;
    lo.backend = apxchol::solve_backend::cpu;
    lo.num_threads = 1;
    apxchol::solver loaded = apxchol::solver::load(argv[2], lo);
    print_digest("loaded_x", loaded.solve(b).x);

    apxchol::solver copied(s);
    print_digest("copy_x", copied.solve(b).x);

    // The one-shot solve, which on CPU-only builds can reduce a Laplacian first.
    const apxchol::solve_result once =
        apxchol::solve(apxchol::csc_view64{n, colptr, rowval, nzval}, b, std::nullopt,
                       std::nullopt, {}, so);
    std::memcpy(&residual, &once.residual, sizeof residual);
    print_digest("once_x", once.x);
    std::printf("once_iterations %lld\nonce_residual %016llx\n",
                static_cast<long long>(once.iterations), static_cast<unsigned long long>(residual));
    return 0;
}
