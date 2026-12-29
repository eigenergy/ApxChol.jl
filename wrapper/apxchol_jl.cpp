// CxxWrap module over apxchol's public C++ API (apxchol/solver/solve.h,
// factorization.h, factor_options.h, views.h): the calls ApxChol.jl makes
// (src/native.jl). apxchol validates operators, options and arguments itself;
// this file only turns Julia's raw arrays into apxchol's borrowed views,
// reports apxchol's two error classes, and lets other Julia threads collect
// garbage while a long call runs. The two rules apxchol keeps in `detail`
// (the one-call sampler choice and the graph-adjacency rule) are in detail.cpp.
#include <jlcxx/jlcxx.hpp>
#include <jlcxx/tuple.hpp>

#include <apxchol/solver/factorization.h>
#include <apxchol/solver/solve.h>
#include <apxchol/version.h>

#include "detail.h"
#include "guarded.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include <omp.h>

namespace {

using apxchol_jl::guarded;

/// Lets other Julia threads collect garbage while native code runs (what
/// `@ccall gc_safe = true` does on Julia 1.12 and later). Constructed after
/// CxxWrap has converted the arguments; inside it only C++ memory and the raw
/// data of arrays the Julia caller roots are touched. Left on unwind, before
/// CxxWrap rethrows into Julia.
class gc_safe_region {
public:
    gc_safe_region() : ptls_(jl_current_task->ptls), state_(jl_gc_safe_enter(ptls_)) {}
    ~gc_safe_region() { jl_gc_safe_leave(ptls_, state_); }
    gc_safe_region(const gc_safe_region&) = delete;
    gc_safe_region& operator=(const gc_safe_region&) = delete;
private:
    jl_ptls_t ptls_;
    int8_t state_;
};

/// The calling thread's OpenMP limit for one call, restored afterwards:
/// factorize() has no thread option of its own (solve_options::num_threads
/// covers solvers).
class omp_threads_scope {
public:
    explicit omp_threads_scope(int threads) : previous_(omp_get_max_threads()), set_(threads > 0) {
        if (set_) omp_set_num_threads(threads);
    }
    ~omp_threads_scope() { if (set_) omp_set_num_threads(previous_); }
    omp_threads_scope(const omp_threads_scope&) = delete;
    omp_threads_scope& operator=(const omp_threads_scope&) = delete;
private:
    int previous_;
    bool set_;
};

// ── Codes src/native.jl passes ───────────────────────────────────────────────

apxchol::solve_backend backend_from(std::int32_t code) {
    switch (code) {
    case 0: return apxchol::solve_backend::automatic;
    case 1: return apxchol::solve_backend::cpu;
    case 2: return apxchol::solve_backend::gpu;
    }
    throw std::invalid_argument("backend must be auto, cpu or gpu");
}
std::int32_t backend_code(apxchol::solve_backend b) {
    return b == apxchol::solve_backend::automatic ? 0 : b == apxchol::solve_backend::cpu ? 1 : 2;
}
apxchol::factor_storage_type storage_from(std::int32_t code) {
    switch (code) {
    case 0: return apxchol::factor_storage_type::automatic;
    case 16: return apxchol::factor_storage_type::fp16;
    case 32: return apxchol::factor_storage_type::fp32;
    }
    throw std::invalid_argument("factor_storage must be auto, float16 or float32");
}
std::int32_t storage_code(apxchol::factor_storage_type s) {
    return s == apxchol::factor_storage_type::automatic ? 0
         : s == apxchol::factor_storage_type::fp16      ? 16 : 32;
}

// ── Views of Julia arrays ────────────────────────────────────────────────────

/// The 0-based CSC arrays Julia passes: n columns, nnz entries.
template <class Index>
apxchol::basic_csc_view<Index> csc(std::int64_t n, std::int64_t nnz, const Index* colptr,
                                   const Index* rowval, const double* values) {
    if (n < 1) throw std::invalid_argument("A must have at least one row");
    return {n, std::span<const Index>(colptr, static_cast<std::size_t>(n) + 1),
            std::span<const Index>(rowval, static_cast<std::size_t>(nnz)),
            std::span<const double>(values, static_cast<std::size_t>(nnz))};
}

std::span<const double> vec(const double* data, std::int64_t n) {
    return {data, static_cast<std::size_t>(n)};
}
apxchol::const_matrix_view cmat(const double* data, std::int64_t rows, std::int64_t cols,
                                std::int64_t stride) {
    return {data, rows, cols, stride};
}
apxchol::matrix_view mat(double* data, std::int64_t rows, std::int64_t cols, std::int64_t stride) {
    return {data, rows, cols, stride};
}

// ── Operations ───────────────────────────────────────────────────────────────

template <class Index>
apxchol::solver* create_solver(std::int64_t n, std::int64_t nnz, const Index* colptr,
                               const Index* rowval, const double* values,
                               const apxchol::factorization* factor,
                               const apxchol::solve_options& opts) {
    const auto A = csc(n, nnz, colptr, rowval, values);
    return factor == nullptr ? new apxchol::solver(A, opts)
                             : new apxchol::solver(A, *factor, opts);
}

template <class Index>
apxchol::factorization* factorize(std::int64_t n, std::int64_t nnz, const Index* colptr,
                                  const Index* rowval, const double* values,
                                  const apxchol::solve_options& opts) {
    const omp_threads_scope threads(opts.num_threads);
    return new apxchol::factorization(
        apxchol::factorize(csc(n, nnz, colptr, rowval, values), opts.factor_opts));
}

/// One right-hand side into x; writes the iterations, residual and convergence
/// to the caller's one-element arrays and returns the solve seconds.
double solve(apxchol::solver& s, const double* b, double* x, const double* x0, double tol,
             std::int32_t max_iter, std::int64_t* iterations, double* residual,
             std::int32_t* converged) {
    const std::int64_t n = s.rows();
    const apxchol::solve_result r =
        s.solve(vec(b, n), std::span<double>(x, static_cast<std::size_t>(n)), tol, max_iter,
                x0 == nullptr ? std::span<const double>() : vec(x0, n));
    *iterations = r.iterations;
    *residual = r.residual;
    *converged = r.converged ? 1 : 0;
    return r.solve_seconds;
}

/// apxchol's one-shot solve: setup and one right-hand side in a single call,
/// which on CPU-only builds can first reduce a Laplacian (apxchol #199). Writes
/// x and the iterations, residual and convergence; returns the solve seconds.
template <class Index>
double solve_once(std::int64_t n, std::int64_t nnz, const Index* colptr, const Index* rowval,
                  const double* values, const double* b, double* x, const double* x0,
                  double tol, std::int32_t max_iter, const apxchol::solve_options& opts,
                  std::int64_t* iterations, double* residual, std::int32_t* converged) {
    const apxchol::solve_result r =
        apxchol::solve(csc(n, nnz, colptr, rowval, values), vec(b, n), tol, max_iter,
                       x0 == nullptr ? std::span<const double>() : vec(x0, n), opts);
    if (std::cmp_not_equal(r.x.size(), n))
        throw std::runtime_error("apxchol returned a solution of the wrong length");
    std::copy(r.x.begin(), r.x.end(), x);
    *iterations = r.iterations;
    *residual = r.residual;
    *converged = r.converged ? 1 : 0;
    return r.solve_seconds;
}

/// k right-hand sides in one native batched solve; per column the iterations,
/// residual and convergence; returns the batch's solve seconds.
double solve_batch(apxchol::solver& s, std::int64_t k, const double* B, std::int64_t ldb,
                   double* X, std::int64_t ldx, const double* X0, std::int64_t ldx0, double tol,
                   std::int32_t max_iter, std::int64_t* iterations, double* residuals,
                   std::int32_t* converged) {
    const std::int64_t n = s.rows();
    const apxchol::batch_solve_result r =
        s.solve(cmat(B, n, k, ldb), mat(X, n, k, ldx), tol, max_iter,
                X0 == nullptr ? apxchol::const_matrix_view{} : cmat(X0, n, k, ldx0));
    for (std::int64_t j = 0; j < k; ++j) {
        const apxchol::solve_result& c = r.columns[static_cast<std::size_t>(j)];
        iterations[j] = c.iterations;
        residuals[j] = c.residual;
        converged[j] = c.converged ? 1 : 0;
    }
    return r.solve_seconds;
}

/// The factor in Julia's form: G = L S (exact in Float64; S = I unless the
/// storage is fp16) with 1-based indices, and perm (perm[v] = v's elimination
/// position, 1-based).
void export_factor(const apxchol::factorization& F, std::int64_t* colptr, std::int64_t* rowval,
                   double* nzval, std::int64_t* perm) {
    const auto outer = F.L.col_ptrs();
    const auto inner = F.L.row_indices();
    const auto vals = F.L.values();
    const std::size_t n = F.perm.size();
    if (static_cast<std::size_t>(F.L.rows()) != n || outer.size() != n + 1)
        throw std::logic_error("factor dimension differs from its permutation");
    if (!F.L.has_values() && F.L.nonZeros() > 0)
        throw std::runtime_error("the factor has no values to export");
    for (std::size_t j = 0; j <= n; ++j) colptr[j] = static_cast<std::int64_t>(outer[j]) + 1;
    for (std::size_t j = 0; j < n; ++j) {
        const double scale = F.scale.empty() ? 1.0 : static_cast<double>(F.scale[j]);
        for (std::size_t p = outer[j]; p < outer[j + 1]; ++p) {
            rowval[p] = static_cast<std::int64_t>(inner[p]) + 1;
            nzval[p] = static_cast<double>(vals[p]) * scale;
        }
    }
    for (std::size_t v = 0; v < n; ++v) perm[v] = static_cast<std::int64_t>(F.perm[v]) + 1;
}

const char* device_name() {
#if defined(APXCHOL_USE_METAL)
    return "metal";
#elif defined(APXCHOL_USE_CUDA)
    return "cuda";
#else
    return "none";
#endif
}

}  // namespace

JLCXX_MODULE define_julia_module(jlcxx::Module& mod) {
    using apxchol::factorization;
    using apxchol::solve_options;
    using apxchol::solver;

    mod.add_type<solve_options>("SolveOptions");
    mod.add_type<solver>("Solver");
    mod.add_type<factorization>("Factorization");

    // ── Build and library facts ──────────────────────────────────────────────
    mod.method("version", []() { return std::string(APXCHOL_VERSION); });
    mod.method("git_sha", []() { return std::string(APXCHOL_GIT_SHA); });
    mod.method("index_bits", []() {
        return std::make_tuple(std::int32_t(APXCHOL_NODE_INDEX_BITS),
                               std::int32_t(APXCHOL_EDGE_INDEX_BITS));
    });
    mod.method("device", []() { return std::string(device_name()); });
    mod.method("max_threads", []() { return static_cast<std::int32_t>(omp_get_max_threads()); });
    mod.method("default_tol", []() { return apxchol::default_tol; });
    mod.method("default_max_iter",
               []() { return static_cast<std::int32_t>(apxchol::default_max_iter); });
    mod.method("backend_available", [](std::int32_t code) {
        return guarded([&] { return apxchol::backend_available(backend_from(code)); });
    });

    // ── Options: setters for the keywords Julia was given, a getter for
    // reports. Unset fields keep apxchol's own defaults (a default-constructed
    // solve_options), and apxchol validates every value at setup.
    mod.method("set_backend!", [](solve_options& o, std::int32_t c) {
        guarded([&] { o.backend = backend_from(c); });
    });
    mod.method("set_num_threads!", [](solve_options& o, std::int32_t v) { o.num_threads = v; });
    mod.method("set_seed!", [](solve_options& o, std::uint32_t v) { o.factor_opts.seed = v; });
    mod.method("set_factor_storage!", [](solve_options& o, std::int32_t c) {
        guarded([&] { o.factor_opts.factor_storage = storage_from(c); });
    });
    mod.method("set_drop_tolerance!",
               [](solve_options& o, double v) { o.factor_opts.drop_tolerance = v; });
    mod.method("set_positive_offdiag_tolerance!", [](solve_options& o, double v) {
        o.factor_opts.positive_offdiag_tolerance = v;
    });
    mod.method("set_verbose!", [](solve_options& o, bool v) { o.factor_opts.verbose = v; });
    // (backend, num_threads, seed, factor_storage, drop_tolerance,
    //  positive_offdiag_tolerance, verbose)
    mod.method("stable_options", [](const solve_options& o) {
        const auto& f = o.factor_opts;
        return std::make_tuple(backend_code(o.backend), std::int32_t(o.num_threads),
                               std::uint32_t(f.seed), storage_code(f.factor_storage),
                               f.drop_tolerance, f.positive_offdiag_tolerance, f.verbose);
    });

    // Research controls, outside apxchol's 1.x compatibility promise.
    mod.method("set_partitioner!", [](solve_options& o, std::int32_t c) {
        guarded([&] {
            if (c < 0 || c > 2) throw std::invalid_argument("invalid partitioner");
            o.factor_opts.experimental.partitioner = static_cast<apxchol::partitioner_kind>(c);
        });
    });
    mod.method("set_sampler!", [](solve_options& o, std::int32_t c) {
        guarded([&] {
            if (c < 0 || c > 1) throw std::invalid_argument("invalid clique sampler");
            o.factor_opts.experimental.sampler = static_cast<apxchol::clique_sampler>(c);
        });
    });
    mod.method("set_cpu_schedule!", [](solve_options& o, std::int32_t c) {
        guarded([&] {
            if (c < 0 || c > 1) throw std::invalid_argument("cpu_schedule must be auto or levels");
            o.factor_opts.experimental.cpu_schedule = static_cast<apxchol::cpu_sptrsv_schedule>(c);
        });
    });
    mod.method("set_degree_quantile!", [](solve_options& o, double v) {
        o.factor_opts.experimental.partition.degree_quantile = v;
    });
    mod.method("set_degree_multiplier!", [](solve_options& o, double v) {
        o.factor_opts.experimental.partition.degree_multiplier = v;
    });
    mod.method("set_min_is_fraction!",
               [](solve_options& o, double v) { o.factor_opts.experimental.min_is_fraction = v; });
    mod.method("set_omp_threshold!", [](solve_options& o, std::uint64_t v) {
        o.factor_opts.experimental.omp_threshold = static_cast<std::size_t>(v);
    });
    mod.method("set_parallel_residual_threshold!", [](solve_options& o, std::uint64_t v) {
        o.factor_opts.experimental.parallel_residual_threshold = static_cast<std::size_t>(v);
    });
    mod.method("set_exact_core_max_h!", [](solve_options& o, std::uint64_t v) {
        o.factor_opts.experimental.exact_core_max_h = static_cast<std::size_t>(v);
    });
    mod.method("set_double_cycle_min_h!", [](solve_options& o, std::uint64_t v) {
        o.factor_opts.experimental.double_cycle_min_h = static_cast<std::size_t>(v);
    });
    mod.method("sampler_code", [](const solve_options& o) {
        return static_cast<std::int32_t>(o.factor_opts.experimental.sampler);
    });

    // ── Solvers and factors ──────────────────────────────────────────────────
#define APXCHOL_JL_CREATE(Index)                                                                   \
    mod.method("create_solver", [](std::int64_t n, std::int64_t nnz, const Index* colptr,          \
                                   const Index* rowval, const double* values,                     \
                                   const factorization* factor, const solve_options& opts) {      \
        const gc_safe_region region;                                                               \
        return guarded(                                                                            \
            [&] { return create_solver(n, nnz, colptr, rowval, values, factor, opts); });          \
    });                                                                                            \
    mod.method("factorize", [](std::int64_t n, std::int64_t nnz, const Index* colptr,              \
                               const Index* rowval, const double* values,                         \
                               const solve_options& opts) {                                       \
        const gc_safe_region region;                                                               \
        return guarded([&] { return factorize(n, nnz, colptr, rowval, values, opts); });           \
    });                                                                                            \
    mod.method("solve_once", [](std::int64_t n, std::int64_t nnz, const Index* colptr,             \
                                const Index* rowval, const double* values, const double* b,       \
                                double* x, const double* x0, double tol, std::int32_t max_iter,   \
                                const solve_options& opts, std::int64_t* iterations,              \
                                double* residual, std::int32_t* converged) {                      \
        const gc_safe_region region;                                                               \
        return guarded([&] {                                                                       \
            return solve_once(n, nnz, colptr, rowval, values, b, x, x0, tol, max_iter, opts,       \
                              iterations, residual, converged);                                    \
        });                                                                                        \
    });
    APXCHOL_JL_CREATE(std::int32_t)
    APXCHOL_JL_CREATE(std::int64_t)
#undef APXCHOL_JL_CREATE

    mod.method("copy_solver", [](const solver* s) {
        const gc_safe_region region;
        return guarded([&] { return new solver(*s); });
    });
    mod.method("load_solver", [](const std::string& path, const solve_options& opts) {
        const gc_safe_region region;
        return guarded(
            [&] { return new solver(solver::load(std::filesystem::path(path), opts)); });
    });
    mod.method("save_solver", [](const solver* s, const std::string& path) {
        const gc_safe_region region;
        guarded([&] { s->save(std::filesystem::path(path)); });
    });
    mod.method("solver_factor", [](const solver* s) {
        const gc_safe_region region;
        return guarded([&] { return new factorization(s->factor()); });
    });
    mod.method("destroy_solver", [](solver* s) { delete s; });
    mod.method("destroy_factor", [](factorization* f) { delete f; });

    // (rows, operator_nnz, backend, factor_storage, setup_seconds)
    mod.method("solver_info", [](const solver* s) {
        return guarded([&] {
            return std::make_tuple(s->rows(), s->operator_nnz(), backend_code(s->backend()),
                                   storage_code(s->factor_storage()), s->setup_seconds());
        });
    });
    // (n, nnz, sddm, lumped_offdiag, rounds, storage)
    mod.method("factor_info", [](const factorization* f) {
        return std::make_tuple(static_cast<std::int64_t>(f->perm.size()),
                               static_cast<std::int64_t>(f->L.nonZeros()), f->sddm,
                               static_cast<std::int64_t>(f->lumped_offdiag),
                               static_cast<std::int64_t>(f->rounds.size()),
                               storage_code(f->storage));
    });
    mod.method("export_factor", [](const factorization* f, std::int64_t* colptr,
                                   std::int64_t* rowval, double* nzval, std::int64_t* perm) {
        const gc_safe_region region;
        guarded([&] { export_factor(*f, colptr, rowval, nzval, perm); });
    });

    mod.method("solve", [](solver* s, const double* b, double* x, const double* x0, double tol,
                           std::int32_t max_iter, std::int64_t* iterations, double* residual,
                           std::int32_t* converged) {
        const gc_safe_region region;
        return guarded([&] {
            return solve(*s, b, x, x0, tol, max_iter, iterations, residual, converged);
        });
    });
    mod.method("solve_batch", [](solver* s, std::int64_t k, const double* B, std::int64_t ldb,
                                 double* X, std::int64_t ldx, const double* X0, std::int64_t ldx0,
                                 double tol, std::int32_t max_iter, std::int64_t* iterations,
                                 double* residuals, std::int32_t* converged) {
        const gc_safe_region region;
        return guarded([&] {
            return solve_batch(*s, k, B, ldb, X, ldx, X0, ldx0, tol, max_iter, iterations,
                               residuals, converged);
        });
    });
    mod.method("apply", [](solver* s, std::int64_t k, const double* R, std::int64_t ldr, double* Z,
                           std::int64_t ldz) {
        const gc_safe_region region;
        guarded([&] {
            const std::int64_t n = s->rows();
            s->apply(cmat(R, n, k, ldr), mat(Z, n, k, ldz));
        });
    });

    apxchol_jl::define_detail(mod);
}
