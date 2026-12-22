// The two rules apxchol keeps in `detail` that its own bindings share, bound
// exactly as apxchol's Python extension (python/src/apxchol_ext.cpp) binds
// them, so Julia follows the same rule rather than a copy of it:
//   - detail::choose_sampler: the clique sampler of a one-call solve with many
//     right-hand sides (Python `apxchol.solve`, MATLAB `apxchol_solve`, the
//     CLI's `--rhs` matrix);
//   - detail::is_graph_adjacency / adjacency_laplacian: the rule behind the
//     CLI's `--convert-input`, Python's `as_operator` and MATLAB's
//     `apxchol_as_operator`.
// `detail` is outside apxchol's compatibility promise; this file is the only
// place ApxChol.jl reaches into it, and the package pins apxchol's exact
// minor version.
#include <jlcxx/jlcxx.hpp>
#include <jlcxx/tuple.hpp>

#include <apxchol/detail/csc_input.h>
#include <apxchol/detail/csc_matrix.h>
#include <apxchol/operator_class.h>
#include <apxchol/solver/detail/solve_backend.h>
#include <apxchol/solver/solve.h>

#include "detail.h"
#include "guarded.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <tuple>

namespace {

using laplacian = apxchol::detail::csc_matrix<double>;

/// The graph Laplacian of M when M is a graph adjacency matrix, otherwise
/// null (M is used unchanged and the solver validates it).
template <class Index>
laplacian* as_operator(std::int64_t n, std::int64_t nnz, const Index* colptr, const Index* rowval,
                       const double* values) {
    if (n < 1) throw std::invalid_argument("M must have at least one row");
    const apxchol::basic_csc_view<Index> view{
        n, std::span<const Index>(colptr, static_cast<std::size_t>(n) + 1),
        std::span<const Index>(rowval, static_cast<std::size_t>(nnz)),
        std::span<const double>(values, static_cast<std::size_t>(nnz))};
    const apxchol::detail::csc_input M(view);
    if (!apxchol::detail::is_graph_adjacency(M.ref())) return nullptr;
    return new laplacian(apxchol::detail::adjacency_laplacian(M.ref()));
}

}  // namespace

namespace apxchol_jl {

void define_detail(jlcxx::Module& mod) {
    mod.add_type<laplacian>("Laplacian");

    mod.method("choose_sampler!", [](apxchol::solve_options& o, std::int64_t columns) {
        guarded([&] { apxchol::detail::choose_sampler(o, columns); });
    });

#define APXCHOL_JL_AS_OPERATOR(Index)                                                              \
    mod.method("as_operator", [](std::int64_t n, std::int64_t nnz, const Index* colptr,            \
                                 const Index* rowval, const double* values) {                     \
        return guarded([&] { return as_operator(n, nnz, colptr, rowval, values); });               \
    });
    APXCHOL_JL_AS_OPERATOR(std::int32_t)
    APXCHOL_JL_AS_OPERATOR(std::int64_t)
#undef APXCHOL_JL_AS_OPERATOR

    // (n, nnz)
    mod.method("laplacian_size", [](const laplacian* L) {
        return std::make_tuple(static_cast<std::int64_t>(L->rows()),
                               static_cast<std::int64_t>(L->ptr()[L->rows()]));
    });
    // 1-based CSC arrays.
    mod.method("export_laplacian", [](const laplacian* L, std::int64_t* colptr,
                                      std::int64_t* rowval, double* nzval) {
        const auto n = static_cast<std::size_t>(L->rows());
        const auto nnz = static_cast<std::size_t>(L->ptr()[n]);
        for (std::size_t j = 0; j <= n; ++j) colptr[j] = static_cast<std::int64_t>(L->ptr()[j]) + 1;
        for (std::size_t p = 0; p < nnz; ++p) {
            rowval[p] = static_cast<std::int64_t>(L->idx()[p]) + 1;
            nzval[p] = L->val()[p];
        }
    });
    mod.method("destroy_laplacian", [](laplacian* L) { delete L; });
}

}  // namespace apxchol_jl
