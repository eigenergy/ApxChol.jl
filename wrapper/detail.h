#pragma once
namespace jlcxx { class Module; }

namespace apxchol_jl {
/// Registers the calls over apxchol's `detail` rules (detail.cpp).
void define_detail(jlcxx::Module& mod);
}
