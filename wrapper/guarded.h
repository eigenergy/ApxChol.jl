#pragma once
// apxchol's two error classes, as src/native.jl reads them.
#include <exception>
#include <new>
#include <stdexcept>
#include <string>

namespace apxchol_jl {

/// Runs `body` and rethrows every exception as "[invalid_argument] message"
/// (std::invalid_argument: invalid input or options, or an unsupported
/// request) or "[runtime_error] message" (everything else: execution
/// failures, an unavailable device). CxxWrap turns that into an
/// ErrorException, and src/native.jl into an ArgumentError or ApxCholError.
template <class Body>
auto guarded(Body&& body) -> decltype(body()) {
    const char* kind = "[runtime_error] ";
    std::string message;
    try {
        return body();
    } catch (const std::invalid_argument& e) {
        kind = "[invalid_argument] ";
        message = e.what();
    } catch (const std::bad_alloc&) {
        message = "out of memory";
    } catch (const std::exception& e) {
        message = e.what();
    } catch (...) {
        message = "unknown C++ exception";
    }
    throw std::runtime_error(kind + message);
}

}  // namespace apxchol_jl
