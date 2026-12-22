cmake_minimum_required(VERSION 3.20)
project(ApxCholJL LANGUAGES CXX)

# libapxchol_julia: the CxxWrap module over apxchol's installed C++ core
# (find_package(apxchol CONFIG), apxchol::core), the route apxchol documents
# for installed consumers (docs/sdk.md). The builder supplies the core in
# CMAKE_PREFIX_PATH, the OpenMP runtime of its family, and CxxWrap's
# libcxxwrap_julia for the Julia it targets.
find_package(apxchol CONFIG REQUIRED)
find_package(JlCxx CONFIG REQUIRED)

add_library(apxchol_julia SHARED apxchol_jl.cpp detail.cpp)
target_link_libraries(apxchol_julia PRIVATE apxchol::core JlCxx::cxxwrap_julia)
# Default visibility: CxxWrap's type registry fails to resolve types (even
# void) in a module built with hidden symbols. The library finds the OpenMP
# runtime and libcxxwrap_julia through the directories it was linked from.
set_target_properties(apxchol_julia PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(apxchol_julia PRIVATE "LINKER:--no-undefined")
endif()

install(TARGETS apxchol_julia LIBRARY DESTINATION lib)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE" DESTINATION share/licenses/libapxchol_julia)
