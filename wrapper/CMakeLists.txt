cmake_minimum_required(VERSION 3.20)
project(ApxCholJL LANGUAGES CXX)

# libjlapxchol: the CxxWrap module over apxchol's installed C++ core
# (find_package(apxchol CONFIG), apxchol::core), the route apxchol documents
# for installed consumers (docs/sdk.md). The builder supplies the core in
# CMAKE_PREFIX_PATH, the OpenMP runtime of its family, and CxxWrap's
# libcxxwrap_julia for the Julia it targets.
find_package(apxchol CONFIG REQUIRED)
find_package(JlCxx CONFIG REQUIRED)

add_library(jlapxchol SHARED apxchol_jl.cpp detail.cpp)
target_link_libraries(jlapxchol PRIVATE apxchol::core JlCxx::cxxwrap_julia)
# Default visibility: CxxWrap's type registry fails to resolve types (even
# void) in a module built with hidden symbols. The library finds the OpenMP
# runtime and libcxxwrap_julia through the directories it was linked from.
set_target_properties(jlapxchol PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(jlapxchol PRIVATE "LINKER:--no-undefined")
endif()

install(TARGETS jlapxchol LIBRARY DESTINATION lib)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE" DESTINATION share/licenses/jlapxchol)
