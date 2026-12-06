# cmake/StatorDeps.cmake — Self-contained FetchContent / system dependency discovery

include_guard(GLOBAL)
include(FetchContent)

# ---------------------------------------------------------------------------
# simdjson, llhttp, fmt (header/static self-contained builds; 0 apt drift)
# ---------------------------------------------------------------------------
set(SIMDJSON_JUST_LIBRARY ON CACHE BOOL "" FORCE)
set(SIMDJSON_ENABLE_THREADS ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    simdjson
    GIT_REPOSITORY https://github.com/simdjson/simdjson.git
    GIT_TAG        v3.10.1
    GIT_SHALLOW    TRUE
)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_STATIC_LIBS ON CACHE BOOL "" FORCE)
FetchContent_Declare(
    llhttp
    GIT_REPOSITORY https://github.com/nodejs/llhttp.git
    GIT_TAG        release/v9.2.1
    GIT_SHALLOW    TRUE
)

set(FMT_DOC OFF CACHE BOOL "" FORCE)
set(FMT_TEST OFF CACHE BOOL "" FORCE)
set(FMT_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    fmt
    GIT_REPOSITORY https://github.com/fmtlib/fmt.git
    GIT_TAG        11.0.2
    GIT_SHALLOW    TRUE
)

FetchContent_MakeAvailable(simdjson llhttp fmt)

# Suppress third-party compiler warnings from FetchContent targets so -Werror applies strictly to stator.
foreach(_ext_tgt IN ITEMS simdjson llhttp_static fmt)
    if(TARGET ${_ext_tgt})
        target_compile_options(${_ext_tgt} PRIVATE -w)
    endif()
endforeach()

add_library(stator::SIMDJSON INTERFACE IMPORTED)
target_link_libraries(stator::SIMDJSON INTERFACE simdjson)
target_compile_definitions(stator::SIMDJSON INTERFACE STATOR_HAS_SIMDJSON=1)

add_library(stator::LLHTTP INTERFACE IMPORTED)
if(TARGET llhttp_static)
    target_link_libraries(stator::LLHTTP INTERFACE llhttp_static)
elseif(TARGET llhttp)
    target_link_libraries(stator::LLHTTP INTERFACE llhttp)
endif()
target_compile_definitions(stator::LLHTTP INTERFACE STATOR_HAS_LLHTTP=1)

add_library(stator::FMT INTERFACE IMPORTED)
target_link_libraries(stator::FMT INTERFACE fmt::fmt)
target_compile_definitions(stator::FMT INTERFACE STATOR_HAS_FMT=1)

# Optional CUTLASS headers (enabled for M2+ SM121 block-scaled MMA prefill)
if(STATOR_ENABLE_CUTLASS)
    set(CUTLASS_ENABLE_HEADERS_ONLY ON CACHE BOOL "" FORCE)
    set(CUTLASS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(CUTLASS_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        cutlass
        GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
        GIT_TAG        v3.9.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(cutlass)
    add_library(stator::CUTLASS INTERFACE IMPORTED)
    target_include_directories(stator::CUTLASS INTERFACE
        "${cutlass_SOURCE_DIR}/include"
        "${cutlass_SOURCE_DIR}/tools/util/include"
    )
    target_compile_definitions(stator::CUTLASS INTERFACE STATOR_HAS_CUTLASS=1)
endif()

if(STATOR_ENABLE_NCCL)
    find_package(NCCL REQUIRED)
    add_library(stator::NCCL INTERFACE IMPORTED)
    target_link_libraries(stator::NCCL INTERFACE NCCL::NCCL)
    target_compile_definitions(stator::NCCL INTERFACE STATOR_HAS_NCCL=1)
endif()
