cmake_minimum_required(VERSION 3.28)

set(CMAKE_CUDA_ARCHITECTURES OFF CACHE STRING "Handled explicitly by CudaBlackwell.cmake" FORCE)

project(stator VERSION 0.1.0 LANGUAGES C CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(STATOR_BUILD_TESTS "Build unit and property tests under tests/" ON)
option(STATOR_WERROR      "Treat host C++ and nvcc warnings as errors" OFF)
option(STATOR_GPU_TESTS   "Register weight-dependent --gpu ctest variants" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CudaBlackwell)
include(StatorDeps)
set(ARMATURE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ARMATURE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ARMATURE_WERROR ${STATOR_WERROR} CACHE BOOL "" FORCE)
set(_armature_default_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/armature")
if(NOT EXISTS "${_armature_default_dir}/include/armature/hash.hpp")
    foreach(_cand IN ITEMS
        "${CMAKE_CURRENT_SOURCE_DIR}/../armature"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../armature")
        if(EXISTS "${_cand}/include/armature/hash.hpp")
            get_filename_component(_armature_default_dir "${_cand}" REALPATH)
            break()
        endif()
    endforeach()
endif()
set(ARMATURE_SOURCE_DIR "${_armature_default_dir}" CACHE PATH "Path to armature source tree")
add_subdirectory("${ARMATURE_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/armature")
include(StatorModules)
include(CTest)

# -----------------------------------------------------------------------------
# Common compiler flags & public headers
# -----------------------------------------------------------------------------
add_library(stator_compile_opts INTERFACE)
target_compile_options(stator_compile_opts INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter -fno-omit-frame-pointer>
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:${STATOR_CUDA_GENCODE_FLAGS};--expt-relaxed-constexpr;-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter,-fno-omit-frame-pointer>
    $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-O3>
)
if(STATOR_WERROR)
    target_compile_options(stator_compile_opts INTERFACE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Werror>
        $<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings;-Xcompiler=-Werror>
    )
endif()

add_library(stator_headers INTERFACE)
target_include_directories(stator_headers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(stator_headers INTERFACE stator_compile_opts armature::headers)

add_library(stator_cuda_libs INTERFACE)
target_link_libraries(stator_cuda_libs INTERFACE
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
    pthread
    dl
)
if(TARGET stator::CUTLASS)
    target_link_libraries(stator_cuda_libs INTERFACE stator::CUTLASS)
endif()
if(TARGET stator::NCCL)
    target_link_libraries(stator_cuda_libs INTERFACE stator::NCCL)
endif()
find_library(STATOR_IBVERBS_LIB ibverbs)
find_path(STATOR_IBVERBS_INC infiniband/verbs.h)
if(STATOR_IBVERBS_LIB AND STATOR_IBVERBS_INC)
    message(STATUS "libibverbs found: ${STATOR_IBVERBS_LIB} (${STATOR_IBVERBS_INC})")
    target_compile_definitions(stator_cuda_libs INTERFACE STATOR_HAS_IBVERBS=1)
    target_include_directories(stator_cuda_libs SYSTEM INTERFACE "${STATOR_IBVERBS_INC}")
    target_link_libraries(stator_cuda_libs INTERFACE "${STATOR_IBVERBS_LIB}")
endif()

# -----------------------------------------------------------------------------
# Modular static libraries (AGENTS.md §4)
# Layering: cuda <- format, kernels_common, cache <- model_<family> <- models <- executables
# -----------------------------------------------------------------------------
stator_add_module(stator_cuda src/cuda DEPS stator_cuda_libs armature::cache)

stator_add_module(stator_format src/format
    DEPS stator_cuda armature::format
    PRIVATE_DEPS stator::SIMDJSON)

stator_add_module(stator_kernels_common src/kernels DEPS stator_cuda)

stator_add_module(stator_cache src/cache DEPS stator_cuda armature::cache)

# Tokenizer module is provided directly by `armature::tokenizer` (third_party/armature).
add_library(stator_tokenizer INTERFACE)
target_link_libraries(stator_tokenizer INTERFACE stator_headers armature::tokenizer)

set(STATOR_MODEL_FAMILIES qwen4 inkling2 deepseek_v41 muse_glimmer nemochonk)
foreach(_fam IN LISTS STATOR_MODEL_FAMILIES)
    stator_add_module(stator_model_${_fam} src/models/${_fam} RECURSE
        DEPS stator_format stator_kernels_common stator_cache stator_tokenizer stator_cuda)
endforeach()

# Registry: src/models/*.cpp only (non-recursive)
stator_add_module(stator_models src/models
    DEPS stator_model_qwen4 stator_model_inkling2 stator_model_deepseek_v41 stator_model_muse_glimmer stator_model_nemochonk)

# Server delegates HTTP/SSE/OpenAI/Prometheus to `armature::server` via thin bridge.
stator_add_module(stator_server src/server
    DEPS stator_tokenizer armature::server armature::cache stator::LLHTTP stator::FMT stator::SIMDJSON)

# -----------------------------------------------------------------------------
# Executables
# -----------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_serve.cpp" AND TARGET stator_server)
    add_executable(stator-serve src/main_serve.cpp)
    target_link_libraries(stator-serve PRIVATE stator_headers stator_server
        $<TARGET_NAME_IF_EXISTS:stator_models>)
    target_include_directories(stator-serve PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main_bench.cpp")
    add_executable(stator-bench src/main_bench.cpp)
    if(TARGET stator_models)
        target_link_libraries(stator-bench PRIVATE stator_headers stator_models)
    else()
        target_link_libraries(stator-bench PRIVATE stator_headers
            $<TARGET_NAME_IF_EXISTS:stator_cuda>
            $<TARGET_NAME_IF_EXISTS:stator_tokenizer>)
    endif()
    target_include_directories(stator-bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
endif()

# -----------------------------------------------------------------------------
# ctest suite
# -----------------------------------------------------------------------------
if(STATOR_BUILD_TESTS)
    set(STATOR_TEST_DEPS_test_cuda_runtime    stator_cuda)
    set(STATOR_TEST_DEPS_test_format          stator_format stator_cuda)
    set(STATOR_TEST_DEPS_test_kernels_common  stator_kernels_common stator_cuda)
    set(STATOR_TEST_DEPS_test_cache           stator_cache stator_cuda)
    set(STATOR_TEST_DEPS_test_tokenizer       stator_tokenizer)
    set(STATOR_TEST_DEPS_test_server_contract stator_server stator_tokenizer)
    set(STATOR_TEST_DEPS_test_registry        stator_models)

    stator_add_family_tests(
        FAMILY common
        DIR tests/common
        DEPS stator_cuda stator_format stator_kernels_common stator_cache stator_tokenizer
    )

    stator_add_family_tests(
        FAMILY cuda
        DIR tests/cuda
        DEPS stator_cuda
    )

    stator_add_family_tests(
        FAMILY property
        DIR tests/property
        DEPS stator_models stator_server stator_tokenizer stator_cache stator_format stator_kernels_common stator_cuda
    )

    foreach(_fam IN LISTS STATOR_MODEL_FAMILIES)
        stator_add_family_tests(
            FAMILY ${_fam}
            DIR tests/${_fam}
            DEPS stator_model_${_fam}
            GPU_TESTS test_${_fam}_forward
        )
    endforeach()
endif()
