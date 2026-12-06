# cmake/CudaBlackwell.cmake — CUDA 13.0 + Blackwell SM121 (sm_121a) toolchain & arch hooks

include_guard(GLOBAL)

find_package(CUDAToolkit 12.8 REQUIRED)
message(STATUS "CUDA Toolkit: ${CUDAToolkit_VERSION} (${CUDAToolkit_BIN_DIR})")

# Primary target: NVIDIA GB10 (DGX Spark, sm_121a). Override via -DSTATOR_CUDA_ARCHS="121a;120a;100a;90a".
set(STATOR_CUDA_ARCHS "121a" CACHE STRING "Semicolon-separated CUDA arch targets (e.g. 121a;120a;100a;90a)")
option(STATOR_ENABLE_CUTLASS "Fetch CUTLASS headers for Blackwell MMA prefill kernels" OFF)
option(STATOR_ENABLE_NCCL    "Enable NCCL collective backend for multi-Spark TP=2" OFF)

# Build explicit -gencode flags because CMake <3.31 may not natively map 121a via CMAKE_CUDA_ARCHITECTURES.
set(STATOR_CUDA_GENCODE_FLAGS "")
foreach(_arch IN LISTS STATOR_CUDA_ARCHS)
    string(STRIP "${_arch}" _arch)
    if(_arch STREQUAL "")
        continue()
    endif()
    # Strip trailing 'a'/'f' for compute_ if needed? No, nvcc requires compute_121a -> sm_121a for accelerated ops.
    list(APPEND STATOR_CUDA_GENCODE_FLAGS "-gencode=arch=compute_${_arch},code=sm_${_arch}")
endforeach()

# Also emit PTX for the highest configured arch? Only if base virtual arch requested; keep exact cubin for speed.
message(STATUS "Stator CUDA gencode: ${STATOR_CUDA_GENCODE_FLAGS}")

# Enforce strict vs fast-math compilation split by filename:
#   *_mma.cu, *_prefill.cu, *_screen.cu => optional fast-math permitted by math contract
#   everything else (*_exact.cu, etc.)  => IEEE-strict (--ftz=false --prec-div=true --prec-sqrt=true)
function(stator_configure_cuda_sources)
    foreach(_src IN LISTS ARGN)
        get_filename_component(_ext "${_src}" EXT)
        if(NOT _ext STREQUAL ".cu")
            continue()
        endif()
        get_filename_component(_name "${_src}" NAME_WE)
        if(_name MATCHES "(_mma|_prefill|_screen)$")
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "--use_fast_math;-lineinfo"
            )
        else()
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "--ftz=false;--prec-div=true;--prec-sqrt=true;-lineinfo"
            )
        endif()
    endforeach()
endfunction()
