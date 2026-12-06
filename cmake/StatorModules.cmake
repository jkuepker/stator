# cmake/StatorModules.cmake — Auto-discovering module & test helpers

include_guard(GLOBAL)

function(_stator_optional_deps OUT_VAR)
    set(_out "")
    foreach(_d IN LISTS ARGN)
        list(APPEND _out "$<TARGET_NAME_IF_EXISTS:${_d}>")
    endforeach()
    set(${OUT_VAR} "${_out}" PARENT_SCOPE)
endfunction()

function(stator_add_module TARGET_NAME SRC_DIR)
    cmake_parse_arguments(MOD "RECURSE" "" "DEPS;PRIVATE_DEPS;DEFINITIONS" ${ARGN})
    set(_abs_dir "${PROJECT_SOURCE_DIR}/${SRC_DIR}")
    if(NOT IS_DIRECTORY "${_abs_dir}")
        return()
    endif()
    set(_patterns "${_abs_dir}/*.cpp" "${_abs_dir}/*.cu" "${_abs_dir}/*.c")
    if(MOD_RECURSE)
        file(GLOB_RECURSE _srcs CONFIGURE_DEPENDS ${_patterns})
    else()
        file(GLOB _srcs CONFIGURE_DEPENDS ${_patterns})
    endif()
    if(NOT _srcs)
        return()
    endif()
    list(SORT _srcs)
    stator_configure_cuda_sources(${_srcs})

    add_library(${TARGET_NAME} STATIC ${_srcs})
    _stator_optional_deps(_pub ${MOD_DEPS})
    _stator_optional_deps(_priv ${MOD_PRIVATE_DEPS})
    target_link_libraries(${TARGET_NAME} PUBLIC stator_headers ${_pub})
    if(_priv)
        target_link_libraries(${TARGET_NAME} PRIVATE ${_priv})
    endif()
    target_include_directories(${TARGET_NAME} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    if(MOD_DEFINITIONS)
        target_compile_definitions(${TARGET_NAME} PRIVATE ${MOD_DEFINITIONS})
    endif()
    set_target_properties(${TARGET_NAME} PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
    )
endfunction()

function(stator_add_family_tests)
    cmake_parse_arguments(T "" "FAMILY;DIR" "DEPS;GPU_TESTS" ${ARGN})
    if(NOT T_FAMILY OR NOT T_DIR)
        message(FATAL_ERROR "stator_add_family_tests: FAMILY and DIR are required")
    endif()
    set(_abs_dir "${PROJECT_SOURCE_DIR}/${T_DIR}")
    if(NOT IS_DIRECTORY "${_abs_dir}")
        return()
    endif()
    file(GLOB _tests CONFIGURE_DEPENDS "${_abs_dir}/test_*.cpp" "${_abs_dir}/test_*.cu" "${_abs_dir}/prop_*.cpp" "${_abs_dir}/prop_*.cu")
    list(SORT _tests)

    if(T_FAMILY STREQUAL "common")
        set(_out_dir "${CMAKE_BINARY_DIR}")
    else()
        set(_out_dir "${CMAKE_BINARY_DIR}/tests/${T_FAMILY}")
    endif()

    foreach(_src IN LISTS _tests)
        get_filename_component(_name "${_src}" NAME_WE)
        stator_configure_cuda_sources("${_src}")
        set(_target "${_name}")
        if(TARGET ${_target})
            set(_target "${T_FAMILY}_${_name}")
        endif()

        add_executable(${_target} "${_src}")
        set_target_properties(${_target} PROPERTIES
            OUTPUT_NAME "${_name}"
            RUNTIME_OUTPUT_DIRECTORY "${_out_dir}"
        )

        if(DEFINED STATOR_TEST_DEPS_${_name})
            set(_deps ${STATOR_TEST_DEPS_${_name}})
        else()
            set(_deps ${T_DEPS})
        endif()
        _stator_optional_deps(_link ${_deps})
        target_link_libraries(${_target} PRIVATE stator_headers stator_cuda_libs ${_link})
        target_include_directories(${_target} PRIVATE "${PROJECT_SOURCE_DIR}/src")

        set(_test_name "${_name}")
        if(NOT T_FAMILY STREQUAL "common")
            set(_test_name "${T_FAMILY}/${_name}")
        endif()
        add_test(NAME ${_test_name} COMMAND ${_target})
        set_tests_properties(${_test_name} PROPERTIES
            LABELS "${T_FAMILY}"
            SKIP_RETURN_CODE 77
        )

        if(STATOR_GPU_TESTS AND _name IN_LIST T_GPU_TESTS)
            add_test(NAME ${_test_name}_gpu COMMAND ${_target} --gpu)
            set_tests_properties(${_test_name}_gpu PROPERTIES
                LABELS "${T_FAMILY};gpu"
                SKIP_RETURN_CODE 77
            )
        endif()
    endforeach()
endfunction()
