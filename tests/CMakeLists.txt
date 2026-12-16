# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
if(WIN32)
    # Windows looks for a DLL next to the program.
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
endif()
add_executable(gscope_unit unit.cpp)
target_include_directories(gscope_unit PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(gscope_unit PRIVATE ${GSCOPE_MAIN})
if(GSCOPE_MAIN_SHARED)
    # The internal kernels are not exported, so test only the public API.
    target_compile_definitions(gscope_unit PRIVATE GSCOPE_API_ONLY)
endif()
add_test(NAME unit COMMAND gscope_unit)

# The header and the library from a plain C program.
enable_language(C)
add_executable(gscope_c_api c_api.c)
set_target_properties(gscope_c_api PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
if(NOT MSVC)
    target_compile_options(gscope_c_api PRIVATE -Wall -Wextra -Wpedantic)
endif()
target_link_libraries(gscope_c_api PRIVATE ${GSCOPE_MAIN})
add_test(NAME c_api COMMAND gscope_c_api)
if(GSCOPE_BUILD_BOTH)
    # The same with the shared library; everything else uses the static one.
    add_executable(gscope_c_api_shared c_api.c)
    set_target_properties(gscope_c_api_shared PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_link_libraries(gscope_c_api_shared PRIVATE garudascope)
    add_test(NAME c_api_shared COMMAND gscope_c_api_shared)
endif()

find_package(Python3 COMPONENTS Interpreter)
if(GSCOPE_BUILD_CLI AND Python3_FOUND)
    add_test(NAME cli COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.py $<TARGET_FILE:garudascope-cli>)
    add_test(NAME docs COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/docs_test.py $<TARGET_FILE:garudascope-cli>)
endif()

# Every device must give exactly the CPU's numbers.
if(GSCOPE_ENABLE_OPENCL)
    add_executable(gscope_opencl device_test.cpp)
    target_link_libraries(gscope_opencl PRIVATE ${GSCOPE_MAIN})
    foreach(index RANGE 2) # the first three devices, as far as there are any
        add_test(NAME opencl_${index} COMMAND gscope_opencl opencl ${index})
        set_tests_properties(opencl_${index} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()
if(GSCOPE_ENABLE_CUDA)
    add_executable(gscope_cuda device_test.cpp)
    target_link_libraries(gscope_cuda PRIVATE ${GSCOPE_MAIN})
    add_test(NAME cuda COMMAND gscope_cuda)
    set_tests_properties(cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()

# The same check without a GPU: runs the CUDA source on the CPU.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND Python3_FOUND AND NOT GSCOPE_MAIN_SHARED)
    set(shim ${CMAKE_CURRENT_SOURCE_DIR}/cuda_shim)
    set(translated ${CMAKE_CURRENT_BINARY_DIR}/cuda_backend_shim.cpp)
    add_custom_command(OUTPUT ${translated}
        COMMAND ${Python3_EXECUTABLE} ${shim}/translate.py ${PROJECT_SOURCE_DIR}/src/cuda_backend.cu ${translated}
        DEPENDS ${shim}/translate.py ${PROJECT_SOURCE_DIR}/src/cuda_backend.cu)
    add_executable(gscope_cuda_emulated device_test.cpp ${translated} ${PROJECT_SOURCE_DIR}/src/api.cpp
        ${PROJECT_SOURCE_DIR}/src/engine.cpp ${PROJECT_SOURCE_DIR}/src/luminance.cpp
        ${PROJECT_SOURCE_DIR}/src/cpu.cpp ${PROJECT_SOURCE_DIR}/src/kernels_baseline.cpp)
    target_include_directories(gscope_cuda_emulated PRIVATE ${shim} ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
    target_compile_definitions(gscope_cuda_emulated PRIVATE GSCOPE_HAVE_CUDA)
    target_compile_options(gscope_cuda_emulated PRIVATE -ffp-contract=off)
    target_link_libraries(gscope_cuda_emulated PRIVATE Threads::Threads)
    add_test(NAME cuda_emulated COMMAND gscope_cuda_emulated)
endif()
