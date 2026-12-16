# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
cmake_minimum_required(VERSION 3.16...3.31)
# The header is the one place that states the version.
file(STRINGS include/garudascope/garudascope.h GSCOPE_LINES REGEX "^#define GSCOPE_VERSION_(MAJOR|MINOR|PATCH) ")
string(REGEX REPLACE "[^;0-9]+" "" GSCOPE_LINES "${GSCOPE_LINES}")
string(REPLACE ";" "." GSCOPE_VERSION "${GSCOPE_LINES}")
project(GarudaScope VERSION ${GSCOPE_VERSION} LANGUAGES CXX)

# Inside another project only the library is built unless asked for more.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(GSCOPE_STANDALONE ON)
else()
    set(GSCOPE_STANDALONE OFF)
endif()

option(BUILD_SHARED_LIBS "Build the library as a shared library instead of a static one" OFF)
option(GSCOPE_BUILD_BOTH "Build the shared and the static library" OFF)
option(GSCOPE_BUILD_CLI "Build the command-line tool" ${GSCOPE_STANDALONE})
option(GSCOPE_BUILD_TESTS "Build the tests" ${GSCOPE_STANDALONE})
option(GSCOPE_BUILD_EXAMPLES "Build the x264 example (needs libx264)" OFF)
option(GSCOPE_ENABLE_OPENCL "Use OpenCL devices when the system has them (needs no SDK)" ON)
option(GSCOPE_ENABLE_CUDA "Add analysis on NVIDIA GPUs (needs the CUDA Toolkit)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

find_package(Threads REQUIRED)
include(CheckCXXSourceCompiles)
include(GNUInstallDirs)

# garudascope is shared or static, as BUILD_SHARED_LIBS says. With GSCOPE_BUILD_BOTH it is shared, and
# garudascope_static is added. The program and the tests link GSCOPE_MAIN.
set(GSCOPE_LIBRARIES garudascope)
set(GSCOPE_MAIN garudascope)
set(GSCOPE_MAIN_SHARED ${BUILD_SHARED_LIBS})
if(GSCOPE_BUILD_BOTH)
    add_library(garudascope SHARED)
    add_library(garudascope_static STATIC)
    list(APPEND GSCOPE_LIBRARIES garudascope_static)
    set(GSCOPE_MAIN garudascope_static)
    set(GSCOPE_MAIN_SHARED OFF)
    if(NOT MSVC)
        # Visual Studio needs the name garudascope.lib for the DLL, so there the file is garudascope_static.lib.
        set_target_properties(garudascope_static PROPERTIES OUTPUT_NAME garudascope)
    endif()
else()
    add_library(garudascope)
endif()
foreach(library ${GSCOPE_LIBRARIES})
    add_library(GarudaScope::${library} ALIAS ${library})
    target_sources(${library} PRIVATE src/api.cpp src/engine.cpp src/luminance.cpp src/cpu.cpp src/kernels_baseline.cpp)
    target_include_directories(${library} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    target_compile_definitions(${library} PRIVATE GSCOPE_VERSION="${PROJECT_VERSION}" GSCOPE_BUILDING)
    get_target_property(type ${library} TYPE)
    if(type STREQUAL "SHARED_LIBRARY")
        target_compile_definitions(${library} PUBLIC GSCOPE_SHARED)
    endif()
    set_target_properties(${library} PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
        POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(${library} PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options(${library} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /fp:precise>)
    else()
        # No fused multiply-add, so every CPU gives the same numbers.
        target_compile_options(${library} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -ffp-contract=off>)
    endif()
endforeach()
if(NOT MSVC)
    set(GSCOPE_KERNEL_OPTIONS "$<$<CONFIG:Release>:-O3;-fno-math-errno>")
    set_source_files_properties(src/kernels_baseline.cpp PROPERTIES COMPILE_OPTIONS "${GSCOPE_KERNEL_OPTIONS}")
endif()

# The processor that the compiler builds for. On macOS that can be both at once:
# -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" makes a universal binary.
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(GSCOPE_X86_64 OFF)
    set(GSCOPE_ARM64 OFF)
    if("x86_64" IN_LIST CMAKE_OSX_ARCHITECTURES)
        set(GSCOPE_X86_64 ON)
    endif()
    if("arm64" IN_LIST CMAKE_OSX_ARCHITECTURES)
        set(GSCOPE_ARM64 ON)
    endif()
else()
    check_cxx_source_compiles("
#if !defined(__x86_64__) && !defined(_M_X64)
#error not x86-64
#endif
int main() { return 0; }" GSCOPE_X86_64)
    check_cxx_source_compiles("
#if !defined(__aarch64__) && !defined(_M_ARM64)
#error not ARM64
#endif
int main() { return 0; }" GSCOPE_ARM64)
endif()

set(GSCOPE_PATHS "")
if(GSCOPE_X86_64)
    list(APPEND GSCOPE_PATHS "x86-64 (SSE2, AVX2, AVX-512)")
    foreach(library ${GSCOPE_LIBRARIES})
        target_sources(${library} PRIVATE src/kernels_avx2.cpp src/kernels_avx512.cpp)
        target_compile_definitions(${library} PRIVATE GSCOPE_X86_KERNELS)
    endforeach()
    if(MSVC)
        set(GSCOPE_AVX2_FLAGS "/arch:AVX2")
        set(GSCOPE_AVX512_FLAGS "/arch:AVX512")
    else()
        set(only "")
        if(GSCOPE_ARM64)
            set(only "-Xarch_x86_64 ") # leaves the ARM half of a universal binary alone
        endif()
        set(GSCOPE_AVX2_FLAGS "${only}-mavx2")
        set(GSCOPE_AVX512_FLAGS "${only}-mavx512f ${only}-mavx512bw ${only}-mavx512dq ${only}-mavx512vl")
        if(MINGW)
            # GCC aligns the stack to only 16 bytes on Windows but assumes more for wide registers.
            string(APPEND GSCOPE_AVX2_FLAGS " -Wa,-muse-unaligned-vector-move")
            string(APPEND GSCOPE_AVX512_FLAGS " -Wa,-muse-unaligned-vector-move")
        endif()
    endif()
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES
        COMPILE_FLAGS "${GSCOPE_AVX2_FLAGS}" COMPILE_OPTIONS "${GSCOPE_KERNEL_OPTIONS}")
    set_source_files_properties(src/kernels_avx512.cpp PROPERTIES
        COMPILE_FLAGS "${GSCOPE_AVX512_FLAGS}" COMPILE_OPTIONS "${GSCOPE_KERNEL_OPTIONS}")
endif()
if(GSCOPE_ARM64)
    list(APPEND GSCOPE_PATHS "ARM64 (NEON)")
endif()
if(NOT GSCOPE_PATHS)
    set(GSCOPE_PATHS "${CMAKE_SYSTEM_PROCESSOR} (plain C++)")
endif()
set(GSCOPE_SYSTEM "${CMAKE_SYSTEM_NAME}")
if(APPLE)
    set(GSCOPE_SYSTEM "macOS")
endif()
string(REPLACE ";" " and " GSCOPE_PATHS "${GSCOPE_PATHS}")
message(STATUS "GarudaScope: building for ${GSCOPE_SYSTEM}, ${GSCOPE_PATHS}")

if(GSCOPE_ENABLE_OPENCL)
    foreach(library ${GSCOPE_LIBRARIES})
        target_sources(${library} PRIVATE src/opencl_backend.cpp)
        target_compile_definitions(${library} PRIVATE GSCOPE_HAVE_OPENCL)
        target_link_libraries(${library} PRIVATE ${CMAKE_DL_LIBS})
    endforeach()
endif()

if(GSCOPE_ENABLE_CUDA)
    if(CMAKE_VERSION VERSION_LESS 3.18)
        message(FATAL_ERROR "GSCOPE_ENABLE_CUDA needs CMake 3.18 or later")
    endif()
    enable_language(CUDA)
    foreach(library ${GSCOPE_LIBRARIES})
        target_sources(${library} PRIVATE src/cuda_backend.cu)
        target_compile_definitions(${library} PRIVATE GSCOPE_HAVE_CUDA)
        target_compile_features(${library} PRIVATE cuda_std_17)
        # No fused multiply-add, so the GPU gives the same numbers as the CPU.
        target_compile_options(${library} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
        set_target_properties(${library} PROPERTIES CUDA_EXTENSIONS OFF)
    endforeach()
endif()

if(GSCOPE_BUILD_CLI)
    add_executable(garudascope-cli cli/main.cpp cli/input.cpp cli/report.cpp)
    set_target_properties(garudascope-cli PROPERTIES OUTPUT_NAME garudascope)
    target_link_libraries(garudascope-cli PRIVATE ${GSCOPE_MAIN})
    # The installed program finds a shared library in the folder next to its own.
    file(RELATIVE_PATH GSCOPE_BIN_TO_LIB "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
    if(GSCOPE_MAIN_SHARED AND APPLE)
        set_target_properties(garudascope-cli PROPERTIES INSTALL_RPATH "@loader_path/${GSCOPE_BIN_TO_LIB}")
    elseif(GSCOPE_MAIN_SHARED AND NOT WIN32)
        set_target_properties(garudascope-cli PROPERTIES INSTALL_RPATH "$ORIGIN/${GSCOPE_BIN_TO_LIB}")
    endif()
    if(MSVC)
        # The library and the tool share a name, so keep their .lib files apart.
        set_target_properties(garudascope-cli PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/cli)
        target_compile_options(garudascope-cli PRIVATE /W4 /utf-8)
        target_compile_definitions(garudascope-cli PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(garudascope-cli PRIVATE -Wall -Wextra)
    endif()
    if(WIN32)
        # The icon of the program file.
        enable_language(RC)
        file(WRITE ${PROJECT_BINARY_DIR}/garudascope.rc "1 ICON \"${PROJECT_SOURCE_DIR}/assets/garudascope.ico\"\n")
        target_sources(garudascope-cli PRIVATE ${PROJECT_BINARY_DIR}/garudascope.rc)
    endif()
    install(TARGETS garudascope-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

install(TARGETS ${GSCOPE_LIBRARIES} EXPORT GarudaScopeTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/garudascope DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE LICENSING.md DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/garudascope)

# The Python package (pyproject.toml) carries one plain library file next to its modules.
if(SKBUILD)
    set_target_properties(garudascope PROPERTIES VERSION "" SOVERSION "" NO_SONAME ON)
    if(MSVC)
        # The C++ runtime is not part of Python, so build it in.
        set_target_properties(garudascope PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
    endif()
    install(TARGETS garudascope COMPONENT python
        LIBRARY DESTINATION garudascope COMPONENT python NAMELINK_SKIP
        RUNTIME DESTINATION garudascope COMPONENT python
        ARCHIVE DESTINATION garudascope COMPONENT python-unused)
endif()

# For find_package(GarudaScope) and pkg-config.
include(CMakePackageConfigHelpers)
set(GSCOPE_PACKAGE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/GarudaScope)
install(EXPORT GarudaScopeTargets NAMESPACE GarudaScope:: DESTINATION ${GSCOPE_PACKAGE_DIR})
configure_package_config_file(cmake/GarudaScopeConfig.cmake.in ${PROJECT_BINARY_DIR}/GarudaScopeConfig.cmake
    INSTALL_DESTINATION ${GSCOPE_PACKAGE_DIR})
write_basic_package_version_file(${PROJECT_BINARY_DIR}/GarudaScopeConfigVersion.cmake COMPATIBILITY SameMajorVersion)
install(FILES ${PROJECT_BINARY_DIR}/GarudaScopeConfig.cmake ${PROJECT_BINARY_DIR}/GarudaScopeConfigVersion.cmake
    DESTINATION ${GSCOPE_PACKAGE_DIR})

foreach(dir LIBDIR INCLUDEDIR)
    if(IS_ABSOLUTE "${CMAKE_INSTALL_${dir}}")
        set(GSCOPE_PC_${dir} "${CMAKE_INSTALL_${dir}}")
    else()
        set(GSCOPE_PC_${dir} "\${prefix}/${CMAKE_INSTALL_${dir}}")
    endif()
endforeach()
# What a C program needs to link the static library: the C++ runtime and threads.
set(GSCOPE_PC_PRIVATE ${CMAKE_CXX_IMPLICIT_LINK_LIBRARIES})
list(FILTER GSCOPE_PC_PRIVATE INCLUDE REGEX "^(stdc\\+\\+|c\\+\\+|m)$")
list(TRANSFORM GSCOPE_PC_PRIVATE PREPEND "-l")
list(APPEND GSCOPE_PC_PRIVATE ${CMAKE_THREAD_LIBS_INIT})
if(GSCOPE_ENABLE_OPENCL AND CMAKE_DL_LIBS)
    list(APPEND GSCOPE_PC_PRIVATE -l${CMAKE_DL_LIBS})
endif()
list(REMOVE_DUPLICATES GSCOPE_PC_PRIVATE)
string(REPLACE ";" " " GSCOPE_PC_PRIVATE "${GSCOPE_PC_PRIVATE}")
set(GSCOPE_PC_DEFINES "")
if(BUILD_SHARED_LIBS AND NOT GSCOPE_BUILD_BOTH)
    set(GSCOPE_PC_DEFINES " -DGSCOPE_SHARED")
endif()
configure_file(cmake/garudascope.pc.in ${PROJECT_BINARY_DIR}/garudascope.pc @ONLY)
install(FILES ${PROJECT_BINARY_DIR}/garudascope.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

if(GSCOPE_BUILD_EXAMPLES)
    enable_language(C)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(X264 REQUIRED IMPORTED_TARGET x264)
    add_executable(x264_encode examples/x264_encode.c)
    target_compile_features(x264_encode PRIVATE c_std_99)
    target_link_libraries(x264_encode PRIVATE ${GSCOPE_MAIN} PkgConfig::X264)
endif()

if(GSCOPE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
