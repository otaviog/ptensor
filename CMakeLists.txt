cmake_minimum_required(VERSION 3.27)

# vcpkg reads its macOS triplet from CMAKE_OSX_ARCHITECTURES while the toolchain
# runs inside project(). Left empty it cannot tell arm64 from x86_64, warns
# "Unable to determine target architecture" and continues *without vcpkg*, so
# every dependency (Catch2 first) then fails to be found. Default it to the
# host's architecture; an explicit -DCMAKE_OSX_ARCHITECTURES still wins.
if(CMAKE_HOST_APPLE AND NOT CMAKE_OSX_ARCHITECTURES)
  # OS_PLATFORM, not CMAKE_HOST_SYSTEM_PROCESSOR: the latter is only filled in
  # by project(), which is exactly what we are ahead of here.
  cmake_host_system_information(RESULT _host_arch QUERY OS_PLATFORM)
  set(CMAKE_OSX_ARCHITECTURES "${_host_arch}"
      CACHE STRING "Architectures to build for on macOS" FORCE)
endif()

project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set_property(GLOBAL PROPERTY USE_FOLDERS On)

# Configure installation directories
include(GNUInstallDirs)

# Create compile_commands.json
include("./cmake/export_compile_commands.cmake")
include("./cmake/ptensor_target_options.cmake")

# OpenMP powers TileExecution::PARALLEL in the simd tiler. Apple clang does not
# ship an OpenMP runtime, so point FindOpenMP at brew's libomp before probing.
if(APPLE AND NOT DEFINED OpenMP_CXX_FLAGS)
    execute_process(
        COMMAND brew --prefix libomp
        OUTPUT_VARIABLE LIBOMP_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(LIBOMP_PREFIX AND EXISTS "${LIBOMP_PREFIX}/lib/libomp.dylib")
        set(OpenMP_CXX_FLAGS "-Xclang -fopenmp -I${LIBOMP_PREFIX}/include")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib")
    endif()
endif()
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP enabled for parallel tiling")
else()
    message(STATUS "OpenMP not found; TileExecution::PARALLEL runs sequentially")
endif()

find_package(zstd CONFIG REQUIRED)
  
set(BUILD_TESTS OFF CACHE BOOL "Build tests")
if(BUILD_TESTS)
    find_package(Catch2 CONFIG REQUIRED)
    find_package(trompeloeil CONFIG REQUIRED)
    include(CTest)
    include(Catch)
    enable_testing()

    find_package(Threads REQUIRED)
    find_package(benchmark CONFIG REQUIRED)
endif()

set(BUILD_APPS OFF CACHE BOOL "Build applications")
if (BUILD_APPS)
  find_package(CLI11 CONFIG REQUIRED)
endif()

set(PTENSOR_INSTALL_LIB_DIR $<IF:$<CONFIG:Debug>,debug/lib,lib>)
set(PTENSOR_INSTALL_BIN_DIR $<IF:$<CONFIG:Debug>,debug/bin,bin>)

if (WIN32)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/out/Debug)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/out/Release)

    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/out/Debug)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/out/Release)

    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/out/Debug)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/out/Release)
endif(WIN32)

add_subdirectory(src)
if (BUILD_TESTS)
  add_subdirectory(tests)
 endif (BUILD_TESTS)

if (EMSCRIPTEN)
    add_subdirectory(platforms/wasm)
endif()

set(BUILD_VIEW_APP OFF CACHE BOOL "Build, install and package the ptensor View desktop app (requires bun)")
if (BUILD_VIEW_APP)
    add_subdirectory(bindings/typescript/ptensor-view/packages/desktop)
endif()

# Install the prebuilt VS Code extension .vsix alongside the library, if present.
# Build it first with `just vscode-package` (writes build/ptensor-vscode.vsix).
# The existence check runs at install time, so the .vsix can be built after
# configuring; it is simply skipped when the file is absent.
set(_PTENSOR_VSIX ${CMAKE_SOURCE_DIR}/build/ptensor-vscode.vsix)
install(CODE "
    if (EXISTS \"${_PTENSOR_VSIX}\")
        file(INSTALL \"${_PTENSOR_VSIX}\"
             DESTINATION \"\${CMAKE_INSTALL_PREFIX}/share/ptensor\")
    else()
        message(STATUS \"ptensor-vscode .vsix not found, skipping (build with: just vscode-package)\")
    endif()
")

# Create and install the config files
# The export will generate ptensorTargets.cmake and configuration-specific files
# like ptensorTargets-debug.cmake and ptensorTargets-release.cmake
install(EXPORT ptensorTargets
    FILE ptensorTargets.cmake
    NAMESPACE p10::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ptensor
)

# Create the config file. vcpkg.json holds the version (see `just set-version`).
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/vcpkg.json" _PTENSOR_MANIFEST)
string(JSON PTENSOR_VERSION GET "${_PTENSOR_MANIFEST}" version)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    ptensorConfigVersion.cmake
    VERSION ${PTENSOR_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ptensorConfig.cmake.in
    ptensorConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ptensor
)

# Install the config files
install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/ptensorConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/ptensorConfigVersion.cmake
    DESTINATION
        ${CMAKE_INSTALL_LIBDIR}/cmake/ptensor
)
