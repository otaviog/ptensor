# Builds the desktop app with bun/electrobun and unpacks the plain app bundle.
#
#   cmake -DBUN=<bun> -DDESKTOP_DIR=<this package> -DOUT_DIR=<dir> -P build_bundle.cmake
#
# A stable electrobun build leaves two things behind: a self-extracting wrapper
# (which installs into the user's home on first run) and, in artifacts/, a
# tar.zst of the app bundle itself. The second is what a system install wants,
# so it is extracted into OUT_DIR:
#
#   macOS: OUT_DIR/ptensor View.app
#   Linux: OUT_DIR/ptensorView/{bin,lib,Resources}

foreach(_var BUN DESKTOP_DIR OUT_DIR)
    if(NOT DEFINED ${_var})
        message(FATAL_ERROR "build_bundle.cmake: ${_var} is not set")
    endif()
endforeach()

get_filename_component(VIEW_ROOT "${DESKTOP_DIR}/../.." ABSOLUTE)
get_filename_component(PTENSOR_TS_DIR "${VIEW_ROOT}/../ptensor-ts" ABSOLUTE)

function(run_bun _dir)
    execute_process(
        COMMAND "${BUN}" ${ARGN}
        WORKING_DIRECTORY "${_dir}"
        RESULT_VARIABLE _result)
    if(NOT _result EQUAL 0)
        string(REPLACE ";" " " _args "${ARGN}")
        message(FATAL_ERROR "bun ${_args} failed in ${_dir} (exit code ${_result})")
    endif()
endfunction()

# `run --bun` makes the `node` the package scripts call resolve to bun, so node
# does not have to be installed alongside it.
run_bun("${PTENSOR_TS_DIR}" install --frozen-lockfile)
run_bun("${PTENSOR_TS_DIR}" run --bun build)
run_bun("${VIEW_ROOT}" install --frozen-lockfile)
run_bun("${VIEW_ROOT}" run --bun build/view)
run_bun("${VIEW_ROOT}" run --bun build/tlog)
run_bun("${DESKTOP_DIR}" run --bun build --env=stable)

file(GLOB _tarballs "${DESKTOP_DIR}/artifacts/stable-*-ptensorView*.tar.zst")
list(LENGTH _tarballs _count)
if(NOT _count EQUAL 1)
    message(FATAL_ERROR
        "Expected one app tarball in ${DESKTOP_DIR}/artifacts, found ${_count}: ${_tarballs}")
endif()

file(REMOVE_RECURSE "${OUT_DIR}")
file(MAKE_DIRECTORY "${OUT_DIR}")
file(ARCHIVE_EXTRACT INPUT "${_tarballs}" DESTINATION "${OUT_DIR}")
message(STATUS "ptensor View bundle unpacked into ${OUT_DIR}")
