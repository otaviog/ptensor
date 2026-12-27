# ptensor View desktop app: build, install and package.
#
# Enabled from the root with -DBUILD_VIEW_APP=ON. The app itself is built by
# bun/electrobun (see cmake/build_bundle.cmake); CMake only drives that build,
# installs the resulting bundle and wraps it with CPack.
#
# Install components:
#   view         what `cmake --install` puts on the system
#   view_bundle  macOS only: the bare .app, for the drag-and-drop DMG

find_program(BUN_EXECUTABLE bun REQUIRED)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/package.json" _view_package_json)
string(JSON PTENSOR_VIEW_VERSION GET "${_view_package_json}" version)

set(_view_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(_ptensor_ts "${_view_root}/../ptensor-ts")
set(_bundle_dir "${CMAKE_CURRENT_BINARY_DIR}/bundle")
set(_bundle_stamp "${CMAKE_CURRENT_BINARY_DIR}/bundle.stamp")

file(GLOB_RECURSE _view_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*"
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/*"
    "${_view_root}/packages/view/src/*"
    "${_view_root}/packages/view/scripts/*"
    "${_view_root}/packages/tlog/src/*"
    "${_ptensor_ts}/src/*")

add_custom_command(
    OUTPUT "${_bundle_stamp}"
    COMMAND ${CMAKE_COMMAND}
        "-DBUN=${BUN_EXECUTABLE}"
        "-DDESKTOP_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DOUT_DIR=${_bundle_dir}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_bundle.cmake"
    COMMAND ${CMAKE_COMMAND} -E touch "${_bundle_stamp}"
    DEPENDS
        ${_view_sources}
        "${CMAKE_CURRENT_SOURCE_DIR}/package.json"
        "${CMAKE_CURRENT_SOURCE_DIR}/electrobun.config.ts"
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_bundle.cmake"
        "${_view_root}/bun.lock"
        "${CMAKE_SOURCE_DIR}/docs/icon-light.png"
    COMMENT "Building ptensor View desktop app"
    USES_TERMINAL
    VERBATIM)
add_custom_target(ptensor_view_app ALL DEPENDS "${_bundle_stamp}")

if(APPLE)
    # Relative paths land under the install prefix. Set it to /Applications to
    # have the app show up in Launchpad and Spotlight.
    set(PTENSOR_VIEW_APP_DIR "Applications" CACHE STRING
        "Where `install` puts ptensor View.app")

    install(DIRECTORY "${_bundle_dir}/ptensor View.app"
        DESTINATION "${PTENSOR_VIEW_APP_DIR}"
        USE_SOURCE_PERMISSIONS
        COMPONENT view)
    install(DIRECTORY "${_bundle_dir}/ptensor View.app"
        DESTINATION .
        USE_SOURCE_PERMISSIONS
        COMPONENT view_bundle
        EXCLUDE_FROM_ALL)

    set(_view_package_component view_bundle)
    set(CPACK_GENERATOR DragNDrop)
elseif(UNIX)
    # electrobun names the bundle after the app name with the spaces removed.
    # The .desktop file it writes points at a bare `launcher`, so ours is
    # installed instead.
    install(DIRECTORY "${_bundle_dir}/ptensorView/"
        DESTINATION lib/ptensor-view
        USE_SOURCE_PERMISSIONS
        COMPONENT view
        PATTERN "*.desktop" EXCLUDE)
    install(PROGRAMS cmake/ptensor-view.sh
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        RENAME ptensor-view
        COMPONENT view)
    install(FILES cmake/ptensor-view.desktop
        DESTINATION ${CMAKE_INSTALL_DATADIR}/applications
        COMPONENT view)
    install(FILES "${_bundle_dir}/ptensorView/Resources/appIcon.png"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor/512x512/apps
        RENAME ptensor-view.png
        COMPONENT view)

    set(_view_package_component view)
    set(CPACK_GENERATOR "DEB;TGZ")
    set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
    set(CPACK_DEBIAN_PACKAGE_SECTION devel)
    # The launcher loads the system WebKitGTK; nothing else is linked in.
    set(CPACK_DEBIAN_PACKAGE_DEPENDS
        "libgtk-3-0, libwebkit2gtk-4.1-0, libayatana-appindicator3-1")
else()
    message(FATAL_ERROR "BUILD_VIEW_APP: packaging is only set up for Linux and macOS")
endif()

# Package only the viewer, not the ptensor library the same build tree holds.
# The config goes to its own file for the same reason:
#   cpack --config <build dir>/CPackViewConfig.cmake
set(CPACK_INSTALL_CMAKE_PROJECTS
    "${CMAKE_BINARY_DIR};${CMAKE_PROJECT_NAME};${_view_package_component};/")
set(CPACK_OUTPUT_CONFIG_FILE "${CMAKE_BINARY_DIR}/CPackViewConfig.cmake")
set(CPACK_SOURCE_OUTPUT_CONFIG_FILE "${CMAKE_BINARY_DIR}/CPackViewSourceConfig.cmake")
set(CPACK_PACKAGE_NAME ptensor-view)
set(CPACK_PACKAGE_VENDOR ptensor)
set(CPACK_PACKAGE_VERSION "${PTENSOR_VIEW_VERSION}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY
    "Desktop app for displaying tensors streamed by the p10::tlog module")
set(CPACK_PACKAGE_CONTACT "Otavio Gomes")
set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/otaviog/ptensor")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_SOURCE_DIR}/LICENSE")
set(CPACK_STRIP_FILES OFF)
include(CPack)
