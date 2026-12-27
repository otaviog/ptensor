#pragma once

#include <string_view>

namespace p10::media {

/// Kind of capture device guarded by an OS privacy permission.
enum class CaptureDeviceKind { Video, Audio };

/// OS privacy permission state for capturing from a device kind.
enum class CapturePermission {
    Granted,  ///< The process may capture from the device.
    Denied,  ///< The user refused access; only the OS settings can change it.
    Restricted,  ///< Access is blocked by policy (e.g. parental controls, MDM).
    NotDetermined  ///< The user was never asked; request_capture_permission() prompts.
};

/// Human-readable name of a permission state (e.g. "denied").
std::string_view to_string(CapturePermission permission);

/// Query the OS permission state for `kind` without prompting.
///
/// Platforms without a privacy gate (Linux, Windows) report Granted; device
/// open errors surface from the capture backend instead.
CapturePermission get_capture_permission(CaptureDeviceKind kind);

/// Ask the OS for permission to capture from `kind`, blocking until answered.
///
/// Shows the system prompt only when the state is NotDetermined; otherwise it
/// returns the current state immediately. The answer is delivered on a
/// background dispatch queue, so calling this from the main thread is safe.
CapturePermission request_capture_permission(CaptureDeviceKind kind);

}  // namespace p10::media
