#include "io/capture_permission.hpp"

#include <string_view>

namespace p10::media {

std::string_view to_string(CapturePermission permission) {
    switch (permission) {
        case CapturePermission::Granted:
            return "granted";
        case CapturePermission::Denied:
            return "denied";
        case CapturePermission::Restricted:
            return "restricted";
        case CapturePermission::NotDetermined:
            return "not determined";
    }
    return "unknown";
}

#ifndef __APPLE__
// macOS implementations live in capture_permission_avf.mm.

CapturePermission get_capture_permission(CaptureDeviceKind /*kind*/) {
    return CapturePermission::Granted;
}

CapturePermission request_capture_permission(CaptureDeviceKind /*kind*/) {
    return CapturePermission::Granted;
}
#endif

}  // namespace p10::media
