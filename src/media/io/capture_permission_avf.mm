#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>

#include "io/capture_permission.hpp"

namespace p10::media {

namespace {

    AVMediaType to_av_media_type(CaptureDeviceKind kind) {
        return kind == CaptureDeviceKind::Video ? AVMediaTypeVideo : AVMediaTypeAudio;
    }

    CapturePermission from_av_status(AVAuthorizationStatus status) {
        switch (status) {
            case AVAuthorizationStatusAuthorized:
                return CapturePermission::Granted;
            case AVAuthorizationStatusDenied:
                return CapturePermission::Denied;
            case AVAuthorizationStatusRestricted:
                return CapturePermission::Restricted;
            case AVAuthorizationStatusNotDetermined:
                return CapturePermission::NotDetermined;
        }
        return CapturePermission::Denied;
    }

}  // namespace

CapturePermission get_capture_permission(CaptureDeviceKind kind) {
    @autoreleasepool {
        return from_av_status([AVCaptureDevice
            authorizationStatusForMediaType:to_av_media_type(kind)]);
    }
}

CapturePermission request_capture_permission(CaptureDeviceKind kind) {
    const CapturePermission current = get_capture_permission(kind);
    if (current != CapturePermission::NotDetermined) {
        return current;
    }

    // The completion handler runs on an arbitrary dispatch queue, so blocking
    // the caller on a semaphore is safe and keeps the API synchronous.
    __block bool granted = false;
    dispatch_semaphore_t answered = dispatch_semaphore_create(0);
    @autoreleasepool {
        [AVCaptureDevice requestAccessForMediaType:to_av_media_type(kind)
                                 completionHandler:^(BOOL ok) {
                                   granted = ok == YES;
                                   dispatch_semaphore_signal(answered);
                                 }];
    }
    dispatch_semaphore_wait(answered, DISPATCH_TIME_FOREVER);
    dispatch_release(answered);
    return granted ? CapturePermission::Granted : CapturePermission::Denied;
}

}  // namespace p10::media
