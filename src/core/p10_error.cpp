#include "p10_error.hpp"

#include <cerrno>
#include <cstring>

#include "detail/panic.hpp"

#ifdef PTENSOR_HAS_WINDOWS_H
    #include <Windows.h>

    #include <system_error>
#endif

namespace p10 {

P10Error P10Error::from_assert(std::string_view message, std::string_view file, int line) {
    return P10Error(
        AssertionError,
        std::string(message) + " (" + std::string(file) + ":" + std::to_string(line) + ")"
    );
}

#ifdef PTENSOR_HAS_WINDOWS_H
P10Error P10Error::from_win32_error(unsigned long error_code) {
    if (error_code == ERROR_SUCCESS) {
        return P10Error::Ok;
    }
    std::error_code ec(error_code, std::system_category());
    return P10Error::OsError << ec.message();
}
#endif

P10Error P10Error::current_os_error() {
#ifdef PTENSOR_HAS_WINDOWS_H
    return from_win32_error(GetLastError());
#else
    return P10Error::OsError << std::strerror(errno);
#endif
}

std::string P10Error::to_string() const {
    std::string str;
    switch (code_) {
        case Ok:
            str = "No error";
            break;
        case UnknownError:
            str = "Unknown error";
            break;
        case AssertionError:
            str = "Assertion error";
            break;
        case InvalidArgument:
            str = "Invalid argument";
            break;
        case InvalidOperation:
            str = "Invalid operation";
            break;
        case OutOfMemory:
            str = "Out of memory";
            break;
        case OutOfRange:
            str = "Out of range";
            break;
        case NotImplemented:
            str = "Not implemented";
            break;
        case OsError:
            str = "OS error";
            break;
        case IoError:
            str = "IO error";
            break;
        default:
            str = "Unknown";
            break;
    }

    if (message_.empty()) {
        return str;
    }

    return str + ": " + message_;
}

void P10Error::expect(const std::string& message) const {
    if (is_error()) {
        detail::panic(message + " - " + to_string());
    }
}

}  // namespace p10
