#pragma once
#ifndef LIBCMAES_LLOGGING_H
#define LIBCMAES_LLOGGING_H

#ifdef ERROR
#undef ERROR
#endif
#ifdef INFO
#undef INFO
#endif
#ifdef WARNING
#undef WARNING
#endif
#ifdef FATAL
#undef FATAL
#endif

namespace libcmaes {

inline const std::string INFO = "INFO";
inline const std::string WARNING = "WARNING";
inline const std::string ERROR = "ERROR";
inline const std::string FATAL = "FATAL";

inline std::ostream& null_stream() { static std::ostream stream(nullptr); return stream; }

inline std::ostream& LOG(const std::string& severity, std::ostream& out = std::cout) {
    out << severity << " - ";
    return out;
}

inline std::ostream& LOG_IF(const std::string& severity, bool condition, std::ostream& out = std::cout) {
    return condition ? LOG(severity, out) : null_stream();
}

} // namespace libcmaes

#endif