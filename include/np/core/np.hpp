module;

#include <cassert>
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

export module np;
import std;

using std::size_t;
using std::ptrdiff_t;
using std::uint32_t;
using std::uint64_t;

#include <np/core/execution.hpp>
#include <np/core/matrix.hpp>
#include <np/core/linalg.hpp>
#include <np/core/compat.hpp>
#include <libcmaes/cmaes.hpp>

namespace np {

export inline constexpr int compat_module_version = 1;
export inline constexpr int cmaes_module_version = 1;

} // namespace np
