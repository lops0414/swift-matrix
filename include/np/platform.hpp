#pragma once

// Non-standard platform/compiler preamble for the module interface unit.
// Standard library is provided exclusively by `import std;`.
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <cassert>

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif