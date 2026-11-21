#pragma once
#ifndef NP_COMPAT_HPP
#define NP_COMPAT_HPP

// Umbrella header for the NumPy-compatible numeric facade.
//
// Scope of this compatibility layer: dense numeric arrays with compile-time
// element types. Runtime dtype objects, ndarray view/strides semantics, masked
// arrays, datetime/string/object arrays and I/O are intentionally not modeled.
#include <np/compat/math.hpp>
#include <np/compat/reductions.hpp>
#include <np/compat/manipulation.hpp>
#include <np/compat/linalg.hpp>
#include <np/compat/fft.hpp>
#include <np/compat/random.hpp>
#include <np/compat/polynomial.hpp>
#include <np/compat/extras.hpp>
#include <np/compat/extras2.hpp>
#include <np/compat/random_extra.hpp>
#include <np/compat/extras3.hpp>
#include <np/compat/extras4.hpp>
#include <np/compat/extras5.hpp>
#include <np/compat/extras6.hpp>
#include <np/compat/view_algorithms.hpp>
#include <np/compat/view_manipulation.hpp>
#include <np/compat/view_linalg.hpp>
#include <np/compat/view_fft_poly.hpp>
#include <np/compat/view_extras.hpp>

#endif // NP_COMPAT_HPP
