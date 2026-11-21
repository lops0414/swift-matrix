module;
#include <np/platform.hpp>

export module np:core;
import std;

// C typedefs used by the legacy headers; `import std;` only exposes them as
// std::* names, not in the global namespace.
using std::size_t;
using std::ptrdiff_t;
using std::uint32_t;
using std::uint64_t;

// The headers are the module's raw material. Only declarations explicitly
// marked `export` below/in the headers are part of the public module API;
// np::detail and libcmaes::detail stay internal.
#include <np/matrix.hpp>
#include <np/linalg.hpp>
#include <np/eigen_selfadjoint.hpp>
#include <np/mat_view.hpp>
#include <np/compat.hpp>
#include <libcmaes/cmaes.hpp>