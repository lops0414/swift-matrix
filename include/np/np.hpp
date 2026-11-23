export module np;

export import :core;
export import :compat;
export import :cmaes;

module :private;

namespace np::module_private {

inline constexpr int private_sentinel = 0;

} // namespace np::module_private