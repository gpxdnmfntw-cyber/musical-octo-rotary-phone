#pragma once
// Scalar-type support and evaluation status of the candidate (B) EOS. WP L2-C (issue #54).

#include <cmath>
#include <complex>
#include <concepts>
#include <limits>
#include <type_traits>

#include "stdg/core.hpp"

namespace stdg::eos::surrogate_b {

/// Outcome of an evaluation (T3 D10.4). Ordered: a combined evaluation takes the worse.
///   in_table  all reference coordinates of every active patch lie in [-1, 1];
///   extended  at least one coordinate lies in a declared extension interval;
///   invalid   a coordinate lies beyond a declared interval, or T <= 0, c_v <= 0, c^2 <= 0,
///             a non-finite result, or no solution of e_B(rho, T) = e on the declared set.
/// The conditions are table geometry and exact sign conditions; there is no margin or
/// threshold (PLAN.md D16). All numerical outputs of an invalid evaluation are NaN.
enum class status : unsigned char { in_table = 0, extended = 1, invalid = 2 };

[[nodiscard]] constexpr status worse(status a, status b) noexcept { return a < b ? b : a; }

namespace detail {
template <class S>
struct is_complex : std::false_type {};
template <class R>
struct is_complex<std::complex<R>> : std::true_type {};
}  // namespace detail

/// Real value of a scalar: the number itself, the real part of a complex number, or
/// value(s) found by argument-dependent lookup (dual numbers). Branches (zone location,
/// clamping, status) depend on this value only.
template <class S>
[[nodiscard]] constexpr real value_of(const S& s) noexcept {
  if constexpr (std::is_arithmetic_v<S>) {
    return static_cast<real>(s);
  } else if constexpr (detail::is_complex<S>::value) {
    return static_cast<real>(s.real());
  } else {
    return static_cast<real>(value(s));
  }
}

/// Natural logarithm of a scalar. For real and complex numbers std::log; for any other
/// type (dual numbers, whose non-real part is nilpotent) the expansion about the real
/// value, exact up to third order in the non-real part, so that the type needs no log.
template <class S>
[[nodiscard]] S log_of(const S& x) noexcept {
  if constexpr (std::is_arithmetic_v<S> || detail::is_complex<S>::value) {
    using std::log;
    return log(x);
  } else {
    const real v = value_of(x);
    const S t = (x - v) * (real{1} / v);
    return std::log(v) + t * (real{1} - t * (real{0.5} - t * (real{1} / real{3})));
  }
}

inline constexpr real nan_v = std::numeric_limits<real>::quiet_NaN();

}  // namespace stdg::eos::surrogate_b
