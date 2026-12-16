#pragma once
// Scalar-type support and evaluation status of the candidate (B) EOS. WP L2-C (issue #54).

#include <cmath>
#include <complex>
#include <concepts>
#include <limits>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/euler/eos.hpp"

namespace stdg::eos::surrogate_b {

/// Outcome of an evaluation (T3 D10.4; ADR 0019 Sect. 2). One status type is shared by
/// stdg::eos and stdg::euler (ADR 0019): this is stdg::euler::eos_status, with the integer
/// values of the table format (0, 1, 2) and "worst of" the maximum (stdg::euler::worst).
///   in_table  all reference coordinates of every active patch lie in [-1, 1]; admissible;
///   extended  at least one coordinate lies in a declared extension interval; admissible
///             and reported;
///   invalid   inadmissible: a coordinate lies beyond a declared interval, or T <= 0,
///             c^2 <= 0, a non-finite result, or (inverse functions only) no unique solution
///             on the declared set, or c_v <= 0 at the solution of e_B(rho, T) = e (no local
///             inverse T(rho, e), T3 R4.4(3)).
/// The sign of p is not a condition (ADR 0019 Sect. 1): p <= 0 is admissible wherever the
/// EOS is valid. Loss of thermodynamic stability (c_v <= 0 or (dp/drho)_T <= 0) at a state
/// that is not invalid is the reported indicator of ADR 0019, not a status (field
/// `stability_lost` of natural_state and state, thermo.hpp). The conditions are table
/// geometry and exact sign conditions; there is no margin or threshold (PLAN.md D16). All
/// numerical outputs of an invalid evaluation are NaN.
using status = euler::eos_status;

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
