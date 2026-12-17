#pragma once
// Scalar types for the heat-structure kernels. Owner: WP-HS (issue #96).
//
// Every residual kernel of stdg::heat is written once, templated on the scalar type S:
//   * S = real                 values;
//   * S = std::complex<real>   complex-step verification of the Jacobian (tests);
//   * S = dual<n>              exact forward-mode derivatives in n directions (the Jacobian
//                              blocks and J v of the slab component).
// Branches (safeguard factor, table extension, laminar/turbulent blend clamp) are decided on
// the real part and differentiated on the active branch ("frozen", T1 C10).
// dual<n> is stdg::euler::dual (one dual type in the project); it provides value() and
// log() for ADL so that the EOS surrogate A runtime (stdg::eos::surrogate_a, "any scalar X")
// accepts it.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"

namespace stdg::heat {

using cplx = std::complex<real>;

// One forward-mode dual type in the project (review of PR #118, N2): stdg::euler::dual, with
// its arithmetic, log/exp/sqrt/atan/pow and chain found by ADL.
using euler::chain;
using euler::dual;
using euler::is_dual;
using euler::is_dual_v;
using euler::value;
[[nodiscard]] inline real value(const cplx& x) noexcept { return x.real(); }

// ---- generic math (real, complex, dual) ---------------------------------------------------
template <class S>
[[nodiscard]] inline S s_exp(const S& x) {
  using std::exp;
  return exp(x);
}
template <class S>
[[nodiscard]] inline S s_log(const S& x) {
  using std::log;
  return log(x);
}
template <class S>
[[nodiscard]] inline S s_sqrt(const S& x) {
  using std::sqrt;
  return sqrt(x);
}
template <class S>
[[nodiscard]] inline S s_atan(const S& x) {
  using std::atan;
  return atan(x);
}
/// x^p for x > 0 (real exponent).
template <class S>
[[nodiscard]] inline S s_pow(const S& x, real p) {
  if constexpr (std::is_same_v<S, real>) {
    return std::pow(x, p);
  } else if constexpr (std::is_same_v<S, cplx>) {
    return std::exp(p * std::log(x));
  } else {
    return pow(x, p);
  }
}
/// |x| differentiated on the active branch (sign of the real part).
template <class S>
[[nodiscard]] inline S s_abs(const S& x) {
  return value(x) < 0 ? S(-1.0) * x : x;
}

}  // namespace stdg::heat
