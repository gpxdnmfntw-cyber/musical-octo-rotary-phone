#pragma once
// Scalar layer of the two-phase closures. Owner: WP-CLOS (issue #92).
//
// Every closure kernel is written once, templated on the scalar S:
//   real                  values;
//   std::complex<real>    complex-step verification of the derivatives (tests);
//   stdg::euler::dual<n>  exact forward-mode derivatives (Jacobian columns).
// Branches (the positive part x_+, |u|, the laminar/turbulent blend of the Nusselt function,
// the small-Re shortcut of the friction factor) are decided on the real part and
// differentiated on the active branch (T1 C10). The closures are C^1 at every branch point
// where T9 claims it (docs/closures.md, "Smoothness"), so the frozen branch gives the
// derivative of the function there.
//
// The helpers are those of stdg::heat (one set of scalar functions for the wall closures,
// which call heat::nusselt).

#include <cmath>
#include <complex>
#include <type_traits>

#include "stdg/core.hpp"
#include "stdg/heat/scalar.hpp"

namespace stdg::closures {

using heat::cplx;
using heat::dual;
using heat::is_dual_v;
using heat::s_abs;
using heat::s_exp;
using heat::s_log;
using heat::s_pow;
using heat::s_sqrt;
using heat::value;

/// The positive part x_+ = max(x, 0), branch on the real part (derivative 1 for x > 0, 0 else).
template <class S>
[[nodiscard]] inline S pos(const S& x) {
  return value(x) > 0 ? x : S(0.0);
}

/// A scalar with value v and derivative dv_da a' + dv_db b' (real, complex, dual).
/// Complex: first-order complex-step continuation, imag = dv_da Im a + dv_db Im b.
template <class S>
[[nodiscard]] inline S lift2(real v, real dv_da, real dv_db, const S& a, const S& b) {
  if constexpr (std::is_same_v<S, real>) {
    (void)dv_da;
    (void)dv_db;
    (void)a;
    (void)b;
    return v;
  } else if constexpr (std::is_same_v<S, cplx>) {
    return cplx(v, dv_da * a.imag() + dv_db * b.imag());
  } else {
    return euler::chain2(v, dv_da, dv_db, a, b);
  }
}

/// True iff the real part (value) of x is finite.
template <class S>
[[nodiscard]] inline bool finite(const S& x) {
  return std::isfinite(value(x));
}

}  // namespace stdg::closures
