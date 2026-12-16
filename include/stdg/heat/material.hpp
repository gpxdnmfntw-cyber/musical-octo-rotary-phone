#pragma once
// Solid material model of a heat-structure layer: conductivity k(T) and volumetric heat
// capacity rho c_p(T) as Chebyshev series in T, the volumetric enthalpy e(T) as their exact
// antiderivative, and the inverse T = Theta(H). Owner: WP-HS (issue #96).
//
// T5 §7: the wall unknown is the volumetric enthalpy H = e(T) = int_{T_lo}^T rho c_p.
// Outside the fitted range [T_lo, T_hi] the material is extended as T5 prescribes: e linear
// with the end value of rho c_p, k constant with its end value. Then e is C^1 and strictly
// increasing on the whole real line (rho c_p > 0 is checked at construction on the CGL
// grid), Theta is globally defined and evaluated by a bracketed Newton iteration.
//
// Fitting (D15: every stored polynomial is Chebyshev): a correlation f(T) is interpolated at
// the CGL nodes of degree M = 128 on [T_lo, T_hi] (cheb::values_to_coeffs) and the series is
// cut at the round-off plateau: n is the largest degree with |c_n| > (M+1) u max_k |c_k|
// (u = unit round-off), the bound of the rounding error of a coefficient computed by the
// DCT-I of M+1 values. Coefficients below it are interpolation noise (for an exact polynomial
// of degree d they are the ~1e-16 |c_0| noise of every c_k, k > d) and are dropped. The same
// plateau criterion as the transport surrogates (stdg::eos::transport) uses; no tolerance is
// chosen (D16). An exact polynomial is recovered with its degree (Zircaloy k: 2, stainless
// steels: 1; test_heat_materials). The fit error against the correlation is measured and
// stored (`fit_error_*`, relative max on a 4x oversampled grid).

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/heat/scalar.hpp"

namespace stdg::heat {

namespace detail {

/// Clenshaw sum_k c_k T_k(x) for a generic scalar x.
template <class S>
[[nodiscard]] S clenshaw(std::span<const real> c, const S& x) {
  S b1(0.0), b2(0.0);
  const S x2 = x * 2.0;
  for (std::size_t k = c.size(); k-- > 1;) {
    const S b0 = x2 * b1 - b2 + c[k];
    b2 = b1;
    b1 = b0;
  }
  return c.empty() ? S(0.0) : x * b1 - b2 + c[0];
}

/// CGL interpolant of f on [a, b] at degree M, cut at the rounding level (see file header).
inline std::vector<real> fit_chebyshev(const std::function<real(real)>& f, real a, real b,
                                       std::size_t M = 128) {
  std::vector<real> x(M + 1), v(M + 1), c(M + 1);
  cheb::cgl_nodes(M, x);
  for (std::size_t k = 0; k <= M; ++k) v[k] = f(0.5 * (a + b) + 0.5 * (b - a) * x[k]);
  cheb::values_to_coeffs(v, c);
  real cmax = 0;
  for (const real ck : c) cmax = std::max(cmax, std::abs(ck));
  const real u = 0.5 * std::numeric_limits<real>::epsilon();
  const real plateau = static_cast<real>(M + 1) * u * cmax;
  std::size_t n = M;
  while (n > 0 && !(std::abs(c[n]) > plateau)) --n;
  c.resize(n + 1);
  return c;
}

}  // namespace detail

/// Provenance of a material correlation (D14, CONTRIBUTING "Licensing and data").
struct Provenance {
  std::string source;      ///< bibliographic reference of the correlation
  std::string verified;    ///< how/where the coefficients were read and checked
  std::string notes;       ///< validity, simplifications, licence remarks
};

class Material {
public:
  Material() = default;
  /// From correlations k(T) [W/(m K)] and rho c_p(T) [J/(m^3 K)] on [T_lo, T_hi] (K).
  Material(std::string name, real T_lo, real T_hi, const std::function<real(real)>& k,
           const std::function<real(real)>& rhocp, Provenance prov = {})
      : name_(std::move(name)), Tlo_(T_lo), Thi_(T_hi), prov_(std::move(prov)) {
    expects(T_hi > T_lo && T_lo > 0, "heat::Material: need 0 < T_lo < T_hi");
    kc_ = detail::fit_chebyshev(k, Tlo_, Thi_);
    cc_ = detail::fit_chebyshev(rhocp, Tlo_, Thi_);
    finish(k, rhocp);
  }
  /// Directly from Chebyshev coefficients in x = (2T - T_lo - T_hi)/(T_hi - T_lo).
  static Material from_series(std::string name, real T_lo, real T_hi, std::vector<real> kc,
                              std::vector<real> cc, Provenance prov = {}) {
    Material m;
    m.name_ = std::move(name);
    m.Tlo_ = T_lo;
    m.Thi_ = T_hi;
    m.prov_ = std::move(prov);
    m.kc_ = std::move(kc);
    m.cc_ = std::move(cc);
    m.finish(nullptr, nullptr);
    return m;
  }

  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] const Provenance& provenance() const noexcept { return prov_; }
  [[nodiscard]] real T_lo() const noexcept { return Tlo_; }
  [[nodiscard]] real T_hi() const noexcept { return Thi_; }
  [[nodiscard]] std::span<const real> k_series() const noexcept { return kc_; }
  [[nodiscard]] std::span<const real> rhocp_series() const noexcept { return cc_; }
  [[nodiscard]] std::span<const real> e_series() const noexcept { return ec_; }
  [[nodiscard]] real fit_error_k() const noexcept { return err_k_; }
  [[nodiscard]] real fit_error_rhocp() const noexcept { return err_c_; }
  /// Smallest conductivity on the CGL grid of the fit (used by the safeguard diagnostics).
  [[nodiscard]] real k_min() const noexcept { return kmin_; }

  /// Conductivity, with constant extension outside [T_lo, T_hi].
  template <class S>
  [[nodiscard]] S k(const S& T) const {
    const real tr = value(T);
    if (tr <= Tlo_) return S(k_lo_);
    if (tr >= Thi_) return S(k_hi_);
    return detail::clenshaw<S>(kc_, to_x(T));
  }
  /// Volumetric heat capacity, constant extension.
  template <class S>
  [[nodiscard]] S rhocp(const S& T) const {
    const real tr = value(T);
    if (tr <= Tlo_) return S(c_lo_);
    if (tr >= Thi_) return S(c_hi_);
    return detail::clenshaw<S>(cc_, to_x(T));
  }
  /// Volumetric enthalpy e(T) = int_{T_lo}^T rho c_p (J/m^3), linear extension.
  template <class S>
  [[nodiscard]] S enthalpy(const S& T) const {
    const real tr = value(T);
    if (tr <= Tlo_) return (T - Tlo_) * c_lo_;
    if (tr >= Thi_) return (T - Thi_) * c_hi_ + e_hi_;
    return detail::clenshaw<S>(ec_, to_x(T));
  }

  /// T = Theta(H). The root of e(T) = value(H) is found in real arithmetic; derivative
  /// information is carried by one exact Newton correction T0 + (H - e(T0)) / rho c_p(T0),
  /// whose first-order part is dT/dH = 1/rho c_p (T5 §7 Jacobian factor).
  template <class S>
  [[nodiscard]] S temperature(const S& H) const {
    const real T0 = temperature_real(value(H));
    return T0 + (H - enthalpy<real>(T0)) / rhocp<real>(T0);
  }

  /// Real inverse of e by Newton with a maintained bracket (bisection when a Newton step
  /// leaves it); stops when the step or the bracket is at rounding level of T.
  /// A non-finite enthalpy is an inadmissible state (D19): the result is NaN, not an
  /// exception, so the residual is non-finite and the KINSOL wrapper reports it as
  /// CallbackStatus::inadmissible (recoverable: KINSOL shortens the step).
  [[nodiscard]] real temperature_real(real H) const {
    if (!std::isfinite(H)) return std::numeric_limits<real>::quiet_NaN();
    if (H <= 0) return Tlo_ + H / c_lo_;
    if (H >= e_hi_) return Thi_ + (H - e_hi_) / c_hi_;
    real lo = Tlo_, hi = Thi_;
    real T = Tlo_ + (Thi_ - Tlo_) * H / e_hi_;
    const real u = std::numeric_limits<real>::epsilon();
    for (int it = 0; it < 200; ++it) {
      const real f = enthalpy<real>(T) - H;
      if (f == 0) break;
      if (f > 0) hi = T; else lo = T;
      real Tn = T - f / rhocp<real>(T);
      if (!(Tn >= lo && Tn <= hi)) Tn = 0.5 * (lo + hi);
      const real step = std::abs(Tn - T);
      T = Tn;
      if (step <= 2 * u * std::abs(T) || hi - lo <= 2 * u * std::abs(T)) break;
    }
    return T;
  }

private:
  template <class S>
  [[nodiscard]] S to_x(const S& T) const {
    return (T * 2.0 - (Tlo_ + Thi_)) / (Thi_ - Tlo_);
  }
  void finish(const std::function<real(real)>& k, const std::function<real(real)>& rhocp) {
    const real Th = 0.5 * (Thi_ - Tlo_);
    ec_.assign(cc_.size() + 1, 0.0);
    cheb::antiderivative(cc_, ec_);
    for (real& c : ec_) c *= Th;
    k_lo_ = cheb::eval(kc_, -1.0);
    k_hi_ = cheb::eval(kc_, 1.0);
    c_lo_ = cheb::eval(cc_, -1.0);
    c_hi_ = cheb::eval(cc_, 1.0);
    e_hi_ = cheb::eval(ec_, 1.0);
    // positivity of k and rho c_p on a fine CGL grid (exactly invalid otherwise, D16)
    const std::size_t M = 4 * std::max(kc_.size(), cc_.size()) + 8;
    std::vector<real> x(M + 1);
    cheb::cgl_nodes(M, x);
    kmin_ = std::numeric_limits<real>::infinity();
    err_k_ = err_c_ = 0;
    for (const real xi : x) {
      const real kv = cheb::eval(kc_, xi), cv = cheb::eval(cc_, xi);
      expects(kv > 0 && cv > 0, "heat::Material: k and rho c_p must be positive on the range");
      kmin_ = std::min(kmin_, kv);
      if (k) {
        const real T = 0.5 * (Tlo_ + Thi_) + Th * xi;
        err_k_ = std::max(err_k_, std::abs(kv - k(T)) / std::abs(k(T)));
        err_c_ = std::max(err_c_, std::abs(cv - rhocp(T)) / std::abs(rhocp(T)));
      }
    }
  }

  std::string name_;
  real Tlo_ = 0, Thi_ = 0;
  Provenance prov_;
  std::vector<real> kc_, cc_, ec_;
  real k_lo_ = 0, k_hi_ = 0, c_lo_ = 0, c_hi_ = 0, e_hi_ = 0, kmin_ = 0;
  real err_k_ = 0, err_c_ = 0;
};

}  // namespace stdg::heat
