#pragma once
// Chebyshev surrogates of the water transport properties (PLAN.md D15). Owner: WP-FRIC (#85),
// shared with WP-HS (#96).
//
// A surrogate stores g = ln(property / reference) as a tensor Chebyshev series
//
//   g(x, y) = sum_{i<=nx, j<=ny} c_ij T_i(s) T_j(t),   s, t in [-1, 1] affine in
//   x = T*/T in [x_lo, x_hi],  y = rho/rho* in [y_lo, y_hi],
//
// interpolated at the (nx+1) x (ny+1) tensor CGL nodes (DCT-I, stdg::cheb runtime kernels).
// The log keeps the property positive. In these variables the IAPWS background terms
// (iapws.hpp) are polynomials in y of known degree (7 for the viscosity, 6 for the
// conductivity), so ny is that degree and the y-direction is exact; in x they are analytic
// and nx is chosen by doubling (8, 16, ..., max_degree) until the two highest x-coefficient
// rows are below the round-off level of the series, (nx+1) u max|c| (u the unit round-off):
// a plateau criterion derived from the arithmetic, not a tolerance (D16). The fit error on
// a validation grid is recorded in `max_rel_error` and reported, never used as a gate.
//
// Evaluation returns the property and its partials in (rho, T) and a status: `in_range`
// inside the box, `extrapolated` outside (the series is still evaluated; callers map this
// to eos_status::extended).
//
// Default boxes (water_viscosity(), water_conductivity_background()):
//   T in [273.15, 1173.15] K (validity range of both releases, from the IF97 lower bound),
//   rho in [0, 1250] kg/m^3 (beyond the 1200 kg/m^3 of the verification tables).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"
#include "stdg/eos/transport/iapws.hpp"

namespace stdg::eos::transport {

enum class range_status : int { in_range = 0, extrapolated = 1 };

/// Property value with its first partial derivatives in (rho, T).
struct property_point {
  real value = 0;
  real d_rho = 0;  ///< (d value / d rho)_T
  real d_T = 0;    ///< (d value / d T)_rho
  range_status status = range_status::in_range;
};

/// Axis-aligned box in (T, rho).
struct box {
  real T_lo = 273.15, T_hi = 1173.15;  ///< K
  real rho_lo = 0.0, rho_hi = 1250.0;  ///< kg/m^3
};

class log_surrogate {
public:
  static constexpr std::size_t max_degree = 128;

  log_surrogate() = default;

  /// Fit ln(property/ref) = g(x, y) given as a callable g(x, y) (reduced variables).
  template <class G>
  static log_surrogate fit(G&& g, const box& b, std::size_t ny, real reference) {
    expects(b.T_lo > 0 && b.T_hi > b.T_lo && b.rho_hi > b.rho_lo && b.rho_lo >= 0, "surrogate box");
    log_surrogate s;
    s.box_ = b;
    s.ref_ = reference;
    s.x_lo_ = iapws::T_star / b.T_hi;
    s.x_hi_ = iapws::T_star / b.T_lo;
    s.y_lo_ = b.rho_lo / iapws::rho_star;
    s.y_hi_ = b.rho_hi / iapws::rho_star;
    s.ny_ = ny;
    constexpr real u = std::numeric_limits<real>::epsilon() / 2;
    for (std::size_t nx = 8; nx <= max_degree; nx *= 2) {
      s.interpolate(g, nx);
      real cmax = 0, tail = 0;
      for (std::size_t i = 0; i <= nx; ++i)
        for (std::size_t j = 0; j <= ny; ++j) {
          const real a = std::abs(s.c_[i * (ny + 1) + j]);
          cmax = std::max(cmax, a);
          if (i + 1 >= nx) tail = std::max(tail, a);
        }
      if (tail <= static_cast<real>(nx + 1) * u * cmax) break;
    }
    s.validate(g);
    return s;
  }

  /// Property and partials at (rho, T).
  [[nodiscard]] property_point operator()(real rho, real T) const {
    const real x = iapws::T_star / T, y = rho / iapws::rho_star;
    const real sx = 2.0 / (x_hi_ - x_lo_), sy = 2.0 / (y_hi_ - y_lo_);
    const real s = (x - x_lo_) * sx - 1.0, t = (y - y_lo_) * sy - 1.0;
    real g = 0, gs = 0, gt = 0;
    eval(s, t, g, gs, gt);
    property_point p;
    p.value = ref_ * std::exp(g);
    const real g_x = gs * sx, g_y = gt * sy;
    p.d_T = p.value * g_x * (-x / T);
    p.d_rho = p.value * g_y / iapws::rho_star;
    const bool inside = T >= box_.T_lo && T <= box_.T_hi && rho >= box_.rho_lo && rho <= box_.rho_hi;
    p.status = inside ? range_status::in_range : range_status::extrapolated;
    return p;
  }

  [[nodiscard]] std::size_t degree_x() const noexcept { return nx_; }
  [[nodiscard]] std::size_t degree_y() const noexcept { return ny_; }
  [[nodiscard]] std::span<const real> coefficients() const noexcept { return c_; }
  [[nodiscard]] const box& domain() const noexcept { return box_; }
  /// Maximum relative error of the property against the fitted function on the validation
  /// grid (4 nx + 1) x (4 ny + 1) points (reported, not a gate).
  [[nodiscard]] real max_rel_error() const noexcept { return err_; }

private:
  template <class G>
  void interpolate(G& g, std::size_t nx) {
    nx_ = nx;
    const std::size_t ny = ny_;
    std::vector<real> xs(nx + 1), ys(ny + 1), col(nx + 1), cc(nx + 1), row(ny + 1), rc(ny + 1);
    cheb::cgl_nodes(nx, xs);
    cheb::cgl_nodes(ny, ys);
    std::vector<real> f((nx + 1) * (ny + 1));
    for (std::size_t i = 0; i <= nx; ++i)
      for (std::size_t j = 0; j <= ny; ++j)
        f[i * (ny + 1) + j] = g(x_lo_ + 0.5 * (xs[i] + 1.0) * (x_hi_ - x_lo_),
                                y_lo_ + 0.5 * (ys[j] + 1.0) * (y_hi_ - y_lo_));
    // DCT-I along y, then along x.
    for (std::size_t i = 0; i <= nx; ++i) {
      for (std::size_t j = 0; j <= ny; ++j) row[j] = f[i * (ny + 1) + j];
      cheb::values_to_coeffs(row, rc);
      for (std::size_t j = 0; j <= ny; ++j) f[i * (ny + 1) + j] = rc[j];
    }
    c_.assign(f.size(), 0.0);
    for (std::size_t j = 0; j <= ny; ++j) {
      for (std::size_t i = 0; i <= nx; ++i) col[i] = f[i * (ny + 1) + j];
      cheb::values_to_coeffs(col, cc);
      for (std::size_t i = 0; i <= nx; ++i) c_[i * (ny + 1) + j] = cc[i];
    }
  }

  template <class G>
  void validate(G& g) {
    const std::size_t mx = 4 * nx_ + 1, my = 4 * ny_ + 1;
    err_ = 0;
    for (std::size_t i = 0; i <= mx; ++i)
      for (std::size_t j = 0; j <= my; ++j) {
        const real s = -1.0 + 2.0 * static_cast<real>(i) / static_cast<real>(mx);
        const real t = -1.0 + 2.0 * static_cast<real>(j) / static_cast<real>(my);
        real v = 0, vs = 0, vt = 0;
        eval(s, t, v, vs, vt);
        const real ex = g(x_lo_ + 0.5 * (s + 1.0) * (x_hi_ - x_lo_), y_lo_ + 0.5 * (t + 1.0) * (y_hi_ - y_lo_));
        err_ = std::max(err_, std::abs(std::expm1(v - ex)));
      }
  }

  /// g, dg/ds, dg/dt at (s, t) by the three-term recurrences of T_n and T_n'.
  void eval(real s, real t, real& g, real& gs, real& gt) const {
    std::array<real, max_degree + 1> Ts{}, dTs{}, Tt{}, dTt{};
    basis(s, nx_, Ts, dTs);
    basis(t, ny_, Tt, dTt);
    g = gs = gt = 0;
    for (std::size_t i = 0; i <= nx_; ++i) {
      real b = 0, bt = 0;
      for (std::size_t j = 0; j <= ny_; ++j) {
        const real c = c_[i * (ny_ + 1) + j];
        b += c * Tt[j];
        bt += c * dTt[j];
      }
      g += b * Ts[i];
      gs += b * dTs[i];
      gt += bt * Ts[i];
    }
  }

  static void basis(real x, std::size_t n, std::array<real, max_degree + 1>& T,
                    std::array<real, max_degree + 1>& dT) {
    T[0] = 1;
    dT[0] = 0;
    if (n == 0) return;
    T[1] = x;
    dT[1] = 1;
    for (std::size_t k = 1; k < n; ++k) {
      T[k + 1] = 2 * x * T[k] - T[k - 1];
      dT[k + 1] = 2 * T[k] + 2 * x * dT[k] - dT[k - 1];
    }
  }

  box box_{};
  real ref_ = 1;
  real x_lo_ = 0, x_hi_ = 1, y_lo_ = 0, y_hi_ = 1;
  std::size_t nx_ = 0, ny_ = 0;
  std::vector<real> c_;
  real err_ = 0;
};

/// Viscosity of water [Pa s], IAPWS R12-08 with mu_2 = 1, as a Chebyshev surrogate.
[[nodiscard]] inline log_surrogate water_viscosity(const box& b = {}) {
  return log_surrogate::fit([](real x, real y) { return iapws::ln_viscosity_reduced(x, y); }, b, 7,
                            iapws::mu_star);
}

/// Background thermal conductivity lambda_0 lambda_1 of water [W/(m K)], IAPWS R15-11,
/// as a Chebyshev surrogate. The critical enhancement is iapws::critical_enhancement.
[[nodiscard]] inline log_surrogate water_conductivity_background(const box& b = {}) {
  return log_surrogate::fit([](real x, real y) { return iapws::ln_conductivity_background_reduced(x, y); },
                            b, 6, iapws::lambda_star);
}

}  // namespace stdg::eos::transport
