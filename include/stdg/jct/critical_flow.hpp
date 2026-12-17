#pragma once
// Critical-flow junction (WP-JCT, issue #87; PLAN.md D18 (ii), ADR 0018, T6 Def 6.7(iv),
// Prop 6.8).
//
// A component between a volume node J and a reservoir R with one unknown mass flux g on the
// area A_b (positive from J to R), a Chebyshev series in tau of degree N like the node
// unknowns; its row is collocated at the padded tau-nodes and projected (Pi_N W_Mt):
//
//   mid( g + C_D G_c(Y_R),  [v^ g|g|/(2 C_D^2) - (p_J - p_R)] / c_J,  g - C_D G_c(Y_J) ) = 0,
//
// mid(a, b, c) = max(c, min(a, b)), v^ the specific volume of the donor (J for g >= 0, else
// R), G_c(p_0, h_0) a stored bivariate Chebyshev series evaluated at the stagnation states of
// the node and the reservoir (D15; no critical-flow equation is solved at run time). The
// middle argument is row (M) with K = 1 on the effective area C_D A_b, divided by the node
// sound speed c_J > 0 so that the three arguments share the units of a mass flux; T6 Prop
// 6.8(a): positive factors on the arguments do not move the root, the unique
// g = clamp(g_orf, -C_D G_c(Y_R), C_D G_c(Y_J)). Node J receives -A_b g of mass and
// -A_b g h_donor of energy. G_c and C_D are data of the case (D16, D18).

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"
#include "stdg/jct/port.hpp"
#include "stdg/jct/scalar.hpp"

namespace stdg::jct {

/// f(x, y) = sum_ij c_ij T_i(xi) T_j(eta) on the box [x0, x1] x [y0, y1], xi, eta affine in
/// x, y (D15). Outside the box the series is evaluated as it is; in_box reports it.
class ChebyshevSurface {
public:
  ChebyshevSurface() = default;
  /// c: (nx+1) x (ny+1) row-major coefficients [i][j].
  ChebyshevSurface(real x0, real x1, real y0, real y1, std::size_t nx, std::size_t ny, std::vector<real> c)
      : x0_(x0), x1_(x1), y0_(y0), y1_(y1), nx_(nx), ny_(ny), c_(std::move(c)) {
    expects(x1 > x0 && y1 > y0, "ChebyshevSurface: empty box");
    expects(c_.size() == (nx + 1) * (ny + 1), "ChebyshevSurface: coefficient count");
    cx_.assign(c_.size(), 0.0);
    cy_.assign(c_.size(), 0.0);
    std::vector<real> in(nx + 1), out(nx + 1);
    for (std::size_t j = 0; j <= ny; ++j) {  // d/dxi along i
      for (std::size_t i = 0; i <= nx; ++i) in[i] = c_[i * (ny + 1) + j];
      if (nx >= 1) cheb::derivative(in, out);
      for (std::size_t i = 0; i <= nx; ++i) cx_[i * (ny + 1) + j] = nx >= 1 ? out[i] : 0.0;
    }
    std::vector<real> iny(ny + 1), outy(ny + 1);
    for (std::size_t i = 0; i <= nx; ++i) {  // d/deta along j
      for (std::size_t j = 0; j <= ny; ++j) iny[j] = c_[i * (ny + 1) + j];
      if (ny >= 1) cheb::derivative(iny, outy);
      for (std::size_t j = 0; j <= ny; ++j) cy_[i * (ny + 1) + j] = ny >= 1 ? outy[j] : 0.0;
    }
  }

  /// Interpolant of f at the (nx+1) x (ny+1) CGL nodes of the box (DCT-I in both variables).
  [[nodiscard]] static ChebyshevSurface interpolate(const std::function<real(real, real)>& f, real x0, real x1,
                                                    real y0, real y1, std::size_t nx, std::size_t ny) {
    expects(nx >= 1 && ny >= 1, "ChebyshevSurface::interpolate: degrees >= 1");
    std::vector<real> xn(nx + 1), yn(ny + 1);
    cheb::cgl_nodes(nx, xn);
    cheb::cgl_nodes(ny, yn);
    std::vector<real> v((nx + 1) * (ny + 1)), c(v.size());
    for (std::size_t i = 0; i <= nx; ++i)
      for (std::size_t j = 0; j <= ny; ++j)
        v[i * (ny + 1) + j] = f(0.5 * (x0 + x1) + 0.5 * (x1 - x0) * xn[i], 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * yn[j]);
    std::vector<real> a(ny + 1), b(ny + 1);
    for (std::size_t i = 0; i <= nx; ++i) {
      for (std::size_t j = 0; j <= ny; ++j) a[j] = v[i * (ny + 1) + j];
      cheb::values_to_coeffs(a, b);
      for (std::size_t j = 0; j <= ny; ++j) v[i * (ny + 1) + j] = b[j];
    }
    std::vector<real> a2(nx + 1), b2(nx + 1);
    for (std::size_t j = 0; j <= ny; ++j) {
      for (std::size_t i = 0; i <= nx; ++i) a2[i] = v[i * (ny + 1) + j];
      cheb::values_to_coeffs(a2, b2);
      for (std::size_t i = 0; i <= nx; ++i) c[i * (ny + 1) + j] = b2[i];
    }
    return {x0, x1, y0, y1, nx, ny, std::move(c)};
  }

  struct Value {
    real f = 0, fx = 0, fy = 0;
    bool in_box = true;
  };
  [[nodiscard]] Value operator()(real x, real y) const {
    const real xi = (2 * x - x0_ - x1_) / (x1_ - x0_);
    const real eta = (2 * y - y0_ - y1_) / (y1_ - y0_);
    Value v;
    v.in_box = std::abs(xi) <= 1 && std::abs(eta) <= 1;
    v.f = eval(c_, xi, eta);
    v.fx = eval(cx_, xi, eta) * 2 / (x1_ - x0_);
    v.fy = eval(cy_, xi, eta) * 2 / (y1_ - y0_);
    return v;
  }

private:
  [[nodiscard]] real eval(const std::vector<real>& c, real xi, real eta) const {
    std::vector<real> col(nx_ + 1);
    for (std::size_t i = 0; i <= nx_; ++i)
      col[i] = cheb::eval(std::span<const real>(c).subspan(i * (ny_ + 1), ny_ + 1), eta);
    return cheb::eval(std::span<const real>(col), xi);
  }
  real x0_ = 0, x1_ = 1, y0_ = 0, y1_ = 1;
  std::size_t nx_ = 0, ny_ = 0;
  std::vector<real> c_, cx_, cy_;
};

/// Data of one critical-flow junction (T6 Def 6.7).
struct CriticalFlowData {
  real area = 0;                        ///< A_b
  real cd = 1;                          ///< discharge coefficient C_D (case input)
  const ChebyshevSurface* gc = nullptr;  ///< G_c(p_0, h_0) [kg/(m^2 s)]
};

template <class T>
struct CriticalFlowPoint {
  T row;
  T mass_in, energy_in;  ///< into the node J
  bool valid = true;
  bool in_box = true;    ///< both G_c evaluations inside the stored box (reported)
};

/// Row and node inflow at one padded tau-node: node J (T-valued), reservoir R, unknown g.
template <class T, class Th>
[[nodiscard]] CriticalFlowPoint<T> critical_flow_point(const Th& th, const CriticalFlowData& d,
                                                       const NodeSide<T>& J, const NodeSide<real>& R, const T& g) {
  CriticalFlowPoint<T> r{};
  r.valid = th.admissible(J.rho, J.p) && th.admissible(R.rho, R.p) && finite_t(g) && d.gc != nullptr &&
            d.cd > 0 && d.area > 0 && finite_t(J.h) && std::isfinite(R.h);
  if (!r.valid) return r;
  const auto vJ = (*d.gc)(val(J.p), val(J.h));
  const auto vR = (*d.gc)(R.p, R.h);
  r.in_box = vJ.in_box && vR.in_box;
  const T GJ = lift2(vJ.f, vJ.fx, vJ.fy, J.p, J.h);
  const real GR = vR.f;
  const bool forward = val(g) >= 0;
  const T vhat = forward ? T(1.0) / J.rho : T(1.0 / R.rho);
  const T cJ = sqrt_t(th.sound_speed2(J.rho, J.p));
  const T orifice = (vhat * signed_square(g) / (2 * d.cd * d.cd) - (J.p - R.p)) / cJ;
  r.row = mid_t(T(g + d.cd * GR), orifice, T(g - d.cd * GJ));
  r.mass_in = -d.area * g;
  r.energy_in = forward ? T(-d.area * g * J.h) : T(-d.area * g * R.h);
  // A failed map of the port thermodynamics (NaN) makes the row inadmissible (D19; review of
  // #178, B2): the sound speed, the surface values and every output.
  if (!finite_t(cJ) || !std::isfinite(vJ.f) || !std::isfinite(vR.f) || !finite_t(r.row) || !finite_t(r.mass_in) ||
      !finite_t(r.energy_in))
    r.valid = false;
  return r;
}

}  // namespace stdg::jct
