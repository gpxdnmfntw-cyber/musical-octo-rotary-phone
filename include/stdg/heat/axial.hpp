#pragma once
// Axial mesh and stations of a heat structure (D51, ADR 0051 §1 and §5 (a)). Owner: WP-HS.
//
// A heat structure is defined on a `geom::Centerline` and an interval [a, b] of its arc
// length: the curve object of a pipe, or a curve of its own. The structure owns its axial
// elements (boundaries a = s_0 < s_1 < ... < s_K = b in arc length), its axial degree
// N_w >= 1 and its stations. The stations are the CGL nodes of every axial element,
// duplicated at element boundaries; station (k, j) has index k (N_w + 1) + j, with
// xi_j = cos(pi j / N_w) descending inside element k (the order of the fluid's nodes in a
// coincident attachment), position s_{k,j} = s_k + (h_k / 2)(1 + xi_j), h_k = s_{k+1} - s_k,
// and measure
//   l_{k,j} = (h_k / 2) int_{-1}^{1} l_j(xi) dxi,
// l_j the CGL cardinal function. Wall energy, heat flow, power-shape normalisation and
// Doppler weights use these measures: sum_{k,j} l_{k,j} g(s_{k,j}) is the integral over
// [a, b] of the element-wise CGL interpolant of g. There is no axial conduction (ADR 0008),
// so stations do not interact.
//
// The measures are computed once, from the Chebyshev integrals and the map from nodal values to
// coefficients (D15). A fluid with the same element boundaries and degree (a coincident
// attachment, ADR 0051 §2; every attachment of PR #118 is one) has the same integral weights,
// to rounding.

#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/geom/centerline.hpp"
#include "stdg/heat/structure.hpp"

namespace stdg::heat {

class AxialMesh {
public:
  /// Elements with boundaries `breaks` (arc length of `curve`, strictly ascending, at least
  /// two entries, inside [0, curve.length()]; the interval is [breaks.front(), breaks.back()])
  /// and axial degree `degree` >= 1.
  AxialMesh(geom::Centerline curve, std::vector<real> breaks, std::size_t degree)
      : curve_(std::move(curve)), breaks_(std::move(breaks)), N_(degree) {
    expects(N_ >= 1, "heat::AxialMesh: axial degree >= 1");
    expects(breaks_.size() >= 2, "heat::AxialMesh: at least one element");
    expects(breaks_.front() >= 0 && breaks_.back() <= curve_.length(),
            "heat::AxialMesh: the interval lies in [0, length] of the curve");
    for (std::size_t k = 0; k + 1 < breaks_.size(); ++k)
      expects(breaks_[k] < breaks_[k + 1], "heat::AxialMesh: element boundaries strictly ascending");
    const std::size_t n1 = N_ + 1;
    std::vector<real> xi(n1), e(n1), c(n1), w(n1, 0.0);
    cheb::cgl_nodes(N_, xi);
    for (std::size_t j = 0; j < n1; ++j) {  // w_j = int l_j = sum_m (int T_m) (V^{-1})_{m j}
      e.assign(n1, 0.0);
      e[j] = 1;
      cheb::values_to_coeffs(e, c);
      for (std::size_t m = 0; m < n1; ++m) w[j] += detail::cheb_integral(m) * c[m];
    }
    const std::size_t K = breaks_.size() - 1;
    pos_.resize(K * n1);
    meas_.resize(K * n1);
    for (std::size_t k = 0; k < K; ++k) {
      const real h = breaks_[k + 1] - breaks_[k];
      for (std::size_t j = 0; j < n1; ++j) {
        pos_[k * n1 + j] = breaks_[k] + 0.5 * h * (1 + xi[j]);
        meas_[k * n1 + j] = 0.5 * h * w[j];
      }
    }
  }

  /// A straight curve of length `length` along z from the origin with `elements` equal
  /// elements of degree `degree` over the whole curve (stand-alone structures and tests).
  [[nodiscard]] static AxialMesh straight(real length, std::size_t elements, std::size_t degree) {
    expects(length > 0 && elements >= 1, "heat::AxialMesh::straight: length > 0, elements >= 1");
    const geom::Vec3 pts[2] = {geom::Vec3{0, 0, 0}, geom::Vec3{0, 0, length}};
    geom::Centerline cl = geom::Centerline::fit(pts);
    const real L = cl.length();
    std::vector<real> br(elements + 1);
    for (std::size_t k = 0; k <= elements; ++k) br[k] = L * static_cast<real>(k) / static_cast<real>(elements);
    br.back() = L;
    return AxialMesh(std::move(cl), std::move(br), degree);
  }

  [[nodiscard]] const geom::Centerline& curve() const noexcept { return curve_; }
  /// The arc-length interval [a, b] of the curve that the structure covers.
  [[nodiscard]] real begin() const noexcept { return breaks_.front(); }
  [[nodiscard]] real end() const noexcept { return breaks_.back(); }
  /// Element boundaries in arc length (elements() + 1).
  [[nodiscard]] const std::vector<real>& breaks() const noexcept { return breaks_; }
  [[nodiscard]] std::size_t elements() const noexcept { return breaks_.size() - 1; }
  [[nodiscard]] std::size_t degree() const noexcept { return N_; }
  /// Number of stations, elements() (degree() + 1).
  [[nodiscard]] std::size_t size() const noexcept { return pos_.size(); }
  /// Arc length s_{k,j} of station s = k (N_w + 1) + j.
  [[nodiscard]] real position(std::size_t s) const { return pos_.at(s); }
  /// Measure l_{k,j} (m) of station s.
  [[nodiscard]] real measure(std::size_t s) const { return meas_.at(s); }
  [[nodiscard]] std::span<const real> positions() const noexcept { return pos_; }
  [[nodiscard]] std::span<const real> measures() const noexcept { return meas_; }

private:
  geom::Centerline curve_;
  std::vector<real> breaks_;
  std::size_t N_ = 1;
  std::vector<real> pos_, meas_;
};

}  // namespace stdg::heat
