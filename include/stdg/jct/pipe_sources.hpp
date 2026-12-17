#pragma once
// Stationary source fields of the network pipes for dg::EulerSourceLaw (P1, issue #166; ADR
// 0068 §2.2). Builds PipeModel::fields from a net::Pipe and a per-pipe PipeSources:
//
//   D_h       the hydraulic diameter of the pipe mesh (net::PipeMesh::dh, `dh` key)
//   eps       the absolute roughness of the pipe (`roughness` key), constant
//   kappa     sum of the distributed losses: K over [s0, s1] uniformly, referred to the area
//             A_ref of its dynamic head (D33), kappa(s) = K/(s1 - s0) (A(s)/A_ref)^2, so that
//             a loss over a pipe of constant area A_ref removes K rho u|u|/2 of pressure
//   q'        the prescribed linear heat rate q'(e, s) [W/m] (ADR 0069 §1)
//   wall      the fields of the wall slot, per element as values at the CGL nodes
//
// Each field is interpolated at the CGL nodes of every element (D15); a field that jumps must
// jump at an element break: the ends s0, s1 of a distributed loss must be element breaks (or
// the pipe ends), else the field would be interpolated across its jump and the integral would
// not be K.

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/euler_source_law.hpp"
#include "stdg/net/network.hpp"

namespace stdg::jct {

/// A form loss K distributed uniformly over [s0, s1] of a pipe (s1 < 0: to the pipe end),
/// referred to the area A_ref of its dynamic head (A_ref = 0: the local flow area).
struct DistributedLoss {
  real k = 0;
  real area_ref = 0;
  real s0 = 0;
  real s1 = -1;
};

/// Sources of one pipe. `wall(e, s)` gives the slot's fields at arc length s of element e.
template <std::size_t n_wall_fields = 0>
struct PipeSources {
  std::vector<DistributedLoss> losses;
  std::function<real(std::size_t element, real s)> heat_rate;  ///< q'(s) [W/m]; empty: none
  std::function<std::array<real, n_wall_fields>(std::size_t element, real s)> wall;
};

/// The fields 2 .. n_aux-1 of dg::EulerSourceLaw for element e of `pipe`.
template <class Law, std::size_t N>
[[nodiscard]] std::array<cheb::typed::coeffs<N>, Law::n_aux - 2> source_fields(
    const net::Pipe& pipe, std::size_t e, const PipeSources<Law::n_wall_fields>& src) {
  constexpr std::size_t n1 = N + 1;
  const net::PipeMesh& mesh = pipe.mesh;
  expects(static_cast<std::size_t>(mesh.degree) == N, "source_fields: mesh degree must equal N");
  expects(e < mesh.num_elements, "source_fields: element index");
  const real a = mesh.breaks[e], b = mesh.breaks[e + 1];
  const auto& x = cheb::cgl_nodes<N>();
  std::array<real, n1> Ac{};
  for (std::size_t n = 0; n < n1; ++n) Ac[n] = mesh.area[e * n1 + n];
  std::array<std::array<real, n1>, Law::n_aux - 2> v{};
  for (std::size_t k = 0; k < n1; ++k) {
    const real s = a + 0.5 * (b - a) * (1 + x[k]);
    const real A = cheb::eval(Ac, x[k]);
    v[0][k] = 0;  // D_h: coefficients below
    v[1][k] = pipe.roughness;
    real kappa = 0;
    for (const auto& l : src.losses) {
      const real s1 = l.s1 < 0 ? mesh.length : l.s1;
      const real mid = 0.5 * (a + b);  // s0 and s1 are breaks (check_loss_breaks)
      if (!(mid > l.s0 && mid < s1)) continue;
      const real r = l.area_ref > 0 ? A / l.area_ref : 1.0;
      kappa += l.k / (s1 - l.s0) * r * r;
    }
    v[2][k] = kappa;
    v[3][k] = src.heat_rate ? src.heat_rate(e, s) : 0.0;
    if constexpr (Law::n_wall_fields > 0) {
      expects(static_cast<bool>(src.wall), "source_fields: the wall slot needs its fields");
      const auto w = src.wall(e, s);
      for (std::size_t f = 0; f < Law::n_wall_fields; ++f) v[4 + f][k] = w[f];
    }
  }
  std::array<cheb::typed::coeffs<N>, Law::n_aux - 2> out{};
  std::array<real, n1> dh{};
  for (std::size_t n = 0; n < n1; ++n) dh[n] = mesh.dh[e * n1 + n];
  out[0] = cheb::typed::coeffs<N>(dh);
  for (std::size_t f = 1; f + 2 < Law::n_aux; ++f) out[f] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(v[f]));
  return out;
}

/// Checks that the ends of every distributed loss are element breaks of the pipe.
inline void check_loss_breaks(const net::Pipe& pipe, const std::vector<DistributedLoss>& losses) {
  const auto& br = pipe.mesh.breaks;
  auto is_break = [&](real s) {
    for (const real x : br)
      if (std::abs(x - s) <= 64 * std::numeric_limits<real>::epsilon() * pipe.mesh.length) return true;
    return false;
  };
  for (const auto& l : losses) {
    const real s1 = l.s1 < 0 ? pipe.mesh.length : l.s1;
    if (!(s1 > l.s0) || !is_break(l.s0) || !is_break(s1))
      throw contract_violation("source_fields: the distributed loss of pipe '" + pipe.name +
                               "' must start and end at element breaks");
  }
}

/// PipeModel::fields for per-pipe sources (index = pipe index of the network).
template <class Law, std::size_t N>
[[nodiscard]] auto source_field_model(const net::Network& net, std::vector<PipeSources<Law::n_wall_fields>> src) {
  expects(src.size() == net.pipes.size(), "source_field_model: one PipeSources per pipe");
  for (std::size_t p = 0; p < src.size(); ++p) check_loss_breaks(net.pipes[p], src[p].losses);
  return [&net, src = std::move(src)](std::size_t p, std::size_t e) {
    return source_fields<Law, N>(net.pipes[p], e, src[p]);
  };
}

}  // namespace stdg::jct
