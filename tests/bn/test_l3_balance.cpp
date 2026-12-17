// WP-L3 (issue #91) gate: well-balancing of the n-phase BN slab at rest with jumps of the
// volume fractions, the densities and the area, plus gravity (T2 Prop. 9.5(a),(b) and the
// discrete hydrostatic balance Delta p* = 0 of docs/bn.md).
//
// Rest state of the test: a closed loop (periodic), the potential phi a continuous triangle
// wave (up, then down; linear in every element), A piecewise constant with a jump at every
// face, alpha piecewise constant with jumps, and in element e all phases with the density
// rho_e(phi) = a_e + b phi and one pressure p(phi) with dp/dphi = -rho, continuous across
// faces (the a_e are symmetric about the top of the loop so that p closes around it). The
// gas composition is uniform (Dalton forces vanish), p and u are in equilibrium (pressure and
// velocity relaxation and the lock vanish); heat and mass transfer are off, since the
// phase temperatures differ. Conservative unknowns are of degree 2 in s, so the state is in
// V_N for N >= 2, and the DG residual vanishes to rounding (asserted against the D17
// rounding bound gamma_n |J| U of every entry). The subcell FV rows are well-balanced at rest
// without gravity (asserted); with gravity their subcell averages are not a discrete
// hydrostatic state (L1-D note section 9, item 8), and the residual is reported.

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "l3_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

constexpr real g_phi = 1000.0;  // amplitude of phi, J/kg (a column of about 100 m)
constexpr std::size_t K = 6;
const std::array<real, K> a_e{50.0, 40.0, 45.0, 45.0, 40.0, 50.0};  // symmetric: p closes
constexpr real b_rho = -2e-3;                                       // drho/dphi, kg/m^3 per J/kg
const std::array<real, K> area{1.0, 1.3, 0.8, 1.1, 0.7, 1.2};
const std::array<real, K> alpha0{0.5, 0.3, 0.6, 0.45, 0.2, 0.55};

real phi_of(real s, bool gravity) { return gravity ? g_phi * (1 - std::abs(2 * s - 1)) : 0.0; }

/// Pressure constant P_e of element e (p = P_e - a_e phi - b phi^2 / 2), continuous at faces.
std::array<real, K> pressure_constants(bool gravity) {
  std::array<real, K> P{};
  P[0] = 7.0e6;
  for (std::size_t f = 1; f < K; ++f) {
    const real phf = phi_of(static_cast<real>(f) / K, gravity);
    P[f] = P[f - 1] - (a_e[f - 1] - a_e[f]) * phf;
  }
  return P;
}

template <class Law>
Law rest_law() {
  if constexpr (Law::n == 2) {
    Law L(std::tuple{water, steam});
    L.relax.kappa_p = relaxation<2>::uniform(1e-4);
    L.relax.kappa_u = relaxation<2>::uniform(3e3);
    return L;
  } else {
    Law L(std::tuple{water, steam, nitrogen()});
    L.relax.kappa_p = relaxation<3>::uniform(1e-4);
    L.relax.kappa_u = relaxation<3>::uniform(3e3);
    L.relax.tau_star = 1e-4;
    return L;
  }
}

template <class Law, std::size_t N>
void rest_case(bool gravity, const std::vector<char>& flags) {
  using slab_t = dg::SystemSlab<Law, N>;
  constexpr std::size_t n = Law::n;
  const auto b = l3::breaks(K);
  slab_t s(rest_law<Law>(), b, l3::fields<slab_t>(b, [&](std::size_t e, real x) {
             return std::array<real, 2>{area[e], phi_of(x, gravity)};
           }));
  const auto P = pressure_constants(gravity);
  const Law& L = s.law();
  s.set_initial_interpolate([&](index_t e, real, const std::array<real, 2>& a) {
    const auto i = static_cast<std::size_t>(e);
    const real ph = a[1];
    const real rho = a_e[i] + b_rho * ph;
    const real p = P[i] - a_e[i] * ph - 0.5 * b_rho * ph * ph;
    primitive_data<n> w{};
    if constexpr (n == 2)
      w.alpha = {0.0, 1 - alpha0[i]};
    else
      w.alpha = {0.0, 0.6 * (1 - alpha0[i]), 0.4 * (1 - alpha0[i])};
    for (std::size_t k = 0; k < n; ++k) {
      w.rho[k] = rho;
      w.p[k] = p;
    }
    return to_conservative(L.eos, w, a[0]);
  });
  s.set_dt(1e-3);
  s.set_flags(flags);
  std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
  s.initial_guess(U);
  s.residual(U, R);
  const real ratio = l3::rounding_ratio(s, U, R);
  int nfv = 0;
  for (const char f : flags) nfv += f != 0 ? 1 : 0;
  const bool asserted = nfv == 0 || !gravity;
  std::printf("  n = %zu, N = %zu, %s, %d FV elements: max |R_i| / (gamma_n T_i) = %.3g%s\n", n, N,
              gravity ? "gravity" : "no gravity", nfv, ratio, asserted ? "" : " (reported: FV rows with gravity)");
  if (asserted) STDG_CHECK(ratio <= 1.0);
}

}  // namespace

STDG_TEST(dg_slab_is_well_balanced_at_rest_with_jumps_and_gravity) {
  const std::vector<char> none(K, 0);
  rest_case<law2, 2>(true, none);
  rest_case<law2, 3>(true, none);
  rest_case<law3, 2>(true, none);
  rest_case<law3, 4>(true, none);
  rest_case<law3, 2>(false, none);
}

STDG_TEST(subcell_rows_at_rest) {
  const std::vector<char> some{1, 0, 1, 1, 0, 1};
  const std::vector<char> all(K, 1);
  rest_case<law2, 2>(false, some);
  rest_case<law3, 3>(false, all);
  rest_case<law3, 2>(true, some);  // reported
  rest_case<law3, 2>(true, all);   // reported
}

int main() { return stdg::test::run_all(); }
