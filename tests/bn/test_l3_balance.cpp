// WP-L3 (issue #91) gate: well-balancing of the n-phase BN slab at rest with jumps of the
// volume fractions, the densities and the area, plus gravity (T2 Prop. 9.5(a),(b) and the
// discrete hydrostatic balance Delta p* = 0 of docs/bn.md; ADR 0056).
//
// Rest state of the test: a closed loop (periodic), the potential phi a continuous triangle
// wave of amplitude g (up, then down; linear in every element), A piecewise constant with a
// jump at every face, alpha piecewise constant with jumps, and in element e all phases with
// the density rho_e(phi) = a_e + b phi and one pressure p(phi) with dp/dphi = -rho,
// continuous across faces (the a_e are symmetric about the top of the loop so that p closes
// around it). The gas composition is uniform (Dalton forces vanish), p and u are in
// equilibrium (pressure and velocity relaxation and the lock vanish); heat and mass transfer
// are off, since the phase temperatures differ. Max |R_i| / (gamma_n T_i), T = |J| U.
//
// Asserted against the D17 rounding bound:
//   * DG rows (no flag), density linear in phi with jumps at faces, with and without gravity:
//     the state is in V_N for N >= 2 and the DG residual vanishes to rounding;
//   * every flag pattern of the K = 6 elements, uniform density, gravity, jumps of alpha and
//     A: the subcell rows preserve their own rest states (Delta p* = 0 across every subcell
//     face and every DG|FV face; ADR 0056 decision 1);
//   * every flag pattern without gravity.
// Reported (ADR 0056 decision 2: the reading of a pointwise hydrostatic state as subcell
// averages is a truncation error, not an imbalance of the rows), at g, g/2, g/4 with the
// observed order in g and the two-sided verdict of stdg::verify: density linear in phi
// (order 2: the CGL subcells have unequal sizes) and density jumps at faces (order 1 at a
// DG|FV face), 4 of 6 elements FV; and density jumps with all 6 elements FV and A, alpha
// uniform (the face defect vanishes between FV elements of equal size).

#include <algorithm>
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
const std::array<real, K> a_jump{50.0, 40.0, 45.0, 45.0, 40.0, 50.0};  // symmetric: p closes
const std::array<real, K> a_flat{45.0, 45.0, 45.0, 45.0, 45.0, 45.0};
constexpr real b_rho = -2e-3;  // drho/dphi, kg/m^3 per J/kg
const std::array<real, K> area_jump{1.0, 1.3, 0.8, 1.1, 0.7, 1.2};
const std::array<real, K> area_flat{1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
const std::array<real, K> alpha_jump{0.5, 0.3, 0.6, 0.45, 0.2, 0.55};
const std::array<real, K> alpha_flat{0.5, 0.5, 0.5, 0.5, 0.5, 0.5};

/// One rest state: density a_e + b phi, potential amplitude g (0: no gravity), A and alpha.
struct rest {
  const std::array<real, K>* a = &a_jump;
  real b = b_rho;
  real g = g_phi;
  bool jumps = true;  ///< jumps of A and alpha (otherwise uniform)
};

real phi_of(real s, real g) { return g * (1 - std::abs(2 * s - 1)); }

/// Pressure constant P_e of element e (p = P_e - a_e phi - b phi^2 / 2), continuous at faces.
std::array<real, K> pressure_constants(const rest& r) {
  std::array<real, K> P{};
  P[0] = 7.0e6;
  for (std::size_t f = 1; f < K; ++f) {
    const real phf = phi_of(static_cast<real>(f) / K, r.g);
    P[f] = P[f - 1] - ((*r.a)[f - 1] - (*r.a)[f]) * phf;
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

/// max |R_i| / (gamma_n T_i) of the rest state r with the given flags.
template <class Law, std::size_t N>
real rest_ratio(const rest& r, const std::vector<char>& flags) {
  using slab_t = dg::SystemSlab<Law, N>;
  constexpr std::size_t n = Law::n;
  const auto& area = r.jumps ? area_jump : area_flat;
  const auto& alpha0 = r.jumps ? alpha_jump : alpha_flat;
  const auto b = l3::breaks(K);
  slab_t s(rest_law<Law>(), b, l3::fields<slab_t>(b, [&](std::size_t e, real x) {
             return std::array<real, 2>{area[e], phi_of(x, r.g)};
           }));
  const auto P = pressure_constants(r);
  const Law& L = s.law();
  s.set_initial_interpolate([&](index_t e, real, const std::array<real, 2>& a) {
    const auto i = static_cast<std::size_t>(e);
    const real ph = a[1];
    const real rho = (*r.a)[i] + r.b * ph;
    const real p = P[i] - (*r.a)[i] * ph - 0.5 * r.b * ph * ph;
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
  return l3::rounding_ratio(s, U, R);
}

std::vector<char> pattern(unsigned bits) {
  std::vector<char> f(K, 0);
  for (std::size_t e = 0; e < K; ++e) f[e] = static_cast<char>((bits >> e) & 1U);
  return f;
}

/// Largest ratio over every flag pattern of the K elements (2^K patterns).
template <class Law, std::size_t N>
real every_pattern(const rest& r) {
  real worst = 0;
  for (unsigned bits = 0; bits < (1U << K); ++bits) worst = std::max(worst, rest_ratio<Law, N>(r, pattern(bits)));
  return worst;
}

/// The reported class at g, g/2, g/4: ratios, observed orders in g, two-sided verdict.
template <class Law, std::size_t N>
void reported_class(const char* what, rest r, const std::vector<char>& flags, real expected) {
  std::vector<real> h, e;
  for (const real f : {1.0, 0.5, 0.25}) {
    r.g = g_phi * f;
    h.push_back(r.g);
    e.push_back(rest_ratio<Law, N>(r, flags));
  }
  int nfv = 0;
  for (const char f : flags) nfv += f != 0 ? 1 : 0;
  const auto v = verify::order_verdict(h, e, expected);
  std::printf("  %s, n = %zu, N = %zu, %d of %zu FV (reported): ratio %.3g, %.3g, %.3g at g = %g, %g, %g J/kg; orders "
              "in g %.2f, %.2f; limit %.2f +- %.2f; verdict for %g: %s\n",
              what, Law::n, N, nfv, K, e[0], e[1], e[2], h[0], h[1], h[2], v.p_prev, v.p_last, v.p_limit,
              v.uncertainty, expected, v.pass ? "pass" : "fail");
}

}  // namespace

STDG_TEST(dg_slab_is_well_balanced_at_rest_with_jumps_and_gravity) {
  const std::vector<char> none(K, 0);
  const rest grav{}, flat{&a_jump, b_rho, 0.0, true};
  const std::array<real, 5> r{rest_ratio<law2, 2>(grav, none), rest_ratio<law2, 3>(grav, none),
                              rest_ratio<law3, 2>(grav, none), rest_ratio<law3, 4>(grav, none),
                              rest_ratio<law3, 2>(flat, none)};
  std::printf("  DG rows, density a_e + b phi with jumps, A and alpha jumps: max |R_i| / (gamma_n T_i) = %.3g (n 2, "
              "N 2), %.3g (n 2, N 3), %.3g (n 3, N 2), %.3g (n 3, N 4) with gravity; %.3g (n 3, N 2) without\n",
              r[0], r[1], r[2], r[3], r[4]);
  for (const real x : r) STDG_CHECK(x <= 1.0);
}

STDG_TEST(subcell_rows_balance_their_own_rest_states) {
  // ADR 0056 decision 3: uniform density, gravity, jumps of alpha and A, every flag pattern.
  const rest uniform{&a_flat, 0.0, g_phi, true};
  const real u22 = every_pattern<law2, 2>(uniform), u32 = every_pattern<law3, 2>(uniform),
             u33 = every_pattern<law3, 3>(uniform);
  std::printf("  uniform density, gravity, A and alpha jumps, all %u flag patterns: largest ratio %.3g (n 2, N 2), "
              "%.3g (n 3, N 2), %.3g (n 3, N 3)\n",
              1U << K, u22, u32, u33);
  STDG_CHECK(u22 <= 1.0 && u32 <= 1.0 && u33 <= 1.0);
  // Without gravity every rest state of the slab is a rest state of the rows.
  const rest nograv{&a_jump, b_rho, 0.0, true};
  const real n22 = every_pattern<law2, 2>(nograv), n33 = every_pattern<law3, 3>(nograv);
  std::printf("  no gravity, density and A and alpha jumps, all flag patterns: largest ratio %.3g (n 2, N 2), %.3g "
              "(n 3, N 3)\n",
              n22, n33);
  STDG_CHECK(n22 <= 1.0 && n33 <= 1.0);
}

STDG_TEST(reading_a_dg_rest_state_as_subcell_averages) {
  // ADR 0056 decision 2: reported with the observed order in the potential amplitude.
  const std::vector<char> some{1, 0, 1, 1, 0, 1};
  const std::vector<char> all(K, 1);
  reported_class<law3, 2>("density linear in phi, A and alpha jumps", rest{&a_flat, b_rho, g_phi, true}, some, 2.0);
  reported_class<law3, 2>("density jumps at faces, A and alpha jumps", rest{&a_jump, 0.0, g_phi, true}, some, 1.0);
  const rest jumps_only{&a_jump, 0.0, g_phi, false};
  std::printf("  density jumps at faces, A and alpha uniform, all 6 FV (reported): ratio %.3g\n",
              rest_ratio<law3, 2>(jumps_only, all));
}

int main() { return stdg::test::run_all(); }
