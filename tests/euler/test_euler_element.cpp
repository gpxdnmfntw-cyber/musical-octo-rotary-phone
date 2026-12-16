// Chebyshev element kernels: volume-term exactness (differentiate, then project), negative
// control, well-balancing in elements and across faces, tangent, discrete conservation
// (WP L1-A, issue #38).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "euler_test_util.hpp"

using namespace stdg;
using namespace stdg::euler;
using stdg::euler::test::rng;
namespace typed = stdg::cheb::typed;
using kernel = element_kernel<4>;

namespace {

constexpr std::size_t N = 4;
constexpr std::size_t nc = (N + 1) * (N + 1);
using elem = std::array<real, element_size<N>>;

// Exact polynomial algebra with stdg::cheb on series padded to degree L - 1.
constexpr std::size_t L = 12;
using poly = std::array<real, L>;

poly pad(std::initializer_list<real> c) {
  poly p{};
  std::size_t i = 0;
  for (real x : c) p[i++] = x;
  return p;
}
poly mul(const poly& a, const poly& b) {
  const auto ab = cheb::product(a, b);
  poly r{};
  for (std::size_t i = 0; i < L; ++i) r[i] = ab[i];
  for (std::size_t i = L; i < ab.size(); ++i) STDG_CHECK(ab[i] == 0);
  return r;
}
poly add(const poly& a, const poly& b, real sb = 1) {
  poly r{};
  for (std::size_t i = 0; i < L; ++i) r[i] = a[i] + sb * b[i];
  return r;
}
poly scale(const poly& a, real s) {
  poly r{};
  for (std::size_t i = 0; i < L; ++i) r[i] = s * a[i];
  return r;
}
cheb::coeffs<N> to_n(const poly& a) {
  cheb::coeffs<N> r{};
  for (std::size_t i = 0; i <= N; ++i) r[i] = a[i];
  for (std::size_t i = N + 1; i < L; ++i) STDG_CHECK(std::abs(a[i]) < 1e-13 * (1 + std::abs(a[0])));
  return r;
}

typed::coeffs<N> tn(const poly& a) { return typed::coeffs<N>(to_n(a)); }
typed::coeffs<N> tn(const std::array<real, N + 1>& a) { return typed::coeffs<N>(a); }

/// Element with tau-independent components q_c(xi) given as series.
elem element_from(const poly& q0, const poly& q1, const poly& q2) {
  elem U{};
  const auto a = to_n(q0), b = to_n(q1), c = to_n(q2);
  for (std::size_t j = 0; j <= N; ++j) {
    U[j] = a[j];
    U[nc + j] = b[j];
    U[2 * nc + j] = c[j];
  }
  return U;
}

real max_abs(std::span<const real> v) {
  real m = 0;
  for (real x : v) m = std::max(m, std::abs(x));
  return m;
}

real element_integral(std::span<const real> Uc) {
  const auto w = cheb::integral_weights<N + 1>();
  real s = 0;
  for (std::size_t b = 0; b <= N; ++b)
    for (std::size_t a = 0; a <= N; ++a) s += w[a] * w[b] * Uc[b * (N + 1) + a];
  return s;
}

}  // namespace

STDG_TEST(volume_term_exact_on_polynomial_data) {
  // A, rho, u in P_1, p, phi in P_3: q in P_4 = P_N, the energy flux and the energy gravity
  // term have degree N+1, so Pi_N matters; the result must be Pi_N[d f + B dq~] formed with
  // exact products (stdg::cheb), derivative of the UNPROJECTED flux.
  const real gam = 1.4;
  const ideal_gas g{gam};
  const poly A = pad({1.0, 0.3}), rho = pad({1.2, -0.2}), u = pad({0.5, 0.4}), p = pad({2.0, 0.3, -0.2, 0.1});
  const poly phi = pad({0.0, 1.5, 0.4, -0.3});
  const poly Arho = mul(A, rho), Arhou = mul(Arho, u), rhou2 = mul(mul(rho, u), u);
  const poly q2 = mul(A, add(scale(p, 1 / (gam - 1)), scale(rhou2, 0.5)));
  const poly f0 = Arhou, f1 = mul(A, add(rhou2, p));
  const poly f2 = mul(mul(A, u), add(scale(p, gam / (gam - 1)), scale(rhou2, 0.5)));
  const poly dA = cheb::derivative(A), dphi = cheb::derivative(phi);
  const poly g1 = add(scale(mul(p, dA), -1), mul(Arho, dphi)), g2 = mul(Arhou, dphi);
  const std::array<cheb::coeffs<N>, 3> ref = {cheb::l2_project<N>(cheb::derivative(f0)),
                                              cheb::l2_project<N>(add(cheb::derivative(f1), g1)),
                                              cheb::l2_project<N>(add(cheb::derivative(f2), g2))};
  const elem U = element_from(Arho, Arhou, q2);
  const element_geometry<N> geo{tn(A), tn(phi)};
  elem V{};
  STDG_CHECK(kernel::volume_term(g, U, geo, V) == eos_status::in_table);
  real err = 0, rest = 0;
  for (std::size_t c = 0; c < 3; ++c)
    for (std::size_t b = 0; b <= N; ++b)
      for (std::size_t a = 0; a <= N; ++a) {
        const real v = V[c * nc + b * (N + 1) + a];
        if (b == 0) err = std::max(err, std::abs(v - ref[c][a]));
        else rest = std::max(rest, std::abs(v));
      }
  std::printf("  volume term vs exact Pi_N d f: %.2e (tau-modes > 0: %.2e)\n", err, rest);
  STDG_CHECK(err < 1e-13);
  STDG_CHECK(rest < 1e-13);
  // Unpadded collocation (Mx = Mt = N) is not exact for the degree-(N+1) energy terms.
  elem Vn{};
  (void)element_kernel<N, N, N>::volume_term(g, U, geo, Vn);
  real errn = 0;
  for (std::size_t a = 0; a <= N; ++a) errn = std::max(errn, std::abs(Vn[2 * nc + a] - ref[2][a]));
  std::printf("  unpadded I_N: %.2e\n", errn);
  STDG_CHECK(errn > 1e-6);
  // Negative control (T1 review finding B1): project first, then differentiate.
  const auto wrong = cheb::derivative(cheb::l2_project<N>(f2));
  const auto right = cheb::l2_project<N>(cheb::derivative(f2));
  real d = 0;
  for (std::size_t a = 0; a <= N; ++a) d = std::max(d, std::abs(wrong[a] - right[a]));
  std::printf("  |d Pi_N f - Pi_N d f| (energy) = %.2e\n", d);
  STDG_CHECK(d > 1e-3);
}

STDG_TEST(volume_term_well_balanced_curved_pipe) {
  // Hydrostatic state at rest in a curved pipe (phi cubic), linear area, constant density:
  // p = p0 - rho0 phi. V must vanish (ideal and stiffened gas).
  const poly A = pad({0.05, 0.01}), phi = scale(pad({0.0, 0.8, 0.3, -0.2}), 9.81);
  const real rho0 = 1000.0, p0 = 1.5e7;
  const poly p = add(pad({p0}), scale(phi, -rho0));
  const element_geometry<N> geo{tn(A), tn(phi)};
  const stiffened_gas w{4.4, 6e8, 0};
  const ideal_gas g{1.4};
  {
    const elem U = element_from(scale(A, rho0), poly{}, mul(A, scale(add(p, pad({4.4 * 6e8})), 1 / 3.4)));
    elem V{};
    STDG_CHECK(kernel::volume_term(w, U, geo, V) == eos_status::in_table);
    std::printf("  stiffened gas: max |V| / (A (p + gamma p_inf)) = %.2e\n",
                max_abs(V) / (0.06 * (p0 + 4.4 * 6e8)));
    STDG_CHECK(max_abs(V) < 1e-14 * 0.06 * (p0 + 4.4 * 6e8));
  }
  {
    const real r0 = 1.2, P0 = 1e5;
    const poly pg = add(pad({P0}), scale(phi, -r0));
    const elem U = element_from(scale(A, r0), poly{}, mul(A, scale(pg, 1 / 0.4)));
    elem V{};
    STDG_CHECK(kernel::volume_term(g, U, geo, V) == eos_status::in_table);
    std::printf("  ideal gas: max |V| = %.2e\n", max_abs(V));
    STDG_CHECK(max_abs(V) < 1e-14 * 0.06 * P0 * 4);
  }
  {
    // Stratified density in an inclined straight pipe: rho in P_3, p = p0 - int rho phi'.
    const poly phil = pad({0.0, 9.81 * 0.5});
    const poly rho = pad({1.2, 0.1, -0.05, 0.02});
    const auto P = cheb::antiderivative(cheb::l2_project<N - 1>(mul(rho, cheb::derivative(phil))));
    poly ps = pad({1e5});
    for (std::size_t i = 0; i < P.size(); ++i) ps[i] -= P[i];
    const element_geometry<N> geol{tn(pad({1.0})), tn(phil)};
    const elem U = element_from(rho, poly{}, scale(ps, 1 / 0.4));
    elem V{};
    STDG_CHECK(kernel::volume_term(g, U, geol, V) == eos_status::in_table);
    std::printf("  stratified: max |V| = %.2e\n", max_abs(V));
    STDG_CHECK(max_abs(V) < 1e-14 * 1e5 * 4);
  }
}

STDG_TEST(spatial_operator_well_balanced_with_area_jumps) {
  // K elements on a curved pipe with discontinuous linear areas and piecewise-constant
  // density (stationary contacts), pressure continuous and hydrostatic: volume terms, face
  // fluctuations and the lifted element operators vanish.
  constexpr std::size_t K = 4;
  const ideal_gas g{1.4};
  const real ds = 0.5;
  auto phi_s = [](real s) { return 9.81 * (0.7 * s - 0.4 * s * s + 0.1 * s * s * s); };
  rng R;
  std::vector<element_geometry<N>> geo(K);
  std::vector<elem> U(K), Res(K);
  real pface = 1e5;
  for (std::size_t i = 0; i < K; ++i) {
    std::array<real, N + 1> v{};
    const auto& x = cheb::cgl_nodes<N>();
    for (std::size_t k = 0; k <= N; ++k) v[k] = phi_s(ds * (static_cast<real>(i) + 0.5 * (1 + x[k])));
    geo[i].phi = tn(cheb::values_to_coeffs<N>(v));  // exact: phi is cubic (C^0 traces)
    geo[i].area = tn(std::array<real, N + 1>{R(0.5, 1.5), R(-0.2, 0.2), 0, 0, 0});
    const real rho = R(0.8, 1.5);
    poly A{}, p{};
    for (std::size_t a = 0; a <= N; ++a) {
      A[a] = geo[i].area[a];
      p[a] = -rho * geo[i].phi[a];
    }
    p[0] += pface + rho * phi_s(ds * static_cast<real>(i));
    U[i] = element_from(scale(A, rho), poly{}, scale(mul(A, p), 1 / 0.4));
    pface = cheb::trace_plus(to_n(p));
  }
  real dmax = 0;
  for (std::size_t i = 0; i < K; ++i) (void)kernel::volume_term(g, U[i], geo[i], Res[i]);
  for (auto kind : {dissipation::roe, dissipation::roe_lm}) {
    for (std::size_t j = 1; j < K; ++j) {
      const auto F = kernel::face_fluctuations(g, xi_trace<N>(U[j - 1], +1), xi_trace<N>(U[j], -1),
                                               face_geometry(geo[j - 1], +1), face_geometry(geo[j], -1), {kind});
      STDG_CHECK(F.status == eos_status::in_table);
      for (std::size_t c = 0; c < 3; ++c) dmax = std::max({dmax, max_abs(F.dm[c].view()), max_abs(F.dp[c].view())});
      if (kind == dissipation::roe_lm) {
        lift_right_face<N>(F.dm, Res[j - 1]);
        lift_left_face<N>(F.dp, Res[j]);
      }
    }
  }
  real rmax = 0;
  for (const auto& r : Res) rmax = std::max(rmax, max_abs(r));
  // Round-off scale: the dissipation multiplies pressure round-off (~1e-16 p) by c.
  const real scale = std::sqrt(1.4 * 1e5) * 1e5;
  std::printf("  max |D| / (c p) = %.2e, max |element operator| / (c p) = %.2e\n", dmax / scale, rmax / scale);
  STDG_CHECK(dmax < 1e-14 * scale);
  STDG_CHECK(rmax < 1e-14 * static_cast<real>((N + 1) * (N + 1)) * scale);
}

STDG_TEST(volume_tangent_vs_differences) {
  rng R;
  const stdg::euler::test::nonlinear_test_eos t{};
  const element_geometry<N> geo{tn(std::array<real, N + 1>{1.0, 0.2, -0.05, 0.01, 0.0}),
                                tn(std::array<real, N + 1>{0.0, 2.0, 0.5, -0.3, 0.1})};
  elem U{}, dU{};
  const auto q = to_conservative(t, 1.0, 0.3, 1.0, 1.0);
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::size_t i = 0; i < nc; ++i) {
      U[c * nc + i] = 0.03 * std::abs(q[c] + 0.5) * R(-1.0, 1.0) / static_cast<real>(1 + i);
      dU[c * nc + i] = R(-1.0, 1.0);
    }
    U[c * nc] = q[c];
  }
  elem T{};
  STDG_CHECK(kernel::volume_tangent(t, U, dU, geo, T) == eos_status::in_table);
  const real h = 1e-4;
  auto Vat = [&](real s) {
    elem Us = U, V{};
    for (std::size_t i = 0; i < Us.size(); ++i) Us[i] += s * h * dU[i];
    (void)kernel::volume_term(t, Us, geo, V);
    return V;
  };
  const elem p1 = Vat(1), m1 = Vat(-1), p2 = Vat(2), m2 = Vat(-2);
  real err = 0, sc = 0;
  for (std::size_t i = 0; i < T.size(); ++i) {
    const real fd = (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h);
    err = std::max(err, std::abs(fd - T[i]));
    sc = std::max(sc, std::abs(T[i]));
  }
  std::printf("  tangent vs differences: %.2e (scale %.2e)\n", err, sc);
  STDG_CHECK(err < 1e-8 * sc);
}

STDG_TEST(spatial_operator_conserves_mass_and_energy) {
  // Periodic flat pipe (phi = const) with discontinuous areas and random tau-dependent
  // states: sum_i int int (V_i + lifted D) vanishes for mass and energy (T1 Prop 3.3/3.4,
  // hypothesis (H)); momentum is not conserved (p dA is a genuine source).
  constexpr std::size_t K = 5;
  rng R;
  const ideal_gas g{1.4};
  std::vector<element_geometry<N>> geo(K);
  std::vector<elem> U(K), Res(K);
  for (std::size_t i = 0; i < K; ++i) {
    geo[i].area = tn(std::array<real, N + 1>{R(0.5, 1.5), R(-0.2, 0.2), R(-0.05, 0.05), 0, 0});
    geo[i].phi = tn(std::array<real, N + 1>{3.0, 0, 0, 0, 0});
    const auto q = to_conservative(g, R(0.8, 1.2), R(-0.5, 0.5), R(0.8, 1.2), geo[i].area[0]);
    for (std::size_t c = 0; c < 3; ++c) {
      for (std::size_t j = 0; j < nc; ++j)
        U[i][c * nc + j] = 0.05 * std::abs(q[c] + 0.3) * R(-1.0, 1.0) / static_cast<real>(1 + j);
      U[i][c * nc] = q[c];
    }
    (void)kernel::volume_term(g, U[i], geo[i], Res[i]);
  }
  for (std::size_t j = 0; j < K; ++j) {
    const std::size_t l = (j + K - 1) % K;
    const auto F = kernel::face_fluctuations(g, xi_trace<N>(U[l], +1), xi_trace<N>(U[j], -1),
                                             face_geometry(geo[l], +1), face_geometry(geo[j], -1));
    lift_right_face<N>(F.dm, Res[l]);
    lift_left_face<N>(F.dp, Res[j]);
  }
  std::array<real, 3> tot{}, mag{};
  for (std::size_t i = 0; i < K; ++i)
    for (std::size_t c = 0; c < 3; ++c) {
      const std::span<const real> rc(Res[i].data() + c * nc, nc);
      tot[c] += element_integral(rc);
      mag[c] = std::max(mag[c], max_abs(rc));
    }
  std::printf("  sum of element integrals: mass %.2e, momentum %.2e, energy %.2e (max |R| %.2e)\n", tot[0],
              tot[1], tot[2], std::max({mag[0], mag[1], mag[2]}));
  STDG_CHECK(std::abs(tot[0]) < 1e-13 * mag[0]);
  STDG_CHECK(std::abs(tot[2]) < 1e-13 * mag[2]);
  STDG_CHECK(std::abs(tot[1]) > 1e-6);
}

STDG_TEST(volume_term_balance_beyond_degree_condition) {
  // Negative control for the degree condition deg A + deg phi <= N of the element
  // well-balancing proposition: phi in P_3, A in P_2 (N = 4), constant density, state
  // projected by Pi_N. The momentum residual is a visible fraction of the gravity term.
  const real rho0 = 1.2, P0 = 1e5;
  const poly A = pad({1.0, 0.2, 0.1}), phi = scale(pad({0.0, 0.8, 0.3, -0.2}), 9.81);
  const poly p = add(pad({P0}), scale(phi, -rho0));
  const ideal_gas g{1.4};
  const auto q0 = cheb::l2_project<N>(scale(A, rho0));
  const auto q2 = cheb::l2_project<N>(mul(A, scale(p, 1 / 0.4)));
  elem Up{};
  for (std::size_t j = 0; j <= N; ++j) {
    Up[j] = q0[j];
    Up[2 * nc + j] = q2[j];
  }
  const element_geometry<N> geo{tn(A), tn(phi)};
  elem V{};
  STDG_CHECK(kernel::volume_term(g, Up, geo, V) == eos_status::in_table);
  const poly grav = mul(scale(A, rho0), cheb::derivative(phi));
  real gmax = 0;
  for (real x : cheb::cgl_nodes<32>()) gmax = std::max(gmax, std::abs(cheb::eval(grav, x)));
  const real rel = max_abs(std::span<const real>(V.data() + nc, nc)) / gmax;
  std::printf("  deg A + deg phi = 5 > N: max |V_mom| / max |A rho dphi| = %.2e\n", rel);
  STDG_CHECK(rel > 1e-3);
}

STDG_TEST(inadmissible_states_report_invalid) {
  const ideal_gas g{1.4};
  const element_geometry<N> geo{tn(pad({1.0})), tn(pad({0.0}))};
  elem U = element_from(pad({1.0}), poly{}, pad({2.5}));
  elem V{};
  STDG_CHECK(kernel::volume_term(g, U, geo, V) == eos_status::in_table);
  U[2 * nc] = -2.5;  // negative internal energy
  for (real& x : V) x = 7;
  STDG_CHECK(kernel::volume_term(g, U, geo, V) == eos_status::invalid);
  STDG_CHECK(max_abs(V) == 0);
  U[2 * nc] = 2.5;
  U[0] = 0.0;  // vacuum
  STDG_CHECK(kernel::volume_term(g, U, geo, V) == eos_status::invalid);
  elem dU{};
  STDG_CHECK(kernel::volume_tangent(g, U, dU, geo, V) == eos_status::invalid);
  const auto F = kernel::face_fluctuations(g, xi_trace<N>(U, +1), xi_trace<N>(element_from(pad({1.0}), poly{}, pad({2.5})), -1),
                                           geometry{}, geometry{});
  STDG_CHECK(F.status == eos_status::invalid);
}

int main() { return stdg::test::run_all(); }
