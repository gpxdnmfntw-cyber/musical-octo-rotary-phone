// WP-L3 (issue #91): the status channel of the SystemLaw concept (ADR 0027 §7, ADR 0062) and the
// subcell finite-volume rows of SystemSlab for the n-phase Baer-Nunziato law (L1-D for
// systems): exact tangent and blocks for every flag pattern, mixed faces and FV end
// elements, and the conservation identity of L1-D Prop. 5.3 for systems.
//
// Asserted only exact facts, derived bounds and orders (PLAN.md D16):
//   * the tangent is the derivative: the error of central differences against it falls with
//     the order 2 of the difference formula (two-sided verdict of stdg::verify);
//   * element and coupling blocks reproduce the tangent to the rounding bound of the sum;
//   * Delta totals = residual totals for phase masses (water + steam with mass transfer),
//     total momentum and total energy to the rounding bound of the sums (Higham).

#include <array>
#include <cmath>
#include <limits>
#include <cstdio>
#include <type_traits>
#include <utility>
#include <vector>

#include "l3_util.hpp"
#include "stdg/dg/euler_law.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

static_assert(std::is_same_v<decltype(std::declval<const law3&>().status(std::declval<const law3::vec&>(),
                                                                        std::declval<const law3::aux&>())),
                             stdg::eos_status>);
static_assert(dg::PositiveFunctionalLaw<law2> && dg::PositiveFunctionalLaw<law3>);
static_assert(dg::PositiveFunctionalLaw<dg::EulerLaw<euler::stiffened_gas>>);
static_assert(std::is_same_v<euler::eos_status, stdg::eos_status>);

template <class Law>
Law relaxing_law(bool mass_transfer) {
  Law L = [] {
    if constexpr (Law::n == 2)
      return Law(std::tuple{water, steam});
    else
      return Law(std::tuple{water, steam, nitrogen()});
  }();
  L.relax.kappa_p = relaxation<Law::n>::uniform(1e-4);
  L.relax.kappa_u = relaxation<Law::n>::uniform(3e3);
  L.relax.kappa_t = relaxation<Law::n>::uniform(2e5);
  if (mass_transfer) L.relax.kappa_g = 5.0;
  if constexpr (Law::n >= 3) L.relax.tau_star = 1e-4;
  return L;
}

/// Smooth state: liquid fraction, densities, velocities and pressures varying in s.
template <class Law>
typename Law::vec smooth_state(const Law& L, real s, real A) {
  constexpr std::size_t n = Law::n;
  const real sn = std::sin(2 * std::numbers::pi * s), cs = std::cos(2 * std::numbers::pi * s);
  primitive_data<n> w{};
  const real a0 = 0.45 + 0.1 * sn;
  if constexpr (n == 2) {
    w.alpha = {0.0, 1 - a0};
  } else {
    w.alpha = {0.0, 0.6 * (1 - a0), 0.4 * (1 - a0)};
  }
  for (std::size_t k = 0; k < n; ++k) {
    w.rho[k] = k == 0 ? 780.0 + 10.0 * cs : 36.0 + 2.0 * sn + 3.0 * static_cast<real>(k);
    w.u[k] = 30.0 + 5.0 * sn + 2.0 * static_cast<real>(k) * cs;  // away from u = 0 (Roe branches)
    w.p[k] = 7.0e6 * (1 + 0.01 * sn + 0.002 * static_cast<real>(k));
  }
  return to_conservative(L.eos, w, A);
}

template <class Law, std::size_t N>
struct setup {
  using slab_t = dg::SystemSlab<Law, N>;
  l3::transmissive<Law::m> bc;
  slab_t s;
  setup(const Law& L, std::size_t K, bool periodic)
      : s(L, l3::breaks(K), l3::fields<slab_t>(l3::breaks(K), [](std::size_t, real x) {
            return std::array<real, 2>{1.0 + 0.2 * std::sin(2 * std::numbers::pi * x), 9.81 * 0.3 * x};
          }),
          periodic ? dg::Ends::periodic : dg::Ends::open) {
    if (!periodic) {
      s.set_boundary(-1, &bc);
      s.set_boundary(+1, &bc);
    }
    const Law& LL = s.law();
    s.set_initial_interpolate([&](index_t, real x, const std::array<real, 2>& a) { return smooth_state(LL, x, a[0]); });
    s.set_dt(2e-5);
  }
};

/// Size of every unknown: |mean| (coefficient T_0 T_0) of its element and component.
template <class Slab>
std::vector<real> mean_size(const Slab& s, std::span<const real> U) {
  constexpr std::size_t nc = Slab::nc;
  std::vector<real> z(U.size());
  for (std::size_t i = 0; i < U.size(); ++i) z[i] = std::abs(U[i / nc * nc]);
  (void)s;
  return z;
}

/// A slab vector near the predictor: initial guess plus a perturbation of every coefficient
/// relative to the mean of its element and component.
template <class Slab>
std::vector<real> perturbed_iterate(const Slab& s, rng& r, real rel) {
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n);
  s.initial_guess(U);
  const auto z = mean_size(s, U);
  for (std::size_t i = 0; i < n; ++i) U[i] += rel * z[i] * r(-1, 1);
  return U;
}

template <class Law, std::size_t N>
void tangent_case(bool periodic, const std::vector<char>& flags) {
  setup<Law, N> st(relaxing_law<Law>(true), flags.size(), periodic);
  auto& s = st.s;
  s.set_flags(flags);
  rng r;
  const auto U = perturbed_iterate(s, r, 1e-3);
  const auto n = U.size();
  std::vector<real> dU(n), Jv(n), Rp(n), Rm(n), Up(n), Um(n);
  const auto z = mean_size(s, U);
  for (std::size_t i = 0; i < n; ++i) dU[i] = z[i] * r(-1, 1);
  s.tangent(U, dU, Jv);
  real jn = 0;
  for (const real v : Jv) jn = std::max(jn, std::abs(v));
  std::array<real, 3> h{1e-4, 5e-5, 2.5e-5}, e{};
  for (std::size_t l = 0; l < 3; ++l) {
    for (std::size_t i = 0; i < n; ++i) {
      Up[i] = U[i] + h[l] * dU[i];
      Um[i] = U[i] - h[l] * dU[i];
    }
    s.residual(Up, Rp);
    s.residual(Um, Rm);
    for (std::size_t i = 0; i < n; ++i) e[l] = std::max(e[l], std::abs((Rp[i] - Rm[i]) / (2 * h[l]) - Jv[i]) / jn);
  }
  const auto v = verify::order_verdict(h, e, 2.0);
  // blocks against the tangent: J v assembled from element and coupling blocks
  const auto K = flags.size();
  constexpr std::size_t nb = dg::SystemSlab<Law, N>::nb;
  std::vector<real> B(nb * nb), Jb(n, 0.0), absJ(n, 0.0);
  for (std::size_t i = 0; i < K; ++i)
    for (int side : {0, -1, +1}) {
      if (side != 0 && !periodic && ((side < 0 && i == 0) || (side > 0 && i + 1 == K))) continue;
      if (side == 0)
        s.element_jacobian(U, static_cast<index_t>(i), B);
      else
        s.element_coupling(U, static_cast<index_t>(i), side, B);
      const std::size_t col = (i + K + static_cast<std::size_t>(side + 1) - 1) % K;
      for (std::size_t rr = 0; rr < nb; ++rr)
        for (std::size_t c = 0; c < nb; ++c) {
          Jb[i * nb + rr] += B[rr * nb + c] * dU[col * nb + c];
          absJ[i * nb + rr] += std::abs(B[rr * nb + c] * dU[col * nb + c]);
        }
    }
  real blk = 0;  // in units of the rounding bound of the sum (3 nb terms per row)
  for (std::size_t i = 0; i < n; ++i)
    if (absJ[i] > 0) blk = std::max(blk, std::abs(Jb[i] - Jv[i]) / verify::roundoff_bound(3 * nb, absJ[i]));
  int nfv = 0;
  for (const char f : flags) nfv += f != 0 ? 1 : 0;
  std::printf("  n = %zu, N = %zu, K = %zu, %s, %d FV elements: central-difference error %.2e %.2e %.2e, order %.2f "
              "(verdict %s); blocks vs J v: %.2f of the rounding bound\n",
              Law::n, N, K, periodic ? "periodic" : "open (transmissive)", nfv, e[0], e[1], e[2], v.p_last,
              v.pass ? "pass" : "FAIL", blk);
  STDG_CHECK(v.pass);
  STDG_CHECK(blk <= 1.0);
}

template <class Law, std::size_t N>
void conservation_case(const std::vector<char>& flags) {
  constexpr std::size_t n = Law::n, nb = dg::SystemSlab<Law, N>::nb, n1 = N + 1;
  // constant A and phi: the sums over phases of momentum and energy are conservative
  using slab_t = dg::SystemSlab<Law, N>;
  const auto b = l3::breaks(flags.size());
  slab_t s(relaxing_law<Law>(true), b,
           l3::fields<slab_t>(b, [](std::size_t, real) { return std::array<real, 2>{1.0, 0.0}; }));
  const Law& L = s.law();
  s.set_initial_interpolate([&](index_t, real x, const std::array<real, 2>& a) { return smooth_state(L, x, a[0]); });
  s.set_dt(2e-5);
  s.set_flags(flags);
  rng r;
  const auto U = perturbed_iterate(s, r, 1e-2);
  std::vector<real> R(U.size());
  s.residual(U, R);
  const auto rt = s.residual_totals(R);
  const auto t0 = s.totals();
  // absolute sums for the rounding bound: |coefficient contributions| of R, of U^n and U^{n+1}
  std::vector<real> Rabs(R.size());
  for (std::size_t i = 0; i < R.size(); ++i) Rabs[i] = std::abs(R[i]);
  const auto rabs = s.residual_totals(Rabs);
  s.accept(U);
  const auto t1 = s.totals();
  // groups: water + steam mass; each other phase mass; total momentum; total energy
  std::vector<std::vector<std::size_t>> groups{{index_u(n, 0, 0), index_u(n, 1, 0)}};
  for (std::size_t k = 2; k < n; ++k) groups.push_back({index_u(n, k, 0)});
  std::vector<std::size_t> mom, en;
  for (std::size_t k = 0; k < n; ++k) {
    mom.push_back(index_u(n, k, 1));
    en.push_back(index_u(n, k, 2));
  }
  groups.push_back(mom);
  groups.push_back(en);
  real worst = 0;
  for (const auto& g : groups) {
    real d = 0, scale = 0;
    for (const std::size_t c : g) {
      d += t1[c] - t0[c] - rt[c];
      scale += std::abs(t1[c]) + std::abs(t0[c]) + std::abs(rabs[c]);
    }
    // terms: the residual entries (each a chain of slab_operation_count operations) and the
    // quadrature sums over the K nb coefficients
    const auto nops = static_cast<std::size_t>(slab_t::slab_operation_count) + flags.size() * nb + n1 * n1;
    worst = std::max(worst, std::abs(d) / verify::roundoff_bound(nops, scale));
  }
  int nfv = 0;
  for (const char f : flags) nfv += f != 0 ? 1 : 0;
  std::printf("  n = %zu, N = %zu, %d of %zu elements FV: |Delta totals - residual totals| <= %.3f of the rounding bound "
              "(water+steam, other phase masses, total momentum, total energy)\n",
              n, N, nfv, flags.size(), worst);
  STDG_CHECK(worst <= 1.0);
}

}  // namespace

STDG_TEST(status_channel_reports_and_rejects) {
  // The shared status type is the SystemLaw member (ADR 0027 §7, ADR 0062). An invalid state makes the
  // residual throw InadmissibleState (CallbackStatus::inadmissible in SlabSystem); the
  // status report counts it, for DG nodes and for FV subcell values.
  setup<law3, 2> st(relaxing_law<law3>(false), 5, true);
  auto& s = st.s;
  std::vector<real> U(static_cast<std::size_t>(s.size())), R(U.size());
  s.initial_guess(U);
  const auto c0 = s.status_report(U);
  STDG_CHECK(c0.invalid == 0 && c0.in_table > 0);
  U[2 * law3::m * 9] = -0.2;  // alpha_1 coefficient T_0 T_0 of element 2: alpha_1 < 0
  bool threw = false;
  try {
    s.residual(U, R);
  } catch (const dg::InadmissibleState&) {
    threw = true;
  }
  const auto c1 = s.status_report(U);
  s.set_flags(std::vector<char>{0, 0, 1, 0, 0});
  bool threw_fv = false;
  try {
    s.residual(U, R);
  } catch (const dg::InadmissibleState&) {
    threw_fv = true;
  }
  const auto c2 = s.status_report(U);
  std::printf("  invalid states: DG %ld of %ld, FV %ld of %ld; residual throws: DG %d, FV %d\n", c1.invalid,
              c1.in_table + c1.extended + c1.invalid, c2.invalid, c2.in_table + c2.extended + c2.invalid, threw ? 1 : 0,
              threw_fv ? 1 : 0);
  STDG_CHECK(threw && threw_fv && c1.invalid > 0 && c2.invalid > 0);
}

STDG_TEST(subcell_tangent_and_blocks_are_exact) {
  // A(s) and gravity, all relaxation processes with mass transfer (and the lock for n = 3);
  // open ends with FV end elements and periodic meshes; mixed DG|FV and FV|FV faces.
  tangent_case<law2, 2>(false, {1, 0, 1, 1, 0});
  tangent_case<law2, 2>(true, {0, 1, 0, 0, 1});
  tangent_case<law3, 2>(false, {1, 1, 0, 1, 1});
  tangent_case<law3, 3>(true, {0, 1, 1, 0, 0, 1});
  tangent_case<law3, 1>(false, {0, 0, 0, 0});  // no flags: the DG path
}

STDG_TEST(conservation_identity_for_every_flag_pattern) {
  conservation_case<law2, 2>({0, 0, 0, 0, 0});
  conservation_case<law2, 2>({1, 0, 1, 1, 0});
  conservation_case<law3, 2>({0, 1, 0, 1, 1});
  conservation_case<law3, 3>({1, 1, 1, 1, 1});
}

STDG_TEST(status_is_invalid_exactly_under_the_hard_conditions) {
  // ADR 0062 decision 5: one state per hard condition of ADR 0019 §1, and `admissible` is
  // status != invalid. For a stiffened gas c^2 <= 0, T <= 0 and the EOS condition
  // p + p_inf > 0 coincide (c^2 = gamma (p + p_inf) / rho, p + p_inf = (gamma - 1) rho c_v T),
  // so one state covers the three.
  const law3 L = make_law3();
  primitive_data<3> w{};
  w.alpha = {0.5, 0.3, 0.2};
  w.rho = {800.0, 30.0, 60.0};
  w.u = {1.0, 2.0, 3.0};
  w.p = {7e6, 7e6, 7e6};
  const law3::aux a{1.0, 0.0};
  const law3::vec q = to_conservative(L.eos, w, a[0]);
  STDG_CHECK(L.status(q, a) == eos_status::in_table && L.admissible(q, a));
  auto changed = [&](std::size_t i, real v) {
    law3::vec r = q;
    r[i] = v;
    return r;
  };
  const real m0 = q[index_u(3, 0, 0)];
  struct hard_case {
    const char* what;
    law3::vec q;
    law3::aux a;
  };
  const std::array<hard_case, 8> cases{{
      {"A = 0", q, {0.0, 0.0}},
      {"A < 0", q, {-1.0, 0.0}},
      {"alpha_0 <= 0", changed(index_alpha(1), 0.8), a},
      {"alpha_1 <= 0", changed(index_alpha(1), 0.0), a},
      {"partial mass of phase 2 <= 0", changed(index_u(3, 2, 0), 0.0), a},
      {"q not finite", changed(index_u(3, 1, 1), std::numeric_limits<real>::quiet_NaN()), a},
      {"A not finite", q, {std::numeric_limits<real>::infinity(), 0.0}},
      {"EOS invalid (p + p_inf <= 0, so c^2 <= 0 and T <= 0)",
       changed(index_u(3, 0, 2), m0 * water.q), a},  // e = q_water: p = -gamma p_inf
  }};
  for (const auto& c : cases) {
    const eos_status st = L.status(c.q, c.a);
    std::printf("  %-55s status invalid: %d, admissible: %d\n", c.what, st == eos_status::invalid ? 1 : 0,
                L.admissible(c.q, c.a) ? 1 : 0);
    STDG_CHECK(st == eos_status::invalid && !L.admissible(c.q, c.a));
  }
  // EulerLaw: A > 0, finite q, A rho > 0 and the EOS condition.
  const dg::EulerLaw<euler::ideal_gas> E{};
  const dg::svec<3> qe{1.2, 0.5, 2.5e5};
  const dg::svec<2> ae{1.0, 0.0};
  STDG_CHECK(E.status(qe, ae) != eos_status::invalid && E.admissible(qe, ae));
  const std::array<std::pair<dg::svec<3>, dg::svec<2>>, 5> ec{{{qe, {0.0, 0.0}},
                                                               {{0.0, 0.5, 2.5e5}, ae},
                                                               {{1.2, std::numeric_limits<real>::quiet_NaN(), 2.5e5}, ae},
                                                               {{1.2, 0.5, 0.0}, ae},
                                                               {{-1.2, 0.5, 2.5e5}, ae}}};
  for (const auto& [qq, aa] : ec) STDG_CHECK(E.status(qq, aa) == eos_status::invalid && !E.admissible(qq, aa));
}

int main() { return stdg::test::run_all(); }
