// Path-conservative fluctuations of the n-phase Baer-Nunziato kernels (WP-BN, issue #80):
// path identity, closed-form path integrals, conservation, well-balancing, contacts.
// Theory: T2 Props. 9.2, 9.3, 9.5, Sect. 3.5; T1 C6, C7.

#include "bn_test_util.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

// Rounding gate: 64 unit round-offs of the row magnitude (flux_magnitude). 64 bounds the
// number of rounded operations between the primitive data and one fluctuation entry divided
// by the cancellation-free magnitude; the measured values are printed.
constexpr real round_tol = 64 * eps;

template <std::size_t n>
primitive_data<n> blend(const primitive_data<n>& a, const primitive_data<n>& b, real t) {
  primitive_data<n> w{};
  for (std::size_t k = 0; k < n; ++k) {
    w.alpha[k] = a.alpha[k] + t * (b.alpha[k] - a.alpha[k]);
    w.rho[k] = a.rho[k] + t * (b.rho[k] - a.rho[k]);
    w.u[k] = a.u[k] + t * (b.u[k] - a.u[k]);
    w.p[k] = a.p[k] + t * (b.p[k] - a.p[k]);
  }
  return w;
}

template <class Law>
qvec<real, Law::n> magnitude(const Law& L, const primitive_data<Law::n>& wl, real Al,
                             const primitive_data<Law::n>& wr, real Ar) {
  const auto a = flux_magnitude(to_primitive(L.eos, to_conservative(L.eos, wl, Al), Al));
  const auto b = flux_magnitude(to_primitive(L.eos, to_conservative(L.eos, wr, Ar), Ar));
  qvec<real, Law::n> s{};
  for (std::size_t i = 0; i < Law::m; ++i) s[i] = std::max(a[i], b[i]);
  return s;
}

/// D^- + D^+ = f_R - f_L + N for every dissipation, and N (without Dalton forces) against a
/// reference quadrature of the pointwise product along the primitive path.
template <class Law>
void check_path(Law L, const char* name, unsigned long long seed) {
  constexpr std::size_t n = Law::n;
  constexpr std::size_t m = Law::m;
  rng r{seed};
  real worst_id = 0, worst_path = 0;
  for (int it = 0; it < 30; ++it) {
    const primitive_data<n> pl = random_state<n>(r), pr = random_state<n>(r);
    const std::array<real, 2> al{r(0.5, 2.0), r(-5, 5)}, ar{r(0.5, 2.0), r(-5, 5)};
    const auto ql = to_conservative(L.eos, pl, al[0]), qr = to_conservative(L.eos, pr, ar[0]);
    const auto wl = to_primitive(L.eos, ql, al[0]), wr = to_primitive(L.eos, qr, ar[0]);
    const auto scale = magnitude(L, pl, al[0], pr, ar[0]);
    const auto fl = L.flux(ql, al), fr = L.flux(qr, ar);
    for (bool dalton : {true, false}) {
      L.options.dalton = dalton;
      const auto N = path_integral(wl, wr, geometry{al[0], al[1]}, geometry{ar[0], ar[1]}, dalton);
      for (auto kind : {dissipation::roe, dissipation::roe_lm, dissipation::rusanov}) {
        L.options.face.kind = kind;
        const auto D = L.fluctuations(ql, qr, al, ar);
        std::array<real, m> res{};
        for (std::size_t i = 0; i < m; ++i) res[i] = D.dm[i] + D.dp[i] - (fr[i] - fl[i] + N[i]);
        worst_id = std::max(worst_id, max_rel(res, scale));
      }
      if (dalton && n >= 3) continue;
      // Reference: int_0^1 B(psi(t)) psi'(t) dt with psi linear in the primitive variables.
      const real dA = ar[0] - al[0], dphi = ar[1] - al[1];
      const auto ref = simpson(
          [&](real t) {
            const real A = al[0] + t * dA;
            const auto q = to_conservative(L.eos, blend(pl, pr, t), A);
            const auto w = to_primitive(L.eos, q, A);
            std::array<real, m> dq{};  // only the alpha components enter without Dalton forces
            for (std::size_t l = 1; l < n; ++l) dq[index_alpha(l)] = pr.alpha[l] - pl.alpha[l];
            return nonconservative(w, q, dq, dA, dphi, false);
          },
          0.0, 1.0, 64);
      std::array<real, m> res{};
      for (std::size_t i = 0; i < m; ++i) res[i] = N[i] - ref[i];
      worst_path = std::max(worst_path, max_rel(res, scale));
    }
  }
  std::printf("  %s: |D- + D+ - (df + N)| = %.1e, |N - quadrature| = %.1e (relative to the flux magnitude)\n",
              name, worst_id, worst_path);
  STDG_CHECK(worst_id <= round_tol);
  // Composite Simpson with h = 1/128 on a polynomial of degree <= 5: error h^4/180 max|f''''|,
  // below 1e-10 of the integrand magnitude.
  STDG_CHECK(worst_path <= 1e-10);
}

}  // namespace

STDG_TEST(path_identity_and_path_integral) {
  check_path(make_law2(), "n = 2", 21);
  check_path(make_law3(), "n = 3", 22);
  check_path(make_law4(), "n = 4", 23);
}

STDG_TEST(dalton_log_integral_is_closed_form) {
  // int_0^1 P(t) x'(t)/x(t) dt against composite Simpson in y = ln x (smooth for every ratio),
  // for the ratios of T2 Sect. 3.5: 1 + 1e-6 (series branch), 1.0001, 2, 10, 1e4, 1e-4.
  using detail::lin;
  const std::array<lin<real>, 5> f{{{1.2, 0.7}, {0.3, 0.45}, {7.0e6, 6.1e6}, {0.6, 0.2}, {12.0, -7.0}}};
  real worst = 0;
  for (real ratio : {1.0 + 1e-6, 1.0001, 2.0, 10.0, 1e4, 1e-4}) {
    const real xl = ratio > 1 ? 0.9 / ratio : 0.9, xr = ratio > 1 ? 0.9 : 0.9 * ratio;
    for (std::size_t K : {std::size_t{4}, std::size_t{5}}) {
      const real yl = 0.0, yr = std::log1p((xr - xl) / xl);  // y = ln(x / x_L), no cancellation
      real mag = 0;
      auto P = [&](real y) {
        const real t = xl * std::expm1(y - yl) / (xr - xl);
        real prod = 1;
        for (std::size_t i = 0; i < K; ++i) prod *= f[i].at(t);
        return prod;
      };
      const real ref = simpson(P, yl, yr, 4096);
      mag = simpson([&](real y) { return std::abs(P(y)); }, yl, yr, 4096);
      real got = 0;
      if (K == 4) got = log_path_integral<real, 4>({f[0], f[1], f[2], f[3]}, xl, xr);
      else got = log_path_integral<real, 5>(f, xl, xr);
      const real err = std::abs(got - ref) / std::abs(mag);
      std::printf("  x_R/x_L = %-9.3g K = %zu: relative error %.1e\n", xr / xl, K, err);
      worst = std::max(worst, err);
    }
  }
  // Bound: recurrence amplification eps_c^-K with eps_c = eps^(1/32) and K = 5 is 281, times
  // the (K + 1) coefficients, times the unit round-off: 3.7e-13. The Simpson reference has
  // h^4/180 with h = ln(1e4)/8192, far below.
  STDG_CHECK(worst <= 6 * std::pow(eps, 1.0 - 5.0 / 32.0));
}

STDG_TEST(interface_terms_conserve_total_momentum_and_energy) {
  // Without area change and gravity the non-conservative products only exchange momentum and
  // energy between the phases (T2 Cor. 2.4, Prop. 3.6): sum_k N_k = 0; mass rows are zero.
  auto run = [](auto L, const char* name, unsigned long long seed) {
    constexpr std::size_t n = std::remove_cvref_t<decltype(L)>::n;
    rng r{seed};
    real worst = 0;
    for (int it = 0; it < 50; ++it) {
      const primitive_data<n> pl = random_state<n>(r), pr = random_state<n>(r);
      const real A = r(0.5, 2.0);
      const auto wl = to_primitive(L.eos, to_conservative(L.eos, pl, A), A);
      const auto wr = to_primitive(L.eos, to_conservative(L.eos, pr, A), A);
      const auto N = path_integral(wl, wr, geometry{A, 0.0}, geometry{A, 0.0}, true);
      real mom = 0, en = 0, amom = 0, aen = 0;
      for (std::size_t k = 0; k < n; ++k) {
        STDG_CHECK(N[index_u(n, k, 0)] == 0.0);
        mom += N[index_u(n, k, 1)];
        en += N[index_u(n, k, 2)];
        amom += std::abs(N[index_u(n, k, 1)]);
        aen += std::abs(N[index_u(n, k, 2)]);
      }
      worst = std::max({worst, std::abs(mom) / amom, std::abs(en) / aen});
    }
    std::printf("  %s: |sum_k N_k| / sum_k |N_k| = %.1e\n", name, worst);
    STDG_CHECK(worst <= round_tol);
  };
  run(make_law2(), "n = 2", 31);
  run(make_law3(), "n = 3", 32);
  run(make_law4(), "n = 4", 33);
}

namespace {

/// Gas fractions and densities of `w` rescaled so that the gas composition x_j equals that of
/// `ref` (x_j ~ alpha_j rho_j R_j): keeps alpha_0 and the gas densities, redistributes the gas
/// volume. With equal gas densities on both sides this means equal alpha_j / (1 - alpha_0).
template <std::size_t n>
void uniform_composition(primitive_data<n>& w, const primitive_data<n>& ref) {
  real gl = 0;
  for (std::size_t k = 1; k < n; ++k) gl += ref.alpha[k];
  real a0 = 1;
  for (std::size_t k = 1; k < n; ++k) a0 -= w.alpha[k];
  for (std::size_t k = 1; k < n; ++k) {
    w.alpha[k] = (1 - a0) * ref.alpha[k] / gl;
    w.rho[k] = ref.rho[k];
  }
}

}  // namespace

STDG_TEST(rest_states_are_preserved) {
  // T2 Prop. 9.5(a): u = 0, one pressure, arbitrary jumps of alpha, rho_k and A: D^-/+ = 0 for
  // the Roe-type dissipations. With Dalton forces the gas composition must be uniform (T2
  // Remark 5.8(3)); a composition jump at rest is a force (checked: D != 0).
  auto run = [](auto L, const char* name, unsigned long long seed) {
    constexpr std::size_t n = std::remove_cvref_t<decltype(L)>::n;
    rng r{seed};
    real worst = 0, worst_rus = 0, force = 0;
    for (int it = 0; it < 50; ++it) {
      primitive_data<n> pl = random_state<n>(r), pr = random_state<n>(r);
      const real p = 7.0e6 * r(0.5, 2.0);
      for (std::size_t k = 0; k < n; ++k) {
        pl.u[k] = pr.u[k] = 0;
        pl.p[k] = pr.p[k] = p;
      }
      const std::array<real, 2> al{r(0.5, 2.0), 3.0}, ar{r(0.5, 2.0), 3.0};
      const auto scale = magnitude(L, pl, al[0], pr, ar[0]);
      if (n >= 3) {  // composition jump: not a rest state with Dalton forces
        L.options.dalton = true;
        L.options.face.kind = dissipation::roe;
        const auto D = L.fluctuations(to_conservative(L.eos, pl, al[0]), to_conservative(L.eos, pr, ar[0]), al, ar);
        force = std::max(force, std::max(max_rel(D.dm, scale), max_rel(D.dp, scale)));
        L.options.dalton = false;
        for (auto kind : {dissipation::roe, dissipation::roe_lm}) {
          L.options.face.kind = kind;
          const auto D0 =
              L.fluctuations(to_conservative(L.eos, pl, al[0]), to_conservative(L.eos, pr, ar[0]), al, ar);
          worst = std::max(worst, std::max(max_rel(D0.dm, scale), max_rel(D0.dp, scale)));
        }
        L.options.dalton = true;
      }
      uniform_composition(pr, pl);
      const auto ql = to_conservative(L.eos, pl, al[0]), qr = to_conservative(L.eos, pr, ar[0]);
      for (auto kind : {dissipation::roe, dissipation::roe_lm, dissipation::rusanov}) {
        L.options.face.kind = kind;
        const auto D = L.fluctuations(ql, qr, al, ar);
        const real e = std::max(max_rel(D.dm, scale), max_rel(D.dp, scale));
        (kind == dissipation::rusanov ? worst_rus : worst) = std::max(kind == dissipation::rusanov ? worst_rus : worst, e);
      }
    }
    std::printf("  %s: Roe-type |D| = %.1e, Rusanov |D| = %.1e, composition jump with Dalton forces |D| = %.1e\n",
                name, worst, worst_rus, force);
    STDG_CHECK(worst <= round_tol);
    STDG_CHECK(worst_rus > 1e3 * round_tol);  // T2 Prop. 9.5(e): Rusanov is not well-balanced
    if (n >= 3) STDG_CHECK(force > 1e3 * round_tol);
  };
  run(make_law2(), "n = 2", 41);
  run(make_law3(), "n = 3", 42);
  run(make_law4(), "n = 4", 43);
}

STDG_TEST(discrete_hydrostatic_balance_with_gravity_and_area_jump) {
  // u = 0 with gravity: the face is balanced iff, for every phase,
  //   dp_k + dphi int A alpha_k rho_k / int A alpha_k + c_k / int A alpha_k = 0
  // (the "balanced pressure jump" of fluctuation.hpp). The right pressures are solved from
  // this condition (linear in them); then D^-/+ = 0 for arbitrary jumps of alpha, rho_k, A, phi.
  auto run = [](auto L, const char* name, unsigned long long seed) {
    constexpr std::size_t n = std::remove_cvref_t<decltype(L)>::n;
    constexpr std::size_t m = std::remove_cvref_t<decltype(L)>::m;
    rng r{seed};
    real worst = 0, worst_dp = 0;
    for (int it = 0; it < 50; ++it) {
      primitive_data<n> pl = random_state<n>(r), pr = random_state<n>(r);
      for (std::size_t k = 0; k < n; ++k) pl.u[k] = pr.u[k] = 0;
      uniform_composition(pr, pl);
      const std::array<real, 2> al{r(0.5, 2.0), 0.0}, ar{r(0.5, 2.0), 9.81 * r(-2.0, 2.0)};
      // The central momentum rows are affine in the right pressures: Newton in one step,
      // repeated once to remove rounding.
      L.options.face.kind = dissipation::roe;
      auto central = [&](const primitive_data<n>& right) {
        const auto D = L.fluctuations(to_conservative(L.eos, pl, al[0]), to_conservative(L.eos, right, ar[0]), al, ar);
        std::array<real, n> c{};
        for (std::size_t k = 0; k < n; ++k) c[k] = D.dm[index_u(n, k, 1)] + D.dp[index_u(n, k, 1)];
        return c;
      };
      for (int sweep = 0; sweep < 3; ++sweep) {
        // gases first (their rows do not involve the liquid pressure), then the liquid
        for (std::size_t kk = 0; kk < n; ++kk) {
          const std::size_t k = (kk + 1) % n;
          const real h = 1.0e5;
          const real c0 = central(pr)[k];
          primitive_data<n> pp = pr;
          pp.p[k] += h;
          const real c1 = central(pp)[k];
          pr.p[k] -= c0 * h / (c1 - c0);
        }
      }
      worst_dp = std::max(worst_dp, std::abs(pr.p[0] - pl.p[0]));
      const auto scale = magnitude(L, pl, al[0], pr, ar[0]);
      const auto ql = to_conservative(L.eos, pl, al[0]), qr = to_conservative(L.eos, pr, ar[0]);
      STDG_CHECK(L.admissible(ql, al) && L.admissible(qr, ar));
      for (auto kind : {dissipation::roe, dissipation::roe_lm}) {
        L.options.face.kind = kind;
        const auto D = L.fluctuations(ql, qr, al, ar);
        std::array<real, m> dm = D.dm, dp = D.dp;
        worst = std::max(worst, std::max(max_rel(dm, scale), max_rel(dp, scale)));
      }
    }
    std::printf("  %s: |D| = %.1e at hydrostatic pressure jumps up to %.2e Pa\n", name, worst, worst_dp);
    STDG_CHECK(worst <= round_tol);
    STDG_CHECK(worst_dp > 1e3);  // the test is not vacuous
  };
  run(make_law2(), "n = 2", 51);
  run(make_law3(), "n = 3", 52);
  run(make_law4(), "n = 4", 53);
}

STDG_TEST(moving_contacts_are_upwinded_exactly) {
  // T2 Prop. 9.5(c), (d) with stiffened-gas phases: uniform velocity u, uniform gas pressures,
  // uniform sum_k alpha_k p_k (so the liquid pressure may jump with alpha: zero-slip contact
  // with pressure disequilibrium), arbitrary jumps of alpha and rho_k at uniform gas
  // composition. The exact solution is advection with u, so Roe-type upwinding gives
  // D^- = 0 for u > 0 and D^+ = 0 for u < 0.
  auto run = [](auto L, const char* name, unsigned long long seed, bool disequilibrium) {
    constexpr std::size_t n = std::remove_cvref_t<decltype(L)>::n;
    rng r{seed};
    real worst = 0, moved = 0;
    for (int it = 0; it < 50; ++it) {
      primitive_data<n> pl = random_state<n>(r), pr = random_state<n>(r);
      uniform_composition(pr, pl);
      const real u = (it % 2 == 0 ? 1.0 : -1.0) * r(0.5, 40.0);
      const real p = 7.0e6 * r(0.5, 2.0);
      real sl = 0, sr = 0;
      for (std::size_t k = 0; k < n; ++k) {
        pl.u[k] = pr.u[k] = u;
        pl.p[k] = pr.p[k] = k == 0 || !disequilibrium ? p : p * r(0.8, 1.2);
      }
      real a0l = 1, a0r = 1;
      for (std::size_t k = 1; k < n; ++k) {
        a0l -= pl.alpha[k];
        a0r -= pr.alpha[k];
        sl += pl.alpha[k] * pl.p[k];
        sr += pr.alpha[k] * pr.p[k];
      }
      pr.p[0] = (a0l * pl.p[0] + sl - sr) / a0r;  // sum_k alpha_k p_k uniform
      const real A = r(0.5, 2.0);
      const std::array<real, 2> a{A, 1.0};
      const auto scale = magnitude(L, pl, A, pr, A);
      const auto ql = to_conservative(L.eos, pl, A), qr = to_conservative(L.eos, pr, A);
      STDG_CHECK(L.admissible(ql, a) && L.admissible(qr, a));
      for (auto kind : {dissipation::roe, dissipation::roe_lm}) {
        L.options.face.kind = kind;
        const auto D = L.fluctuations(ql, qr, a, a);
        worst = std::max(worst, max_rel(u > 0 ? D.dm : D.dp, scale));
        moved = std::max(moved, max_rel(u > 0 ? D.dp : D.dm, scale));
      }
    }
    std::printf("  %s%s: upwind side |D| = %.1e, downwind side |D| = %.1e\n", name,
                disequilibrium ? ", pressure disequilibrium" : "", worst, moved);
    STDG_CHECK(worst <= round_tol);
    STDG_CHECK(moved > 1e3 * round_tol);
  };
  run(make_law2(), "n = 2", 61, false);
  run(make_law3(), "n = 3", 62, false);
  run(make_law4(), "n = 4", 63, false);
  run(make_law2(), "n = 2", 64, true);
  run(make_law3(), "n = 3", 65, true);
}

STDG_TEST(area_and_potential_are_never_diffused) {
  // T2 Prop. 9.5(b): A and phi are data, not unknowns; the dissipation acts on the dynamic
  // jump only. A pure geometry jump at a uniform rest state leaves no fluctuation, for every
  // dissipation including Rusanov (which acts on dq, and dq != 0 here because q contains A).
  law3 L = make_law3();
  rng r{71};
  real worst = 0;
  for (int it = 0; it < 30; ++it) {
    primitive_data<3> w = random_state<3>(r);
    for (std::size_t k = 0; k < 3; ++k) {
      w.u[k] = 0;
      w.p[k] = 7.0e6;
    }
    const std::array<real, 2> al{r(0.5, 2.0), 0.0}, ar{r(0.5, 2.0), 0.0};
    const auto scale = magnitude(L, w, al[0], w, ar[0]);
    for (auto kind : {dissipation::roe, dissipation::roe_lm, dissipation::rusanov}) {
      L.options.face.kind = kind;
      const auto D = L.fluctuations(to_conservative(L.eos, w, al[0]), to_conservative(L.eos, w, ar[0]), al, ar);
      worst = std::max(worst, std::max(max_rel(D.dm, scale), max_rel(D.dp, scale)));
    }
  }
  std::printf("  area jump at a uniform rest state: |D| = %.1e\n", worst);
  STDG_CHECK(worst <= round_tol);
}

int main() { return stdg::test::run_all(); }
