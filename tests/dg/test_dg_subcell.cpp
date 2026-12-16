// A-posteriori subcell finite-volume fallback for the implicit space-time DG slab (WP L1-D).
// All solver runs use KINSOL's default tolerances (PLAN.md D16); conservation is asserted
// through the identity  Delta mass = residual_mass(R)  (round-off), not through a tolerance.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/dg/subcell_slab.hpp"
#include "stdg/dg/troubled.hpp"
#include "stdg/solver/context.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

constexpr real pi = std::numbers::pi;

real shock_u0(real x) { return 0.5 + std::sin(2 * pi * x); }

/// Exact entropy solution for u0 = 0.5 + sin(2 pi x): Galilean shift of the sine wave,
/// whose shock sits at x' = 1/2; the root of v = sin(2 pi (x' - v t)) with the sign of the
/// branch is unique and found by bisection.
real shock_exact(real x, real t) {
  real xp = x - 0.5 * t;
  xp -= std::floor(xp);
  real lo = xp < 0.5 ? 0.0 : -1.0, hi = xp < 0.5 ? 1.0 : 0.0;
  for (int it = 0; it < 80; ++it) {
    const real mid = 0.5 * (lo + hi);
    (mid - std::sin(2 * pi * (xp - mid * t)) > 0 ? hi : lo) = mid;
  }
  return 0.5 + 0.5 * (lo + hi);
}

template <std::size_t N>
std::vector<char> pattern(index_t K, unsigned seed) {
  std::mt19937 gen(seed);
  std::vector<char> f(static_cast<std::size_t>(K));
  for (auto& c : f) c = (gen() % 2 == 0) ? 1 : 0;
  return f;
}

template <std::size_t N>
void jacobian_and_mass_identity() {
  constexpr index_t K = 6;
  constexpr std::size_t nb = (N + 1) * (N + 1);
  SubcellScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0});
  s.set_initial_project(shock_u0);
  s.set_dt(0.37);
  std::mt19937 gen(5);
  std::uniform_real_distribution<real> d(-1, 1);
  const auto n = static_cast<std::size_t>(s.size());
  std::vector<real> U(n), V(n), R(n), Rp(n), Rm(n), JV(n);
  for (unsigned seed : {1u, 2u, 3u}) {
    const auto f = seed == 3u ? std::vector<char>(static_cast<std::size_t>(K), 1) : pattern<N>(K, seed);
    s.set_flags(f);
    s.initial_guess(U);
    for (auto& v : U) v += 0.2 * d(gen);
    for (auto& v : V) v = d(gen);
    // (a) exact tangent vs central differences
    s.residual(U, R);
    s.tangent(U, V, JV);
    const real h = 1e-6;
    std::vector<real> Up(U), Um(U);
    for (std::size_t i = 0; i < n; ++i) {
      Up[i] += h * V[i];
      Um[i] -= h * V[i];
    }
    s.residual(Up, Rp);
    s.residual(Um, Rm);
    real err = 0, scale = 0;
    for (std::size_t i = 0; i < n; ++i) {
      err = std::max(err, std::abs(JV[i] - (Rp[i] - Rm[i]) / (2 * h)));
      scale = std::max(scale, std::abs(JV[i]));
    }
    STDG_CHECK(err <= 1e-8 * scale);
    // (b) element blocks (diagonal and both couplings) reproduce J v
    std::vector<real> blk(nb * nb), acc(n, 0.0);
    for (index_t e = 0; e < K; ++e)
      for (int w : {-1, 0, 1}) {
        s.element_block(U, e, w, blk);
        const auto q = static_cast<std::size_t>((e + K + w) % K);
        for (std::size_t r = 0; r < nb; ++r)
          for (std::size_t c = 0; c < nb; ++c)
            acc[static_cast<std::size_t>(e) * nb + r] += blk[r * nb + c] * V[q * nb + c];
      }
    real berr = 0;
    for (std::size_t i = 0; i < n; ++i) berr = std::max(berr, std::abs(acc[i] - JV[i]));
    STDG_CHECK(berr <= 1e-12 * scale);
    // (c) mass identity for an arbitrary (non-converged) iterate and flag pattern
    const real m0 = s.mass();
    SubcellScalarSlab<Burgers, N> t = s;
    t.accept(U);
    const real dm = t.mass() - m0;
    STDG_CHECK(std::abs(dm - s.residual_mass(R)) <= 1e-13);
    std::printf("  N=%zu flags#%u: |Jv - FD| %.1e, |blocks - Jv| %.1e, mass identity %.1e\n", N,
                seed, err / scale, berr / scale, std::abs(dm - s.residual_mass(R)));
  }
}

struct ShockRun {
  SubcellMarchStats st;
  real l1 = 0, umin = 0, umax = 0, drift = 0;
};

template <std::size_t N>
ShockRun burgers_shock(index_t K, real cfl, bool sticky, SlabSystem::Preconditioner pc) {
  solver::Context ctx;
  SubcellScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0});
  s.set_initial_project(shock_u0);
  const real T = 0.4;  // shock forms at 1/(2 pi) = 0.159
  const real dx = 1.0 / static_cast<real>(K);
  const auto steps = static_cast<index_t>(std::ceil(T * 1.5 / (cfl * dx)));
  SubcellMarchOptions mo;
  mo.sticky = sticky;
  mo.preconditioner = pc;
  ShockRun r;
  const real m0 = s.mass();
  r.st = march_subcell(ctx, s, steps, T / static_cast<real>(steps), mo);
  r.drift = std::abs(s.mass() - m0);
  // range of the final data: rigorous enclosure for DG data, subcell values for FV data
  cheb::RangeCertifier cert(N + 1);
  r.umin = 1e300;
  r.umax = -1e300;
  const auto enc = s.start_encoding();
  for (index_t e = 0; e < K; ++e) {
    if (enc[static_cast<std::size_t>(e)] != 0) {
      for (const real w : s.start_subcells(e)) {
        r.umin = std::min(r.umin, w);
        r.umax = std::max(r.umax, w);
      }
    } else {
      r.umin = std::min(r.umin, cert.min(s.trace(e)).lo);
      r.umax = std::max(r.umax, cert.max(s.trace(e)).hi);
    }
  }
  // L1 error (midpoint rule on 200 points per element; the solution has a shock)
  constexpr int Q = 200;
  for (index_t e = 0; e < K; ++e)
    for (int q = 0; q < Q; ++q) {
      const real xi = -1 + (2.0 * q + 1) / Q;
      r.l1 += std::abs(cheb::eval(s.trace(e), xi) - shock_exact(s.mesh().x(e, xi), T)) * dx / Q;
    }
  return r;
}

template <std::size_t N>
void shock_case(real cfl, bool sticky, SlabSystem::Preconditioner pc) {
  constexpr index_t K = 30;
  const ShockRun r = burgers_shock<N>(K, cfl, sticky, pc);
  const auto& st = r.st;
  std::printf("  N=%zu CFL %.0f %s %s: slabs %ld solves %ld (max %ld/slab, %ld failed) newton %ld "
              "krylov %ld | FV %.1f%% rough %ld smooth-accepted %ld released %ld | range [%.4f, %.4f] "
              "L1 %.2e | mass: identity %.1e, residual mean %.1e, drift %.1e, |R| %.1e\n",
              N, cfl, sticky ? "sticky" : "fresh ",
              pc == SlabSystem::Preconditioner::line ? "line" : "bjac", static_cast<long>(st.slabs),
              st.solves, st.max_solves_per_slab, st.failed_solves, st.newton, st.krylov,
              100.0 * static_cast<real>(st.troubled_element_slabs) / static_cast<real>(st.slabs * K),
              static_cast<long>(st.dmp_rough), static_cast<long>(st.dmp_smooth),
              static_cast<long>(st.released), r.umin, r.umax, r.l1, st.max_mass_defect,
              st.max_residual_mass, r.drift, st.max_fnorm);
  STDG_CHECK(st.converged);
  STDG_CHECK(st.troubled_element_slabs > 0);                 // the shock was detected
  STDG_CHECK(st.max_mass_defect <= 1e-14);                   // conservation: round-off
  STDG_CHECK(r.drift <= static_cast<real>(st.slabs) * (st.max_residual_mass + 1e-14));
  // bounded: the initial range is [-0.5, 1.5]; exact solution at T=0.4 has range of width
  // < 2. Accepted smooth extrema may exceed the data range only at truncation-error level.
  STDG_CHECK(r.umin >= -0.5 - 1e-2 && r.umax <= 1.5 + 1e-2);
  STDG_CHECK(r.l1 <= 4e-2);
}

}  // namespace

STDG_TEST(exact_jacobian_blocks_and_mass_identity) {
  jacobian_and_mass_identity<1>();
  jacobian_and_mass_identity<2>();
  jacobian_and_mass_identity<3>();
  jacobian_and_mass_identity<5>();
}

STDG_TEST(decay_test_separates_jump_from_smooth) {
  // P_N projections on one element of width h: a smooth wave is not rough, a jump is.
  for (std::size_t n : {4u, 5u, 6u, 7u}) {
    const std::size_t N = n - 1;
    std::vector<real> x(n), v(n), c(n);
    cheb::cgl_nodes(N, x);
    for (std::size_t k = 0; k < n; ++k) v[k] = std::sin(0.3 + 0.2 * x[k]);
    cheb::values_to_coeffs(v, c);
    STDG_CHECK(!decay_rough(c, n).rough);
    for (std::size_t k = 0; k < n; ++k) v[k] = x[k] > 0.1 ? 1.0 : 0.0;
    cheb::values_to_coeffs(v, c);
    STDG_CHECK(decay_rough(c, n).rough);
    // constant + round-off noise: not data, not rough
    for (std::size_t k = 0; k < n; ++k) v[k] = 3.0 + 1e-16 * static_cast<real>(k % 2);
    cheb::values_to_coeffs(v, c);
    STDG_CHECK(!decay_rough(c, n).rough);
  }
  // degree 1 cannot be tested: rough by definition
  const std::vector<real> lin{1.0, 0.5};
  STDG_CHECK(decay_rough(lin, 2).rough);
}

STDG_TEST(scaling_limiter_certified) {
  constexpr std::size_t n = 6;
  std::vector<real> x(n), v(n), c(n);
  cheb::cgl_nodes(n - 1, x);
  for (std::size_t k = 0; k < n; ++k) v[k] = x[k] > 0.3 ? 1.0 : 0.01;  // Gibbs undershoot < 0
  cheb::values_to_coeffs(v, c);
  cheb::RangeCertifier cert(n);
  STDG_CHECK(cert.min(c).hi < 0);
  auto mean = [&] {
    real s = 0;
    for (std::size_t m = 0; m < n; m += 2) s += c[m] / (1 - static_cast<real>(m * m));
    return s;
  };
  const real m0 = mean();
  const real theta = scale_to_range(c, 0.0, 1.0, cert);
  STDG_CHECK(theta > 0 && theta < 1);
  STDG_CHECK_CLOSE(mean(), m0, 1e-15);
  STDG_CHECK(cert.min(c).lo >= -1e-13 && cert.max(c).hi <= 1 + 1e-13);
  STDG_CHECK(cert.min(c).hi <= 1e-10 || cert.max(c).lo >= 1 - 1e-10);  // one bound is active
  std::vector<real> ok{0.5, 0.1, 0.05, 0, 0, 0};
  STDG_CHECK(scale_to_range(ok, 0.0, 1.0, cert) == 1.0);  // untouched
}

STDG_TEST(burgers_shock_bounded_conservative_n3_to_n6) {
  using P = SlabSystem::Preconditioner;
  shock_case<3>(1.0, true, P::line);
  shock_case<4>(1.0, true, P::line);
  shock_case<5>(1.0, true, P::line);
  shock_case<6>(1.0, true, P::line);
}

STDG_TEST(burgers_shock_variants) {
  using P = SlabSystem::Preconditioner;
  shock_case<3>(1.0, false, P::line);          // every slab starts unflagged (pure MOOD)
  shock_case<3>(1.0, true, P::block_jacobi);
  shock_case<3>(4.0, true, P::line);           // CFL 4: wider domain of dependence
  shock_case<4>(4.0, true, P::line);
}

// Admissible-range certificate: u >= 0 for a pulse on a small positive background. The DG
// candidate undershoots below zero at the foot of the forming shock; the certificate flags
// it and the fallback keeps every subcell value >= the background (monotone scheme).
STDG_TEST(positivity_certificate_and_fallback) {
  constexpr std::size_t N = 4;
  constexpr index_t K = 24;
  solver::Context ctx;
  SubcellScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0});
  const real bg = 1e-3;
  s.set_initial_project([&](real x) { return bg + std::exp(-200 * (x - 0.3) * (x - 0.3)); });
  s.set_admissible_range(0.0, std::nullopt);
  real wmin = 1e300, dgmin = 1e300;
  cheb::RangeCertifier cert(N + 1, N + 1);
  auto cb = [&](std::span<const real> U) {
    const auto f = s.flags();
    for (index_t e = 0; e < K; ++e) {
      if (f[static_cast<std::size_t>(e)] != 0) {
        for (const real w : s.subcell_values(U, e)) wmin = std::min(wmin, w);
      } else {
        const auto Ue = U.subspan(static_cast<std::size_t>(e) * (N + 1) * (N + 1), (N + 1) * (N + 1));
        STDG_CHECK(cert.certify_above(Ue, 0.0) == cheb::Certificate::certified);
        dgmin = std::min(dgmin, cert.min(Ue, 1e-8).lo);
      }
    }
  };
  const SubcellMarchStats st = march_subcell(ctx, s, 16, 0.02, {}, cb);
  std::printf("  positivity: solves %ld / %ld slabs, admissibility flags %ld, rough %ld, min FV "
              "subcell %.3e, min certified DG %.3e, mass identity %.1e\n",
              st.solves, static_cast<long>(st.slabs), static_cast<long>(st.admissibility),
              static_cast<long>(st.dmp_rough), wmin, dgmin, st.max_mass_defect);
  STDG_CHECK(st.converged);
  STDG_CHECK(st.max_mass_defect <= 1e-14);
  STDG_CHECK(wmin > 0);
  STDG_CHECK(dgmin > 0);
}

int main() { return stdg::test::run_all(); }
