// A-posteriori subcell finite-volume fallback for the implicit space-time DG slab (WP L1-D).
// All solver runs use KINSOL's default tolerances (PLAN.md D16); conservation is asserted
// through the identity  Delta mass = residual mass  (round-off), with the residual mass
// computed here from independently written weights, not through a tolerance. Admissibility
// (D19) is asserted exactly: certificates on DG data, strict inequalities on FV values.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <utility>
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

/// Integral of T_n over [-1, 1] (independent of stdg::cheb).
real int_T(std::size_t n) {
  if (n % 2 == 1) return 0;
  const auto r = static_cast<real>(n);
  return 2 / (1 - r * r);
}

/// Subcell sizes h_a = e_{a+1} - e_a, e_a = -cos(pi a / (N+1)) (independent of stdg::cheb).
template <std::size_t N>
std::vector<real> sizes() {
  std::vector<real> h(N + 1);
  for (std::size_t a = 0; a <= N; ++a)
    h[a] = std::cos(pi * static_cast<real>(a) / (N + 1)) - std::cos(pi * static_cast<real>(a + 1) / (N + 1));
  return h;
}

/// (dx/2) sum_e int u_e of trace data, by the weights above.
template <std::size_t N>
real mass_of(std::span<const real> tr, real dx) {
  real s = 0;
  for (std::size_t k = 0; k < tr.size(); ++k) s += int_T(k % (N + 1)) * tr[k];
  return 0.5 * dx * s;
}

/// Residual mass by Prop. 5.3 with the weights above: DG rows (dx/2) int int R,
/// FV rows (dx/2) sum_{b,a} h_a R_{b,a}.
template <std::size_t N>
real residual_mass_of(std::span<const real> R, std::span<const char> flags, real dx) {
  constexpr std::size_t n1 = N + 1, nb = n1 * n1;
  const auto h = sizes<N>();
  real s = 0;
  for (std::size_t e = 0; e < flags.size(); ++e)
    for (std::size_t b = 0; b < n1; ++b)
      for (std::size_t a = 0; a < n1; ++a) {
        const real w = flags[e] != 0 ? h[a] : int_T(a) * int_T(b);
        s += w * R[e * nb + b * n1 + a];
      }
  return 0.5 * dx * s;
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
    // (c) mass identity for an arbitrary (non-converged) iterate and flag pattern, with
    //     mass and residual mass from the independent weights of this file
    const real dx = s.mesh().dx();
    const real m0 = mass_of<N>(s.trace(), dx);
    SubcellScalarSlab<Burgers, N> t = s;
    t.accept(U);
    const real dm = mass_of<N>(t.trace(), dx) - m0;
    const real rm = residual_mass_of<N>(R, f, dx);
    STDG_CHECK(std::abs(dm - rm) <= 1e-13);
    STDG_CHECK(std::abs(s.residual_mass(R) - rm) <= 1e-13);
    std::printf("  N=%zu flags#%u: |Jv - FD| %.1e, |blocks - Jv| %.1e, mass identity %.1e\n", N,
                seed, err / scale, berr / scale, std::abs(dm - rm));
  }
}

struct ShockRun {
  SubcellMarchStats st;
  real l1 = 0, umin = 0, umax = 0, drift = 0, lo = 0, hi = 0;
  bool admissible = true;  ///< final data: certified / strictly inside (lo, hi)
};

template <std::size_t N>
ShockRun burgers_shock(index_t K, real cfl, bool sticky, SlabSystem::Preconditioner pc) {
  solver::Context ctx;
  SubcellScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0});
  s.set_initial_project(shock_u0);
  // Admissible set: the invariant region of the entropy solution from these data (D19 for a
  // scalar law: the only troubled-cell trigger is an exact admissibility failure).
  const auto [lo, hi] = s.data_range();
  s.set_admissible_range(lo, hi);
  const real T = 0.4;  // shock forms at 1/(2 pi) = 0.159
  const real dx = 1.0 / static_cast<real>(K);
  const auto steps = static_cast<index_t>(std::ceil(T * 1.5 / (cfl * dx)));
  SubcellMarchOptions mo;
  mo.sticky = sticky;
  mo.preconditioner = pc;
  ShockRun r;
  r.lo = lo;
  r.hi = hi;
  const real m0 = s.mass();
  r.st = march_subcell(ctx, s, steps, T / static_cast<real>(steps), mo);
  r.drift = std::abs(s.mass() - m0);
  // final data: certified inside (lo, hi) for DG data, strictly inside for FV subcell values;
  // range reported from enclosure ends (DG) and subcell values (FV)
  cheb::RangeCertifier cert(N + 1);
  r.umin = 1e300;
  r.umax = -1e300;
  const auto enc = s.start_encoding();
  for (index_t e = 0; e < K; ++e) {
    if (enc[static_cast<std::size_t>(e)] != 0) {
      for (const real w : s.start_subcells(e)) {
        r.umin = std::min(r.umin, w);
        r.umax = std::max(r.umax, w);
        r.admissible = r.admissible && w > lo && w < hi;
      }
    } else {
      r.umin = std::min(r.umin, cert.min(s.trace(e)).lo);
      r.umax = std::max(r.umax, cert.max(s.trace(e)).hi);
      r.admissible = r.admissible &&
                     cert.certify_above(s.trace(e), lo) == cheb::Certificate::certified &&
                     cert.certify_below(s.trace(e), hi) == cheb::Certificate::certified;
    }
  }
  // L1 error (midpoint rule on 200 points per element; the solution has a shock). FV-encoded
  // elements are measured through their subcell averages (piecewise constant).
  constexpr int Q = 200;
  const auto h = sizes<N>();
  for (index_t e = 0; e < K; ++e) {
    const bool fv = enc[static_cast<std::size_t>(e)] != 0;
    const auto w = s.start_subcells(e);
    for (int q = 0; q < Q; ++q) {
      const real xi = -1 + (2.0 * q + 1) / Q;
      real v = 0;
      if (fv) {
        std::size_t a = 0;
        real edge = -1 + h[0];
        while (a < N && xi > edge) edge += h[++a];
        v = w[a];
      } else {
        v = cheb::eval(s.trace(e), xi);
      }
      r.l1 += std::abs(v - shock_exact(s.mesh().x(e, xi), T)) * dx / Q;
    }
  }
  return r;
}

template <std::size_t N>
void shock_case(real cfl, bool sticky, SlabSystem::Preconditioner pc) {
  constexpr index_t K = 30;
  const ShockRun r = burgers_shock<N>(K, cfl, sticky, pc);
  const auto& st = r.st;
  std::printf("  N=%zu CFL %.0f %s %s: slabs %ld solves %ld (max %ld/slab, %ld failed, %ld ptc "
              "retries) newton %ld krylov %ld | FV %.1f%% refuted %ld undecided %ld released %ld | "
              "DMP (reported) %ld, max excess %.1e | range [%.4f, %.4f] in (%.4f, %.4f) L1 %.2e | "
              "mass: identity %.1e, residual mean %.1e, drift %.1e, |R| %.1e\n",
              N, cfl, sticky ? "sticky" : "fresh ",
              pc == SlabSystem::Preconditioner::line ? "line" : "bjac", static_cast<long>(st.slabs),
              st.solves, st.max_solves_per_slab, st.failed_solves, st.ptc_retries, st.newton,
              st.krylov,
              100.0 * static_cast<real>(st.troubled_element_slabs) / static_cast<real>(st.slabs * K),
              static_cast<long>(st.refuted), static_cast<long>(st.undecided),
              static_cast<long>(st.released), static_cast<long>(st.dmp_violations),
              st.dmp_max_excess, r.umin, r.umax, r.lo, r.hi, r.l1, st.max_mass_defect,
              st.max_residual_mass, r.drift, st.max_fnorm);
  STDG_CHECK(st.converged);
  STDG_CHECK(st.refuted > 0);                    // the shock left the admissible set: detected
  STDG_CHECK(st.max_mass_defect <= 1e-14);       // conservation identity: round-off
  STDG_CHECK(r.drift <= static_cast<real>(st.slabs) * (st.max_residual_mass + 1e-14));
  STDG_CHECK(r.admissible);                      // exact: certified / strict
  STDG_CHECK(r.l1 <= 4e-2);
}

}  // namespace

STDG_TEST(exact_jacobian_blocks_and_mass_identity) {
  jacobian_and_mass_identity<1>();
  jacobian_and_mass_identity<2>();
  jacobian_and_mass_identity<3>();
  jacobian_and_mass_identity<5>();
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
  const ScaleResult sr = scale_to_range(c, 0.0, 1.0, cert);
  STDG_CHECK(sr.status == ScaleStatus::scaled);
  const real theta = sr.theta;
  STDG_CHECK(theta > 0 && theta < 1);
  STDG_CHECK_CLOSE(mean(), m0, 1e-15);
  STDG_CHECK(cert.min(c).lo >= -1e-13 && cert.max(c).hi <= 1 + 1e-13);
  STDG_CHECK(cert.min(c).hi <= 1e-10 || cert.max(c).lo >= 1 - 1e-10);  // one bound is active
  std::vector<real> ok{0.5, 0.1, 0.05, 0, 0, 0};
  const ScaleResult u = scale_to_range(ok, 0.0, 1.0, cert);
  STDG_CHECK(u.status == ScaleStatus::unchanged && u.theta == 1.0);
  // constant below the range: no admissible scaling exists; reported, series unchanged
  std::vector<real> below{-0.25, 0, 0, 0, 0, 0};
  const ScaleResult b = scale_to_range(below, 0.0, 1.0, cert);
  STDG_CHECK(b.status == ScaleStatus::mean_outside);
  STDG_CHECK(below[0] == -0.25);
  // mean outside, non-constant
  std::vector<real> above{1.5, 0.3, 0, 0, 0, 0};
  STDG_CHECK(scale_to_range(above, 0.0, 1.0, cert).status == ScaleStatus::mean_outside);
  // non-finite coefficient
  std::vector<real> bad{0.5, std::numeric_limits<real>::quiet_NaN(), 0, 0, 0, 0};
  STDG_CHECK(scale_to_range(bad, 0.0, 1.0, cert).status == ScaleStatus::nonfinite);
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

// Admissibility u > 0 (D19: the hard condition of a density) for a pulse on a positive
// background, down to backgrounds far below KINSOL's absolute tolerance 6e-6 (the slab's
// scaling hook makes the residual relative). DG candidates are certified on the whole
// space-time element; FV candidates must have every subcell value > 0 or are not accepted.
template <std::size_t N>
void positivity_case(real bg) {
  constexpr index_t K = 24;
  constexpr std::size_t nb = (N + 1) * (N + 1);
  solver::Context ctx;
  SubcellScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0});
  s.set_initial_project([&](real x) { return bg + std::exp(-200 * (x - 0.3) * (x - 0.3)); });
  s.set_admissible_range(0.0, std::nullopt);
  real wmin = 1e300, dgmin = 1e300, trmin = 1e300;
  bool dg_ok = true;
  cheb::RangeCertifier cert(N + 1, N + 1), cert1(N + 1);
  auto cb = [&](std::span<const real> U) {
    const auto f = s.flags();
    for (index_t e = 0; e < K; ++e) {
      if (f[static_cast<std::size_t>(e)] != 0) {
        for (const real w : s.subcell_values(U, e)) wmin = std::min(wmin, w);
      } else {
        const auto Ue = U.subspan(static_cast<std::size_t>(e) * nb, nb);
        dg_ok = dg_ok && cert.certify_above(Ue, 0.0) == cheb::Certificate::certified;
        dgmin = std::min(dgmin, cert.min(Ue).lo);
      }
    }
  };
  const SubcellMarchStats st = march_subcell(ctx, s, 16, 0.02, {}, cb);
  // slab-end data: DG-encoded traces certified > 0; FV-encoded ones are read through their
  // subcell averages (their polynomial is an encoding, not data; reported only)
  bool end_ok = true;
  const auto enc = s.start_encoding();
  for (index_t e = 0; e < K; ++e) {
    trmin = std::min(trmin, cert1.min(s.trace(e)).lo);
    if (enc[static_cast<std::size_t>(e)] != 0) {
      for (const real w : s.start_subcells(e)) end_ok = end_ok && w > 0;
    } else {
      end_ok = end_ok && cert1.certify_above(s.trace(e), 0.0) == cheb::Certificate::certified;
    }
  }
  std::printf("  positivity N=%zu bg %.0e: solves %ld / %ld slabs, refuted %ld, undecided %ld, "
              "FV inadmissible %ld, ptc retries %ld | min FV subcell %.3e, min DG enclosure lower end %.3e, "
              "min trace polynomial (FV encodings incl.) %.2e | mass identity %.1e\n",
              N, bg, st.solves, static_cast<long>(st.slabs), static_cast<long>(st.refuted),
              static_cast<long>(st.undecided), static_cast<long>(st.fv_inadmissible),
              st.ptc_retries, wmin, dgmin, trmin, st.max_mass_defect);
  STDG_CHECK(st.converged);
  STDG_CHECK(st.max_mass_defect <= 1e-14);
  STDG_CHECK(wmin > 0);
  STDG_CHECK(dg_ok);
  STDG_CHECK(end_ok);
}

STDG_TEST(positivity_certificate_and_fallback) {
  positivity_case<4>(1e-3);
  positivity_case<4>(1e-6);
  positivity_case<4>(1e-8);
  positivity_case<3>(1e-6);
}

// Background 0 violates the hard condition u > 0: input error before any solve.
STDG_TEST(inadmissible_start_data_rejected) {
  solver::Context ctx;
  SubcellScalarSlab<Burgers, 4> s(Burgers{}, PeriodicMesh{24, 1.0, 0.0});
  s.set_initial_project([](real x) { return x < 0.5 ? 0.0 : 1.0; });
  s.set_admissible_range(0.0, std::nullopt);
  const SubcellMarchStats st = march_subcell(ctx, s, 4, 0.02);
  STDG_CHECK(!st.converged);
  STDG_CHECK(st.solves == 0);
  STDG_CHECK(st.first_failure.find("inadmissible slab-start data") != std::string::npos);
  // The P_3 projection of a positive pulse on the background 1e-8 undershoots below 0
  // (by ~5e-8): the projected data violate u > 0 and are rejected the same way.
  SubcellScalarSlab<Burgers, 3> p(Burgers{}, PeriodicMesh{24, 1.0, 0.0});
  p.set_initial_project([](real x) { return 1e-8 + std::exp(-200 * (x - 0.3) * (x - 0.3)); });
  p.set_admissible_range(0.0, std::nullopt);
  STDG_CHECK(p.inadmissible_start() > 0);
}

// An FV element with a subcell value <= the lower bound makes the candidate inadmissible
// (flags cannot repair it); a DG element with an attained value <= the bound is troubled.
STDG_TEST(detect_exact_conditions) {
  constexpr std::size_t N = 3, nb = (N + 1) * (N + 1);
  constexpr index_t K = 4;
  SubcellScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0});
  s.set_initial_project([](real) { return 1.0; });
  s.set_admissible_range(0.0, 2.0);
  s.set_dt(0.01);
  std::vector<real> U(static_cast<std::size_t>(s.size()));
  s.initial_guess(U);
  auto d = s.detect(U);
  STDG_CHECK(!d.any() && !d.inadmissible() && d.refuted == 0 && d.undecided == 0);
  // element 1 DG: constant 1 plus a xi-mode that reaches -0.5 at xi = -1
  U[1 * nb + 1] = 1.5;
  d = s.detect(U);
  STDG_CHECK(d.troubled[1] == 1 && d.refuted == 1 && !d.inadmissible());
  // the same element as FV: its first subcell average is < 0 -> inadmissible candidate
  s.set_flags(std::vector<char>{0, 1, 0, 0});
  STDG_CHECK(s.subcell_values(U, 1)[0] < 0);
  d = s.detect(U);
  STDG_CHECK(d.inadmissible() && d.fv_inadmissible == 1 && !d.any());
  // a non-finite value in a DG element: troubled (never certified)
  s.set_flags(std::vector<char>(K, 0));
  U[1 * nb + 1] = 0;
  U[2 * nb + 3] = std::numeric_limits<real>::quiet_NaN();
  d = s.detect(U);
  STDG_CHECK(d.troubled[2] == 1 && d.nonfinite == 1);
}

// D24 recovery: a slab that more flags cannot repair (here: no convergence with every element
// FV, forced by a small iteration limit, a path parameter) is retried with PTC from the
// initial guess (default) and, opt-in, split in two; without recovery the march stops with
// a failure and accepts nothing.
STDG_TEST(recovery_ptc_retry_and_subdivision) {
  constexpr std::size_t N = 3;
  constexpr index_t K = 16;
  auto run = [&](bool ptc, bool halve) {
    solver::Context ctx;
    SubcellScalarSlab<Burgers, N> s(Burgers{}, PeriodicMesh{K, 1.0, 0.0});
    s.set_initial_project(shock_u0);
    SubcellMarchOptions mo;
    if (!ptc) mo.kinsol.ptc.mode = solver::PtcMode::off;
    mo.ptc_retry = ptc;
    mo.kinsol.max_iterations = 6;
    mo.halve_dt = halve;
    const SubcellMarchStats st = march_subcell(ctx, s, 1, 0.2, mo);
    std::printf("  recovery ptc=%d halve_dt=%d: converged %d, slabs %ld, solves %ld, failed %ld, "
                "ptc retries %ld, subdivisions %ld%s%s\n",
                ptc ? 1 : 0, halve ? 1 : 0, st.converged ? 1 : 0, static_cast<long>(st.slabs),
                st.solves, st.failed_solves, st.ptc_retries, st.subdivisions,
                st.converged ? "" : " | ", st.first_failure.c_str());
    return std::pair{st, s.time()};
  };
  const auto [none, t_none] = run(false, false);
  STDG_CHECK(!none.converged && none.slabs == 0 && t_none == 0.0);
  const auto [half, t_half] = run(false, true);
  STDG_CHECK(half.converged && half.subdivisions > 0 && half.slabs > 1);
  STDG_CHECK_CLOSE(t_half, 0.2, 1e-15);
  // default: the PTC fallback inside the first solve reaches the root (no flags needed)
  const auto [ptc, t_ptc] = run(true, false);
  STDG_CHECK(ptc.converged && ptc.slabs == 1);
  STDG_CHECK_CLOSE(t_ptc, 0.2, 1e-15);
}

int main() { return stdg::test::run_all(); }
