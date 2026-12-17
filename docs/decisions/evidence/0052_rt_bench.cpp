// Evidence for ADR 0052 (real time and robustness): wall time of the slab kernels and of slab
// marches on the integration tip. Not part of the build and not a test: it reports, it asserts
// nothing.
//
// Build (Release, from a configured build tree; the include paths are those of the tests):
//   g++ -std=c++23 -O3 -DNDEBUG -I include -I tests -I tests/bn -I tests/dg \
//       -isystem <build>/_deps/sundials-build/include -isystem <sundials-src>/include \
//       docs/decisions/evidence/0052_rt_bench.cpp <the libraries test_bn_system_slab links> -o rt_bench
// Run: ./rt_bench [euler|water|bn]     (single thread)
//
// Cases
//   E   SystemSlab<EulerLaw<ideal_gas>, N>, periodic pipe of K elements, smooth wave at Mach 0.01
//   W   the same with a stiffened-gas liquid (water-like) at 15.5 MPa and 5 m/s
//   B   SystemSlab<bn::law (water, steam, N2), N>, K periodic elements, pressure and velocity
//       relaxation, the lock and Dalton forces (the case of tests/bn/test_bn_system_slab.cpp)
// For every case: time of one residual, of one exact J v, of one assembly of the line Jacobian
// and of one block-tridiagonal factorization; then marches at several time steps with KINSOL
// defaults (D16), the D17 scaling and the line preconditioner: wall time per slab, Newton,
// Krylov, residual evaluations and preconditioner set-ups.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

#include "bn_test_util.hpp"
#include "stdg/dg/dg.hpp"
#include "stdg/dg/euler_law.hpp"

using namespace stdg;
namespace {

constexpr real pi = std::numbers::pi;
using clk = std::chrono::steady_clock;
real secs(clk::time_point a) { return std::chrono::duration<real>(clk::now() - a).count(); }

/// Smallest time of `f` over repeated batches (at least 0.3 s in total).
template <class F>
real time_of(F&& f) {
  real best = 1e300, total = 0;
  int reps = 1;
  while (total < 0.3) {
    const auto t0 = clk::now();
    for (int i = 0; i < reps; ++i) f();
    const real t = secs(t0);
    total += t;
    best = std::min(best, t / reps);
    if (t < 0.02) reps *= 4;
  }
  return best;
}

std::vector<real> uniform_breaks(std::size_t K, real L) {
  std::vector<real> b(K + 1);
  for (std::size_t i = 0; i <= K; ++i) b[i] = L * static_cast<real>(i) / static_cast<real>(K);
  return b;
}

template <class Slab, std::size_t N>
std::vector<typename Slab::aux_series> unit_fields(std::size_t K) {
  std::vector<typename Slab::aux_series> f(K);
  for (auto& fe : f) {
    std::array<real, N + 1> va{}, vp{};
    va.fill(1.0);
    fe[0] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(va));
    fe[1] = cheb::typed::coeffs<N>(cheb::values_to_coeffs<N>(vp));
  }
  return f;
}

template <class Slab>
void kernels(const char* name, Slab& s, real dt) {
  s.set_dt(dt);
  const auto n = static_cast<std::size_t>(s.size());
  const index_t K = s.elements();
  std::vector<real> U(n), R(n), V(n, 1.0), JV(n);
  s.initial_guess(U);
  const std::vector<index_t> off{0, static_cast<index_t>(n)};
  const dg::SlabState st(U, off);
  const real t_res = time_of([&] { s.residual(U, R); });
  const real t_jv = time_of([&] { s.tangent(U, V, JV); });
  dg::BlockTridiagonal T(K, static_cast<index_t>(Slab::nb), s.periodic());
  const real t_jac = time_of([&] {
    T.set_zero();
    s.line_jacobian(st, 0, T);
  });
  const real t_fac = time_of([&] {
    T.set_zero();
    s.line_jacobian(st, 0, T);
    (void)T.factorize();
  }) - t_jac;
  T.set_zero();
  s.line_jacobian(st, 0, T);
  (void)T.factorize();
  const real t_sol = time_of([&] {
    JV = V;
    T.solve_in_place(JV);
  });
  std::printf("KERNEL %-16s K %3td block %4zu n %6zu | residual %9.3e s (%7.2f us/elem) | Jv %9.3e s | "
              "line Jacobian %9.3e s (%8.1f us/elem) | factorize %9.3e s (%8.1f us/elem) | solve %9.3e s\n",
              name, K, static_cast<std::size_t>(Slab::nb), n, t_res, 1e6 * t_res / static_cast<real>(K), t_jv, t_jac,
              1e6 * t_jac / static_cast<real>(K), t_fac, 1e6 * t_fac / static_cast<real>(K), t_sol);
  std::fflush(stdout);
}

template <class Slab>
void march_case(const char* name, Slab s, real dt, index_t nslabs, const char* dt_label) {
  solver::Context ctx;
  dg::MarchOptions mo;
  mo.preconditioner = dg::SlabSystem::Preconditioner::line;
  long newton = 0, krylov = 0, res = 0, setups = 0, max_newton = 0;
  index_t done = 0;
  bool ok = true;
  std::string msg;
  real worst = 0;
  const auto t0 = clk::now();
  for (index_t k = 0; k < nslabs && ok; ++k) {
    const auto ts = clk::now();
    const dg::MarchStats st = dg::march(ctx, s, 1, dt, mo);
    worst = std::max(worst, secs(ts));
    newton += st.newton;
    krylov += st.krylov;
    res += st.residuals;
    setups += st.prec_setups;
    max_newton = std::max(max_newton, st.max_newton);
    ok = st.converged;
    if (ok) ++done; else msg = st.first_failure;
  }
  const real wall = secs(t0);
  const real attempts = static_cast<real>(done + (ok ? 0 : 1));
  const real per = wall / attempts;
  std::printf("MARCH  %-16s K %3td dt %9.3e s (%s) | %3td/%3td slabs | wall/slab %9.3e s, worst %9.3e s | "
              "Newton/slab %5.2f (max %ld) | Krylov/Newton %5.2f | residuals/slab %6.1f | setups/slab %4.2f | "
              "wall per simulated second %9.3e s%s%s\n",
              name, s.elements(), dt, dt_label, done, nslabs, per, worst, static_cast<real>(newton) / attempts,
              max_newton, newton > 0 ? static_cast<real>(krylov) / static_cast<real>(newton) : 0.0,
              static_cast<real>(res) / attempts, static_cast<real>(setups) / attempts, per / dt,
              ok ? "" : " | FAILED: ", msg.c_str());
  std::fflush(stdout);
}

// ------------------------------------------------------------------ single-phase cases
template <class Eos, std::size_t N>
dg::SystemSlab<dg::EulerLaw<Eos>, N> euler_slab(const Eos& eos, std::size_t K, real L, real rho0, real u0, real p0) {
  using Slab = dg::SystemSlab<dg::EulerLaw<Eos>, N>;
  const auto b = uniform_breaks(K, L);
  Slab s(dg::EulerLaw<Eos>{eos}, b, unit_fields<Slab, N>(K));
  s.set_initial_project([=](real x) {
    const real w = std::sin(2 * pi * x / L);
    return euler::to_conservative(eos, rho0 * (1 + 1e-3 * w), u0 * (1 + 0.1 * w), p0 * (1 + 1e-4 * w), 1.0);
  });
  return s;
}

template <std::size_t N>
void euler_cases(std::size_t K) {
  // E: ideal gas, rho 1, p 1; Mach 0.01. h = 0.5.
  const euler::ideal_gas gas{};
  const real L = 0.5 * static_cast<real>(K), h = 0.5, c = std::sqrt(1.4), u = 0.01 * c;
  char name[64];
  std::snprintf(name, sizeof name, "E ideal N=%zu", N);
  {
    auto s = euler_slab<euler::ideal_gas, N>(gas, K, L, 1.0, u, 1.0);
    kernels(name, s, h / c);
  }
  march_case(name, euler_slab<euler::ideal_gas, N>(gas, K, L, 1.0, u, 1.0), h / c, 20, "acoustic CFL 1");
  march_case(name, euler_slab<euler::ideal_gas, N>(gas, K, L, 1.0, u, 1.0), 10 * h / c, 20, "acoustic CFL 10");
  march_case(name, euler_slab<euler::ideal_gas, N>(gas, K, L, 1.0, u, 1.0), h / u, 10, "material CFL 1");
}

template <std::size_t N>
void water_cases(std::size_t K) {
  // W: stiffened-gas water at 15.5 MPa, 720 kg/m3, 5 m/s; h = 0.5 m.
  using Eos = euler::stiffened_gas;
  const Eos eos{bn::test::water.gamma, bn::test::water.p_inf};
  const real L = 0.5 * static_cast<real>(K), h = 0.5, rho = 720.0, u = 5.0, p = 15.5e6;
  char name[64];
  std::snprintf(name, sizeof name, "W water N=%zu", N);
  real c = 0;
  {
    auto s = euler_slab<Eos, N>(eos, K, L, rho, u, p);
    c = s.law().max_speed(s.value(0, 0.0), {1.0, 0.0}) - u;
    kernels(name, s, h / c);
  }
  std::printf("       (c = %.1f m/s, acoustic CFL 1 = %.3e s, material CFL 1 = %.3e s)\n", c, h / c, h / u);
  march_case(name, euler_slab<Eos, N>(eos, K, L, rho, u, p), h / c, 20, "acoustic CFL 1");
  march_case(name, euler_slab<Eos, N>(eos, K, L, rho, u, p), 0.01, 20, "10 ms");
  march_case(name, euler_slab<Eos, N>(eos, K, L, rho, u, p), 0.05, 20, "50 ms");
  march_case(name, euler_slab<Eos, N>(eos, K, L, rho, u, p), h / u, 20, "material CFL 1 = 100 ms");
  march_case(name, euler_slab<Eos, N>(eos, K, L, rho, u, p), 0.2, 10, "200 ms");
}

// ------------------------------------------------------------------ BN n = 3
template <std::size_t N>
dg::SystemSlab<bn::test::law3, N> bn_slab(std::size_t K, real L) {
  using namespace stdg::bn;
  using namespace stdg::bn::test;
  using Slab = dg::SystemSlab<law3, N>;
  law3 Lw(std::tuple{water, steam, nitrogen()});
  Lw.relax.tau_star = 1e-4;
  Lw.relax.kappa_p = relaxation<3>::uniform(1e-4);
  Lw.relax.kappa_u = relaxation<3>::uniform(3e3);
  Slab s(Lw, uniform_breaks(K, L), unit_fields<Slab, N>(K));
  const auto eos = s.law().eos;
  s.set_initial_project([eos, L](real x) {
    const real sn = std::sin(2 * pi * x / L), cs = std::cos(2 * pi * x / L);
    primitive_data<3> w{};
    const real a0 = 0.4 + 0.1 * sn;
    const real x1 = 0.6 + 0.05 * cs;
    w.alpha = {0.0, x1 * (1 - a0), (1 - x1) * (1 - a0)};
    w.rho = {780.0 + 10.0 * cs, 36.0 + 2.0 * sn, 40.0 - 1.5 * sn};
    w.u = {1.0 + 0.5 * sn, 2.0 + 0.3 * cs, 1.5 - 0.4 * sn};
    w.p = {7.0e6 * (1 + 0.01 * sn), 7.0e6 * (1 + 0.012 * sn + 0.001), 7.0e6 * (1 + 0.012 * sn)};
    return to_conservative(eos, w, 1.0);
  });
  return s;
}

template <std::size_t N>
void bn_cases(std::size_t K) {
  const real L = 1.0, h = L / static_cast<real>(K);
  char name[64];
  std::snprintf(name, sizeof name, "B BN n=3 N=%zu", N);
  real smax = 0;
  {
    auto s = bn_slab<N>(K, L);
    for (std::size_t e = 0; e < K; ++e)
      smax = std::max(smax, s.law().max_speed(s.value(static_cast<index_t>(e), 0.0), {1.0, 0.0}));
    kernels(name, s, 0.5 * h / smax);
  }
  march_case(name, bn_slab<N>(K, L), 0.5 * h / smax, 10, "acoustic CFL 0.5");
  march_case(name, bn_slab<N>(K, L), 5 * h / smax, 10, "acoustic CFL 5");
  march_case(name, bn_slab<N>(K, L), 50 * h / smax, 10, "acoustic CFL 50");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "all";
  if (what == "all" || what == "euler") {
    euler_cases<1>(40);
    euler_cases<2>(40);
    euler_cases<3>(40);
    euler_cases<4>(40);
  }
  if (what == "all" || what == "water") {
    water_cases<1>(40);
    water_cases<2>(40);
    water_cases<3>(40);
    water_cases<4>(40);
  }
  if (what == "all" || what == "bn") {
    bn_cases<1>(8);
    bn_cases<2>(8);
    bn_cases<3>(8);
  }
  return 0;
}
