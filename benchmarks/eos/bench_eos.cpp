// L2-BM: neutral EOS benchmark harness (WP L2-BM, issue #53). Protocol: docs/eos/benchmark-protocol.md.
//
// Measures, for every candidate EOS satisfying the L1-A concept stdg::euler::Eos:
//   (1) pointwise evaluation cost of p, T, c^2 and the full derivative set,
//   (2) accuracy against the IAPWS-IF97 reference on identical states,
//   (3) KINSOL solves of two residual problems (P1 pressure equilibrium, P2 Euler slab step)
//       with finite-difference (FD) and analytic (AN) Jv, default KinsolOptions,
//   (4) Jacobian condition estimates and cost per residual plus Jacobian-vector product.
// Output: one JSON object per line on stdout. Report: benchmarks/eos/report.py.
//
// Stand-in candidates until L2-B/L2-C land: IF97 reference (adapter), stiffened gas (L1-A).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <utility>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/euler/dual.hpp"
#include "stdg/euler/eos.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/solver/context.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace bench {

using stdg::index_t;
using stdg::real;
namespace euler = stdg::euler;
namespace if97 = stdg::eos::if97;
namespace solver = stdg::solver;
using euler::dual;

constexpr real nan_v = std::numeric_limits<real>::quiet_NaN();
constexpr std::uint64_t kSeed = 20260516;  // protocol section 3.3

// ----------------------------------------------------------------- math helpers (real or dual)
inline real absv(real x) { return std::fabs(x); }
template <std::size_t n>
dual<n> absv(const dual<n>& x) { return euler::abs(x); }
inline real sqrtv(real x) { return std::sqrt(x); }
template <std::size_t n>
dual<n> sqrtv(const dual<n>& x) { return euler::sqrt(x); }

// ----------------------------------------------------------------- candidate adapters
static_assert(euler::Eos<euler::stiffened_gas>);

/// IAPWS-IF97 reference as an Eos (stand-in). Region equation and temperature guess are supplied
/// by the harness per state (the reference region is a state label, not something a candidate
/// would know from (rho, e)). First partials are analytic from the (rho, T) properties; second
/// partials are central differences of the first partials.
struct If97Eos {
  if97::Equation eq = if97::Equation::region1;
  real T_guess = 0.0;  ///< <= 0: the reference's automatic guess

  struct First { real p, p_rho, p_e, T; bool ok; };

  [[nodiscard]] First first(real rho, real e) const {
    auto r = if97::evaluate_rho_e(eq, rho, e, T_guess);
    if (!r.has_value()) return {nan_v, nan_v, nan_v, nan_v, false};
    const auto& pr = r.value().props;
    const real cv = pr.cv;
    const real p_e = pr.dpdT_rho / cv;
    const real p_rho = pr.dpdrho_T - pr.dpdT_rho * (pr.p - pr.T * pr.dpdT_rho) / (rho * rho * cv);
    return {pr.p, p_rho, p_e, pr.T, true};
  }

  [[nodiscard]] euler::eos_point pressure(real rho, real e) const {
    const First f0 = first(rho, e);
    euler::eos_point P{};
    P.p = f0.p;
    P.p_rho = f0.p_rho;
    P.p_e = f0.p_e;
    if (!f0.ok) {
      P.p_rhorho = P.p_rhoe = P.p_ee = nan_v;
      P.status = euler::eos_status::invalid;
      return P;
    }
    P.status = euler::eos_status::in_table;
    const real hr = 1e-5 * rho;
    const real he = 1e-5 * std::max(std::abs(e), 1e4);
    const First rp = first(rho + hr, e), rm = first(rho - hr, e);
    const First ep = first(rho, e + he), em = first(rho, e - he);
    P.p_rhorho = (rp.p_rho - rm.p_rho) / (2 * hr);
    P.p_rhoe = (ep.p_rho - em.p_rho) / (2 * he);
    P.p_ee = (ep.p_e - em.p_e) / (2 * he);
    return P;
  }

  [[nodiscard]] real internal_energy(real rho, real p) const {
    real lo = 274.0, hi = 620.0;  // bisection on T at fixed rho (p increases with T for region 1)
    for (int it = 0; it < 200 && hi - lo > 1e-10; ++it) {
      const real mid = 0.5 * (lo + hi);
      auto r = if97::evaluate_rhoT(eq, rho, mid);
      if (!r.has_value()) return nan_v;
      if (r.value().props.p < p) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    auto r = if97::evaluate_rhoT(eq, rho, 0.5 * (lo + hi));
    return r.has_value() ? r.value().props.u : nan_v;
  }

  [[nodiscard]] real temperature(real rho, real e) const { return first(rho, e).T; }
};

static_assert(euler::Eos<If97Eos>);

/// Reference values at a state: first partials analytic, second partials by Richardson-extrapolated
/// central differences of the first partials (protocol section 2.2). Returns the Richardson error
/// estimate |D(h) - D(h/2)| / max(|D|, tiny) for the worst second partial.
struct RefValues {
  real p, T, c2, p_rho, p_e, p_rhorho, p_rhoe, p_ee, ref_err;
};

RefValues reference_values(if97::Equation eq, real rho, real e, real T) {
  If97Eos ref{eq, T};
  const auto f0 = ref.first(rho, e);
  auto second = [&](real h_r, real h_e, real& d_rr, real& d_re, real& d_ee, real& err) {
    auto fd = [&](real hr, real he, real& rr, real& re, real& ee) {
      const auto rp = ref.first(rho + hr, e), rm = ref.first(rho - hr, e);
      const auto ep = ref.first(rho, e + he), em = ref.first(rho, e - he);
      rr = (rp.p_rho - rm.p_rho) / (2 * hr);
      re = (ep.p_rho - em.p_rho) / (2 * he);
      ee = (ep.p_e - em.p_e) / (2 * he);
    };
    real a_rr, a_re, a_ee, b_rr, b_re, b_ee;
    fd(h_r, h_e, a_rr, a_re, a_ee);
    fd(0.5 * h_r, 0.5 * h_e, b_rr, b_re, b_ee);
    d_rr = (4 * b_rr - a_rr) / 3;
    d_re = (4 * b_re - a_re) / 3;
    d_ee = (4 * b_ee - a_ee) / 3;
    err = std::max({std::abs(b_rr - a_rr), std::abs(b_re - a_re), std::abs(b_ee - a_ee)});
  };
  RefValues R{};
  R.p = f0.p;
  R.T = f0.T;
  R.p_rho = f0.p_rho;
  R.p_e = f0.p_e;
  R.c2 = R.p_rho + R.p * R.p_e / (rho * rho);
  const real h_r = 1e-4 * rho, h_e = 1e-4 * std::max(std::abs(e), 1e4);
  real err = 0;
  second(h_r, h_e, R.p_rhorho, R.p_rhoe, R.p_ee, err);
  R.ref_err = err / std::max({std::abs(R.p_rhorho), std::abs(R.p_rhoe), std::abs(R.p_ee), 1e-30});
  return R;
}

// ----------------------------------------------------------------- state set (protocol 2.1)
struct StateRec {
  std::string set;
  if97::Equation eq;
  real p, T, rho, e;
};

/// Builds the fixed state set from the IF97 reference. Returns the number of skipped points.
std::vector<StateRec> build_states(int& skipped) {
  std::vector<StateRec> out;
  skipped = 0;
  auto add_pt = [&](const std::string& set, real p, real T) {
    auto r = if97::evaluate_pT(p, T);
    if (!r.has_value()) {
      ++skipped;
      return;
    }
    out.push_back({set, r.value().equation, p, T, r.value().props.rho, r.value().props.u});
  };
  auto add_meta = [&](const std::string& set, if97::Equation eq, real p, real T) {
    auto r = if97::evaluate_pT(eq, p, T);
    if (!r.has_value()) {
      ++skipped;
      return;
    }
    out.push_back({set, eq, p, T, r.value().props.rho, r.value().props.u});
  };
  for (real p : {0.5e6, 1e6, 5e6, 10e6, 20e6})
    for (real T : {275.16, 300.0, 350.0, 400.0, 450.0})
      if (T < if97::Tsat(p) - 1.0) add_pt("liquid", p, T);
  for (real p : {0.5e6, 1e6, 5e6})
    for (real T : {400.0, 500.0, 600.0, 700.0})
      if (T > if97::Tsat(p) + 1.0) add_pt("vapour", p, T);
  for (real p : {1e6, 5e6, 10e6}) {
    const real Ts = if97::Tsat(p);
    add_pt("near_saturation", p, Ts - 0.5);
    add_pt("near_saturation", p, Ts + 0.5);
  }
  for (real p : {22.0e6, 22.5e6, 23.0e6})
    for (real T : {646.5, 647.0, 647.5, 648.0}) add_pt("near_critical", p, T);
  for (real p : {16.6e6, 18e6, 21e6})
    for (real T : {620.0, 640.0}) add_pt("overpressure", p, T);
  add_meta("metastable", if97::Equation::region1, 0.1e6, 400.0);
  add_meta("metastable", if97::Equation::region2_meta, 0.5e6, 420.0);
  add_meta("metastable", if97::Equation::region2_meta, 1e6, 440.0);
  return out;
}

// ----------------------------------------------------------------- timing (protocol 3.1)
volatile real g_sink = 0;

/// Median and IQR of ns per call. `pass` performs one sweep over N_calls items and returns a value.
struct Timing {
  real median_ns = nan_v, q25_ns = nan_v, q75_ns = nan_v;
  long reps = 0;
};

template <class Pass>
Timing time_pass(std::size_t n_calls, Pass&& pass) {
  using clock = std::chrono::steady_clock;
  real acc = 0;
  auto t0 = clock::now();
  acc += pass();
  const real t1 = std::chrono::duration<real>(clock::now() - t0).count();
  long K = std::max<long>(1, static_cast<long>(std::ceil(0.02 / std::max(t1, 1e-9))));
  for (int w = 0; w < 3; ++w)
    for (long k = 0; k < K; ++k) acc += pass();
  std::vector<real> blocks;
  for (int b = 0; b < 15; ++b) {
    auto s = clock::now();
    for (long k = 0; k < K; ++k) acc += pass();
    const real dt = std::chrono::duration<real>(clock::now() - s).count();
    blocks.push_back(dt * 1e9 / (static_cast<real>(K) * static_cast<real>(n_calls)));
  }
  g_sink = acc;
  std::sort(blocks.begin(), blocks.end());
  Timing T;
  T.median_ns = blocks[7];
  T.q25_ns = blocks[3];
  T.q75_ns = blocks[11];
  T.reps = K;
  return T;
}

// ----------------------------------------------------------------- output helpers
std::string jnum(real x) {
  if (!std::isfinite(x)) return "null";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

void emit(const std::string& line) { std::printf("%s\n", line.c_str()); }

// ----------------------------------------------------------------- residual problems (protocol 3.3)
// Dimensionless scales (fixed problem definition, identical for all candidates).
constexpr real E_REF = 1e5;       // P1 specific energy scale [J/kg]
constexpr real P_REF = 1e6;       // P1 pressure scale [Pa]
constexpr real ETOT_REF = 1e8;    // P1 total energy scale [J/m^3 equivalent]
constexpr real RHO_REF = 1e3;     // P2 density scale [kg/m^3]
constexpr real MOM_REF = 1e5;     // P2 momentum scale [kg/(m^2 s)]
constexpr real ENE_REF = 1e8;     // P2 energy scale [J/m^3]
constexpr real DT = 1e-5;         // P2 time step [s]
constexpr real DX_LEN = 1.0;      // P2 domain length [m]

/// P1 data: N cells with densities rho_i, volumes V_i = 1/N, total energy from the nominal state.
struct P1Data {
  index_t N = 0;
  std::vector<real> rho, V;
  real Etot = 0;
  std::vector<real> e_nom;
  real P_nom = 0;
};

template <class E>
P1Data make_p1(const E& eos, index_t N) {
  P1Data d;
  d.N = N;
  d.rho.resize(static_cast<std::size_t>(N));
  d.V.assign(static_cast<std::size_t>(N), 1.0 / static_cast<real>(N));
  d.e_nom.resize(static_cast<std::size_t>(N));
  real Pmean = 0;
  for (index_t i = 0; i < N; ++i) {
    const real th = 2.0 * std::acos(-1.0) * static_cast<real>(i) / static_cast<real>(N);
    const real rho = 950.0 * (1.0 + 0.02 * std::cos(th));
    const real p = 1e6 * (1.0 + 0.1 * std::sin(th));
    d.rho[static_cast<std::size_t>(i)] = rho;
    d.e_nom[static_cast<std::size_t>(i)] = eos.internal_energy(rho, p);
    Pmean += p / static_cast<real>(N);
  }
  d.P_nom = Pmean;
  for (index_t i = 0; i < N; ++i) {
    const auto k = static_cast<std::size_t>(i);
    d.Etot += d.rho[k] * d.e_nom[k] * d.V[k];
  }
  return d;
}

/// P1 residual. Unknowns x = (e_1/E_REF, ..., e_N/E_REF, P/P_REF).
///   F_i = (p(rho_i, e_i) - P)/P_REF,  F_{N+1} = (sum_i rho_i e_i V_i - Etot)/ETOT_REF.
template <class E, class T>
void p1_residual(const E& eos, const P1Data& d, std::span<const T> x, std::span<T> F) {
  const auto N = static_cast<std::size_t>(d.N);
  const T P = x[N] * P_REF;
  T sumE = T(0.0);
  for (std::size_t i = 0; i < N; ++i) {
    const T e = x[i] * E_REF;
    const T rho = T(d.rho[i]);
    F[i] = (euler::thermo(eos, rho, e).p - P) * (1.0 / P_REF);
    sumE = sumE + rho * e * d.V[i];
  }
  F[N] = (sumE - T(d.Etot)) * (1.0 / ETOT_REF);
}

/// P2 data: N cells of a wall-bounded slab, nominal primitive state (rho_i, u_i, p_i).
struct P2Data {
  index_t N = 0;
  real dx = 0;
  std::vector<real> x_n;  ///< nominal scaled conservative state, 3 per cell
};

template <class E>
P2Data make_p2(const E& eos, index_t N) {
  P2Data d;
  d.N = N;
  d.dx = DX_LEN / static_cast<real>(N);
  d.x_n.resize(static_cast<std::size_t>(3 * N));
  for (index_t i = 0; i < N; ++i) {
    const real th = 2.0 * std::acos(-1.0) * static_cast<real>(i) / static_cast<real>(N);
    const real rho = 950.0 * (1.0 + 0.02 * std::cos(th));
    const real p = 1e6 * (1.0 + 0.1 * std::sin(th));
    const real u = 0.1 * std::sin(th);
    const real e = eos.internal_energy(rho, p);
    const real E_tot = rho * (e + 0.5 * u * u);
    const auto k = static_cast<std::size_t>(3 * i);
    d.x_n[k] = rho / RHO_REF;
    d.x_n[k + 1] = rho * u / MOM_REF;
    d.x_n[k + 2] = E_tot / ENE_REF;
  }
  return d;
}

/// Rusanov flux of the Euler equations (conservative variables U = (rho, m, E)).
template <class E, class T>
void rusanov(const E& eos, const T* UL, const T* UR, T* F) {
  auto state_flux = [&](const T* U, T& u, T& c, T* Fl) {
    const T rho = U[0];
    u = U[1] / rho;
    const T e = U[2] / rho - 0.5 * u * u;
    const auto th = euler::thermo(eos, rho, e);
    c = sqrtv(th.c2);
    Fl[0] = U[1];
    Fl[1] = U[1] * u + th.p;
    Fl[2] = u * (U[2] + th.p);
  };
  T uL, uR, cL, cR, FL[3], FR[3];
  state_flux(UL, uL, cL, FL);
  state_flux(UR, uR, cR, FR);
  const T sL = absv(uL) + cL, sR = absv(uR) + cR;
  const T s = euler::max_of(sL, sR);
  for (int k = 0; k < 3; ++k) F[k] = 0.5 * (FL[k] + FR[k]) - 0.5 * s * (UR[k] - UL[k]);
}

/// P2 residual, unknowns x = (rho/RHO_REF, m/MOM_REF, E/ENE_REF) per cell. Walls: mirrored ghost
/// cells with reversed momentum. R_i = (x_i - x_n,i) + DT/dx * (F_{i+1/2} - F_{i-1/2}) / Uref.
template <class E, class T>
void p2_residual(const E& eos, const P2Data& d, std::span<const T> x, std::span<T> R) {
  const auto N = static_cast<std::size_t>(d.N);
  std::vector<T> U(3 * N);
  for (std::size_t i = 0; i < N; ++i) {
    U[3 * i] = x[3 * i] * RHO_REF;
    U[3 * i + 1] = x[3 * i + 1] * MOM_REF;
    U[3 * i + 2] = x[3 * i + 2] * ENE_REF;
  }
  // Interface fluxes F[j] between cell j-1 and cell j (j = 0..N).
  std::vector<T> Fi(3 * (N + 1));
  T ghostL[3], ghostR[3], F[3];
  ghostL[0] = U[0];
  ghostL[1] = -U[1];
  ghostL[2] = U[2];
  rusanov(eos, ghostL, &U[0], F);
  for (int k = 0; k < 3; ++k) Fi[static_cast<std::size_t>(k)] = F[k];
  for (std::size_t j = 1; j < N; ++j) {
    rusanov(eos, &U[3 * (j - 1)], &U[3 * j], F);
    for (int k = 0; k < 3; ++k) Fi[3 * j + static_cast<std::size_t>(k)] = F[k];
  }
  ghostR[0] = U[3 * (N - 1)];
  ghostR[1] = -U[3 * (N - 1) + 1];
  ghostR[2] = U[3 * (N - 1) + 2];
  rusanov(eos, &U[3 * (N - 1)], ghostR, F);
  for (int k = 0; k < 3; ++k) Fi[3 * N + static_cast<std::size_t>(k)] = F[k];

  const real lam = DT / d.dx;
  const real scl[3] = {RHO_REF, MOM_REF, ENE_REF};
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t k = 0; k < 3; ++k) {
      const std::size_t c = 3 * i + k;
      R[c] = (x[c] - d.x_n[c]) + lam * (Fi[3 * (i + 1) + k] - Fi[3 * i + k]) * (1.0 / scl[k]);
    }
  }
}

// ----------------------------------------------------------------- solver runs (protocol 3.3)
/// Forward-mode Jv of a residual: jv = d/dt R(x + t v) at t = 0 (exact, dual<1>).
template <class Res>
void jv_dual(Res&& res, std::span<const real> x, std::span<const real> v, std::span<real> jv) {
  std::vector<dual<1>> xd(x.size()), Rd(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    xd[i] = dual<1>(x[i]);
    xd[i].d[0] = v[i];
  }
  res(std::span<const dual<1>>(xd), std::span<dual<1>>(Rd));
  for (std::size_t i = 0; i < x.size(); ++i) jv[i] = Rd[i].d[0];
}

/// Dense Jacobian from AN Jv columns, reciprocal condition estimate (protocol 3.4).
template <class Res>
real rcond_at(index_t n, std::span<const real> x, Res&& res) {
  const auto nn = static_cast<std::size_t>(n);
  std::vector<real> J(nn * nn), v(nn, 0.0), jv(nn);
  for (std::size_t j = 0; j < nn; ++j) {
    std::fill(v.begin(), v.end(), 0.0);
    v[j] = 1.0;
    jv_dual(res, x, v, jv);
    for (std::size_t i = 0; i < nn; ++i) J[i * nn + j] = jv[i];
  }
  real anorm = 0;
  for (std::size_t j = 0; j < nn; ++j) {
    real s = 0;
    for (std::size_t i = 0; i < nn; ++i) s += std::abs(J[i * nn + j]);
    anorm = std::max(anorm, s);
  }
  std::vector<index_t> piv(nn);
  if (solver::lu_factor(std::span<real>(J), n, std::span<index_t>(piv)) != 0) return 0.0;
  return solver::lu_rcond_estimate(std::span<const real>(J), n, std::span<const index_t>(piv), anorm);
}

/// Runs one problem (P1 or P2) for both Jv variants: nominal guess (10 timed repetitions) and the
/// seeded guesses; emits solve, robust and cond records.
template <class Res>
void run_set(const std::string& name, const std::string& pname, index_t N, index_t n, Res&& res,
             const std::vector<real>& nominal, bool p1, long seeds) {
  const auto nn = static_cast<std::size_t>(n);
  for (int analytic = 0; analytic <= 1; ++analytic) {
    const std::string jv = analytic ? "AN" : "FD";
    solver::Context ctx;
    solver::NonlinearProblem prob;
    prob.size = n;
    prob.residual = [&res](std::span<const real> u, std::span<real> f) {
      res(u, f);
      return solver::CallbackStatus::ok;
    };
    if (analytic) {
      prob.jac_times_vec = [&res](std::span<const real> u, std::span<const real> v, std::span<real> jv_out, bool) {
        jv_dual(res, u, v, jv_out);
        return solver::CallbackStatus::ok;
      };
    }
    solver::KinsolSolver ks(ctx, std::move(prob), solver::KinsolOptions{});
    std::vector<real> u(nn);

    auto solve_from = [&](const std::vector<real>& guess, std::vector<real>& out) {
      std::copy(guess.begin(), guess.end(), out.begin());
      const auto t0 = std::chrono::steady_clock::now();
      const solver::SolveResult r = ks.solve(out);
      const real ms = std::chrono::duration<real, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return std::pair{r, ms};
    };
    auto emit_solve = [&](const std::string& guess_label, const solver::SolveResult& r, real ms) {
      emit("{\"kind\":\"solve\",\"candidate\":\"" + name + "\",\"problem\":\"" + pname + "\",\"N\":" +
           std::to_string(N) + ",\"jv\":\"" + jv + "\",\"guess\":\"" + guess_label + "\",\"status\":\"" +
           std::string(solver::to_string(r.status)) + "\",\"flag\":" + std::to_string(r.flag) +
           ",\"nonlin_iters\":" + std::to_string(r.stats.nonlinear_iterations) +
           ",\"res_evals\":" + std::to_string(r.stats.residual_evaluations) +
           ",\"lin_iters\":" + std::to_string(r.stats.linear_iterations) +
           ",\"jv_evals\":" + std::to_string(r.stats.jac_times_vec_evaluations) +
           ",\"prec_setups\":" + std::to_string(r.stats.preconditioner_setups) +
           ",\"fnorm\":" + jnum(r.stats.fnorm) + ",\"time_ms\":" + jnum(ms) + "}");
    };

    // Nominal guess: 10 repetitions, median time reported (the first run is a warm-up).
    std::vector<real> times;
    solver::SolveResult nom_res;
    for (int rep = 0; rep < 11; ++rep) {
      auto [r, ms] = solve_from(nominal, u);
      nom_res = r;
      if (rep > 0) times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    emit_solve("nominal", nom_res, times[5]);
    if (nom_res.status == solver::SolveStatus::converged) {
      std::vector<real> sol = u;  // converged state of the nominal solve
      const real rc_sol = rcond_at(n, std::span<const real>(sol), res);
      emit("{\"kind\":\"cond\",\"candidate\":\"" + name + "\",\"problem\":\"" + pname + "\",\"N\":" + std::to_string(N) +
           ",\"point\":\"solution\",\"rcond\":" + jnum(rc_sol) + "}");
    }
    const real rc_nom = rcond_at(n, std::span<const real>(nominal), res);
    emit("{\"kind\":\"cond\",\"candidate\":\"" + name + "\",\"problem\":\"" + pname + "\",\"N\":" + std::to_string(N) +
         ",\"point\":\"nominal\",\"rcond\":" + jnum(rc_nom) + "}");

    // Seeded guesses (protocol 3.3): same generator and order for every candidate.
    std::mt19937_64 rng(kSeed);
    std::uniform_real_distribution<real> U01(-1.0, 1.0);
    long converged = 0;
    std::vector<real> guess(nn);
    for (long sd = 0; sd < seeds; ++sd) {
      for (std::size_t i = 0; i < nn; ++i) {
        const bool p_unknown = p1 && i + 1 == nn;
        const bool e_unknown = p1 && !p_unknown;
        const bool momentum = !p1 && i % 3 == 1;
        if (momentum) {
          guess[i] = nominal[i] + 0.05 * U01(rng);
        } else {
          const real amp = e_unknown ? 0.5 : (p_unknown ? 0.2 : 0.2);
          guess[i] = nominal[i] * (1.0 + amp * U01(rng));
        }
      }
      auto [r, ms] = solve_from(guess, u);
      if (r.status == solver::SolveStatus::converged) ++converged;
      emit_solve("seed" + std::to_string(sd), r, ms);
    }
    emit("{\"kind\":\"robust\",\"candidate\":\"" + name + "\",\"problem\":\"" + pname + "\",\"N\":" + std::to_string(N) +
         ",\"jv\":\"" + jv + "\",\"seeds\":" + std::to_string(seeds) + ",\"converged\":" + std::to_string(converged) + "}");
  }
}

/// Cost per residual and per analytic Jv product (protocol 3.5), on the nominal guess.
template <class Res>
void run_cost(const std::string& name, const std::string& pname, index_t N, index_t n, Res&& res,
              const std::vector<real>& nominal) {
  const auto nn = static_cast<std::size_t>(n);
  std::vector<real> f(nn), v(nn, 0.0), jv(nn);
  v[0] = 1.0;
  const Timing tr = time_pass(1, [&] {
    res(std::span<const real>(nominal), std::span<real>(f));
    return f[0];
  });
  const Timing tj = time_pass(1, [&] {
    jv_dual(res, std::span<const real>(nominal), std::span<const real>(v), std::span<real>(jv));
    return jv[0];
  });
  emit("{\"kind\":\"cost_problem\",\"candidate\":\"" + name + "\",\"problem\":\"" + pname + "\",\"N\":" +
       std::to_string(N) + ",\"residual_ns\":" + jnum(tr.median_ns) + ",\"jv_ns\":" + jnum(tj.median_ns) +
       ",\"residual_plus_jv_ns\":" + jnum(tr.median_ns + tj.median_ns) + "}");
}

// ----------------------------------------------------------------- self-checks (protocol 6)
template <class E>
void self_checks(const std::string& name, const E& eos, const std::vector<StateRec>& states,
                 const std::vector<E>& eos_at) {
  // Check 4 (protocol 6.4): AN Jv against a forward difference of the real residual, P2 N=16.
  const index_t N = 16;
  const P2Data d = make_p2(eos, N);
  auto res = [&](auto xs, auto Fs) { p2_residual(eos, d, xs, Fs); };
  const auto nn = static_cast<std::size_t>(3 * N);
  std::vector<real> v(nn), jv(nn), R0(nn), R1(nn), xp(nn);
  for (std::size_t i = 0; i < nn; ++i) v[i] = std::sin(0.37 * static_cast<real>(i) + 0.1);
  res(std::span<const real>(d.x_n), std::span<real>(R0));
  jv_dual(res, std::span<const real>(d.x_n), std::span<const real>(v), std::span<real>(jv));
  real max_rel = 0, scale = 0;
  for (real x : jv) scale = std::max(scale, std::abs(x));
  const real eps = 1e-7;
  for (std::size_t i = 0; i < nn; ++i) xp[i] = d.x_n[i] + eps * v[i];
  res(std::span<const real>(xp), std::span<real>(R1));
  for (std::size_t i = 0; i < nn; ++i) {
    const real fd = (R1[i] - R0[i]) / eps;
    max_rel = std::max(max_rel, std::abs(fd - jv[i]) / std::max(scale, 1e-30));
  }
  emit("{\"kind\":\"check\",\"candidate\":\"" + name + "\",\"name\":\"AN_vs_FD_Jv_P2_N16\",\"value\":" + jnum(max_rel) +
       ",\"threshold\":1e-6,\"pass\":" + (max_rel <= 1e-6 ? "true" : "false") + "}");

  // Check 1 (protocol 6.1): partials against central differences, on the candidate's own partials.
  real worst = 0;
  for (std::size_t s = 0; s < states.size(); s += 7) {
    const auto& st = states[s];
    const E& q = eos_at[s];
    const auto P = q.pressure(st.rho, st.e);
    const real hr = 1e-6 * st.rho, he = 1e-6 * std::max(std::abs(st.e), 1e4);
    const real dr = (q.pressure(st.rho + hr, st.e).p - q.pressure(st.rho - hr, st.e).p) / (2 * hr);
    const real de = (q.pressure(st.rho, st.e + he).p - q.pressure(st.rho, st.e - he).p) / (2 * he);
    worst = std::max({worst, std::abs(dr - P.p_rho) / std::max(std::abs(P.p_rho), 1e-30),
                      std::abs(de - P.p_e) / std::max(std::abs(P.p_e), 1e-30)});
  }
  emit("{\"kind\":\"check\",\"candidate\":\"" + name + "\",\"name\":\"first_partials_vs_central_fd\",\"value\":" +
       jnum(worst) + ",\"threshold\":1e-7,\"pass\":" + (worst <= 1e-7 ? "true" : "false") + "}");
}

// ----------------------------------------------------------------- candidates
template <class E>
void run_candidate(const std::string& name, const std::vector<StateRec>& states, const std::vector<E>& eos_at,
                   const E& eos_problem, long seeds, const std::vector<index_t>& p1_sizes,
                   const std::vector<index_t>& p2_sizes) {
  const std::size_t ns = states.size();
  std::vector<real> rho(ns), e(ns);
  for (std::size_t s = 0; s < ns; ++s) {
    rho[s] = states[s].rho;
    e[s] = states[s].e;
  }
  const bool has_T = requires(const E& q) { q.temperature(real{}, real{}); };

  // (1) cost of p, T, c2 and the full derivative set (protocol 3.1).
  const Timing tp = time_pass(ns, [&] {
    real a = 0;
    for (std::size_t s = 0; s < ns; ++s) a += eos_at[s].pressure(rho[s], e[s]).p;
    return a;
  });
  const Timing tc2 = time_pass(ns, [&] {
    real a = 0;
    for (std::size_t s = 0; s < ns; ++s) a += euler::thermo(eos_at[s], rho[s], e[s]).c2;
    return a;
  });
  const Timing tfull = time_pass(ns, [&] {
    real a = 0;
    for (std::size_t s = 0; s < ns; ++s) {
      const auto P = eos_at[s].pressure(rho[s], e[s]);
      const auto th = euler::thermo(eos_at[s], rho[s], e[s]);
      a += P.p + P.p_rhorho + P.p_rhoe + P.p_ee + th.kappa + th.eps + th.c2;
    }
    return a;
  });
  Timing tT{};
  if constexpr (requires(const E& q) { q.temperature(real{}, real{}); }) {
    tT = time_pass(ns, [&] {
      real a = 0;
      for (std::size_t s = 0; s < ns; ++s) a += eos_at[s].temperature(rho[s], e[s]);
      return a;
    });
  }
  emit("{\"kind\":\"cost\",\"candidate\":\"" + name + "\",\"n_states\":" + std::to_string(ns) +
       ",\"p_ns\":" + jnum(tp.median_ns) + ",\"p_q25_ns\":" + jnum(tp.q25_ns) + ",\"p_q75_ns\":" + jnum(tp.q75_ns) +
       ",\"T_ns\":" + (has_T ? jnum(tT.median_ns) : std::string("null")) +
       ",\"c2_ns\":" + jnum(tc2.median_ns) + ",\"c2_q25_ns\":" + jnum(tc2.q25_ns) + ",\"c2_q75_ns\":" + jnum(tc2.q75_ns) +
       ",\"full_ns\":" + jnum(tfull.median_ns) + ",\"full_q25_ns\":" + jnum(tfull.q25_ns) +
       ",\"full_q75_ns\":" + jnum(tfull.q75_ns) + ",\"warm_start_bytes_per_point\":0}");

  // (2) accuracy on identical states (protocol 3.2; errors are formed by the report script).
  for (std::size_t s = 0; s < ns; ++s) {
    const auto& st = states[s];
    const RefValues R = reference_values(st.eq, st.rho, st.e, st.T);
    const euler::eos_point P = eos_at[s].pressure(st.rho, st.e);
    const auto th = euler::thermo(eos_at[s], st.rho, st.e);
    real T_model = nan_v;
    if constexpr (requires(const E& q) { q.temperature(real{}, real{}); }) T_model = eos_at[s].temperature(st.rho, st.e);
    emit("{\"kind\":\"accuracy\",\"candidate\":\"" + name + "\",\"set\":\"" + st.set + "\",\"p\":" + jnum(P.p) +
         ",\"p_ref\":" + jnum(R.p) + ",\"T\":" + jnum(T_model) +
         ",\"T_ref\":" + jnum(R.T) + ",\"c2\":" + jnum(th.c2) + ",\"c2_ref\":" + jnum(R.c2) +
         ",\"p_rho\":" + jnum(P.p_rho) + ",\"p_rho_ref\":" + jnum(R.p_rho) + ",\"p_e\":" + jnum(P.p_e) +
         ",\"p_e_ref\":" + jnum(R.p_e) + ",\"p_rhorho\":" + jnum(P.p_rhorho) + ",\"p_rhorho_ref\":" + jnum(R.p_rhorho) +
         ",\"p_rhoe\":" + jnum(P.p_rhoe) + ",\"p_rhoe_ref\":" + jnum(R.p_rhoe) + ",\"p_ee\":" + jnum(P.p_ee) +
         ",\"p_ee_ref\":" + jnum(R.p_ee) + ",\"ref_err\":" + jnum(R.ref_err) + "}");
  }

  self_checks(name, eos_problem, states, eos_at);

  // (3) and (4): P1 and P2 problems with the candidate's EOS at the problem's liquid states.
  for (index_t N : p1_sizes) {
    const P1Data d = make_p1(eos_problem, N);
    const auto n = static_cast<std::size_t>(N + 1);
    std::vector<real> nominal(n);
    for (index_t i = 0; i < N; ++i) nominal[static_cast<std::size_t>(i)] = d.e_nom[static_cast<std::size_t>(i)] / E_REF;
    nominal[n - 1] = d.P_nom / P_REF;
    auto res = [&](auto xs, auto Fs) { p1_residual(eos_problem, d, xs, Fs); };
    run_set(name, "P1", N, N + 1, res, nominal, true, seeds);
    if (N == 32) run_cost(name, "P1", N, N + 1, res, nominal);
  }
  for (index_t N : p2_sizes) {
    const P2Data d = make_p2(eos_problem, N);
    const auto n = static_cast<index_t>(3 * N);
    auto res = [&](auto xs, auto Fs) { p2_residual(eos_problem, d, xs, Fs); };
    std::vector<real> nominal = d.x_n;
    run_set(name, "P2", N, n, res, nominal, false, seeds);
    run_cost(name, "P2", N, n, res, nominal);
  }
}

}  // namespace bench

int main(int argc, char** argv) {
  using namespace bench;
  long seeds = 200;
  long if97_seeds = 20;
  bool dump = false;
  for (int a = 1; a < argc; ++a) {
    if (std::strcmp(argv[a], "--seeds") == 0 && a + 1 < argc) seeds = std::stol(argv[++a]);
    else if (std::strcmp(argv[a], "--if97-seeds") == 0 && a + 1 < argc) if97_seeds = std::stol(argv[++a]);
    else if (std::strcmp(argv[a], "--dump-states") == 0) dump = true;
  }
  int skipped = 0;
  const std::vector<StateRec> states = build_states(skipped);
  if (dump) {
    std::printf("set,region,p_Pa,T_K,rho_kg_m3,e_J_kg\n");
    for (const auto& s : states)
      std::printf("%s,%d,%.17g,%.17g,%.17g,%.17g\n", s.set.c_str(), static_cast<int>(s.eq), s.p, s.T, s.rho, s.e);
    return 0;
  }
  emit("{\"kind\":\"meta\",\"states\":" + std::to_string(states.size()) + ",\"skipped\":" + std::to_string(skipped) +
       ",\"seeds\":" + std::to_string(seeds) + ",\"if97_seeds\":" + std::to_string(if97_seeds) + "}");

  // Stiffened gas stand-in (L1-A parameters).
  const euler::stiffened_gas sg{};
  run_candidate("stiffened_gas", states, std::vector<euler::stiffened_gas>(states.size(), sg), sg, seeds,
                {8, 32}, {16, 64});

  // IF97 reference stand-in: region and temperature guess taken from each state.
  std::vector<If97Eos> ref_at;
  ref_at.reserve(states.size());
  for (const auto& s : states) ref_at.push_back(If97Eos{s.eq, s.T});
  // Cost: one IF97 pressure evaluation is ~3 ms, so the reference runs the smallest sizes only (protocol 2.2/3.3).
  run_candidate("if97_reference", states, ref_at, If97Eos{if97::Equation::region1, 300.0}, if97_seeds, {8},
                {16});
  return 0;
}
