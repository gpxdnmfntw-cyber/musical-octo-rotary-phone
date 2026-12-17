// D17 low-Mach gates with real KINSOL (PLAN.md D17, ADR 0017, issue #76; docs/verification/L1.md
// LM-1, LM-3). The slab is the N = 0 member (fv_nozzle.hpp): quasi-1D Euler, stiffened-gas
// water at 15.5 MPa, nozzle A = 1 - 0.3 sin^2(pi x), backward-Euler slab, stdg::euler
// fluctuations, solved by stdg::solver::KinsolSolver with KINSOL DEFAULT tolerances (D16),
// default Eisenstat-Walker forcing, difference-quotient J v, and the stdg::precond network
// preconditioner equilibrated with (T, U). The D17 scales come from stdg::precond::SlabScaling.
// The N >= 1 runs need the system slab of L1-B (#67) and are a required follow-up.
//
// Gates (no hand-picked thresholds):
//   LM-3 (identity / robustness): an exact discrete steady state is accepted at iteration 0;
//        in a slow inlet ramp at M = 1e-4 every slab converges and no slab is accepted at
//        iteration 0 (KIN_INITIAL_GUESS_OK), i.e. no slab is frozen.
//   LM-1 (convergence, N = 0 member): the steady pressure variation (p - p_out)/(rho u_in^2)
//        converges with the expected order N + 1 = 1, two-sided verdict (PLAN.md D24, ADR 0024
//        §8), against the exact compressible (isentropic quasi-1D) steady state on 16 ... 256
//        cells for M = 1e-2, 1e-3, 1e-4, the steady state being reached by KINSOL itself (a
//        slab accepted at iteration 0 ends the march).
// Reported, not gated: algebraic error against a fully converged (dense Newton) solve in
// Mach-scaled norms, mass defect, Newton/Krylov counts, and the same ramp with acoustic
// residual scaling (f_scale = 1/U), which freezes slabs.
// The SlabSystem (stdg::dg) D17 path is cross-checked against SlabScaling on the same slab.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "fv_nozzle.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/precond/network_preconditioner.hpp"
#include "stdg/precond/slab_scaling.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "stdg/solver/kinsol_solver.hpp"
#include "stdg/solver/scaling.hpp"
#include "stdg/verify/gates.hpp"
#include "stdg/verify/norms.hpp"
#include "test_util.hpp"

using namespace stdg;
using stdg::testing::FvNozzle;
namespace sv = stdg::solver;
namespace pc = stdg::precond;

namespace {

constexpr long n_ops = euler::pointwise_operation_count;

std::size_t sz(index_t i) { return static_cast<std::size_t>(i); }

enum class Rule { d17, acoustic };

/// One KINSOL solver for the slabs of a nozzle; the scaling hook recomputes the scales from
/// the slab-start state at every solve.
struct SlabSolver {
  FvNozzle& m;
  Rule rule;
  pc::NetworkMatrix J0;
  pc::SlabScaling sc;
  std::vector<index_t> groups;
  std::unique_ptr<pc::NetworkPreconditioner> pre;
  std::unique_ptr<sv::KinsolSolver> kin;

  SlabSolver(sv::Context& ctx, FvNozzle& model, Rule r, sv::KinsolOptions opt = {})
      : m(model), rule(r), J0(model.structure()) {
    groups = pc::network_residual_groups(J0, 3);
    pc::NetworkPreconditionerOptions po;
    po.scaling = pc::ScalingMode::user;
    pre = std::make_unique<pc::NetworkPreconditioner>(
        m.structure(),
        [this](std::span<const real> u, std::span<const real>, pc::NetworkMatrix& J) {
          return m.jacobian(u, J) ? sv::CallbackStatus::ok : sv::CallbackStatus::recoverable;
        },
        po, [this](std::span<const real>, std::span<real> row, std::span<real> col) {
          sc.equilibration(row, col);
        });
    sv::NonlinearProblem p;
    p.size = m.size();
    p.residual = [this](std::span<const real> u, std::span<real> f) {
      return m.residual(u, f) ? sv::CallbackStatus::ok : sv::CallbackStatus::inadmissible;
    };
    p.scaling = [this](std::span<const real> u0, std::span<real> us, std::span<real> fs) {
      const auto n = u0.size();
      std::vector<real> r0(n), U(n);
      expects(m.residual(u0, r0) && m.jacobian(u0, J0), "SlabSolver: admissible slab start");
      m.magnitude(u0, U);
      sc.compute(J0, U, r0, groups, n_ops);
      sc.apply(us, fs);
      if (rule == Rule::acoustic)  // residual measured on the unknown's acoustic magnitude
        for (std::size_t i = 0; i < n; ++i) fs[i] = us[i];
    };
    p.ptc_mass = [this](std::span<const real>, std::span<real> mass) {
      std::copy(sc.ptc_mass().begin(), sc.ptc_mass().end(), mass.begin());
    };
    pre->install(p);
    kin = std::make_unique<sv::KinsolSolver>(ctx, std::move(p), opt);
  }
  SlabSolver(const SlabSolver&) = delete;
  SlabSolver& operator=(const SlabSolver&) = delete;

  /// Solve the slab from the canonical predictor q = qn (in place).
  sv::SolveResult solve(std::vector<real>& q) { return kin->solve(q); }
};

/// Fully converged root: dense Newton with the exact Jacobian until the scaled update stops
/// decreasing (stagnation at round-off).
std::vector<real> converge_dense(const FvNozzle& m, std::vector<real> q) {
  const std::size_t n = sz(m.size());
  pc::NetworkMatrix J(m.structure());
  std::vector<real> r(n), U(n);
  std::vector<index_t> piv(n);
  m.magnitude(q, U);
  real prev = std::numeric_limits<real>::infinity();
  for (int it = 0; it < 40; ++it) {
    STDG_CHECK(m.residual(q, r) && m.jacobian(q, J));
    auto A = J.to_dense();
    STDG_CHECK(sv::lu_factor(A, m.size(), piv) == 0);
    sv::lu_solve(A, m.size(), piv, r);
    real d = 0;
    for (std::size_t i = 0; i < n; ++i) d = std::max(d, std::abs(r[i]) / U[i]);
    if (!(d < prev)) break;  // stagnation: keep the previous iterate
    for (std::size_t i = 0; i < n; ++i) q[i] -= r[i];
    prev = d;
    if (d == 0) break;
  }
  return q;
}

/// Discrete steady state for inlet velocity u (huge slabs, each converged by dense Newton).
std::vector<real> steady_state(FvNozzle& m, real u) {
  const real nu = m.nu;
  m.u_in = u;
  m.nu = 1e6 * m.length / (m.sound_speed() * m.h());
  std::vector<real> q = m.uniform(u);
  for (int k = 0; k < 8; ++k) {
    m.qn = q;
    q = converge_dense(m, q);
  }
  m.nu = nu;
  m.qn = q;
  return converge_dense(m, q);
}

struct Errors {
  real dp = 0;  ///< max |p - p_ref| / (rho_in u_in^2)
  real du = 0;  ///< max |u - u_ref| / u_in
};

Errors compare(const FvNozzle& m, std::span<const real> q, std::span<const real> ref) {
  Errors e;
  const real dyn = m.rho_in * m.u_in * m.u_in;
  for (index_t i = 0; i < m.K; ++i) {
    const auto a = m.primitive(q, i), b = m.primitive(ref, i);
    e.dp = std::max(e.dp, std::abs(a.p - b.p) / dyn);
    e.du = std::max(e.du, std::abs(a.u - b.u) / m.u_in);
  }
  return e;
}

/// |sum_i R_mass,i| at the returned state, relative to the slab throughput nu A rho u_in.
real mass_defect(const FvNozzle& m, std::span<const real> q) {
  std::vector<real> r(sz(m.size()));
  (void)m.residual(q, r);
  real s = 0;
  for (index_t i = 0; i < m.K; ++i) s += r[sz(3 * i)];
  return std::abs(s) / (m.nu * m.ai(0) * m.rho_in * m.u_in);
}

struct RampReport {
  index_t slabs = 0;
  index_t converged = 0;
  long initial_guess_returns = 0;
  long min_newton = std::numeric_limits<long>::max();
  long newton = 0, krylov = 0, step_tolerance = 0;
  Errors worst;
  real mass = 0;
};

/// Slow inlet ramp: u_in grows by `rate` (relative) per slab, `nslab` slabs from q.
RampReport ramp(sv::Context& ctx, FvNozzle& m, std::vector<real> q, real u0, real rate,
                index_t nslab, Rule rule) {
  SlabSolver S(ctx, m, rule);
  RampReport rep;
  for (index_t s = 0; s < nslab; ++s) {
    m.qn = q;
    m.u_in = u0 * (1 + rate * static_cast<real>(s + 1));
    std::vector<real> guess = q;
    const auto r = S.solve(guess);
    ++rep.slabs;
    if (r.converged()) ++rep.converged;
    if (r.status == sv::SolveStatus::step_tolerance) ++rep.step_tolerance;
    rep.initial_guess_returns += r.stats.initial_guess_returns;
    rep.min_newton = std::min(rep.min_newton, r.stats.nonlinear_iterations);
    rep.newton += r.stats.nonlinear_iterations;
    rep.krylov += r.stats.linear_iterations;
    const auto ref = converge_dense(m, guess);
    const Errors e = compare(m, guess, ref);
    rep.worst.dp = std::max(rep.worst.dp, e.dp);
    rep.worst.du = std::max(rep.worst.du, e.du);
    rep.mass = std::max(rep.mass, mass_defect(m, guess));
    q = guess;  // the solver's state goes on (errors accumulate as in production)
  }
  return rep;
}

void print(const char* name, const RampReport& r) {
  std::printf("  %-9s slabs %3lld converged %3lld (step_tolerance %ld) | IG returns %3ld | Newton %5.2f/slab "
              "(min %ld) Krylov %5.2f/Newton | max dp/(rho u^2) %.2e, du/u %.2e | mass defect "
              "%.1e\n",
              name, static_cast<long long>(r.slabs), static_cast<long long>(r.converged),
              r.step_tolerance, r.initial_guess_returns,
              static_cast<real>(r.newton) / static_cast<real>(r.slabs), r.min_newton,
              r.newton > 0 ? static_cast<real>(r.krylov) / static_cast<real>(r.newton) : 0.0,
              r.worst.dp, r.worst.du, r.mass);
}

/// Exact compressible steady state of the quasi-1D nozzle (PLAN.md D24, ADR 0024 §8): the
/// isentropic flow of the stiffened gas with constant mass flow rho_in u0 (A_in = 1), total
/// enthalpy and entropy, at area A (A_in = A_out = 1). With d = rho/rho_in - 1, P = p_out + p_inf
/// and a2 = gamma P / rho_in, the total enthalpy balance is
///   a2/(gamma-1) ((1+d)^(gamma-1) - 1) + u0^2/2 (1/((1+d)^2 A^2) - 1) = 0,
/// solved by Newton from d = 0 (subsonic branch) until the update stops decreasing. Returns
/// (p - p_out)/(rho_in u0^2) = P ((1+d)^gamma - 1) / (rho_in u0^2).
real exact_pressure_variation(const FvNozzle& m, real u0, real A) {
  const real g = m.eos.gamma, P = m.p_out + m.eos.p_inf, a2 = g * P / m.rho_in;
  real d = 0, prev = std::numeric_limits<real>::infinity();
  for (int it = 0; it < 100; ++it) {
    const real b = 1 + d;
    const real f = a2 / (g - 1) * std::expm1((g - 1) * std::log1p(d)) +
                   0.5 * u0 * u0 * (1 / (b * b * A * A) - 1);
    const real fp = a2 * std::pow(b, g - 2) - u0 * u0 / (b * b * b * A * A);
    const real step = f / fp;
    if (!(std::abs(step) < prev)) break;  // stagnation at round-off
    d -= step;
    prev = std::abs(step);
    if (step == 0) break;
  }
  return P * std::expm1(g * std::log1p(d)) / (m.rho_in * u0 * u0);
}

}  // namespace

// LM-3: exact steady state accepted at iteration 0; slow ramp at M = 1e-4 never frozen.
STDG_TEST(lm3_slow_ramp_no_frozen_slab) {
  STDG_CHECK(verify::l1::find_gate("LM-3") != nullptr);
  sv::Context ctx;
  FvNozzle m(48, 0.3);
  const real c = m.sound_speed(), mach = 1e-4, u0 = mach * c;
  m.nu = 1.0 / c;  // acoustic CFL c dt / h = 1
  const std::vector<real> q0 = steady_state(m, u0);

  {  // (a) the exact discrete steady state is accepted without iterating
    SlabSolver S(ctx, m, Rule::d17);
    m.qn = q0;
    m.u_in = u0;
    std::vector<real> q = q0;
    const auto r = S.solve(q);
    std::printf("  steady slab: %s, IG returns %ld, Newton %ld, floor rows %lld/%lld\n",
                r.message.c_str(), r.stats.initial_guess_returns, r.stats.nonlinear_iterations,
                static_cast<long long>(S.sc.floor_rows()), static_cast<long long>(m.size()));
    STDG_CHECK(r.converged());
    STDG_CHECK(r.stats.initial_guess_returns == 1);
    STDG_CHECK(r.stats.nonlinear_iterations == 0);
    STDG_CHECK(q == q0);
  }
  // (b) slow ramp: u_in += 2e-4 u0 per slab, 100 slabs at acoustic CFL 1.
  const RampReport d = ramp(ctx, m, q0, u0, 2e-4, 100, Rule::d17);
  print("D17", d);
  STDG_CHECK(d.converged == d.slabs);
  STDG_CHECK(d.initial_guess_returns == 0);
  STDG_CHECK(d.min_newton >= 1);
  // Reported only: acoustic residual scaling on the same ramp.
  const RampReport a = ramp(ctx, m, q0, u0, 2e-4, 100, Rule::acoustic);
  print("acoustic", a);
}

// LM-1 (N = 0 member, real KINSOL): steady nozzle pressure variation in Mach-scaled norms.
STDG_TEST(lm1_nozzle_mach_scaled_order_real_kinsol) {
  const auto* gate = verify::l1::find_gate("LM-1");
  STDG_CHECK(gate != nullptr);
  sv::Context ctx;
  for (const real mach : {1e-2, 1e-3, 1e-4}) {
    std::vector<real> hs, es;
    for (const index_t K : {16, 32, 64, 128, 256}) {
      FvNozzle m(K, 0.3);
      m.flux.kind = euler::dissipation::roe_lm;
      const real c = m.sound_speed(), u0 = mach * c;
      m.u_in = u0;
      m.nu = 1e6 / c;  // acoustic CFL 1e6: a march to the steady state
      sv::KinsolOptions ko;
      ko.ptc.mode = sv::PtcMode::fallback;
      SlabSolver S(ctx, m, Rule::d17, ko);
      std::vector<real> q = m.uniform(u0);
      index_t slabs = 0;
      long newton = 0, ptc = 0;
      bool steady = false, ok = true;
      for (; slabs < 200 && !steady; ++slabs) {
        m.qn = q;
        const auto r = S.solve(q);
        ok = ok && r.converged();
        if (!r.converged()) {
          std::printf("  M %.0e K %lld slab %lld: %s\n", mach, static_cast<long long>(K),
                      static_cast<long long>(slabs), r.message.c_str());
          break;
        }
        newton += r.stats.nonlinear_iterations;
        ptc += r.stats.ptc_steps;
        steady = r.stats.initial_guess_returns > 0;
      }
      STDG_CHECK(ok && steady);
      // Discretization error of (p - p_out)/(rho u_in^2) against the exact compressible
      // steady state at the cell area A_i (the area the scheme uses in cell i).
      const real dyn = m.rho_in * u0 * u0;
      real e1 = 0;
      for (index_t i = 0; i < K; ++i) {
        const real exact = exact_pressure_variation(m, u0, m.ai(i));
        e1 += m.h() * std::abs((m.primitive(q, i).p - m.p_out) / dyn - exact);
      }
      // Algebraic error against a fully converged solve.
      m.qn = q;
      const auto ref = converge_dense(m, q);
      const Errors alg = compare(m, q, ref);
      std::printf("  M %.0e K %4lld: slabs %2lld Newton %3ld PTC %ld | L1 err dp %.3e | "
                  "algebraic dp/(rho u^2) %.1e du/u %.1e\n",
                  mach, static_cast<long long>(K), static_cast<long long>(slabs), newton, ptc, e1,
                  alg.dp, alg.du);
      hs.push_back(m.h());
      es.push_back(e1);
    }
    // Two-sided verdict (ADR 0024 §8). The N >= 1 runs need the L1-B system slab (#67).
    const real p_exp = verify::l1::expected_order(*gate, 0);
    const auto v2 = verify::order_verdict(hs, es, p_exp, true);
    std::printf("  M %.0e: orders", mach);
    for (std::size_t k = 1; k < hs.size(); ++k) {
      std::printf(" %.4f", std::log(es[k - 1] / es[k]) / std::log(hs[k - 1] / hs[k]));
    }
    std::printf(" (last %.4f, prev %.4f, limit %.4f): two-sided %s\n", v2.p_last, v2.p_prev,
                v2.p_limit, v2.pass ? "pass" : "FAIL");
    STDG_CHECK(v2.pass);
  }
}

// The stdg::dg SlabSystem D17 path gives the same scales as stdg::precond::SlabScaling, and
// a slab solved through it converges without freezing.
namespace {
struct FvComponent final : dg::SlabComponent {
  FvNozzle& m;
  explicit FvComponent(FvNozzle& model) : m(model) {}
  [[nodiscard]] index_t size() const override { return m.size(); }
  [[nodiscard]] std::vector<index_t> block_sizes() const override {
    return std::vector<index_t>(sz(m.K), 3);
  }
  void residual(const dg::SlabState& u, index_t self, std::span<real> r) const override {
    (void)m.residual(u.of(self), r);
  }
  void block_jacobian(const dg::SlabState& u, index_t self, sv::BlockJacobi& P,
                      index_t first) const override {
    FvNozzle::RowBlocks b;
    for (index_t i = 0; i < m.K; ++i) {
      (void)m.row_jacobian(u.of(self), i, b);
      std::copy(b.diag.begin(), b.diag.end(), P.block(first + i).begin());
    }
  }
  [[nodiscard]] LineShape line_shape() const override { return {true, false}; }
  void line_jacobian(const dg::SlabState& u, index_t self, dg::BlockTridiagonal& T) const override {
    FvNozzle::RowBlocks b;
    for (index_t i = 0; i < m.K; ++i) {
      (void)m.row_jacobian(u.of(self), i, b);
      std::copy(b.diag.begin(), b.diag.end(), T.diag(i).begin());
      if (i > 0) std::copy(b.lower.begin(), b.lower.end(), T.lower(i).begin());
      if (i + 1 < m.K) std::copy(b.upper.begin(), b.upper.end(), T.upper(i).begin());
    }
  }
  bool magnitude(const dg::SlabState& u0, index_t self, std::span<real> U) const override {
    m.magnitude(u0.of(self), U);
    return true;
  }
  void residual_fields(std::span<index_t> f) const override {
    for (std::size_t i = 0; i < f.size(); ++i) f[i] = static_cast<index_t>(i % 3);
  }
  [[nodiscard]] long operation_count() const override { return n_ops; }
};
}  // namespace

STDG_TEST(slab_system_d17_matches_slab_scaling) {
  sv::Context ctx;
  FvNozzle m(24, 0.3);
  const real c = m.sound_speed(), u0 = 1e-3 * c;
  m.nu = 1.0 / c;
  const auto q0 = steady_state(m, u0);
  m.qn = q0;
  m.u_in = 1.01 * u0;  // a transient slab: B above the floor
  const std::size_t n = sz(m.size());

  FvComponent comp(m);
  dg::SlabSystem sys;
  sys.add(comp);
  auto p = sys.problem({dg::SlabSystem::Preconditioner::line, false});
  std::vector<real> us(n, 1.0), fs(n, 1.0), mass(n, 0.0);
  p.scaling(q0, us, fs);
  p.ptc_mass(q0, mass);

  SlabSolver S(ctx, m, Rule::d17);
  std::vector<real> us2(n), fs2(n);
  {
    std::vector<real> r0(n), U(n);
    STDG_CHECK(m.residual(q0, r0) && m.jacobian(q0, S.J0));
    m.magnitude(q0, U);
    S.sc.compute(S.J0, U, r0, S.groups, n_ops);
    S.sc.apply(us2, fs2);
  }
  // T is summed in a different order in the two paths: compare to the rounding bound of a
  // row sum of 9 terms.
  const real g = verify::roundoff_bound(9, 1.0);
  for (std::size_t i = 0; i < n; ++i) {
    STDG_CHECK(us[i] == us2[i]);
    STDG_CHECK(std::abs(fs[i] - fs2[i]) <= 2 * g * fs2[i]);
    STDG_CHECK(std::abs(mass[i] - S.sc.ptc_mass()[i]) <= 2 * g * S.sc.ptc_mass()[i]);
  }
  sv::KinsolSolver kin(ctx, std::move(p));
  std::vector<real> q = q0;
  const auto r = kin.solve(q);
  std::printf("  SlabSystem slab: %s, Newton %ld, IG %ld\n", r.message.c_str(),
              r.stats.nonlinear_iterations, r.stats.initial_guess_returns);
  STDG_CHECK(r.converged());
  STDG_CHECK(r.stats.initial_guess_returns == 0);
}

// ADR 0054 section 4 (reported, not gated): a quiet low-Mach nozzle (slow inlet ramp at
// M = 1e-4, LM-3 setting) solved in one SlabSystem with an active nozzle (inlet velocity
// step at M = 1e-2). Both carry the same law; FvComponent declares no field family, so each
// keeps its own fields (one factor per field and component); with a shared family the quiet
// rows take the active pipe's factor B_f/T_f and are accepted at u^(1/3) B_f/T_f T_i.
// Reported: the quiet pipe's algebraic pressure error dp/(rho u^2) against a dense converged
// solve, alone and with the active pipe, for own and shared fields. The roundoff level of
// D29 is not implemented on this branch; its column is not available.
namespace {
struct SharedFvComponent final : dg::SlabComponent {
  FvComponent inner;
  explicit SharedFvComponent(FvNozzle& m) : inner(m) {}
  [[nodiscard]] index_t size() const override { return inner.size(); }
  [[nodiscard]] std::vector<index_t> block_sizes() const override { return inner.block_sizes(); }
  void residual(const dg::SlabState& u, index_t s, std::span<real> r) const override { inner.residual(u, s, r); }
  void block_jacobian(const dg::SlabState& u, index_t s, sv::BlockJacobi& P, index_t f) const override {
    inner.block_jacobian(u, s, P, f);
  }
  [[nodiscard]] LineShape line_shape() const override { return inner.line_shape(); }
  void line_jacobian(const dg::SlabState& u, index_t s, dg::BlockTridiagonal& T) const override {
    inner.line_jacobian(u, s, T);
  }
  bool magnitude(const dg::SlabState& u0, index_t s, std::span<real> U) const override {
    return inner.magnitude(u0, s, U);
  }
  void residual_fields(std::span<index_t> f) const override { inner.residual_fields(f); }
  [[nodiscard]] const void* residual_field_family() const override { return &n_ops; }
  [[nodiscard]] long operation_count() const override { return n_ops; }
};

/// Max dp/(rho u^2) algebraic error of the quiet nozzle over `nslab` ramp slabs, solved alone
/// (active == nullptr) or with the active nozzle in one SlabSystem.
template <class Comp>
real quiet_pipe_error(sv::Context& ctx, FvNozzle& quiet, std::vector<real> q, real u0,
                      FvNozzle* active, std::vector<real> qa, real ua, index_t nslab) {
  Comp cq(quiet);
  std::unique_ptr<Comp> ca;
  dg::SlabSystem sys;
  sys.add(cq);
  if (active) {
    ca = std::make_unique<Comp>(*active);
    sys.add(*ca);
  }
  sv::KinsolSolver kin(ctx, sys.problem({dg::SlabSystem::Preconditioner::line, false}));
  real worst = 0;
  for (index_t s = 0; s < nslab; ++s) {
    quiet.qn = q;
    quiet.u_in = u0 * (1 + 2e-4 * static_cast<real>(s + 1));
    std::vector<real> U(q);
    if (active) {
      active->qn = qa;
      active->u_in = ua * 1.5;  // step of the inlet velocity at the first slab, then held
      U.insert(U.end(), qa.begin(), qa.end());
    }
    const auto r = kin.solve(U);
    STDG_CHECK(r.converged());
    STDG_CHECK(r.stats.initial_guess_returns == 0);
    q.assign(U.begin(), U.begin() + static_cast<std::ptrdiff_t>(quiet.size()));
    const auto ref = converge_dense(quiet, q);
    worst = std::max(worst, compare(quiet, q, ref).dp);
    if (active) qa.assign(U.begin() + static_cast<std::ptrdiff_t>(quiet.size()), U.end());
  }
  return worst;
}
}  // namespace

STDG_TEST(quiet_low_mach_pipe_next_to_active_pipe_reported) {
  sv::Context ctx;
  FvNozzle quiet(48, 0.3), active(48, 0.3);
  const real c = quiet.sound_speed();
  quiet.nu = 1.0 / c;
  active.nu = 1.0 / c;
  const real uq = 1e-4 * c, ua = 1e-2 * c;
  const auto q0 = steady_state(quiet, uq);
  const auto qa0 = steady_state(active, ua);
  constexpr index_t ns = 10;
  const real alone = quiet_pipe_error<FvComponent>(ctx, quiet, q0, uq, nullptr, {}, 0, ns);
  const real own = quiet_pipe_error<FvComponent>(ctx, quiet, q0, uq, &active, qa0, ua, ns);
  const real shared = quiet_pipe_error<SharedFvComponent>(ctx, quiet, q0, uq, &active, qa0, ua, ns);
  std::printf("  quiet M = 1e-4 nozzle, %lld ramp slabs, max algebraic dp/(rho u^2): alone %.2e | with an "
              "active M = 1e-2 nozzle: own fields %.2e, shared fields %.2e | roundoff level: not "
              "available\n",
              static_cast<long long>(ns), alone, own, shared);
}

int main() { return stdg::test::run_all(); }
