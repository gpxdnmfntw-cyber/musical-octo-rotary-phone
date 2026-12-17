// Candidate (B) runtime EOS: exactness of all derivatives (complex step), of the
// implicit-function derivatives of T(rho, e), thermodynamic identities, generic scalar
// types, and the L1-A EOS concept. WP L2-C (issue #54).
//
// Complex step: for an analytic function, Im F(x + i h) / h = F'(x) + O(h^2); with
// h = 1e-30 x the result has no subtraction error (W. Squire, G. Trapp, "Using complex
// variables to estimate derivatives of real functions", SIAM Review 40(1) (1998) 110-112,
// doi:10.1137/S003614459631241X; record checked on Crossref).
// The tables are piecewise analytic, and the kernels branch on real parts only.
//
// Comparisons use the tolerance sqrt(epsilon) relative to the largest magnitude of the
// quantity over the sampled states: the two sides are computed by different operation
// sequences from Chebyshev sums whose third derivatives amplify round-off by up to n^6.

#include <cmath>
#include <complex>
#include <type_traits>
#include <cstdio>
#include <string>
#include <vector>

#include "surrogate_b_test_tables.hpp"
#include "test_util.hpp"

#if __has_include("stdg/euler/eos.hpp")
#include "stdg/eos/surrogate_b/euler_adapter.hpp"
#endif

using namespace sbt;
using cplx = std::complex<real>;

namespace {

const real root_eps = std::sqrt(std::numeric_limits<real>::epsilon());

/// Collects max |a - b| and max |b| per named quantity.
struct tally {
  struct row { std::string name; real diff = 0, scale = 0; };
  std::vector<row> rows;
  void add(const char* name, real a, real b) {
    for (row& r : rows)
      if (r.name == name) {
        r.diff = std::max(r.diff, std::abs(a - b));
        r.scale = std::max(r.scale, std::abs(b));
        return;
      }
    rows.push_back({name, std::abs(a - b), std::abs(b)});
  }
  void check(const char* what) const {
    real worst = 0;
    for (const row& r : rows) {
      const real rel = r.scale > 0 ? r.diff / r.scale : r.diff;
      worst = std::max(worst, rel);
      if (!(rel <= root_eps)) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s: %s differs by %.3e relative (max |.| = %.3e)", what,
                      r.name.c_str(), rel, r.scale);
        stdg::test::report(__FILE__, __LINE__, buf);
      }
    }
    std::printf("  %s: %zu quantities, largest relative difference %.2e\n", what, rows.size(), worst);
  }
};

struct sample { real rho, T; };

/// States of a table: interior of every patch, the declared extension in every direction
/// (edges and corners), and blend zones.
std::vector<sample> states(const sb::phase_table& t, std::uint64_t seed, int count) {
  const sb::helmholtz_eos eos(t);
  std::vector<sample> out;
  uniform rnd(seed);
  for (const sb::patch& P : t.patches)
    for (int k = 0; k < count; ++k) {
      // Two thirds inside, one third in the extension box around the patch.
      const real bx = k % 3 == 2 ? 1 + P.dmax_x : 1;
      const real bu = k % 3 == 2 ? 1 + 0.9 * P.dmax_u : 1;
      const real X = rnd(-bx, bx), u = rnd(-bu, bu);
      // physical() evaluates the band curves, which is only allowed inside [-1, 1]: map
      // through the clamped u and shift the primary coordinate.
      const real uc = std::max(-1.0, std::min(1.0, u));
      real rho = 0, T = 0;
      physical(P, X, uc, rho, T);
      if (P.shear == sb::shear_axis::in_density) T += P.hu * (u - uc);
      else rho = P.dens == sb::density_coordinate::log_rho ? rho * std::exp(P.hu * (u - uc)) : rho + P.hu * (u - uc);
      if (eos.natural(rho, T).st != sb::status::invalid) out.push_back({rho, T});
    }
  // Blend zones (the test tables blend in temperature; patch i covers band i).
  for (std::size_t i = 0; i < t.bands.size(); ++i)
    for (int k = 0; k < count; ++k) {
      const sb::patch& P = t.patches[i];
      real rho = 0, T = 0;
      physical(P, rnd(-1, 1), (rnd(t.bands[i].lo, t.bands[i].hi) - P.u0) / P.hu, rho, T);
      if (eos.natural(rho, T).st != sb::status::invalid) out.push_back({rho, T});
    }
  return out;
}

struct named_table { const char* name; sb::phase_table t; };
const std::vector<named_table>& tables() {
  static const std::vector<named_table> v{
      {"liquid", liquid_table()}, {"vapour", vapour_table()}, {"region3", region3_table()}};
  return v;
}

real cs(const cplx& v, real h) { return v.imag() / h; }

}  // namespace

STDG_TEST(natural_state_derivatives_vs_complex_step) {
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    tally tl;
    int extended = 0;
    const std::vector<sample> S = states(nt.t, 101, 300);
    for (const sample& x : S) {
      const sb::natural_state<real> n = eos.natural(x.rho, x.T);
      extended += n.st == sb::status::extended;
      const real hr = 1e-30 * x.rho, hT = 1e-30 * x.T;
      const sb::natural_state<cplx> r = eos.natural(cplx(x.rho, hr), cplx(x.T));
      const sb::natural_state<cplx> t = eos.natural(cplx(x.rho), cplx(x.T, hT));
      STDG_CHECK(r.st == n.st && t.st == n.st);
      // First derivatives of the potential (through p, s, e) and everything above.
      tl.add("f_rho = p/rho^2", cs(r.f, hr), n.p / (x.rho * x.rho));
      tl.add("f_T = -s", cs(t.f, hT), -n.s);
      tl.add("p_rho", cs(r.p, hr), n.p_rho);
      tl.add("p_T", cs(t.p, hT), n.p_T);
      tl.add("e_rho", cs(r.e, hr), n.e_rho);
      tl.add("e_T = cv", cs(t.e, hT), n.cv);
      tl.add("s_rho", cs(r.s, hr), n.s_rho);
      tl.add("s_T", cs(t.s, hT), n.s_T);
      tl.add("g_rho", cs(r.g, hr), n.g_rho);
      tl.add("g_T", cs(t.g, hT), n.g_T);
      tl.add("p_rhorho", cs(r.p_rho, hr), n.p_rhorho);
      tl.add("p_rhoT", cs(t.p_rho, hT), n.p_rhoT);
      tl.add("p_Trho", cs(r.p_T, hr), n.p_rhoT);
      tl.add("p_TT", cs(t.p_T, hT), n.p_TT);
      tl.add("e_rhorho", cs(r.e_rho, hr), n.e_rhorho);
      tl.add("e_rhoT", cs(t.e_rho, hT), n.e_rhoT);
      tl.add("e_TT", cs(t.cv, hT), n.e_TT);
      tl.add("c2_rho", cs(r.c2, hr), n.c2_rho);
      tl.add("c2_T", cs(t.c2, hT), n.c2_T);
    }
    std::printf("  %s: %zu states, %d in the extension\n", nt.name, S.size(), extended);
    STDG_CHECK(S.size() >= 250 && extended > 20);
    tl.check(nt.name);
  }
}

STDG_TEST(implicit_function_derivatives_vs_complex_step) {
  // Reference: T(rho, e) continued to complex arguments by an independent Newton iteration
  // on e_B(rho, T) = e (in this test, converged), then the outputs evaluated there. The
  // library derivatives come from the implicit function theorem at the real solution.
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    tally t1, t2;
    for (const sample& x : states(nt.t, 202, 300)) {
      const real e = eos.natural(x.rho, x.T).e;
      const sb::state<real> s = eos.eval(x.rho, e);
      STDG_CHECK(s.st != sb::status::invalid);
      if (s.st == sb::status::invalid) continue;
      const real hr = 1e-30 * x.rho, he = 1e-30 * std::abs(e);
      const auto continued = [&](const cplx& rho, const cplx& ee) {
        cplx T(s.T);
        for (int it = 0; it < 4; ++it) {
          const sb::natural_state<cplx> n = eos.natural(rho, T);
          T -= (n.e - ee) / n.cv;
        }
        return eos.natural(rho, T);
      };
      const sb::natural_state<cplx> r = continued(cplx(x.rho, hr), cplx(e));
      const sb::natural_state<cplx> q = continued(cplx(x.rho), cplx(e, he));
      t1.add("T_rho", cs(r.T, hr), s.T_rho);
      t1.add("T_e", cs(q.T, he), s.T_e);
      t1.add("p_rho", cs(r.p, hr), s.p_rho);
      t1.add("p_e", cs(q.p, he), s.p_e);
      t1.add("s_rho", cs(r.s, hr), s.s_rho);
      t1.add("s_e", cs(q.s, he), s.s_e);
      t1.add("g_rho", cs(r.g, hr), s.g_rho);
      t1.add("g_e", cs(q.g, he), s.g_e);
      t1.add("c2_rho", cs(r.c2, hr), s.c2_rho);
      t1.add("c2_e", cs(q.c2, he), s.c2_e);
      // Second derivatives: complex step of the library's first derivatives, evaluated
      // with complex arguments (inner solve on the real parts + one complex Newton step).
      const sb::state<cplx> sr = eos.eval(cplx(x.rho, hr), cplx(e));
      const sb::state<cplx> se = eos.eval(cplx(x.rho), cplx(e, he));
      t2.add("lift: p_rho", cs(sr.p, hr), s.p_rho);
      t2.add("lift: p_e", cs(se.p, he), s.p_e);
      t2.add("lift: T_rho", cs(sr.T, hr), s.T_rho);
      t2.add("p_rhorho", cs(sr.p_rho, hr), s.p_rhorho);
      t2.add("p_rhoe", cs(se.p_rho, he), s.p_rhoe);
      t2.add("p_erho", cs(sr.p_e, hr), s.p_rhoe);
      t2.add("p_ee", cs(se.p_e, he), s.p_ee);
      t2.add("T_rhorho", cs(sr.T_rho, hr), s.T_rhorho);
      t2.add("T_rhoe", cs(se.T_rho, he), s.T_rhoe);
      t2.add("T_erho", cs(sr.T_e, hr), s.T_rhoe);
      t2.add("T_ee", cs(se.T_e, he), s.T_ee);
    }
    t1.check((std::string(nt.name) + ", first derivatives in (rho, e)").c_str());
    t2.check((std::string(nt.name) + ", second derivatives in (rho, e)").c_str());
  }
}

STDG_TEST(thermodynamic_identities) {
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    tally tl;
    for (const sample& x : states(nt.t, 303, 300)) {
      const sb::natural_state<real> n = eos.natural(x.rho, x.T);
      const sb::state<real> s = eos.eval(x.rho, n.e, x.T);
      STDG_CHECK(s.st == n.st);
      const real r2 = x.rho * x.rho;
      // Definitions (T3 D4.1).
      tl.add("g = e + p/rho - T s", n.e + n.p / x.rho - x.T * n.s, n.g);
      tl.add("f = e - T s", n.e - x.T * n.s, n.f);
      tl.add("Maxwell s_rho = -p_T/rho^2", n.s_rho, -n.p_T / r2);
      tl.add("s_T = cv/T", n.s_T, n.cv / x.T);
      tl.add("e_rho = (p - T p_T)/rho^2", n.e_rho, (n.p - x.T * n.p_T) / r2);
      tl.add("c2 = p_rho + T p_T^2/(rho^2 cv)", n.p_rho + x.T * n.p_T * n.p_T / (r2 * n.cv), n.c2);
      // T3 P4.2 in (rho, e).
      tl.add("T_e = 1/cv", s.T_e, 1 / n.cv);
      tl.add("T_rho = -(p - T p_T)/(rho^2 cv)", s.T_rho, -(n.p - x.T * n.p_T) / (r2 * n.cv));
      tl.add("p_e = p_T/cv", s.p_e, n.p_T / n.cv);
      tl.add("p_rho|e", s.p_rho, n.p_rho - n.p_T * (n.p - x.T * n.p_T) / (r2 * n.cv));
      tl.add("T_ee = -cv_T/cv^3", s.T_ee, -n.e_TT / (n.cv * n.cv * n.cv));
      tl.add("c2 = p_rho|e + p p_e/rho^2", s.p_rho + s.p * s.p_e / r2, s.c2);
      // Gibbs relation de = T ds + p/rho^2 drho and dg = dp/rho - s dT.
      tl.add("s_e = 1/T", s.s_e, 1 / s.T);
      tl.add("s_rho|e = -p/(rho^2 T)", s.s_rho, -s.p / (r2 * s.T));
      tl.add("g_rho|e = p_rho/rho - s T_rho", s.g_rho, s.p_rho / x.rho - s.s * s.T_rho);
      tl.add("g_e = p_e/rho - s T_e", s.g_e, s.p_e / x.rho - s.s * s.T_e);
    }
    tl.check(nt.name);
  }
}

// A minimal first-order dual number without transcendental functions: the kernels must
// not need more than arithmetic and value() from a scalar type.
namespace tdual_ns {
struct tdual {
  real v = 0, d = 0;
  tdual() = default;
  tdual(real x) : v(x) {}  // NOLINT(google-explicit-constructor)
  tdual(real x, real dx) : v(x), d(dx) {}
};
real value(const tdual& a) { return a.v; }
tdual operator-(const tdual& a) { return {-a.v, -a.d}; }
tdual operator+(const tdual& a, const tdual& b) { return {a.v + b.v, a.d + b.d}; }
tdual operator-(const tdual& a, const tdual& b) { return {a.v - b.v, a.d - b.d}; }
tdual operator*(const tdual& a, const tdual& b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
tdual operator/(const tdual& a, const tdual& b) {
  return {a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v)};
}
}  // namespace tdual_ns

STDG_TEST(dual_number_scalar) {
  using tdual_ns::tdual;
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    tally tl;
    for (const sample& x : states(nt.t, 404, 60)) {
      const real e = eos.natural(x.rho, x.T).e;
      const sb::state<real> s = eos.eval(x.rho, e);
      const sb::state<tdual> dr = eos.eval(tdual(x.rho, 1), tdual(e));
      const sb::state<tdual> de = eos.eval(tdual(x.rho), tdual(e, 1));
      STDG_CHECK(dr.st == s.st && de.st == s.st);
      tl.add("p", dr.p.v, s.p);
      tl.add("p_rho", dr.p.d, s.p_rho);
      tl.add("p_e", de.p.d, s.p_e);
      tl.add("T_rho", dr.T.d, s.T_rho);
      tl.add("T_e", de.T.d, s.T_e);
      tl.add("c2_rho", dr.c2.d, s.c2_rho);
      tl.add("c2_e", de.c2.d, s.c2_e);
      tl.add("p_rhorho", dr.p_rho.d, s.p_rhorho);
      tl.add("p_rhoe", de.p_rho.d, s.p_rhoe);
      tl.add("p_ee", de.p_e.d, s.p_ee);
      const sb::natural_state<tdual> nr = eos.natural(tdual(x.rho, 1), tdual(x.T));
      tl.add("natural p_rho", nr.p.d, eos.natural(x.rho, x.T).p_rho);
    }
    tl.check(nt.name);
  }
}

STDG_TEST(constraint_form_matches_inner_solve) {
  // Option (ii): eliminating T from the constraint r = e - e_B(rho, T) = 0 by its own
  // partials reproduces the (rho, e) derivatives of option (i):
  //   dp/drho|_e = p_rho - p_T r_rho / r_T,   dp/de|_rho = -p_T r_e / r_T.
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    tally tl;
    for (const sample& x : states(nt.t, 505, 200)) {
      const sb::natural_state<real> n = eos.natural(x.rho, x.T);
      const auto c = sb::helmholtz_eos::energy_constraint(n, n.e);
      STDG_CHECK(c.r == 0 && c.st == n.st);
      const sb::state<real> s = eos.eval(x.rho, n.e, x.T);
      tl.add("p_rho|e", n.p_rho - n.p_T * c.r_rho / c.r_T, s.p_rho);
      tl.add("p_e", -n.p_T * c.r_e / c.r_T, s.p_e);
      tl.add("T_rho", -c.r_rho / c.r_T, s.T_rho);
      tl.add("T_e", -c.r_e / c.r_T, s.T_e);
    }
    tl.check(nt.name);
  }
}

// ----------------------------------------------------------------------------- concept
// The L1-A EOS concept (stdg/euler/eos.hpp, final version posted on issue #51). The same
// requirements are stated here on the candidate's own result type; where the Euler header
// is present the adapters are checked against the concept itself and used through the
// kernels' thermo helper.
template <class E>
concept EosShape = requires(const E& eos, real rho, real e, real p) {
  { eos.pressure(rho, e) } -> std::same_as<sb::pressure_point>;
  { eos.pressure(rho, e).p_rhorho } -> std::convertible_to<real>;
  { eos.pressure(rho, e).p_rhoe } -> std::convertible_to<real>;
  { eos.pressure(rho, e).p_ee } -> std::convertible_to<real>;
  { eos.pressure(rho, e).st } -> std::convertible_to<sb::status>;
  { eos.internal_energy(rho, p) } -> std::convertible_to<real>;
};
static_assert(EosShape<sb::helmholtz_eos>);
static_assert(static_cast<int>(sb::status::in_table) == 0 && static_cast<int>(sb::status::extended) == 1 &&
              static_cast<int>(sb::status::invalid) == 2);
#if __has_include("stdg/euler/eos.hpp")
static_assert(stdg::euler::Eos<sb::euler_eos>);
static_assert(stdg::euler::Eos<sb::euler_eos_warm>);
static_assert(sb::euler_eos::warm_start_bytes_per_point == 0);
static_assert(sb::euler_eos_warm::warm_start_bytes_per_point == sizeof(real));
static_assert(std::same_as<sb::status, stdg::euler::eos_status>);  // one status type (ADR 0019)
// Lifetime: an adapter or an EOS cannot be built from a temporary, and has no null default.
static_assert(!std::is_constructible_v<sb::euler_eos, sb::helmholtz_eos&&>);
static_assert(!std::is_constructible_v<sb::euler_eos_warm, sb::helmholtz_eos&&>);
static_assert(!std::is_default_constructible_v<sb::euler_eos>);
static_assert(!std::is_default_constructible_v<sb::euler_eos_warm>);
static_assert(!std::is_constructible_v<sb::helmholtz_eos, sb::phase_table&&>);
static_assert(std::is_constructible_v<sb::helmholtz_eos, const sb::phase_table&>);

STDG_TEST(euler_concept_adapters) {
  for (const named_table& nt : tables()) {
    const sb::helmholtz_eos eos(nt.t);
    const sb::euler_eos cold(eos);
    tally tl;
    for (const sample& x : states(nt.t, 606, 60)) {
      const sb::natural_state<real> n = eos.natural(x.rho, x.T);
      const sb::state<real> s = eos.eval(x.rho, n.e);
      const stdg::euler::eos_point P = cold.pressure(x.rho, n.e);
      STDG_CHECK(static_cast<int>(P.status) == static_cast<int>(s.st));
      // The kernels' own algebra on the concept's partials reproduces c^2 of the potential.
      const auto th = stdg::euler::thermo<real>(cold, x.rho, n.e);
      // ADR 0019: p <= 0 is admissible; the kernels' status is the EOS status (one type).
      STDG_CHECK(th.status == s.st);
      tl.add("thermo c2", th.c2, s.c2);
      tl.add("thermo p", th.p, s.p);
      // Exact derivatives through the kernels' dual numbers.
      using dual = stdg::euler::dual<2>;
      const sb::state<dual> sd = eos.eval(dual::variable(x.rho, 0), dual::variable(n.e, 1));
      tl.add("dual p_rho", sd.p.d[0], s.p_rho);
      tl.add("dual p_e", sd.p.d[1], s.p_e);
      tl.add("dual c2_rho", sd.c2.d[0], s.c2_rho);
      tl.add("dual c2_e", sd.c2.d[1], s.c2_e);
      // Warm adapter (one per point): before the first commit it starts stateless; only
      // commit() changes the start value, evaluations do not.
      sb::euler_eos_warm warm(eos);
      const stdg::euler::eos_point W1 = warm.pressure(x.rho, n.e);
      STDG_CHECK(W1.p == P.p && std::isnan(warm.committed_temperature()));
      (void)warm.pressure(x.rho, n.e * (1 + 1e-3));  // a trial: leaves nothing behind
      STDG_CHECK(std::isnan(warm.committed_temperature()));
      STDG_CHECK(warm.commit(x.rho, n.e) && warm.committed_temperature() == s.T);
      const stdg::euler::eos_point W2 = warm.pressure(x.rho, n.e * (1 + 1e-6));
      tl.add("warm vs cold p", W2.p, cold.pressure(x.rho, n.e * (1 + 1e-6)).p);
      // Same u, different trials evaluated in between: bitwise the same F(u).
      (void)warm.pressure(x.rho, n.e * (1 - 1e-2));
      STDG_CHECK(warm.pressure(x.rho, n.e * (1 + 1e-6)).p == W2.p);
      tl.add("temperature()", cold.temperature(x.rho, n.e), s.T);
    }
    tl.check(nt.name);
  }
}
#endif

STDG_TEST(pressure_point_matches_state) {
  const sb::phase_table& t = tables()[1].t;
  const sb::helmholtz_eos eos(t);
  const sb::natural_state<real> n = eos.natural(3.0, 600.0);
  const sb::state<real> s = eos.eval(3.0, n.e);
  const sb::pressure_point pp = eos.pressure(3.0, n.e);
  STDG_CHECK(pp.st == sb::status::in_table);
  STDG_CHECK(pp.p == s.p && pp.p_rho == s.p_rho && pp.p_e == s.p_e);
  STDG_CHECK(pp.p_rhorho == s.p_rhorho && pp.p_rhoe == s.p_rhoe && pp.p_ee == s.p_ee);
}

int main() { return stdg::test::run_all(); }
