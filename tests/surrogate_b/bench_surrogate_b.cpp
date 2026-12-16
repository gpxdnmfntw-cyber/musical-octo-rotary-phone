// Micro-benchmark of the candidate (B) runtime EOS (WP L2-C, issue #54; T3 metric M7 and
// the warm-start part of M10): cost per evaluation of
//   option (i)  inner solve T(rho, e) per evaluation, stateless and warm-started,
//   option (ii) one natural-variable evaluation with the constraint e - e_B(rho, T) = 0,
// the inner-evaluation histograms, the stopping conditions, and a small model problem
// solved by Newton's method in both formulations. Prints measurements; asserts only that
// the two formulations agree. Timings are processor time on whatever machine runs the test.

#include <array>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <vector>

#include "surrogate_b_test_tables.hpp"
#include "test_util.hpp"

using namespace sbt;

namespace {

struct point { real rho, T, e; };

std::vector<point> make_states(const sb::phase_table& t, std::size_t count) {
  const sb::helmholtz_eos eos(t);
  std::vector<point> out;
  uniform rnd(1234);
  while (out.size() < count) {
    const sb::patch& P = t.patches[out.size() % t.patches.size()];
    real rho = 0, T = 0;
    physical(P, rnd(-0.95, 0.95), rnd(-0.95, 0.95), rho, T);
    const sb::natural_state<real> n = eos.natural(rho, T);
    // The energy is moved by a relative amount of order 1e-9, so that the solution is not
    // the representable temperature T (for which e_B(rho, T) - e would be exactly zero).
    if (n.st == sb::status::in_table) out.push_back({rho, T, n.e + rnd(-1, 1) * 1e-9 * std::abs(n.f)});
  }
  return out;
}

/// Nanoseconds of processor time per call of fn(point) over the states, smallest of several
/// repetitions; `sink` accumulates a result so that the calls are not removed.
template <class Fn>
real time_ns(const std::vector<point>& S, Fn&& fn, real& sink) {
  real best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    const std::clock_t t0 = std::clock();
    for (int pass = 0; pass < 2; ++pass)
      for (const point& x : S) sink += fn(x);
    const std::clock_t t1 = std::clock();
    best = std::min(best, 1e9 * static_cast<real>(t1 - t0) / static_cast<real>(CLOCKS_PER_SEC) /
                              static_cast<real>(2 * S.size()));
  }
  return best;
}

struct named_table { const char* name; sb::phase_table t; };

}  // namespace

STDG_TEST(evaluation_cost_option_i_vs_ii) {
  const std::vector<named_table> tables{
      {"liquid", liquid_table()}, {"vapour", vapour_table()}, {"region3", region3_table()}};
  real sink = 0;
  for (const named_table& nt : tables) {
    const sb::helmholtz_eos eos(nt.t);
    const std::vector<point> S = make_states(nt.t, 4000);
    std::printf("  %s (%zu x %zu terms, %zu patch(es)):\n", nt.name, nt.t.patches[0].nx, nt.t.patches[0].ny,
                nt.t.patches.size());
    const real k2 = time_ns(S, [&](const point& x) { return eos.energy_sample(x.rho, x.T, x.e).dr; }, sink);
    const real k3 = time_ns(S, [&](const point& x) { return eos.natural(x.rho, x.T).p; }, sink);
    std::printf("    kernel: e_B and c_v (order 2) %.0f ns; option (ii) natural state with all derivatives %.0f ns\n", k2, k3);

    for (const sb::stagnation_rule rule : {sb::stagnation_rule::enclosed, sb::stagnation_rule::plain}) {
      const sb::helmholtz_eos solver(nt.t, rule);
      std::printf("    stagnation rule: %s\n", rule == sb::stagnation_rule::enclosed ? "enclosed (default)" : "plain");
      const auto run = [&](const char* label, real dT, bool cold) {
        std::array<long, 12> hist{};
        std::array<long, 5> stops{};
        long evals = 0;
        real defect = 0;
        for (const point& x : S) {
          const sb::temperature_result r =
              cold ? solver.temperature(x.rho, x.e) : solver.temperature(x.rho, x.e, x.T + dT);
          evals += r.evaluations;
          ++hist[static_cast<std::size_t>(std::min(r.evaluations, 11))];
          ++stops[static_cast<std::size_t>(r.stop)];
          defect = std::max(defect, std::abs(solver.energy_sample(x.rho, r.T, x.e).r) / std::abs(x.e));
        }
        const real ns = time_ns(S, [&](const point& x) {
          return cold ? solver.eval(x.rho, x.e).p : solver.eval(x.rho, x.e, x.T + dT).p;
        }, sink);
        std::printf("      (i) %-24s %5.0f ns = %.2f x (ii); inner evaluations mean %.2f, histogram 1..11+:", label,
                    ns, ns / k3, static_cast<real>(evals) / static_cast<real>(S.size()));
        for (std::size_t i = 1; i < hist.size(); ++i) std::printf(" %ld", hist[i]);
        std::printf("; stops r=0/step/stagnation/collapse: %ld/%ld/%ld/%ld; max |e_B - e|/|e| %.1e\n", stops[1],
                    stops[2], stops[3], stops[4], defect);
      };
      run("stateless", 0, true);
      run("warm, start error ~1e-7 K", 0, false);
      run("warm, start error 1 mK", 1e-3, false);
      run("warm, start error 0.1 K", 0.1, false);
      run("warm, start error 1 K", 1.0, false);
      run("warm, start error 5 K", 5.0, false);
    }
  }
  STDG_CHECK(std::isfinite(sink));
}

namespace {

/// Solve the 3x3 system A x = b by Cramer's rule (model problem only).
std::array<real, 3> solve3(const std::array<std::array<real, 3>, 3>& A, const std::array<real, 3>& b) {
  const auto det = [](const std::array<std::array<real, 3>, 3>& M) {
    return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
           M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  };
  const real d = det(A);
  std::array<real, 3> x{};
  for (std::size_t k = 0; k < 3; ++k) {
    auto M = A;
    for (std::size_t i = 0; i < 3; ++i) M[i][k] = b[i];
    x[k] = det(M) / d;
  }
  return x;
}

}  // namespace

STDG_TEST(model_problem_newton_option_i_vs_ii) {
  // Find (rho, e) with p(rho, e) = p*, e + p / rho = h* by Newton's method with the exact
  // Jacobian, (i) in the unknowns (rho, e) with the inner solve, (ii) in the unknowns
  // (rho, e, T) with the constraint row e - e_B(rho, T) = 0. Both run a fixed number of
  // iterations that is ample for quadratic convergence from the perturbed start; counted
  // are the iterations needed to reach the final residual level and the potential
  // evaluations spent.
  const std::vector<named_table> tables{{"liquid", liquid_table()}, {"vapour", vapour_table()}};
  for (const named_table& nt : tables) {
    const sb::helmholtz_eos eos(nt.t);
    const std::vector<point> S = make_states(nt.t, 400);
    uniform rnd(77);
    long it_i = 0, it_ii = 0, ev2_i = 0, ev3_i = 0, ev3_ii = 0, solved = 0;
    real worst = 0;
    for (const point& x : S) {
      const sb::natural_state<real> target = eos.natural(x.rho, x.T);
      const real ps = target.p, hs = target.e + target.p / x.rho;
      // Start: a neighbouring state of the table (relative density change up to 0.1 %
      // for the liquid, 5 % for the vapour; temperature within 2 K).
      const real drho = nt.t.patches[0].carried == 0 ? 1e-3 : 5e-2;
      const real rho0 = x.rho * (1 + drho * rnd(-1, 1)), T0 = x.T + rnd(-2, 2);
      const sb::natural_state<real> start = eos.natural(rho0, T0);
      if (start.st == sb::status::invalid) continue;
      const real scale_p = x.rho * target.c2, scale_h = target.c2;
      const int max_it = 30;
      // (i)
      real rho = rho0, e = start.e, Tw = T0;
      int n_i = max_it;
      bool ok_i = true;
      for (int it = 0; it < max_it; ++it) {
        const sb::state<real> s = eos.eval(rho, e, Tw);
        if (s.st == sb::status::invalid) { ok_i = false; break; }
        Tw = s.T;
        ev2_i += s.inner_evaluations;
        ++ev3_i;
        const real F0 = s.p - ps, F1 = e + s.p / rho - hs;
        if (std::abs(F0) / scale_p + std::abs(F1) / scale_h < 1e-12) { n_i = it; break; }
        const real a = s.p_rho, b = s.p_e, c = s.p_rho / rho - s.p / (rho * rho), d = 1 + s.p_e / rho;
        const real det = a * d - b * c;
        rho -= (d * F0 - b * F1) / det;
        e -= (-c * F0 + a * F1) / det;
      }
      // (ii)
      real r2 = rho0, e2 = start.e, T2 = T0;
      int n_ii = max_it;
      bool ok_ii = true;
      for (int it = 0; it < max_it; ++it) {
        const sb::natural_state<real> n = eos.natural(r2, T2);
        if (n.st == sb::status::invalid) { ok_ii = false; break; }
        ++ev3_ii;
        const auto c = sb::helmholtz_eos::energy_constraint(n, e2);
        const std::array<real, 3> F{n.p - ps, e2 + n.p / r2 - hs, c.r};
        if (std::abs(F[0]) / scale_p + std::abs(F[1]) / scale_h + std::abs(F[2]) / scale_h < 1e-12) { n_ii = it; break; }
        const std::array<std::array<real, 3>, 3> J{{{n.p_rho, 0, n.p_T},
                                                    {n.p_rho / r2 - n.p / (r2 * r2), 1, n.p_T / r2},
                                                    {c.r_rho, c.r_e, c.r_T}}};
        const std::array<real, 3> dx = solve3(J, F);
        r2 -= dx[0];
        e2 -= dx[1];
        T2 -= dx[2];
      }
      if (!ok_i || !ok_ii) continue;
      ++solved;
      it_i += n_i;
      it_ii += n_ii;
      worst = std::max(worst, std::abs(rho - r2) / x.rho + std::abs(e - e2) / target.c2);
      STDG_CHECK(n_i < max_it && n_ii < max_it);
    }
    const real ns = static_cast<real>(solved);
    std::printf("  %s: %ld problems; Newton iterations (i) %.2f, (ii) %.2f; potential evaluations per problem "
                "(i) %.2f order-2 + %.2f order-3, (ii) %.2f order-3; solutions agree to %.1e\n",
                nt.name, solved, static_cast<real>(it_i) / ns, static_cast<real>(it_ii) / ns,
                static_cast<real>(ev2_i) / ns, static_cast<real>(ev3_i) / ns, static_cast<real>(ev3_ii) / ns, worst);
    STDG_CHECK(solved > 300);
    STDG_CHECK(worst < std::sqrt(std::numeric_limits<real>::epsilon()));
  }
}

int main() { return stdg::test::run_all(); }
