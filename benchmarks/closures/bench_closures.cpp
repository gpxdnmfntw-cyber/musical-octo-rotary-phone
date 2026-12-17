// WP-CLOS (issue #92): time per call of closures::evaluate and per derivative evaluation, in the
// small-loop form the ruling of D52 on #92 (item 4) accepts until the #154 harness exists
// (ADR 0052, ADR 0074 §5).
//
// States: the SG design point of T9 (6.895 MPa; IF97 pair, full R15-11 conductivity) with the
// M2 options (Gorenflo, U31 secondary-side Nusselt, contact angle 90 deg, bundle drift), at
// four wall/void states: subcooled boiling, saturated boiling, high void, wall below
// saturation. For each scalar type the loop evaluates the closure set at all four states in
// turn, repeated; the time per call is the median of 15 repetitions of the whole loop divided
// by the number of calls.
//   real       values only;
//   dual<1>    values and one directional derivative (here d/dT_w, the wall coupling);
//   dual<25>   values and the full first derivative in all 25 inputs (two phase points, the
//              saturation point, T_w): one call gives a Jacobian row block of the closures.
// "Per derivative" is (t(dual<25>) - t(real)) / 25.
//
// The closure set has no implicit equation of its own (ADR 0053 §2). The one loop in a call is
// in the friction factor churchill_colebrook of WP-FRIC (D33): a monotone Newton iteration for
// the Colebrook root that stops when an iterate no longer increases, with a bound of 200
// steps (quadratic convergence: a few steps), once per phase.
//
// Output: a table on stdout. Usage: bench_closures [repetitions-per-sample]

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "stdg/closures/closures.hpp"
#include "stdg/closures/if97_pair.hpp"

using namespace stdg;
using namespace stdg::closures;

namespace {

constexpr std::size_t n_in = 25;

struct state {
  phase_point<real> l, v;
  saturation_point<real> sat;
  real Tw = 0;
};

std::array<real, n_in> pack(const state& s) {
  const auto& l = s.l;
  const auto& v = s.v;
  return {l.alpha, l.rho, l.u, l.p, l.T, l.h, l.s, l.mu, l.lambda, l.cp,
          v.alpha, v.rho, v.u, v.p, v.T, v.h, v.s, v.mu, v.lambda, v.cp,
          s.sat.T, s.sat.h1, s.sat.h2, s.sat.sigma, s.Tw};
}

template <class S>
struct sstate {
  phase_point<S> l, v;
  saturation_point<S> sat;
  S Tw{0.0};
};

template <class S>
sstate<S> unpack(const std::array<S, n_in>& x) {
  sstate<S> s;
  auto ph = [&](std::size_t o) {
    phase_point<S> p;
    p.alpha = x[o]; p.rho = x[o + 1]; p.u = x[o + 2]; p.p = x[o + 3]; p.T = x[o + 4];
    p.h = x[o + 5]; p.s = x[o + 6]; p.mu = x[o + 7]; p.lambda = x[o + 8]; p.cp = x[o + 9];
    return p;
  };
  s.l = ph(0);
  s.v = ph(10);
  s.sat.T = x[20]; s.sat.h1 = x[21]; s.sat.h2 = x[22]; s.sat.sigma = x[23];
  s.Tw = x[24];
  return s;
}

state sg(real alpha2, real dT1, real dT2, real u1, real u2, real dTw) {
  const real p = 6.895e6;
  state s;
  s.sat = if97_saturation<real>(p, p);
  const real Ts = s.sat.T;
  s.l = if97_phase_point(true, 1 - alpha2, p, Ts + dT1, u1);
  s.v = if97_phase_point(false, alpha2, p, Ts + dT2, u2);
  s.Tw = Ts + dTw;
  return s;
}

volatile real sink = 0;

template <class S, class Seed>
double ns_per_call(const std::vector<state>& states, const closure_set& cs, const channel& ch, int reps, Seed seed) {
  std::vector<sstate<S>> in;
  for (const auto& s : states) in.push_back(seed(pack(s)));
  std::vector<double> samples;
  for (int k = 0; k < 15; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    real acc = 0;
    for (int r = 0; r < reps; ++r)
      for (const auto& x : in) {
        const auto res = evaluate(x.l, x.v, x.sat, x.Tw, ch, cs);
        acc += value(res.rows[0].energy) + value(res.production);
      }
    const auto t1 = std::chrono::steady_clock::now();
    sink = sink + acc;
    samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(reps) * static_cast<double>(in.size())));
  }
  std::nth_element(samples.begin(), samples.begin() + 7, samples.end());
  return samples[7];
}

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 2000;
  closure_options o;
  o.law = boiling_law::gorenflo;
  o.nusselt = u31_secondary_side_nusselt();
  o.onset = onset_model::davis_anderson;
  o.contact_angle_deg = 90.0;
  o.interphase = interphase_nusselt::ranz_marshall_power_mean;
  o.drift = drift_model::bundle_bestion;
  o.vapour_prandtl = m2_vapour_prandtl_range();
  const auto t0 = std::chrono::steady_clock::now();
  const closure_set cs(o);
  const auto t1 = std::chrono::steady_clock::now();
  const channel ch{18.29e-3, 218.7};
  const std::vector<state> states = {sg(0.05, -3.0, -0.5, 1.1, 1.4, 3.2), sg(0.4, -0.3, 0.4, 1.4, 1.9, 2.7),
                                     sg(0.85, 0.05, 0.3, 2.0, 2.6, 2.4), sg(0.3, -0.2, 0.5, 1.0, 1.5, -1.0)};
  for (const auto& s : states) {
    const auto r = evaluate(s.l, s.v, s.sat, s.Tw, ch, cs);
    if (r.status.status == euler::eos_status::invalid) {
      std::printf("bench_closures: benchmark state is invalid (%s)\n", r.status.reason);
      return 1;
    }
  }
  using D1 = dual<1>;
  using D25 = dual<n_in>;
  const double t_real = ns_per_call<real>(states, cs, ch, reps, [](const std::array<real, n_in>& x) { return unpack(x); });
  const double t_d1 = ns_per_call<D1>(states, cs, ch, reps, [](const std::array<real, n_in>& x) {
    std::array<D1, n_in> y;
    for (std::size_t j = 0; j < n_in; ++j) y[j] = D1(x[j]);
    y[n_in - 1].d[0] = 1;  // d/dT_w
    return unpack(y);
  });
  const double t_d25 = ns_per_call<D25>(states, cs, ch, std::max(1, reps / 8), [](const std::array<real, n_in>& x) {
    std::array<D25, n_in> y;
    for (std::size_t j = 0; j < n_in; ++j) y[j] = D25::variable(x[j], j);
    return unpack(y);
  });
  std::printf("closures::evaluate, M2 options, 4 SG states, median of 15 samples (%d repetitions per sample)\n", reps);
  std::printf("  %s\n", cs.report().c_str());
  std::printf("  construction of closure_set (option validation, two monotonicity checks): %.3f ms (once, outside a frame)\n",
              std::chrono::duration<double, std::milli>(t1 - t0).count());
  std::printf("  | scalar   | ns per call | ratio to real |\n");
  std::printf("  |----------|-------------|---------------|\n");
  std::printf("  | real     | %11.1f | %13.2f |\n", t_real, 1.0);
  std::printf("  | dual<1>  | %11.1f | %13.2f |\n", t_d1, t_d1 / t_real);
  std::printf("  | dual<25> | %11.1f | %13.2f |\n", t_d25, t_d25 / t_real);
  std::printf("  per derivative (dual<25> - real) / 25: %.1f ns\n", (t_d25 - t_real) / static_cast<double>(n_in));
  std::printf("  (sink %g)\n", static_cast<double>(sink));
  return 0;
}
