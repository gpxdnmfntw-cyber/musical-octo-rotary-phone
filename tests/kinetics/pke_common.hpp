#pragma once
// Shared set-up of the KINSOL-based kinetics tests (WP L2b-PK).
#include <cstdio>
#include <cmath>
#include <vector>

#include "reference.hpp"
#include "stdg/kinetics/march.hpp"
#include "stdg/solver/context.hpp"

namespace pke {
using namespace stdg;
using namespace stdg::kinetics;

/// Illustrative six-group data (T4 section 7, Keepin-type thermal U-235; test data only).
inline DelayedNeutronData keepin(real Lambda) {
  return {Lambda, {2.15e-4, 14.24e-4, 12.74e-4, 25.68e-4, 7.48e-4, 2.73e-4}, {0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01}};
}

/// March K uniform slabs of size T/K from y0 at t = 0; returns the final state (empty on failure).
template <std::size_t N>
std::vector<real> march_uniform(const KineticsModel& m, std::function<real(real)> rho, const std::vector<real>& y0,
                                real T, int K, bool guard = true, std::vector<SlabRecord>* rec = nullptr,
                                std::function<real(real)> n_presc = {}, bool sign_halving = true) {
  solver::Context ctx;
  KineticsSlab<N> s(m, std::move(rho));
  if (n_presc) s.set_prescribed_amplitude(std::move(n_presc));
  MarchOptions o;
  o.step_guard = guard;
  o.sign_halving = sign_halving;
  PointKineticsMarch<N> mar(ctx, std::move(s), o);
  mar.keep_records(rec != nullptr);
  mar.set_state(0, y0);
  for (int k = 0; k < K; ++k)
    if (!mar.advance(T / K)) {
      std::fprintf(stderr, "  march failed at t = %g: %s\n", static_cast<double>(mar.time()), mar.last_failure().c_str());
      return {};
    }
  if (rec) *rec = mar.records();
  return mar.state();
}

/// Constant-rho PKE matrix (T4 1.3) in the variables (n, d_i), long double.
inline ref::Mat pke_matrix(const DelayedNeutronData& dn, ref::ld rho) {
  const std::size_t G = dn.beta.size(), n = G + 1;
  ref::Mat A(n * n, 0);
  ref::ld b = 0;
  for (const real x : dn.beta) b += x;
  A[0] = (rho - b) / dn.Lambda;
  for (std::size_t i = 0; i < G; ++i) {
    A[i + 1] = dn.lambda[i] / dn.Lambda;
    A[(i + 1) * n] = dn.beta[i];
    A[(i + 1) * n + i + 1] = -static_cast<ref::ld>(dn.lambda[i]);
  }
  return A;
}

/// Order between successive errors with refinement factor 2.
inline double rate(double e1, double e2) { return std::log2(e1 / e2); }
}  // namespace pke
