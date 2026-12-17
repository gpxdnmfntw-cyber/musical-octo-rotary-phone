#pragma once
// Shared helpers of the closure tests (WP-CLOS, issue #92): options, IF97 phase states with
// the transport properties of stdg::eos::transport, input packing for Jacobian checks.

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>

#include "stdg/closures/closures.hpp"
#include "stdg/closures/if97_pair.hpp"
#include "stdg/eos/if97/if97.hpp"
#include "stdg/heat/closure.hpp"
#include "test_util.hpp"

namespace stdg::closures::test {

using cplx = std::complex<real>;
inline constexpr real eps = std::numeric_limits<real>::epsilon();

/// The secondary-side single-phase correlation of M2 (ADR 0073): the named option
/// u31_secondary_side_nusselt(), Dittus-Boelter n = 0.4 (t9_common.nu_wall, the stand-in of
/// T9's checks, is its cubic power mean with 4.36 and differs only below Re ~ 1e4).
inline heat::NusseltOptions secondary_nusselt() { return u31_secondary_side_nusselt(); }

/// The vapour Prandtl range of the M2 configuration (IF97 + stdg::eos::transport), computed once.
inline prandtl_range vapour_prandtl() {
  static const prandtl_range r = m2_vapour_prandtl_range();
  return r;
}

/// The M2 configuration of T9 with the named law and drift model: U31 secondary-side Nusselt
/// (ADR 0073), contact angle 90 degrees (ADR 0074 §1), vapour Prandtl range from IF97.
inline closure_options options(boiling_law law = boiling_law::gorenflo, drift_model dm = drift_model::bundle_bestion) {
  closure_options o;
  o.law = law;
  o.nusselt = secondary_nusselt();
  o.onset = onset_model::davis_anderson;
  o.contact_angle_deg = 90.0;
  o.interphase = interphase_nusselt::ranz_marshall_power_mean;
  o.drift = dm;
  o.vapour_prandtl = vapour_prandtl();
  return o;
}

/// The validated closure set of options(law, dm), constructed once per combination.
inline const closure_set& set_of(boiling_law law = boiling_law::gorenflo, drift_model dm = drift_model::bundle_bestion) {
  static const closure_set sets[3][2] = {
      {closure_set(options(boiling_law::gorenflo, drift_model::bundle_bestion)),
       closure_set(options(boiling_law::gorenflo, drift_model::pipe_ishii))},
      {closure_set(options(boiling_law::thom, drift_model::bundle_bestion)),
       closure_set(options(boiling_law::thom, drift_model::pipe_ishii))},
      {closure_set(options(boiling_law::jens_lottes, drift_model::bundle_bestion)),
       closure_set(options(boiling_law::jens_lottes, drift_model::pipe_ishii))}};
  const int i = law == boiling_law::gorenflo ? 0 : law == boiling_law::thom ? 1 : 2;
  return sets[i][dm == drift_model::bundle_bestion ? 0 : 1];
}

/// Phase point from an IF97 basic equation at (p, T) with velocity u and fraction alpha;
/// mu and lambda from stdg::eos::transport. With enhancement = true (default) this is
/// if97_phase_point, the full R15-11 conductivity of the model and of T9 since ADR 0075. With
/// enhancement = false, lambda is the background lambda_0 lambda_1 without the critical
/// enhancement lambda_2, the conductivity of T9's checks before ADR 0075; it is printed for the
/// record and no longer asserted.
inline phase_point<real> if97_phase(bool liquid, real alpha, real p, real T, real u, bool enhancement = true) {
  phase_point<real> ph = if97_phase_point(liquid, alpha, p, T, u);
  if (!enhancement) ph.lambda = eos::transport::iapws::conductivity_background(ph.rho, T);
  return ph;
}

/// Number of scalar inputs of evaluate(): 10 per phase, 4 for the saturation point, T_w.
inline constexpr std::size_t n_in = 25;

template <class S>
struct inputs {
  phase_point<S> l, v;
  saturation_point<S> sat;
  S Tw{0.0};
};

inline std::array<real, n_in> pack(const inputs<real>& in) {
  const auto& l = in.l;
  const auto& v = in.v;
  return {l.alpha, l.rho, l.u, l.p, l.T, l.h, l.s, l.mu, l.lambda, l.cp,
          v.alpha, v.rho, v.u, v.p, v.T, v.h, v.s, v.mu, v.lambda, v.cp,
          in.sat.T, in.sat.h1, in.sat.h2, in.sat.sigma, in.Tw};
}

template <class S>
inputs<S> unpack(const std::array<S, n_in>& x) {
  inputs<S> in;
  auto ph = [&](std::size_t o) {
    phase_point<S> p;
    p.alpha = x[o];
    p.rho = x[o + 1];
    p.u = x[o + 2];
    p.p = x[o + 3];
    p.T = x[o + 4];
    p.h = x[o + 5];
    p.s = x[o + 6];
    p.mu = x[o + 7];
    p.lambda = x[o + 8];
    p.cp = x[o + 9];
    return p;
  };
  in.l = ph(0);
  in.v = ph(10);
  in.sat.T = x[20];
  in.sat.h1 = x[21];
  in.sat.h2 = x[22];
  in.sat.sigma = x[23];
  in.Tw = x[24];
  return in;
}

/// Outputs compared in the Jacobian checks.
inline constexpr std::size_t n_out = 12;
template <class S>
std::array<S, n_out> outputs(const closure_result<S>& r) {
  return {r.rows[0].mass, r.rows[0].momentum, r.rows[0].energy, r.rows[1].mass, r.rows[1].momentum,
          r.rows[1].energy, r.wall.flux.to_liquid, r.wall.flux.to_vapour, r.wall.flux.to_evaporation,
          r.gamma_wall, r.gamma_interphase, r.production};
}

/// A two-phase state near the SG design point: IF97 pair at (p1, p2), phases at
/// (T1, T2, u1, u2, alpha_2), wall at Tw.
inline inputs<real> sg_state(real alpha2, real T1, real T2, real u1, real u2, real Tw, real p1 = 6.895e6,
                             real p2 = 6.895e6) {
  inputs<real> in;
  in.l = if97_phase(true, 1 - alpha2, p1, T1, u1);
  in.v = if97_phase(false, alpha2, p2, T2, u2);
  in.sat = if97_saturation<real>(p1, p2);
  in.Tw = Tw;
  return in;
}

}  // namespace stdg::closures::test
