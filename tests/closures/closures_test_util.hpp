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

/// The secondary-side single-phase correlation used by T9's checks: Dittus-Boelter with
/// n = 0.4 (decision requested on #92; the stand-in of t9_common.nu_wall is its cubic power
/// mean with 4.36, which differs from #118's blend only below Re ~ 1e4).
inline heat::NusseltOptions secondary_nusselt() {
  heat::NusseltOptions n;
  n.correlation = heat::TurbulentCorrelation::dittus_boelter;
  n.prandtl_exponent = 0.4;
  return n;
}

inline closure_options options(boiling_law law = boiling_law::gorenflo, drift_model dm = drift_model::bundle_bestion) {
  closure_options o;
  o.law = law;
  o.nusselt = secondary_nusselt();
  o.onset = onset_model::davis_anderson;
  o.interphase = interphase_nusselt::ranz_marshall_power_mean;
  o.drift = dm;
  return o;
}

/// Phase point from an IF97 basic equation at (p, T) with velocity u and fraction alpha;
/// mu and lambda from stdg::eos::transport (through heat::WaterTransport). With
/// enhancement = false, lambda is the background lambda_0 lambda_1 of IAPWS R15-11 without
/// the critical enhancement lambda_2: this is what T9's checks use (t9_common.transport calls
/// iapws._ThCond(rho, T) without the phase data, which sets lambda_2 = 0), so the T9 figures
/// are reproduced with it; the closures themselves take lambda as an input.
inline phase_point<real> if97_phase(bool liquid, real alpha, real p, real T, real u, bool enhancement = true) {
  const eos::GibbsState gs = liquid ? eos::if97::region1_gibbs(p, T) : eos::if97::region2_gibbs(p, T);
  const eos::Properties P = eos::properties(gs);
  const heat::WaterTransport& w = heat::water_transport();
  phase_point<real> ph;
  ph.alpha = alpha;
  ph.rho = P.rho;
  ph.u = u;
  ph.p = p;
  ph.T = T;
  ph.h = P.h;
  ph.s = P.s;
  ph.cp = P.cp;
  ph.mu = w.viscosity(P.rho, T);
  ph.lambda = enhancement ? w.conductivity(eos::transport::iapws::basic_thermo_inputs<real>{P.rho, T, P.cp, P.cv,
                                                                                            1.0 / P.dpdrho_T, ph.mu})
                          : eos::transport::iapws::conductivity_background(P.rho, T);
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
