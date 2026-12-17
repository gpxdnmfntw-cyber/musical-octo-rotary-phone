#pragma once
// The fuel rods and the steam generator tube wall of gate M1 in their steady limit (WP-S1,
// issue #89; ADR 0069, rulings B1 and B2).
//
// At M1 the coolant of CORE receives the prescribed linear heat rate of the core (B1), and the
// coolant of the tube pipes loses, over the heated 19.391 m of each tube, the heat flow of the
// exact steady series resistance tube-side film + wall + secondary film (B2). The wall unknowns
// are not part of the M1 solve. For radial conduction without axial conduction this is the
// steady state of the coupled model, not an approximation of it (ADR 0069, context).
//
// The two terms fill the source slots of the network pipe law of ADR 0068 s2 (P1, #166): the
// prescribed linear heat rate, and the wall heat term q'_w(q, s; theta) with its derivatives.
// WP-HSI (#130) later replaces what fills the wall slot by coupled structures (ADR 0069 s7);
// nothing here assumes that a wall has no unknowns beyond this file.
//
// No correlation or material value is written here (ADR 0069 s3): the tube-side film is
// heat::LiquidConvection (the Nusselt function of stdg::heat, Dittus-Boelter n = 0.3, U31)
// with the water transport properties of stdg::eos::transport, and the wall conductivity is
// the alloy 690 series of stdg::heat (U30). The data of the case (radii, tube count, heated
// interval, power, shape) come from plant.kv and steady-state.md through the driver.
//
// Stand-alone structures (ADR 0069 s2, s4): the WP-HS rod (pellet, gap, cladding) and the
// WP-HS tube wall are solved on a given coolant state, station by station, with the same
// boundary data. The rod gives the reported fuel temperatures and the `fuel_rod` reference
// time; the wall gives the mismatch of its inner-surface heat flux against the series value
// (reported, not judged: it measures the radial discretization of the structure).

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/heat/closure.hpp"
#include "stdg/heat/material.hpp"
#include "stdg/heat/scalar.hpp"

namespace stdg::apr1400 {

// ------------------------------------------------------------------------- B1: core

/// Prescribed linear heat rate of the core coolant (ADR 0069 s1; assumption U9):
///   q'(s) = (P / L) f(s / L),  f(x) = cos(c (x - 1/2)) / int_0^1 cos(c (y - 1/2)) dy,
/// with c = 2.3003 the argument of U9 and int_0^1 f = 1, so int_0^L q' ds = P exactly. The
/// shape of U9 prints the peak-to-average ratio as 1.26; the normalisation gives
/// c / (2 sin(c/2)) = 1.25996 (peak_to_average()), and the printed 1.26 is its rounding.
/// The rods carry 97.5 % of P to the coolant as surface heat and 2.5 % is deposited directly,
/// both with this shape (ADR 0023 s9): their sum is q'. The bypass receives nothing.
/// q' does not depend on the coolant state: its Jacobian and parameter columns are zero.
class CoreHeat {
public:
  /// `power`: the whole core power A1 (W); `active_length`: L (m), s in [0, L] from the core
  /// inlet; `shape_argument`: c of U9.
  CoreHeat(real power, real active_length, real shape_argument);

  /// q'(s) in W/m for s in [0, L]; 0 outside the active length.
  [[nodiscard]] real linear_rate(real s) const;
  [[nodiscard]] real power() const noexcept { return power_; }
  [[nodiscard]] real length() const noexcept { return length_; }
  [[nodiscard]] real shape_argument() const noexcept { return c_; }
  /// max f = f(1/2) = c / (2 sin(c/2)).
  [[nodiscard]] real peak_to_average() const noexcept { return peak_; }

private:
  real power_, length_, c_, peak_;
};

// ------------------------------------------------------------------------- B2: tube wall

/// Geometry of the tube bundle of one steam generator as one equivalent pipe.
struct TubeBundle {
  real r_inner = 0;       ///< tube inside radius (m)
  real r_outer = 0;       ///< tube outside radius (m)
  real tubes = 0;         ///< number of tubes in the equivalent pipe
  real heated_begin = 0;  ///< s of the start of the heated length on the tube pipe (m)
  real heated_end = 0;    ///< s of its end (m)
};

/// Temperatures and heat flow of the series at one station.
template <class S>
struct SeriesState {
  S q_tube{};  ///< heat flow per unit length of one tube, W/m (coolant -> secondary)
  S T_wall_inner{}, T_wall_outer{};
};

/// The wall heat term of the tube pipes (ADR 0069 s3): per unit length of one tube,
///   q = 2 pi r_i h_i (T_f - T_wi) = 2 pi (Phi(T_wi) - Phi(T_wo)) / ln(r_o/r_i)
///     = 2 pi r_o H (T_wo - T_sat),
/// with Phi(T) = int k dT the Kirchhoff integral of the wall material and H = H_SECONDARY.
/// With R_i = 1/(2 pi r_i h_i), R_o = 1/(2 pi r_o H), G = ln(r_o/r_i)/(2 pi), and a
/// conductivity linear in T, k = alpha + beta T (the alloy 690 series of stdg::heat is), so
/// Phi = alpha T + beta T^2/2, eliminating T_wi = T_f - q R_i and T_wo = T_sat + q R_o gives
///   a q^2 - b q + c = 0,  a = beta (R_i^2 - R_o^2)/2,
///   b = G + alpha (R_i + R_o) + beta (T_f R_i + T_sat R_o),  c = Phi(T_f) - Phi(T_sat).
/// The physical root is the one continuous with the constant-conductivity limit beta -> 0,
/// where q = c / b = (T_f - T_sat) / (R_i + G/k + R_o):
///   q = 2 c / (b + sqrt(b^2 - 4 a c)),
/// the form without cancellation (b > 0 for a positive conductivity). The other root,
/// (b + sqrt(b^2 - 4ac)) / (2a), goes to infinity as beta -> 0 and is not a heat flow of the
/// series. Fixed operation count, no iteration. Outside the fitted range of the material the
/// series is extended with constant k by stdg::heat (T5); this closed form does not hold
/// there, and a wall temperature outside [T_lo, T_hi], or a negative discriminant, gives NaN
/// (an inadmissible state, D19), not an exception.
class SgTubeWall {
public:
  /// `wall`: material with a conductivity series of degree <= 1 in T (checked, throws
  /// contract_violation otherwise); `T_sat`: sink temperature, saturation at F4 (K).
  SgTubeWall(TubeBundle bundle, heat::Material wall, real T_sat);

  [[nodiscard]] const TubeBundle& bundle() const noexcept { return b_; }
  [[nodiscard]] const heat::Material& material() const noexcept { return wall_; }
  [[nodiscard]] real sink_temperature() const noexcept { return T_sat_; }
  /// k(T) = alpha + beta T on the fitted range (from the Chebyshev series of the material).
  [[nodiscard]] real alpha() const noexcept { return alpha_; }
  [[nodiscard]] real beta() const noexcept { return beta_; }
  [[nodiscard]] bool heated(real s) const noexcept { return s >= b_.heated_begin && s <= b_.heated_end; }
  /// The physical root of the quadratic above, for the report.
  [[nodiscard]] static const char* root_statement() noexcept {
    return "q = 2c / (b + sqrt(b^2 - 4ac)): the root continuous with the constant-conductivity limit q = c/b";
  }

  /// Series of one tube for the bulk coolant temperature T_f, the tube-side film coefficient
  /// h_i and the secondary coefficient H (any scalar of stdg::heat: real, complex, dual).
  template <class S>
  [[nodiscard]] SeriesState<S> series(const S& T_f, const S& h_i, const S& H) const {
    using heat::s_sqrt;
    constexpr real two_pi = 2 * 3.14159265358979323846;
    const S Ri = S(1.0) / (h_i * (two_pi * b_.r_inner));
    const S Ro = S(1.0) / (H * (two_pi * b_.r_outer));
    const real G = std::log(b_.r_outer / b_.r_inner) / two_pi;
    const S a = (Ri * Ri - Ro * Ro) * (0.5 * beta_);
    const S b = (Ri + Ro) * alpha_ + (T_f * Ri + Ro * T_sat_) * beta_ + G;
    const S c = phi(T_f) - phi(S(T_sat_));
    const S disc = b * b - a * c * 4.0;
    SeriesState<S> out;
    if (!(heat::value(disc) >= 0)) {
      out.q_tube = S(std::numeric_limits<real>::quiet_NaN());
      return out;
    }
    out.q_tube = c * 2.0 / (b + s_sqrt(disc));
    out.T_wall_inner = T_f - out.q_tube * Ri;
    out.T_wall_outer = out.q_tube * Ro + T_sat_;
    const real lo = wall_.T_lo(), hi = wall_.T_hi();
    const real ti = heat::value(out.T_wall_inner), to = heat::value(out.T_wall_outer);
    if (!(ti >= lo && ti <= hi && to >= lo && to <= hi)) out.q_tube = S(std::numeric_limits<real>::quiet_NaN());
    return out;
  }

  /// Heat flow per unit length of the equivalent pipe (all tubes), W/m, from the coolant to
  /// the secondary side, at the station s of the tube pipe: 0 outside the heated length.
  template <class S>
  [[nodiscard]] S series_rate(real s, const S& T_f, const S& h_i, const S& H) const {
    if (!heated(s)) return S(0.0);
    return series(T_f, h_i, H).q_tube * b_.tubes;
  }

  /// The wall heat term of the pipe law: the liquid state y = (rho, rho u, rho E) of the
  /// coolant at station s, the tube-side film of `film` (heat::LiquidConvection with the
  /// tube inside diameter and Dittus-Boelter n = 0.3, U31) and H = H_SECONDARY. Derivatives
  /// in y and in H are exact for dual scalars and complex steps.
  template <class S>
  [[nodiscard]] S heat_rate(const heat::LiquidConvection& film, const eos::surrogate_a::entropy_eos& eos,
                            std::span<const S> y, real s, const S& H) const {
    if (!heated(s)) return S(0.0);
    const heat::LiquidState<S> L = heat::liquid_state<S>(eos, y);
    if (!L.valid) return S(std::numeric_limits<real>::quiet_NaN());
    return series_rate(s, L.T, film.htc<S>(y), H);
  }

  /// Phi(T) = alpha T + beta T^2 / 2 (J/(m s)), the Kirchhoff integral up to a constant.
  template <class S>
  [[nodiscard]] S phi(const S& T) const {
    return T * alpha_ + T * T * (0.5 * beta_);
  }

private:
  TubeBundle b_;
  heat::Material wall_;
  real T_sat_, alpha_ = 0, beta_ = 0;
};

// ------------------------------------------------------------------------- stand-alone structures

/// A coolant station for the stand-alone structures: bulk temperature and surface film
/// coefficient of the certified coolant state (or of a stated trial state), and the heat the
/// structure carries.
struct CoolantStation {
  real s = 0;        ///< position on the pipe (m)
  real T = 0;        ///< bulk coolant temperature (K)
  real h = 0;        ///< film coefficient at the structure surface (W/(m^2 K))
  real q_lin = 0;    ///< rod: linear power of one rod (W/m); wall: unused
};

/// The fuel rod of ADR 0051 / WP-HS: pellet, gap, cladding.
struct RodData {
  heat::Material fuel, clad;
  real r_pellet = 0, r_clad_inner = 0, r_clad_outer = 0;
  real gap_conductance = 0;  ///< U32 (W/(m^2 K)), referred to the pellet surface
  std::size_t fuel_elements = 2, fuel_degree = 6, clad_elements = 1, clad_degree = 4;
};

struct RodStation {
  real s = 0, q_lin = 0, T_coolant = 0, h = 0;
  real T_center = 0, T_fuel_surface = 0, T_clad_inner = 0, T_clad_outer = 0;
  real q_surface = 0;    ///< heat flow per unit length out of the cladding (W/m)
  real time_constant = 0;  ///< stored-energy time constant (s), see solve_rod
  int newton = 0;          ///< Newton steps (-1: not converged within the count)
};

/// Steady stand-alone rod at each station: power q_lin in the pellet (radially uniform),
/// Robin surface h (T_s - T) on the cladding. time_constant = 2 pi (E - E_c) / q_lin with E
/// the wall enthalpy per radian of the steady profile and E_c that of the rod at the coolant
/// temperature: the time the steady stored energy above the coolant would take to leave at
/// the steady power (reported; the `fuel_rod` reference time of steady-state.md s4.4 is the
/// largest over the stations). Newton with the exact station blocks of stdg::heat, at most 60
/// steps, stopped when the correction is at rounding level of the state.
[[nodiscard]] std::vector<RodStation> solve_rod(const RodData& rod, std::span<const CoolantStation> stations);

struct WallStation {
  real s = 0, T_coolant = 0, h_inner = 0;
  real q_series = 0;     ///< series value per tube (W/m)
  real q_structure = 0;  ///< inner-surface heat flow per tube of the WP-HS wall (W/m)
  real relative = 0;     ///< (q_structure - q_series) / q_series
  real T_wall_inner_series = 0, T_wall_inner_structure = 0;
  int newton = 0;
};

/// The WP-HS tube wall (one layer of the wall material from r_i to r_o, `elements` x degree
/// `degree`) solved stand-alone at each station with Robin data h_i, T_f inside and H, T_sat
/// outside, the boundary data of the series; its inner-surface heat flow against the series
/// value (ADR 0069 s4). Reported, not judged.
[[nodiscard]] std::vector<WallStation> check_wall(const SgTubeWall& wall, real H,
                                                  std::span<const CoolantStation> stations,
                                                  std::size_t elements, std::size_t degree);

/// Report lines of the two stand-alone solves.
[[nodiscard]] std::string format_rod(const std::vector<RodStation>& r);
[[nodiscard]] std::string format_wall(const std::vector<WallStation>& w);

}  // namespace stdg::apr1400
