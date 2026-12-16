#pragma once
// Point-kinetics model data (T4 sections 1-4): delayed neutrons, poisons, decay heat, and the
// layout of the state vector. WP L2b-PK (#57).
//
// State y(t) (T4 0.1), in this order:
//   n                     amplitude (normalised fission rate, n = 1 at rated power)
//   d_1..d_G              scaled precursors d_i = Lambda c_i [s]          (T4 1.2)
//   iota, chi, pi, sigma  I-135, Xe-135, Pm-149, Sm-149 in reactivity units (T4 4.3) [if poisons]
//   h_U, h_Np             U-239/Np-239 decay powers / P0                   (T4 3.2) [if actinides]
//   h_1..h_J              fission-product decay-heat groups H_kj / P0       (T4 3.1), all nuclides
//
// No delayed-neutron or reactor data are bundled: they are problem input. The decay-heat
// groups come from a T4-format data set (decay_heat_data.hpp). The poison constants come from
// the problem, with public ENDF/B-VIII.0 defaults in poison_data.hpp.

#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/kinetics/decay_heat_data.hpp"

namespace stdg::kinetics {

/// Effective delayed-neutron data (adjoint-weighted values; problem input).
struct DelayedNeutronData {
  real Lambda = 0;           ///< prompt generation time [s], >= 0 (0: prompt-jump DAE limit)
  std::vector<real> beta;    ///< beta_i
  std::vector<real> lambda;  ///< lambda_i [1/s], > 0
  [[nodiscard]] real beta_total() const noexcept {
    real b = 0;
    for (const real v : beta) b += v;
    return b;
  }
};

/// I-135/Xe-135 and Pm-149/Sm-149 in reactivity units (T4 4.3).
struct PoisonData {
  real gamma_I = 0, gamma_X = 0, gamma_P = 0;  ///< yields per fission
  real nu = 0;                                 ///< neutrons per fission
  real lambda_I = 0, lambda_X = 0, lambda_P = 0;  ///< 1/s
  real Phi_X = 0;  ///< sigma_X phi_0 [1/s] (one-group, spectrum-averaged)
  real Phi_S = 0;  ///< sigma_S phi_0 [1/s]
  real w_X = 1, w_S = 1;  ///< worth multipliers (T4 2.1)

  /// U-235 thermal yields, nu-bar and decay constants from ENDF/B-VIII.0 (poison_data.hpp); the
  /// one-group flux phi_0 [1/(cm^2 s)] and the spectrum-averaged sigma_X, sigma_S [cm^2] are input.
  [[nodiscard]] static PoisonData endfb80_u235(real phi0, real sigma_X, real sigma_S);

  /// Equilibria at constant n (T4 Prop. 4.1): (iota, chi, pi, sigma).
  [[nodiscard]] std::array<real, 4> equilibrium(real n) const;
};

/// Decay-heat model assembled from a data set, the fission fractions and the rated power.
struct DecayHeatModel {
  real P0 = 0;             ///< rated power [W]
  /// sum phi_k - 1 of the input fission fractions (reported; the model uses phi_k / sum phi).
  real fission_fraction_defect = 0;
  real F0 = 0;             ///< nominal fission rate [fissions/s] at n = 1
  real prompt_fraction = 0;  ///< P_fis,0 / P0 (T4 1.5)
  std::vector<real> a;       ///< a_kj = phi_k alpha_kj F0 / P0 [1/s], all nuclides
  std::vector<real> lambda;  ///< lambda_kj [1/s]
  std::vector<std::string> nuclide_of_group;
  bool actinides = false;    ///< U-239/Np-239 chain included (r_c > 0)
  real a_U = 0;              ///< e_U lambda_U r_c F0 / P0 [1/s]
  real lambda_U = 0, lambda_Np = 0;
  real e_ratio = 0;          ///< e_Np / e_U
  /// Capture correction G(t) multiplying the fission-product decay power (T4 3.4); empty = 1.
  std::function<real(real)> capture_correction;

  /// Group values after irradiation at n = 1 for `t_irr` seconds (infinity allowed) followed
  /// by no cooling (T4 3.5): (h_U, h_Np) then h_kj.
  [[nodiscard]] std::vector<real> irradiated_state(real t_irr) const;
};

struct DecayHeatOptions {
  real P0 = 0;  ///< rated power [W], > 0
  /// Fission fractions phi_k by nuclide name. They must sum to 1 within the precision declared
  /// in fission_fraction_resolution; the model uses phi_k / sum phi and reports the defect.
  std::vector<std::pair<std::string, real>> fission_fractions;
  /// Declared precision of the fission fractions: the rounding unit of the data, e.g. 1e-4
  /// for fractions given to four decimals (0: exact data). Each rounded fraction is within
  /// half a unit of its exact value, so the sum of K fractions is within K/2 units of 1, plus
  /// the round-off of the K - 1 additions (gamma_{K-1} with u = DBL_EPSILON, as in D17).
  /// A larger defect is rejected; nothing else is chosen here (D16).
  real fission_fraction_resolution = 0;
  real m = 0;  ///< uncertainty multiplier: alpha -> alpha + m alpha_sigma
  /// Capture rate per fission r_c; overrides the data file (ENDF data write 0).
  std::optional<real> capture_per_fission;
  /// Irradiation at constant power before t = 0 that defines P0 = P_fis,0 + P_dh,0 (T4 1.5):
  /// P_dh,0 is the decay power after t_irr seconds at n = 1. Infinity: equilibrium.
  real t_irr = std::numeric_limits<real>::infinity();
};

/// Build the decay-heat model; enforces E_rec,k - eps_k > 0 and P_fis,0 > 0 (T4 1.5).
[[nodiscard]] DecayHeatModel make_decay_heat_model(const DecayHeatData& data,
                                                   const DecayHeatOptions& opt);

/// Variable indices of the state.
struct Layout {
  index_t G = 0;                ///< delayed groups
  bool poisons = false;
  bool actinides = false;
  index_t J = 0;                ///< decay-heat groups
  [[nodiscard]] index_t n() const noexcept { return 0; }
  [[nodiscard]] index_t d(index_t i) const noexcept { return 1 + i; }
  [[nodiscard]] index_t iota() const noexcept { return 1 + G; }
  [[nodiscard]] index_t chi() const noexcept { return 2 + G; }
  [[nodiscard]] index_t pi() const noexcept { return 3 + G; }
  [[nodiscard]] index_t sigma() const noexcept { return 4 + G; }
  /// Kinetics core (n, d, poisons): coupled block of the Jacobian.
  [[nodiscard]] index_t core() const noexcept { return 1 + G + (poisons ? 4 : 0); }
  [[nodiscard]] index_t hU() const noexcept { return core(); }
  [[nodiscard]] index_t hNp() const noexcept { return core() + 1; }
  [[nodiscard]] index_t group(index_t j) const noexcept { return core() + (actinides ? 2 : 0) + j; }
  [[nodiscard]] index_t size() const noexcept { return group(J); }
};

/// The complete kinetics model.
struct KineticsModel {
  DelayedNeutronData dn;
  std::optional<PoisonData> poisons;
  std::optional<DecayHeatModel> decay_heat;
  real q = 0;  ///< external source [1/s in units of n] (T4 1.1)

  [[nodiscard]] Layout layout() const;
  /// Throws stdg::contract_violation on inconsistent data (sizes, signs).
  void validate() const;
  /// Steady state at amplitude n0 (T4 6.4): d_i = beta_i n0/lambda_i, poisons at equilibrium,
  /// decay heat from DecayHeatModel::irradiated_state(t_irr) scaled by n0.
  [[nodiscard]] std::vector<real> steady_state(real n0, real t_irr = std::numeric_limits<real>::infinity()) const;
  /// Criticality offset: rho_ext(0) that makes the steady state at n0 stationary
  /// (rho = 0, or -Lambda q / n0 with a source, minus the poison reactivity).
  [[nodiscard]] real critical_rho_ext(const std::vector<real>& y0) const;
  /// Typical magnitude of each variable at n = 1 (equilibria), used for unknown scaling.
  [[nodiscard]] std::vector<real> magnitudes() const;
  /// Power P(t)/P0 = prompt_fraction n + G(t) sum_j h_j + h_U + h_Np at a state (G = 1 here).
  [[nodiscard]] real relative_power(const std::vector<real>& y) const;
};

}  // namespace stdg::kinetics
