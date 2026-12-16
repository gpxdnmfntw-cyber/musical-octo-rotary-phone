// Point-kinetics model data. WP L2b-PK (#57).
#include "stdg/kinetics/model.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "stdg/kinetics/poison_data.hpp"

namespace stdg::kinetics {

PoisonData PoisonData::endfb80_u235(real phi0, real sigma_X, real sigma_S) {
  PoisonData p;
  p.gamma_I = endfb80::gamma_I_U235;
  p.gamma_X = endfb80::gamma_X_U235;
  p.gamma_P = endfb80::gamma_P_U235;
  p.nu = endfb80::nu_U235_thermal;
  p.lambda_I = endfb80::lambda_I135;
  p.lambda_X = endfb80::lambda_Xe135;
  p.lambda_P = endfb80::lambda_Pm149;
  p.Phi_X = sigma_X * phi0;
  p.Phi_S = sigma_S * phi0;
  return p;
}

std::array<real, 4> PoisonData::equilibrium(real n) const {
  const real iota = gamma_I / nu * Phi_X * n / lambda_I;
  const real chi = (gamma_I + gamma_X) / nu * Phi_X * n / (lambda_X + Phi_X * n);
  const real pi = gamma_P / nu * Phi_S * n / lambda_P;
  // sigma: lambda_P pi = Phi_S n sigma  ->  gamma_P/nu (flux independent, T4 Prop. 4.1(2));
  // at n = 0 any value is stationary, the formula's limit is used.
  const real sig = gamma_P / nu;
  return {iota, chi, pi, sig};
}

std::vector<real> DecayHeatModel::irradiated_state(real t_irr) const {
  std::vector<real> y;
  auto sat = [&](real lam) { return std::isinf(t_irr) ? 1.0 : -std::expm1(-lam * t_irr); };
  if (actinides) {
    // Two-step chain at constant n = 1 from zero (Bateman): h_U = a_U/lambda_U (1 - e^{-l_U T}),
    // h_Np = (a_U e_ratio / lambda_U) [1 - (l_Np e^{-l_U T} - l_U e^{-l_Np T})/(l_Np - l_U)].
    const real hU = a_U / lambda_U * sat(lambda_U);
    real hNp = a_U * e_ratio / lambda_U;
    if (!std::isinf(t_irr)) {
      const real eU = std::exp(-lambda_U * t_irr), eN = std::exp(-lambda_Np * t_irr);
      hNp *= 1 - (lambda_Np * eU - lambda_U * eN) / (lambda_Np - lambda_U);
    }
    y.push_back(hU);
    y.push_back(hNp);
  }
  for (std::size_t j = 0; j < a.size(); ++j) y.push_back(a[j] / lambda[j] * sat(lambda[j]));
  return y;
}

DecayHeatModel make_decay_heat_model(const DecayHeatData& data, const DecayHeatOptions& opt) {
  expects(opt.P0 > 0, "make_decay_heat_model: P0 > 0");
  expects(!opt.fission_fractions.empty(), "make_decay_heat_model: fission fractions required");
  expects(opt.t_irr > 0, "make_decay_heat_model: t_irr > 0");
  expects(opt.fission_fraction_resolution >= 0, "make_decay_heat_model: fission_fraction_resolution >= 0");
  real fsum = 0;
  for (const auto& [name, phi] : opt.fission_fractions) {
    expects(phi >= 0, "make_decay_heat_model: fission fraction >= 0");
    fsum += phi;
  }
  // Admissible defect from the declared data precision (see DecayHeatOptions): K fractions,
  // each within half a rounding unit, plus the round-off gamma_{K-1} of the sum (u = eps).
  const real K = static_cast<real>(opt.fission_fractions.size());
  const real n_u = (K - 1) * std::numeric_limits<real>::epsilon();
  const real allowed = 0.5 * K * opt.fission_fraction_resolution + n_u / (1 - n_u);
  if (!(std::abs(fsum - 1) <= allowed))
    throw contract_violation("make_decay_heat_model: fission fractions sum to " + std::to_string(fsum) +
                             "; the declared resolution " + std::to_string(opt.fission_fraction_resolution) +
                             " allows |sum - 1| <= " + std::to_string(allowed));
  // Normalised fractions: the model uses phi_k / sum phi (the defect is reported).
  std::vector<std::pair<std::string, real>> fractions = opt.fission_fractions;
  for (auto& f : fractions) f.second /= fsum;
  const real rc = opt.capture_per_fission.value_or(data.actinide ? data.actinide->capture_per_fission : 0.0);
  expects(rc >= 0, "make_decay_heat_model: r_c >= 0");
  expects(rc == 0 || data.actinide.has_value(),
          "make_decay_heat_model: r_c > 0 needs an actinide record (energies, decay constants)");
  auto sat = [&](real lam) { return std::isinf(opt.t_irr) ? 1.0 / lam : -std::expm1(-lam * opt.t_irr) / lam; };

  // Energies per fission [J] at n = 1: prompt (E_rec - eps) and decay heat after irradiation.
  real e_prompt = 0, e_dh = 0;
  for (const auto& [name, phi] : fractions) {
    const DecayHeatNuclide& nu = data.nuclide(name);
    const real eps = data.delayed_energy(name, opt.m, rc);
    if (!(nu.energy_rec_J - eps > 0))
      throw DecayHeatFormatError("decay-heat model: E_rec - eps <= 0 for " + name);
    e_prompt += phi * (nu.energy_rec_J - eps);
    for (const auto& g : nu.groups) e_dh += phi * (g.alpha + opt.m * g.alpha_sigma) * sat(g.lambda);
  }
  DecayHeatModel m;
  m.P0 = opt.P0;
  m.fission_fraction_defect = fsum - 1;
  m.actinides = rc > 0;
  if (m.actinides) {
    const auto& A = *data.actinide;
    m.lambda_U = A.lambda_U;
    m.lambda_Np = A.lambda_Np;
    m.e_ratio = A.e_Np / A.e_U;
    // Actinide decay power per fission after t_irr: e_U r_c (1 - e^{-l_U T}) + Np part.
    const real T = opt.t_irr;
    real fU = 1, fN = 1;
    if (!std::isinf(T)) {
      fU = -std::expm1(-A.lambda_U * T);
      fN = 1 - (A.lambda_Np * std::exp(-A.lambda_U * T) - A.lambda_U * std::exp(-A.lambda_Np * T)) /
                   (A.lambda_Np - A.lambda_U);
    }
    e_dh += rc * (A.e_U * fU + A.e_Np * fN);
  }
  if (!(e_prompt > 0)) throw DecayHeatFormatError("decay-heat model: P_fis,0 <= 0");
  // P0 = F0 (e_prompt + e_dh)  (T4 1.5 with P0 = P_fis,0 + P_dh,0).
  m.F0 = opt.P0 / (e_prompt + e_dh);
  const real f = m.F0 / opt.P0;
  m.prompt_fraction = f * e_prompt;
  for (const auto& [name, phi] : fractions) {
    for (const auto& g : data.nuclide(name).groups) {
      m.a.push_back(phi * (g.alpha + opt.m * g.alpha_sigma) * f);
      m.lambda.push_back(g.lambda);
      m.nuclide_of_group.push_back(name);
    }
  }
  if (m.actinides) m.a_U = data.actinide->e_U * data.actinide->lambda_U * rc * f;
  if (!data.capture_correction.empty()) {
    // Piecewise-linear in the cooling time measured from t = 0 (constant outside the table).
    auto tab = data.capture_correction;
    m.capture_correction = [tab](real t) {
      if (t <= tab.front().t_cool) return tab.front().G;
      for (std::size_t i = 1; i < tab.size(); ++i)
        if (t <= tab[i].t_cool) {
          const real w = (t - tab[i - 1].t_cool) / (tab[i].t_cool - tab[i - 1].t_cool);
          return tab[i - 1].G + w * (tab[i].G - tab[i - 1].G);
        }
      return tab.back().G;
    };
  }
  return m;
}

Layout KineticsModel::layout() const {
  Layout L;
  L.G = static_cast<index_t>(dn.beta.size());
  L.poisons = poisons.has_value();
  L.actinides = decay_heat && decay_heat->actinides;
  L.J = decay_heat ? static_cast<index_t>(decay_heat->a.size()) : 0;
  return L;
}

void KineticsModel::validate() const {
  expects(dn.Lambda >= 0, "KineticsModel: Lambda >= 0");
  expects(dn.beta.size() == dn.lambda.size() && !dn.beta.empty(), "KineticsModel: beta/lambda sizes");
  for (std::size_t i = 0; i < dn.beta.size(); ++i)
    expects(dn.beta[i] >= 0 && dn.lambda[i] > 0, "KineticsModel: beta_i >= 0, lambda_i > 0");
  expects(q >= 0, "KineticsModel: source q >= 0");
  if (poisons) {
    const auto& p = *poisons;
    expects(p.nu > 0 && p.lambda_I > 0 && p.lambda_X > 0 && p.lambda_P > 0,
            "KineticsModel: poison nu, lambdas > 0");
    expects(p.gamma_I >= 0 && p.gamma_X >= 0 && p.gamma_P >= 0 && p.Phi_X >= 0 && p.Phi_S >= 0 &&
                p.w_X >= 0 && p.w_S >= 0,
            "KineticsModel: poison yields, Phi, worths >= 0");
  }
  if (decay_heat) {
    expects(decay_heat->a.size() == decay_heat->lambda.size(), "KineticsModel: decay-heat sizes");
    for (std::size_t j = 0; j < decay_heat->a.size(); ++j)
      expects(decay_heat->a[j] >= 0 && decay_heat->lambda[j] > 0, "KineticsModel: a_j >= 0, lambda_j > 0");
  }
}

std::vector<real> KineticsModel::steady_state(real n0, real t_irr) const {
  const Layout L = layout();
  std::vector<real> y(static_cast<std::size_t>(L.size()), 0.0);
  y[0] = n0;
  for (index_t i = 0; i < L.G; ++i) {
    const auto k = static_cast<std::size_t>(i);
    y[static_cast<std::size_t>(L.d(i))] = dn.beta[k] * n0 / dn.lambda[k];
  }
  if (poisons) {
    const auto e = poisons->equilibrium(n0);
    for (index_t c = 0; c < 4; ++c) y[static_cast<std::size_t>(L.iota() + c)] = e[static_cast<std::size_t>(c)];
  }
  if (decay_heat) {
    const auto h = decay_heat->irradiated_state(t_irr);
    for (std::size_t j = 0; j < h.size(); ++j) y[static_cast<std::size_t>(L.core()) + j] = n0 * h[j];
  }
  return y;
}

real KineticsModel::critical_rho_ext(const std::vector<real>& y0) const {
  const Layout L = layout();
  real rho = (q > 0 && y0[0] > 0) ? -dn.Lambda * q / y0[0] : 0.0;
  if (poisons)
    rho += poisons->w_X * y0[static_cast<std::size_t>(L.chi())] +
           poisons->w_S * y0[static_cast<std::size_t>(L.sigma())];
  return rho;
}

std::vector<real> KineticsModel::magnitudes() const {
  const Layout L = layout();
  std::vector<real> s(static_cast<std::size_t>(L.size()), 1.0);
  auto pos = [](real v) { return v > 0 && std::isfinite(v) ? v : 1.0; };
  for (index_t i = 0; i < L.G; ++i) {
    const auto k = static_cast<std::size_t>(i);
    s[static_cast<std::size_t>(L.d(i))] = pos(dn.beta[k] / dn.lambda[k]);
  }
  if (poisons) {
    const auto& p = *poisons;
    const auto e = p.equilibrium(1.0);
    for (index_t c = 0; c < 4; ++c) s[static_cast<std::size_t>(L.iota() + c)] = pos(e[static_cast<std::size_t>(c)]);
  }
  if (decay_heat) {
    const auto h = decay_heat->irradiated_state(std::numeric_limits<real>::infinity());
    for (std::size_t j = 0; j < h.size(); ++j) s[static_cast<std::size_t>(L.core()) + j] = pos(h[j]);
  }
  return s;
}

real KineticsModel::relative_power(const std::vector<real>& y) const {
  if (!decay_heat) return y[0];
  const Layout L = layout();
  real p = decay_heat->prompt_fraction * y[0];
  for (index_t c = L.core(); c < L.size(); ++c) p += y[static_cast<std::size_t>(c)];
  return p;
}

}  // namespace stdg::kinetics
