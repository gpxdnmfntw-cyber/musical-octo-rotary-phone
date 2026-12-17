#pragma once
// Driver of the EOS-surrogate verification suite (WP L2-V, issue #51).
//
//   Report r = run_suite(surrogate, options);                       // one phase table
//   run_pair_checks(liquid, vapour, r);                              // saturation consistency
//
// The returned Report holds every check with measured value and derived limit; write_json() emits
// it for tools/eos_verify/analyze.py.

#include <cstdlib>
#include <string>

#include "certify.hpp"
#include "checks.hpp"
#include "inverse_checks.hpp"
#include "release.hpp"
#include "saturation.hpp"

namespace stdg::eos::verify {

/// Box of the independent samples in (ln rho, e/E0) with margin, for the certificate.
struct SampleBox {
  double a0 = 1e300, a1 = -1e300, e0 = 1e300, e1 = -1e300, E0 = 0.0;
};
[[nodiscard]] inline SampleBox box_of(const std::vector<Sample>& smp) {
  SampleBox b;
  double sumE = 0.0;
  for (const auto& s : smp) {
    const double a = std::log(s.truth.pt.rho);
    b.a0 = std::min(b.a0, a);
    b.a1 = std::max(b.a1, a);
    b.e0 = std::min(b.e0, s.truth.pt.e);
    b.e1 = std::max(b.e1, s.truth.pt.e);
    sumE += s.truth.pt.T / s.truth.pt.T_e;
  }
  b.E0 = sumE / static_cast<double>(std::max<std::size_t>(smp.size(), 1));
  return b;
}

template <EosSurrogate S>
void check_stability(const S& sur, const std::vector<Sample>& samples, const CertCfg& cfg, Report& rep) {
  const CertResult r = certify_concavity(sur, cfg);
  rep.add("stability.nonconcave_area", "stability",
          "area (in (ln rho, e/E0)) of cells of the in_table region certified NOT concave in (v,e) (enclosure of A=-s_ee or det H entirely below 0); limit 0",
          r.area_nonconcave, 0.0,
          std::to_string(r.cells_nonconcave) + " cells; " + std::to_string(r.cells_total) + " cells examined");
  std::size_t undecided_negative = 0;
  for (const auto& c : r.undecided)
    if (c.node_min_A <= 0.0 || c.node_min_D <= 0.0) ++undecided_negative;
  rep.add("stability.undecided_area", "stability",
          "cells whose enclosure of A or det H straddles 0 at the finest level AND contain a sampled node with A <= 0 or det H <= 0 (evidence of non-concavity not resolved by the certificate); limit 0. Undecided cells with all nodes positive are enclosure looseness near det H -> 0 (critical point) and only reported",
          static_cast<double>(undecided_negative), 0.0,
          std::to_string(r.cells_undecided) + " undecided cells, area " + std::to_string(r.area_undecided) + " (in (ln rho, e/E0))");
  rep.add_flag("stability.certified_area_positive", "stability",
               "a non-empty in_table region was certified concave", r.area_concave > 0.0, r.area_concave,
               "concave area " + std::to_string(r.area_concave) + ", edge cells (mixed status) area " + std::to_string(r.area_edge) +
                   ", min lower bound of A " + std::to_string(r.min_A) + ", of Dp*T^2 " + std::to_string(r.min_D));
  rep.notes.emplace_back("certificate_exact_cells", std::to_string(r.cells_exact) + " of " + std::to_string(r.cells_total) +
                                                        " cells have exact (polynomial) enclosures; the others carry an estimated interpolation tail");
  Table tb;
  tb.name = "nonconcave_cells";
  tb.columns = {"a0", "a1", "e0", "e1"};
  for (const auto& c : r.nonconcave) tb.rows.push_back({c.a0, c.a1, c.b0 * cfg.E0, c.b1 * cfg.E0});
  rep.tables.push_back(tb);
  (void)samples;
}

/// Everything for one phase table. Order of the checks follows the work-package list (1)-(6).
template <EosSurrogate S>
[[nodiscard]] Report run_suite(const S& sur, const SuiteOptions& opt, const std::string& data_dir = {},
                               const CertCfg* cert_cfg = nullptr, bool with_release_if97 = false) {
  Report rep;
  rep.surrogate = sur.name();
  rep.claimed = sur.claimed();
  const Domain dom = sur.domain();
  const auto samples = make_samples(dom, opt.n_bulk, opt.n_sat, opt.n_edge, 0, opt.n_band);
  rep.notes.emplace_back("samples", std::to_string(samples.size()) + " independent (p,T) states, Halton, index 1.. (fit nodes are CGL)");
  check_accuracy(sur, samples, rep);
  check_identities(sur, samples, rep);
  check_derivatives(sur, samples, opt.n_fd, rep);
  check_interfaces(sur, rep);
  check_inverse(sur, samples, rep);
  check_band_profile(sur, rep);
  check_status(sur, samples, opt, rep);
  if (cert_cfg) check_stability(sur, samples, *cert_cfg, rep);
  if (!data_dir.empty()) {
    if (release_data_available(data_dir)) {
      const auto rows = load_release_states(data_dir + "/iapws_r7_97_states.csv");
      const auto sc = load_release_scalars(data_dir + "/iapws_r7_97_scalars.csv");
      if (with_release_if97) check_release_if97(rows, sc, rep);
      check_release_surrogate(sur, rows, rep);
    } else {
      rep.notes.emplace_back("release_skipped", release_skip_reason(data_dir));
    }
  }
  return rep;
}

inline void print_report(const Report& r) {
  std::printf("== %s (%d failing checks)\n", r.surrogate.c_str(), r.failures());
  for (const auto& c : r.checks) {
    if (c.reported)
      std::printf("  [INFO] %-34s measured %-12.4g (reported) %s\n", c.id.c_str(), c.measured, c.note.c_str());
    else
      std::printf("  [%s] %-34s measured %-12.4g limit %-12.4g %s\n", c.pass ? " OK " : "FAIL", c.id.c_str(), c.measured,
                  c.limit, c.note.c_str());
  }
  for (const auto& kv : r.notes)
    if (kv.first.rfind("band.", 0) == 0 || kv.first == "release_skipped")
      std::printf("  note %s: %s\n", kv.first.c_str(), kv.second.c_str());
}

inline void maybe_write_json(const Report& r, const std::string& file_name) {
  if (const char* d = std::getenv("STDG_EOS_VERIFY_OUT")) write_json(r, std::string(d) + "/" + file_name);
}

}  // namespace stdg::eos::verify
