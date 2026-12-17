// Verification suite run against IF97 itself (reference "surrogate"), both phases, plus the release
// check values, Table 43/44 reproduction and the spinodal map of the region-3 loop.
// Set STDG_EOS_VERIFY_OUT=<dir> to also write JSON reports for tools/eos_verify/analyze.py.

#include "suite.hpp"
#include "test_util.hpp"

using namespace stdg::eos::verify;

namespace {

CertCfg liquid_cfg(const std::vector<Sample>& smp) {
  const SampleBox b = box_of(smp);
  CertCfg c;
  c.E0 = b.E0;
  c.a0 = b.a0 - 0.005;
  c.a1 = b.a1 + 0.005;
  c.b0 = b.e0 / c.E0 - 0.02;
  c.b1 = b.e1 / c.E0 + 0.02;
  c.cell_a = 0.05;
  c.cell_b = 0.5;
  c.M = 4;
  c.max_depth = 3;
  c.require_in_table = true;
  return c;
}
CertCfg vapour_cfg(const std::vector<Sample>& smp) {
  const SampleBox b = box_of(smp);
  CertCfg c;
  c.E0 = b.E0;
  c.a0 = b.a0 - 0.02;
  c.a1 = b.a1 + 0.02;
  c.b0 = b.e0 / c.E0 - 0.02;
  c.b1 = b.e1 / c.E0 + 0.02;
  c.cell_a = 0.5;
  c.cell_b = 0.5;
  c.M = 4;
  c.max_depth = 3;
  c.require_in_table = true;
  return c;
}

}  // namespace

STDG_TEST(reference_liquid_passes_all_checks) {
  const If97Reference sur("liquid");
  SuiteOptions opt;
  opt.n_bulk = 1500;
  opt.n_sat = 400;
  opt.n_edge = 400;
  const auto smp = make_samples(sur.domain(), opt.n_bulk, opt.n_sat, opt.n_edge);
  const CertCfg cfg = liquid_cfg(smp);
  Report r = run_suite(sur, opt, STDG_EOS_VERIFY_DATA, &cfg, true);
  print_report(r);
  maybe_write_json(r, "if97_liquid.json");
  STDG_CHECK(r.failures() == 0);
}

STDG_TEST(reference_vapour_passes_all_checks) {
  const If97Reference sur("vapour");
  SuiteOptions opt;
  opt.n_bulk = 1500;
  opt.n_sat = 400;
  opt.n_edge = 400;
  const auto smp = make_samples(sur.domain(), opt.n_bulk, opt.n_sat, opt.n_edge);
  const CertCfg cfg = vapour_cfg(smp);
  Report r = run_suite(sur, opt, STDG_EOS_VERIFY_DATA, &cfg, false);
  print_report(r);
  maybe_write_json(r, "if97_vapour.json");
  STDG_CHECK(r.failures() == 0);
}

STDG_TEST(reference_saturation_pair_and_table44) {
  const If97Reference L("liquid"), V("vapour");
  Report r;
  r.surrogate = "IF97 reference pair";
  check_saturation(L, V, r);
  const std::string dir = STDG_EOS_VERIFY_DATA;
  if (release_data_available(dir)) {
    check_table44_if97(load_release_scalars(dir + "/iapws_r7_97_scalars.csv"), r);
  } else {
    std::printf("%s\n", release_skip_reason(dir).c_str());
  }
  print_report(r);
  maybe_write_json(r, "if97_saturation.json");
  STDG_CHECK(r.failures() == 0);
}

STDG_TEST(spinodal_map_region3_matches_analytic_stability) {
  // Metastable/unstable states of the region-3 loop (T_13 .. T_c) are evaluated by IF97 although they
  // are not stable. The certificate must map the non-concave part of s(v,e) there, and each certified
  // cell must agree with the analytic IF97 stability criterion c_v > 0 and (dp/drho)_T > 0.
  const If97Reference sur("liquid");
  namespace ns = stdg::eos::if97;
  double e0 = 1e300, e1 = -1e300;
  for (double rho : {150.0, 650.0})
    for (double T : {ns::T_13, 647.0}) {
      auto st = ns::evaluate_rhoT(ns::Equation::region3, rho, T);
      if (!st) continue;
      e0 = std::min(e0, st->props.u);
      e1 = std::max(e1, st->props.u);
    }
  CertCfg c;
  c.E0 = 0.5 * (e1 - e0);
  c.a0 = std::log(150.0);
  c.a1 = std::log(650.0);
  c.b0 = e0 / c.E0;
  c.b1 = e1 / c.E0;
  c.cell_a = 0.2;
  c.cell_b = 0.5;
  c.M = 4;
  c.max_depth = 3;
  c.require_in_table = false;
  const CertResult r = certify_concavity(sur, c);
  auto stable = [&](double a, double b) {
    const double rho = std::exp(a), e = b * c.E0;
    const EosPoint o = sur.evaluate(rho, e);
    const int reg = sur.region_of(rho, e);  // the equation that solved the state (region 1 below T_13)
    if (reg < 0 || !(o.T > 0.0)) return -1;
    auto st = ns::evaluate_rhoT(static_cast<ns::Equation>(reg), rho, o.T);
    if (!st) return -1;
    return (st->props.cv > 0.0 && st->props.dpdrho_T > 0.0) ? 1 : 0;
  };
  int wrong = 0, usable = 0;
  for (const auto& k : r.concave)
    for (double fa : {0.5}) {
      const int s = stable(k.a0 + fa * (k.a1 - k.a0), 0.5 * (k.b0 + k.b1));
      if (s < 0) continue;
      ++usable;
      if (s != 1) ++wrong;
    }
  for (const auto& k : r.nonconcave) {
    const int s = stable(0.5 * (k.a0 + k.a1), 0.5 * (k.b0 + k.b1));
    if (s < 0) continue;
    ++usable;
    if (s != 0) ++wrong;
  }
  std::printf("spinodal map: %zu concave, %zu non-concave, %zu undecided cells (area %.4g), %d cell centres compared, %d disagree\n",
              r.cells_concave, r.cells_nonconcave, r.cells_undecided, r.area_undecided, usable, wrong);
  STDG_CHECK(r.cells_nonconcave > 0);  // the loop exists and is mapped
  STDG_CHECK(wrong == 0);
}

int main() { return stdg::test::run_all(); }
