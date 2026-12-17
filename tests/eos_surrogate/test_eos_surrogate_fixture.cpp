// The suite must be able to fail. A Chebyshev patch fixture (cheb_fixture.hpp) is verified clean
// (all checks pass, certificate exact) and with known defects, each of which must be caught by the
// check that is responsible for it (negative controls).
//
// Header claims of the fixture are measured on an independent sample set (Halton index offset
// 1e6), inflated by 1.5, the way a fitting pipeline would write them into the table header. The
// suite reports them next to its own measurement; the accuracy limits are the T3 §7 targets, so an
// honest header does not make a bad table pass (negative_control_honest_header_too_coarse_fails).

#include <cstdio>

#include "cheb_fixture.hpp"
#include "suite.hpp"
#include "test_util.hpp"

using namespace stdg::eos::verify;

namespace {

Domain fixture_domain() {
  Domain d;
  d.phase = "liquid";
  d.T_lo = 300.0;
  d.T_hi = 330.0;
  d.p_lo = 0.0;
  d.p_hi = 25.0e6;
  d.bands.push_back({310.0, 320.0});
  return d;
}

PatchSpec fixture_spec(std::size_t N) {
  const Domain d = fixture_domain();
  const auto smp = make_samples(d, 400, 100, 100);
  double a0 = 1e300, a1 = -1e300, e0 = 1e300, e1 = -1e300;
  for (const auto& s : smp) {
    a0 = std::min(a0, std::log(s.truth.pt.rho));
    a1 = std::max(a1, std::log(s.truth.pt.rho));
    e0 = std::min(e0, s.truth.pt.e);
    e1 = std::max(e1, s.truth.pt.e);
  }
  PatchSpec sp;
  sp.a0 = a0 - 0.1 * (a1 - a0);
  sp.a1 = a1 + 0.1 * (a1 - a0);
  sp.e0 = e0 - 0.1 * (e1 - e0);
  sp.e1 = e1 + 0.1 * (e1 - e0);
  sp.N = N;
  return sp;
}

/// Claims as a fitting pipeline would write them: measured on independent states, times 1.5.
ClaimedErrors measure_claims(const ChebPatch& p) {
  const auto indep = make_samples(p.domain(), 400, 100, 100, 1000000);
  Report scratch;
  check_accuracy(p, indep, scratch);
  ClaimedErrors c;
  c.source = "fixture header: 1.5 x max error on 600 independent states (Halton offset 1e6)";
  auto m = [&](const char* id) { return 1.5 * scratch.find(id)->measured; };
  c.s_abs = m("accuracy.s");
  c.T_abs = m("accuracy.T");
  c.p_rel_rhoc2 = m("accuracy.p");
  c.c2_rel = m("accuracy.c2");
  c.cv_rel = m("accuracy.cv");
  c.g_abs = p.domain().T_hi * c.s_abs;
  c.third_rel = m("accuracy.third");
  c.consistency_rel = 1e-12;  // evaluation round-off of the jets (Markov-amplified, N = 14)
  c.jet_order = 3;
  c.extension_order = 2;
  return c;
}


/// Header claims of a composite model the way a fitting pipeline writes them: errors on independent
/// samples plus the errors at both sides of every interface point (where the error of a Chebyshev fit
/// is largest), against IF97, inflated by 1.5.
template <class M>
ClaimedErrors claims_with_interface_errors(const M& g0, ClaimedErrors c) {
  const auto indep = make_samples(g0.domain(), 400, 100, 100, 1000000);
  Report scratch;
  check_accuracy(g0, indep, scratch);
  c.s_abs = scratch.find("accuracy.s")->measured;
  c.T_abs = scratch.find("accuracy.T")->measured;
  c.p_rel_rhoc2 = scratch.find("accuracy.p")->measured;
  c.c2_rel = scratch.find("accuracy.c2")->measured;
  c.cv_rel = scratch.find("accuracy.cv")->measured;
  c.third_rel = scratch.find("accuracy.third")->measured;
  const If97Reference ref("liquid");
  for (const auto& ip : g0.interfaces())
    for (double sg : {-1.0, 1.0}) {
      const double rho = ip.rho * std::exp(sg * 1e-3);
      const EosPoint o = g0.evaluate(rho, ip.e), tr = ref.evaluate(rho, ip.e);
      const Scales sc = scales_of(tr);
      c.s_abs = std::max(c.s_abs, std::abs(o.s - tr.s));
      c.T_abs = std::max(c.T_abs, std::abs(o.T - tr.T));
      c.p_rel_rhoc2 = std::max(c.p_rel_rhoc2, std::abs(o.p - tr.p) / (tr.rho * tr.c2));
      c.c2_rel = std::max(c.c2_rel, std::abs(o.c2 - tr.c2) / tr.c2);
      c.cv_rel = std::max(c.cv_rel, std::abs(1.0 / o.T_e - 1.0 / tr.T_e) * tr.T_e);
      c.third_rel = std::max(c.third_rel, jet_diff_norm(o.sj, tr.sj, 3, sc) / jet_norm(tr.sj, 3, sc));
    }
  c.s_abs *= 1.5; c.T_abs *= 1.5; c.p_rel_rhoc2 *= 1.5; c.c2_rel *= 1.5; c.cv_rel *= 1.5; c.third_rel *= 1.5;
  return c;
}

CertCfg fixture_cert(const PatchSpec& sp) {
  CertCfg c;
  c.E0 = 0.5 * (sp.e1 - sp.e0);
  c.a0 = sp.a0;
  c.a1 = sp.a1;
  c.b0 = sp.e0 / c.E0;
  c.b1 = sp.e1 / c.E0;
  c.cell_a = (sp.a1 - sp.a0) / 2.0;
  c.cell_b = (c.b1 - c.b0) / 2.0;
  c.M = 2 * sp.N;  // A and Dp are polynomials of degree <= 2N: exact enclosures
  c.max_depth = 2;
  c.require_in_table = true;
  return c;
}

SuiteOptions small_options() {
  SuiteOptions o;
  o.n_bulk = 400;
  o.n_sat = 100;
  o.n_edge = 100;
  o.n_fd = 60;
  o.n_rays = 40;
  o.n_far = 100;
  return o;
}

ChebPatch make_patch(std::size_t N, const ClaimedErrors* claims = nullptr, double s_offset = 0.0,
                     double concavity_defect = 0.0, PatchSpec base = fixture_spec(14)) {
  PatchSpec sp = base;
  sp.N = N;
  sp.s_offset = s_offset;
  sp.concavity_defect = concavity_defect;
  sp.flag_nonphysical = concavity_defect == 0.0;  // defect models are naive: they do not flag the damage
  ChebPatch p(sp, ClaimedErrors{}, fixture_domain());
  p.set_claimed(claims ? *claims : measure_claims(p));
  return p;
}

}  // namespace

STDG_TEST(fixture_clean_passes_everything_and_certificate_is_exact) {
  const ChebPatch p = make_patch(14);
  const CertCfg cfg = fixture_cert(p.spec());
  const std::string dir = STDG_EOS_VERIFY_DATA;
  Report r = run_suite(p, small_options(), dir, &cfg, false);
  print_report(r);
  maybe_write_json(r, "fixture_clean.json");
  for (const auto& c : r.checks) STDG_CHECK(c.pass);
  const auto n = r.notes;
  bool exact_note = false;
  for (const auto& kv : n)
    if (kv.first == "certificate_exact_cells") exact_note = kv.second.find("0 of") != 0;
  STDG_CHECK(exact_note);  // at least one cell enclosure is exact (polynomial)
}

STDG_TEST(negative_control_honest_header_too_coarse_fails) {
  // degree 3 with an HONEST header (its own errors measured and inflated by 1.5): the header is
  // accurate, the table misses the T3 §7 targets, and the suite must say so (review of #122, B2)
  const ChebPatch bad = make_patch(3);  // degree 5 still meets the targets on this 30 K patch
  Report r = run_suite(bad, small_options());
  print_report(r);
  maybe_write_json(r, "fixture_coarse.json");
  STDG_CHECK(r.find("claim.T")->measured <= 1.0);  // the header is honest ...
  STDG_CHECK(r.find("claim.c2")->measured <= 1.0);
  STDG_CHECK(!r.passed("accuracy.c2"));            // ... and the table still fails the targets
  STDG_CHECK(!r.passed("accuracy.cv"));
  STDG_CHECK(!r.passed("accuracy.grad_c2"));
  // the identities hold for ANY fit (P3.4): consistency stays green, which is the point of the split
  STDG_CHECK(r.passed("consistency.maxwell"));
  STDG_CHECK(r.passed("consistency.c2_routes"));
  STDG_CHECK(r.passed("consistency.fd_jet"));
}

/// A surrogate whose c^2 is off by a relative `defect` inside the declared band (310-320 K) and
/// exact elsewhere: only check_accuracy is run on it (the other checks would see the inconsistency).
template <class M>
class BandDefect {
public:
  BandDefect(const M& m, double defect) : m_(m), d_(defect) {}
  [[nodiscard]] std::string name() const { return m_.name() + "-band-defect"; }
  [[nodiscard]] ClaimedErrors claimed() const { return m_.claimed(); }
  [[nodiscard]] Domain domain() const { return m_.domain(); }
  [[nodiscard]] EosPoint evaluate(double rho, double e) const {
    EosPoint o = m_.evaluate(rho, e);
    for (const auto& b : m_.domain().bands)
      if (o.T >= b[0] && o.T <= b[1]) o.c2 *= 1.0 + d_;
    return o;
  }

private:
  M m_;
  double d_;
};

STDG_TEST(band_states_are_kept_out_of_the_bulk_rows) {
  // ADR 0035 §2: inside a band the deviation is the inter-equation mismatch and the T3 §7 rows are
  // not claimed. A 5 % c^2 deviation confined to the band (below the 9.4 % of the band statement)
  // must leave accuracy.c2 green and pass accuracy.band; 20 % must fail accuracy.band only.
  const ChebPatch good = make_patch(14);
  const auto smp = make_samples(good.domain(), 400, 100, 100, 0, 200);
  for (double d : {0.05, 0.20}) {
    const BandDefect<ChebPatch> b(good, d);
    Report r;
    check_accuracy(b, smp, r);
    print_report(r);
    STDG_CHECK(r.passed("accuracy.c2"));
    STDG_CHECK(r.find("accuracy.band") != nullptr);
    STDG_CHECK(r.passed("accuracy.band") == (d < 0.094));
  }
}

STDG_TEST(negative_control_concavity_defect_is_certified_nonconcave) {
  const ChebPatch good = make_patch(14);
  const ClaimedErrors claims = good.claimed();
  const ChebPatch bad = make_patch(14, &claims, 0.0, 2.0);
  const CertCfg cfg = fixture_cert(bad.spec());
  Report r = run_suite(bad, small_options(), {}, &cfg, false);
  print_report(r);
  STDG_CHECK(!r.passed("stability.nonconcave_area"));
  STDG_CHECK(r.find("stability.nonconcave_area")->measured > 0.0);
  // a smaller defect (f = 0.5: -s_ee reduced by half at its minimum) must stay certified concave
  const ChebPatch mild = make_patch(14, &claims, 0.0, 0.5);
  Report r2 = run_suite(mild, small_options(), {}, &cfg, false);
  STDG_CHECK(r2.passed("stability.nonconcave_area"));
}

STDG_TEST(negative_control_glued_patches_jump) {
  const PatchSpec base = fixture_spec(14);
  const double am = 0.5 * (base.a0 + base.a1);
  auto half = [&](bool left, std::size_t N, double s_off) {
    PatchSpec sp = base;
    (left ? sp.a1 : sp.a0) = am;
    sp.N = N;
    sp.s_offset = s_off;
    ChebPatch p(sp, ClaimedErrors{}, fixture_domain());
    return p;
  };
  // clean glue: both halves degree 14, claims measured on the glued model
  {
    ChebPatch l = half(true, 14, 0.0), r = half(false, 14, 0.0);
    Glued<ChebPatch> g0(l, r, am);
    // claims of a glued model: measure on the glued evaluate
    ClaimedErrors c = l.claimed();
    const auto indep = make_samples(g0.domain(), 400, 100, 100, 1000000);
    Report scratch;
    check_accuracy(g0, indep, scratch);
    c.s_abs = scratch.find("accuracy.s")->measured;
    c.T_abs = scratch.find("accuracy.T")->measured;
    c.p_rel_rhoc2 = scratch.find("accuracy.p")->measured;
    c.c2_rel = scratch.find("accuracy.c2")->measured;
    c.cv_rel = scratch.find("accuracy.cv")->measured;
    c.third_rel = scratch.find("accuracy.third")->measured;
    // a header must hold up to the patch edges, where the error of a Chebyshev fit is largest:
    // include the errors at the interface points (both sides) against IF97
    {
      const If97Reference ref("liquid");
      for (const auto& ip : g0.interfaces())
        for (double sg : {-1.0, 1.0}) {
          const double rho = ip.rho * std::exp(sg * 1e-3);
          const EosPoint o = g0.evaluate(rho, ip.e), tr = ref.evaluate(rho, ip.e);
          const Scales sc = scales_of(tr);
          c.s_abs = std::max(c.s_abs, std::abs(o.s - tr.s));
          c.T_abs = std::max(c.T_abs, std::abs(o.T - tr.T));
          c.p_rel_rhoc2 = std::max(c.p_rel_rhoc2, std::abs(o.p - tr.p) / (tr.rho * tr.c2));
          c.c2_rel = std::max(c.c2_rel, std::abs(o.c2 - tr.c2) / tr.c2);
          c.cv_rel = std::max(c.cv_rel, std::abs(1.0 / o.T_e - 1.0 / tr.T_e) * tr.T_e);
          c.third_rel = std::max(c.third_rel, jet_diff_norm(o.sj, tr.sj, 3, sc) / jet_norm(tr.sj, 3, sc));
        }
    }
    c.s_abs *= 1.5;
    c.T_abs *= 1.5;
    c.p_rel_rhoc2 *= 1.5;
    c.c2_rel *= 1.5;
    c.cv_rel *= 1.5;
    c.third_rel *= 1.5;
    l.set_claimed(c);
    Glued<ChebPatch> g(l, r, am);
    Report rep;
    check_interfaces(g, rep);
    print_report(rep);
    for (const auto& k : rep.checks) STDG_CHECK(k.pass);
    // defect 1: right half has an offset in s (value jump)
    Glued<ChebPatch> gj(l, half(false, 14, 1e-4), am);
    Report rj;
    check_interfaces(gj, rj);
    STDG_CHECK(!rj.passed("smoothness.jump_s"));
    // defect 2: right half is much coarser (derivative jumps grow with the order)
    Glued<ChebPatch> gc(l, half(false, 4, 0.0), am);
    Report rc;
    check_interfaces(gc, rc);
    print_report(rc);
    STDG_CHECK(!rc.passed("smoothness.jump_c2"));
    STDG_CHECK(!rc.passed("smoothness.jump_third"));
  }
}

STDG_TEST(negative_control_status_liar_is_caught) {
  const ChebPatch good = make_patch(14);
  StatusLiar<ChebPatch> liar(good);
  Report r = run_suite(liar, small_options());
  print_report(r);
  STDG_CHECK(!r.passed("status.invalid_inputs") || !r.passed("status.physical_or_invalid") ||
             !r.passed("status.finite_or_invalid"));
  // the honest model passes the same checks
  Report ok = run_suite(good, small_options());
  STDG_CHECK(ok.passed("status.invalid_inputs"));
  STDG_CHECK(ok.passed("status.finite_or_invalid"));
  STDG_CHECK(ok.passed("status.physical_or_invalid"));
  STDG_CHECK(ok.passed("status.no_flicker"));
  STDG_CHECK(ok.passed("smoothness.extension_edge"));
}

STDG_TEST(blend_lateral_edges_c3_septic_passes_quintic_fails) {
  // two overlapping patches that disagree by 0.04 J/(kg K) (the size of the IF97 region 1/3 mismatch,
  // release Table 43: 0.042), blended in ln rho: the weight decides the smoothness at the blend edges
  const PatchSpec base = fixture_spec(14);
  const double L = base.a1 - base.a0;
  const double a_lo = base.a0 + 0.35 * L, a_hi = base.a0 + 0.65 * L;
  auto half = [&](bool left, double s_off) {
    PatchSpec sp = base;
    if (left) sp.a1 = base.a0 + 0.7 * L;
    else sp.a0 = base.a0 + 0.3 * L;
    sp.s_offset = s_off;
    return ChebPatch(sp, ClaimedErrors{}, fixture_domain());
  };
  ChebPatch l = half(true, 0.0), r = half(false, 0.04);
  l.set_claimed(measure_claims(make_patch(14)));
  for (int order : {7, 5}) {
    {
      // the header describes the patches themselves: measure with the mismatch offset removed
      const Blended b0(l, half(false, 0.0), a_lo, a_hi, order);
      l.set_claimed(claims_with_interface_errors(b0, l.claimed()));
    }
    Blended b(l, r, a_lo, a_hi, order);
    Report rep;
    check_interfaces(b, rep);
    print_report(rep);
    if (order == 7) {
      for (const auto& k : rep.checks) STDG_CHECK(k.pass);  // C^3: value ... third derivative continuous
    } else {
      STDG_CHECK(rep.passed("smoothness.blend_lateral.jump_s"));
      STDG_CHECK(rep.passed("smoothness.blend_lateral.jump_c2"));   // C^2 weight: orders <= 2 continuous
      STDG_CHECK(!rep.passed("smoothness.blend_lateral.jump_third"));  // third derivative jumps by 60 dpsi / L^3
    }
  }
}

STDG_TEST(inverse_e_rho_p_nonmonotone_cold_end) {
  // liquid water near 4 degC: p(e) at fixed rho has a minimum (Gamma <= 0 on the cold side)
  Domain d;
  d.phase = "liquid";
  d.T_lo = 273.16;
  d.T_hi = 285.0;
  d.p_hi = 25.0e6;
  const auto smp = make_samples(d, 600, 150, 150);
  PatchSpec sp;
  double a0 = 1e300, a1 = -1e300, e0 = 1e300, e1 = -1e300;
  for (const auto& s : smp) {
    a0 = std::min(a0, std::log(s.truth.pt.rho));
    a1 = std::max(a1, std::log(s.truth.pt.rho));
    e0 = std::min(e0, s.truth.pt.e);
    e1 = std::max(e1, s.truth.pt.e);
  }
  sp.a0 = a0 - 0.1 * (a1 - a0);
  sp.a1 = a1 + 0.1 * (a1 - a0);
  sp.e0 = e0 - 0.1 * (e1 - e0);
  sp.e1 = e1 + 0.1 * (e1 - e0);
  sp.N = 16;
  ChebPatch good(sp, ClaimedErrors{}, d);
  ClaimedErrors c;
  c.consistency_rel = 1e-12;
  good.set_claimed(c);
  Report r;
  check_inverse(good, smp, r);
  print_report(r);
  for (const auto& k : r.checks) STDG_CHECK(k.pass);
  STDG_CHECK(std::stoi(r.notes.back().second) > 3);  // the cold window really has Gamma <= 0 densities
  // defect: always the lowest root, guess ignored (violates the basin rule)
  ChebPatch bad = good;
  bad.lowest_only = true;
  Report rb;
  check_inverse(bad, smp, rb);
  STDG_CHECK(!rb.passed("inverse.basin_rule"));
  STDG_CHECK(rb.passed("inverse.multi_root_returns_a_root"));
}

int main() { return stdg::test::run_all(); }
