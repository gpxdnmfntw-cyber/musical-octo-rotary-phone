// Candidate (B) evaluator on the table file of the fitting pipeline (L2-A format v1,
// data/eos/if97_surrogate_B.txt): the conformance vectors of the file are reproduced, the
// evaluator agrees with the reference evaluator of the reader in every zone and extension,
// and the thermodynamic outputs at given (rho, e) agree with IF97 within the tolerances the
// file declares. WP L2-C (issue #54).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>

#include "stdg/eos/surrogate_b/from_table.hpp"
#include "surrogate_b_test_tables.hpp"
#include "test_util.hpp"

using namespace sbt;
namespace tb = stdg::eos::table;

namespace {

const tb::table& file() {
  static const tb::table t = tb::load(std::string(STDG_EOS_TABLE_DIR) + "/if97_surrogate_B.txt");
  return t;
}

sb::status to_status(tb::status s) {
  return s == tb::status::in_table ? sb::status::in_table
                                   : (s == tb::status::extended ? sb::status::extended : sb::status::invalid);
}

/// The ten partials of f in the order of the file: f, f_r, f_T, f_rr, f_rT, f_TT, f_rrr, ...
std::array<real, 10> partials(const sb::jet<real, 3>& f) {
  constexpr std::array<std::array<int, 2>, 10> o{
      {{0, 0}, {1, 0}, {0, 1}, {2, 0}, {1, 1}, {0, 2}, {3, 0}, {2, 1}, {1, 2}, {0, 3}}};
  std::array<real, 10> d{};
  for (std::size_t k = 0; k < 10; ++k) d[k] = f.d(o[k][0], o[k][1]);
  return d;
}

if97::Equation equation(int source) {
  return source == 1 ? if97::Equation::region1 : (source == 2 ? if97::Equation::region2 : if97::Equation::region3);
}

}  // namespace

STDG_TEST(conformance_vectors_reproduced) {
  // Criterion of the format (section 8, the one the reader applies to its own evaluator):
  // status equal, each partial within 1e-10 of the largest magnitude of that partial over
  // the vectors of the phase.
  for (const tb::phase& ph : file().phases) {
    const sb::converted_phase cp = sb::from_table(file(), ph);
    std::array<real, 10> scale{};
    for (const tb::check_vector& cv : ph.checks)
      if (cv.st != tb::status::invalid)
        for (std::size_t i = 0; i < 10; ++i) scale[i] = std::max(scale[i], std::abs(cv.jet[i]));
    real worst = 0;
    std::size_t n_in = 0, n_ext = 0, n_inv = 0;
    for (const tb::check_vector& cv : ph.checks) {
      sb::jet<real, 3> f;
      const sb::status st = sb::eval_table(cp.table, cv.rho, cv.z, f);
      STDG_CHECK(st == to_status(cv.st));
      if (st != to_status(cv.st)) std::printf("    status differs at rho %.17g T %.17g\n", cv.rho, cv.z);
      if (cv.st == tb::status::invalid) {
        ++n_inv;
        continue;
      }
      (cv.st == tb::status::in_table ? n_in : n_ext) += 1;
      if (st == sb::status::invalid) continue;
      const auto d = partials(f);
      for (std::size_t i = 0; i < 10; ++i) {
        const real dev = std::abs(d[i] - cv.jet[i]) / scale[i];
        worst = std::max(worst, dev);
        STDG_CHECK(dev <= 1e-10);
      }
    }
    std::printf("  %s: %zu in_table, %zu extended, %zu invalid vectors; largest scaled deviation %.2e\n",
                ph.name.c_str(), n_in, n_ext, n_inv, worst);
    STDG_CHECK(n_in > 0 && n_ext > 0 && n_inv > 0);
  }
}

STDG_TEST(agrees_with_reference_evaluator) {
  // Random points of every patch square enlarged by the declared extension lengths (and a
  // little beyond, for the invalid status): same status and same ten partials as
  // table::evaluate, scaled as in the format criterion.
  for (const tb::phase& ph : file().phases) {
    const sb::converted_phase cp = sb::from_table(file(), ph);
    uniform rnd(31337);
    std::array<real, 10> scale{};
    for (const tb::check_vector& cv : ph.checks)
      if (cv.st != tb::status::invalid)
        for (std::size_t i = 0; i < 10; ++i) scale[i] = std::max(scale[i], std::abs(cv.jet[i]));
    real worst = 0;
    std::array<std::size_t, 3> count{};
    for (const sb::patch& P : cp.table.patches) {
      for (int k = 0; k < 4000; ++k) {
        const real ex = 1 + 1.1 * P.dmax_x, eu = 1 + 1.1 * P.dmax_u;
        // Half of the points inside the square, half in the enlarged one.
        const real X = k % 2 == 0 ? rnd(-1, 1) : rnd(-ex, ex);
        const real u = k % 2 == 0 ? rnd(-1, 1) : rnd(-eu, eu);
        // Point of the square at the clamped u, then moved along the primary coordinate.
        real rho = 0, T = 0;
        physical(P, X, std::clamp(u, real(-1), real(1)), rho, T);
        if (std::abs(u) > 1) {
          const real dprim = P.hu * (u - std::clamp(u, real(-1), real(1)));
          if (P.shear == sb::shear_axis::in_density)
            T += dprim;
          else
            rho = P.dens == sb::density_coordinate::log_rho ? rho * std::exp(dprim) : rho + dprim;
        }
        if (!(rho > 0) || !(T > 0)) continue;
        const tb::potential_jet ref = tb::evaluate(file(), ph, rho, T);
        sb::jet<real, 3> f;
        const sb::status st = sb::eval_table(cp.table, rho, T, f);
        STDG_CHECK(st == to_status(ref.st));
        ++count[static_cast<std::size_t>(st)];
        if (st == sb::status::invalid || ref.st == tb::status::invalid) continue;
        const auto d = partials(f);
        for (std::size_t i = 0; i < 10; ++i) worst = std::max(worst, std::abs(d[i] - ref.d[i]) / scale[i]);
      }
    }
    std::printf("  %s: %zu in_table, %zu extended, %zu invalid; largest scaled deviation %.2e\n", ph.name.c_str(),
                count[0], count[1], count[2], worst);
    STDG_CHECK(worst <= 1e-10);
    STDG_CHECK(count[0] > 0 && count[1] > 0 && count[2] > 0);
  }
}

STDG_TEST(if97_consistency_within_file_tolerances) {
  // Pure-zone states of every patch (random interior, edges and corners of the reference
  // square), inner solve from (rho, e_IF97): deviations within the tolerances of the table
  // (T3 Sect. 7); the accuracy record of the producer is printed next to them.
  // The squares of the region-3 patches reach into the unstable region; there the claimed
  // domain is the one the file declares (meta domain_liquid / domain_vapour): 623.15 K to
  // 650 K, the density side of the phase, (dp/drho)_T > 0 of IF97.
  constexpr real rho_c = 322.0;
  for (const tb::phase& ph : file().phases) {
    const sb::converted_phase cp = sb::from_table(file(), ph);
    for (std::size_t i = 0; i < cp.table.patches.size(); ++i) {
      const sb::patch_record& r = cp.records[i];
      const bool liquid = ph.name == "liquid";
      const auto declared = [&](real rho, real T, const if97::State& ref) {
        if (r.source != 3) return true;
        const auto& f = ref.helmholtz.f;
        const real p_rho = 2 * rho * f(1, 0) + rho * rho * f(2, 0);
        return T >= 623.15 && T <= 650.0 && (liquid ? rho >= rho_c : rho <= rho_c) && p_rho > 0;
      };
      const errors m = measure(cp.table, i, equation(r.source), 2027 + i, 2000, declared);
      STDG_CHECK(m.states > 0);
      std::printf("  %-4s %4zu states: dT %.2e K (file %.2e), dp/(rho c2) %.2e (%.2e), dc2/c2 %.2e (%.2e), dcv/cv %.2e (%.2e)\n",
                  r.name.c_str(), m.states, m.T, r.measured.T_abs, m.p, r.measured.p_rel_rc2, m.c2, r.measured.c2_rel, m.cv,
                  r.measured.cv_rel);
      STDG_CHECK(m.within(cp.table.tol));
    }
  }
}

STDG_TEST(inner_solve_on_file_tables) {
  // At the in_table conformance states: e = f - T f_T from the stored potential, then the
  // stateless inner solve returns T to round-off (printed in spacings of T).
  for (const tb::phase& ph : file().phases) {
    const sb::converted_phase cp = sb::from_table(file(), ph);
    const sb::helmholtz_eos eos(cp.table);
    real worst = 0;
    real evals = 0;
    std::size_t n = 0;
    for (const tb::check_vector& cv : ph.checks) {
      if (cv.st != tb::status::in_table) continue;
      const sb::natural_state<real> ns = eos.natural(cv.rho, cv.z);
      if (ns.st == sb::status::invalid) continue;  // sign conditions (T3 D10.4)
      const sb::temperature_result tr = eos.temperature(cv.rho, ns.e);
      STDG_CHECK(tr.st != sb::status::invalid);
      const real ulp = std::nextafter(cv.z, 2 * cv.z) - cv.z;
      worst = std::max(worst, std::abs(tr.T - cv.z) / ulp);
      evals += static_cast<real>(tr.evaluations);
      ++n;
    }
    std::printf("  %s: %zu states, |T - T_ref| <= %.0f spacings, %.2f evaluations per solve\n", ph.name.c_str(), n,
                worst, evals / static_cast<real>(n));
    STDG_CHECK(n > 0);
    STDG_CHECK(worst <= std::sqrt(1 / std::numeric_limits<real>::epsilon()));
  }
}

int main() { return stdg::test::run_all(); }
