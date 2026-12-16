#pragma once
// Check of the inverse e(rho,p) (L1-A EOS concept) where p(e) at fixed rho is not monotone.
//
// Near 4 degC at low pressure the Gruneisen parameter Gamma = p_e / rho is <= 0 (liquid water below
// its density maximum expands on heating -> p decreases with T at fixed rho, p_e < 0 there): at fixed
// rho the function p(e) has an interior minimum, so a pressure just above it has TWO roots in e (a
// cold branch with Gamma <= 0 and a warm branch with Gamma > 0) and a pressure below it has none.
// Requirements checked here (all derived from the structure of p(e), no tolerance is chosen per test):
//   R1  every returned root is a root: |p(rho,e*) - p| <= max(64 eps, consistency_rel) (|p| + |p_e e*|)
//   R2  with a guess inside the monotone interval (basin) of a root, that root is returned
//   R3  with several roots, the answer without a guess is deterministic and one of the roots; which
//       one is reported (cold / warm branch) so that the solver's continuation policy can rely on it
//   R4  just beyond the extremum (no root) the inverse returns status invalid, never a garbage root
//   R5  for ordinary states (unique root in the scanned window) the inverse returns the truth e
// Roots are found independently by a dense scan of the surrogate's own p(rho,e) over the cold end of
// the domain and bisection on the sign changes (the extremum by golden-section on p).

#include <algorithm>
#include <cmath>
#include <vector>

#include "checks.hpp"

namespace stdg::eos::verify {

struct Roots {
  std::vector<double> e;       ///< roots in increasing e
  std::vector<double> crit_e;  ///< interior extrema of p(e) (p_e = 0), increasing e
  std::vector<double> crit_p;
};

/// Scan p(rho,e) - p_target on [e0,e1] with n intervals; bisection on sign changes of p - p_target and
/// of p_e (critical points) using the surrogate's own values.
template <EosSurrogate S>
[[nodiscard]] Roots scan_roots(const S& sur, double rho, double p_target, double e0, double e1, int n) {
  Roots r;
  double ep = e0, fp = 0.0, gp = 0.0;
  bool have = false;
  auto F = [&](double e, double& f, double& g) {
    const EosPoint o = sur.evaluate(rho, e);
    if (o.status != Status::in_table) return false;
    f = o.p - p_target;
    g = o.p_e;
    return true;
  };
  for (int i = 0; i <= n; ++i) {
    const double e = e0 + (e1 - e0) * i / n;
    double f, g;
    if (!F(e, f, g)) {
      have = false;
      continue;
    }
    if (have) {
      if ((fp < 0) != (f < 0) || f == 0.0) {
        double a = ep, b = e, fa = fp;
        for (int it = 0; it < 80; ++it) {
          const double m = 0.5 * (a + b);
          double fm, gm;
          if (!F(m, fm, gm)) break;
          if ((fa < 0) == (fm < 0)) { a = m; fa = fm; } else b = m;
        }
        r.e.push_back(0.5 * (a + b));
      }
      if ((gp < 0) != (g < 0)) {
        double a = ep, b = e, ga = gp;
        for (int it = 0; it < 80; ++it) {
          const double m = 0.5 * (a + b);
          double fm, gm;
          if (!F(m, fm, gm)) break;
          if ((ga < 0) == (gm < 0)) { a = m; ga = gm; } else b = m;
        }
        const double ec = 0.5 * (a + b);
        double fc, gc;
        if (F(ec, fc, gc)) {
          r.crit_e.push_back(ec);
          r.crit_p.push_back(fc + p_target);
        }
      }
    }
    ep = e;
    fp = f;
    gp = g;
    have = true;
  }
  return r;
}

template <EosSurrogate S>
void check_inverse(const S& sur, const std::vector<Sample>& samples, Report& rep) {
  if constexpr (HasInverse<S>) {
    const ClaimedErrors cl = sur.claimed();
    const Domain dom = sur.domain();
    const double ctol = std::max(64.0 * eps, cl.consistency_rel);
    auto residual_ok = [&](double rho, double p, double e) {
      const EosPoint o = sur.evaluate(rho, e);
      if (o.status != Status::in_table) return false;
      return std::abs(o.p - p) <= ctol * (std::abs(p) + std::abs(o.p_e * e));
    };
    // R5: ordinary states
    int n5 = 0, bad5 = 0, bad_resid = 0;
    for (std::size_t k = 0; k < samples.size(); k += std::max<std::size_t>(1, samples.size() / 150)) {
      const EosPoint& t = samples[k].truth.pt;
      if constexpr (requires { sur.routing_ambiguous(t.T, t); }) {
        // states of the equation-routing layer are solved by the neighbouring equation (see check_accuracy)
        if (sur.routing_ambiguous(t.T, sur.evaluate(t.rho, t.e))) continue;
      }
      if constexpr (requires { sur.routing_ambiguous_rho_p(t.T, t.rho, t.p); }) {
        if (sur.routing_ambiguous_rho_p(t.T, t.rho, t.p)) continue;
      }
      const InverseResult g = sur.inverse_e(t.rho, t.p, t.e + 0.02 * std::abs(t.e));
      ++n5;
      if (g.status != Status::in_table || !residual_ok(t.rho, t.p, g.e)) {
        ++bad_resid;
        continue;
      }
      // unique-root test: the returned root must be the truth state unless another root exists
      const Scales sc = scales_of(t);
      if (std::abs(g.e - t.e) > 1e-6 * sc.E0) {
        const Roots r = scan_roots(sur, t.rho, t.p, t.e - 0.2 * sc.E0, t.e + 0.2 * sc.E0, 400);
        bool other = false;
        for (double er : r.e) other = other || std::abs(er - g.e) < 1e-6 * sc.E0;
        if (!other || r.e.size() < 2) ++bad5;
      }
    }
    rep.add("inverse.residual", "inverse", "returned e* satisfies p(rho,e*) = p within max(64 eps, consistency_rel)(|p| + |p_e e*|) at ordinary states; violations, limit 0",
            bad_resid, 0.0, std::to_string(n5) + " states, guess 2 % off");
    rep.add("inverse.unique_root_identity", "inverse", "at states with a single root in +-0.2 E0 the inverse returns the truth e (within 1e-6 E0); violations, limit 0",
            bad5, 0.0);

    // multi-root map at the cold end of the domain: rho grid, scan e from e(T_lo) to e(T_lo + 40 K)
    int n_multi = 0, bad_basin = 0, bad_root = 0, bad_none = 0, nonmono_rho = 0, nondet = 0;
    int cold_returned = 0, warm_returned = 0;
    Table tb;
    tb.name = "gruneisen_nonmonotone";
    tb.columns = {"rho", "e_crit", "p_crit", "n_roots_above", "returned_branch_noguess"};
    const auto cold = [&](double rho, double T) {
      auto st = if97ns::evaluate_rhoT(if97ns::Equation::region1, rho, T);
      return st ? st->props.u : std::numeric_limits<double>::quiet_NaN();
    };
    if (dom.phase == "liquid") {
      for (double rho = 998.5; rho <= 1000.01; rho += 0.1) {
        const double e0 = cold(rho, dom.T_lo), e1 = cold(rho, std::min(dom.T_lo + 40.0, dom.T_hi));
        if (!std::isfinite(e0) || !std::isfinite(e1)) continue;
        const Roots base = scan_roots(sur, rho, 1.0e5, e0, e1, 800);
        if (base.crit_e.empty()) continue;
        ++nonmono_rho;
        const double pc = base.crit_p.front(), ec = base.crit_e.front();
        const double span = std::max(std::abs(1.0e5 - pc), 1.0e3);
        // pressures: two roots above the minimum (p_crit < p), none below
        for (double dp : {0.05, 0.5, 2.0}) {
          const double p = pc + dp * std::min(span, 5.0e4) + 1.0e3;
          const Roots r = scan_roots(sur, rho, p, e0, e1, 800);
          if (r.e.size() < 2) continue;
          ++n_multi;
          const InverseResult none = sur.inverse_e(rho, p, std::numeric_limits<double>::quiet_NaN());
          const InverseResult none2 = sur.inverse_e(rho, p, std::numeric_limits<double>::quiet_NaN());
          bool is_root = false;
          int branch = -1;
          for (std::size_t i = 0; i < r.e.size(); ++i)
            if (none.status == Status::in_table && std::abs(none.e - r.e[i]) < 1e-9 * std::abs(e1 - e0)) {
              is_root = true;
              branch = i == 0 ? 0 : 1;
            }
          if (!is_root || !residual_ok(rho, p, none.e)) ++bad_root;
          if (none.status != none2.status || none.e != none2.e) ++nondet;
          (branch == 0 ? cold_returned : warm_returned) += 1;
          tb.rows.push_back({rho, ec, pc, static_cast<double>(r.e.size()), static_cast<double>(branch)});
          // R2: guesses in each basin (between consecutive critical points / window ends)
          const double lo_basin_guess = 0.5 * (e0 + ec), hi_basin_guess = 0.5 * (ec + e1);
          const InverseResult gl = sur.inverse_e(rho, p, lo_basin_guess), gh = sur.inverse_e(rho, p, hi_basin_guess);
          if (!(gl.status == Status::in_table && std::abs(gl.e - r.e.front()) < 1e-9 * std::abs(e1 - e0))) ++bad_basin;
          if (!(gh.status == Status::in_table && std::abs(gh.e - r.e.back()) < 1e-9 * std::abs(e1 - e0))) ++bad_basin;
        }
        // R4: just below the minimum there is no root
        const double p_none = pc - std::max(1.0e3, 1e-3 * std::abs(pc));
        const Roots rn = scan_roots(sur, rho, p_none, e0, e1, 800);
        if (rn.e.empty()) {
          const InverseResult no = sur.inverse_e(rho, p_none, 0.5 * (e0 + e1));
          if (no.status == Status::in_table) ++bad_none;
        }
      }
    }
    rep.tables.push_back(tb);
    const std::string note = std::to_string(nonmono_rho) + " densities with Gamma <= 0 inside the cold window; " +
                             std::to_string(n_multi) + " two-root states; no-guess answer: " + std::to_string(cold_returned) +
                             " cold-branch (Gamma<=0) / " + std::to_string(warm_returned) + " warm-branch";
    rep.add("inverse.multi_root_returns_a_root", "inverse", "at (rho,p) with two roots in e the inverse (no guess) returns one of the independently found roots; violations, limit 0",
            bad_root, 0.0, note);
    rep.add("inverse.deterministic", "inverse", "two calls without guess at a two-root state give identical results; violations, limit 0", nondet, 0.0);
    rep.add("inverse.basin_rule", "inverse", "a guess inside the monotone interval of a root returns that root (cold / warm basin); violations, limit 0",
            bad_basin, 0.0, note);
    rep.add("inverse.no_root_is_invalid", "inverse", "p just below the minimum of p(e) (no root): status must not be in_table; violations, limit 0",
            bad_none, 0.0, note);
    rep.notes.emplace_back("inverse_nonmonotone_densities", std::to_string(nonmono_rho));
  }
}

}  // namespace stdg::eos::verify
