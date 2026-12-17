#pragma once
// A-posteriori troubled-cell loop of the system slab: PAD detection (exact admissibility,
// PLAN.md D19, D25) and the subcell finite-volume fallback of SystemSlab, for every SystemLaw
// that declares its linear admissibility functionals. Owner: WP-L3 (issue #91), built on the
// scalar loop of L1-D (PR #75, docs/theory/L1D-robustness.md sections 4 and 6).
//
// Detection (D25 decision 1: PAD only; D16: everything else is reported):
//   * DG element of a candidate: troubled iff a coefficient is not finite, the certificate of
//     one of the law's linear admissibility functionals l_i(q) = w_i . q + c_i > 0 is refuted
//     or undecided on the whole space-time element (stdg::cheb::RangeCertifier; for BN the
//     volume fractions alpha_k, including alpha_0 = 1 - sum alpha_l, and the partial masses
//     A alpha_k rho_k), or the law's status is `invalid` at a node of its padded volume grid
//     (the pointwise check of D19 for the energy side of a table phase, ADR 0019 §3; it
//     cannot hold at a converged candidate, whose residual evaluated every such node, but it
//     can on the last iterate of a failed solve).
//   * FV element: every subcell value must be finite with a status other than `invalid`;
//     otherwise the candidate is inadmissible (flags cannot repair it unless a DG element of
//     the same candidate is troubled).
//   The energy certificate of D19 for EOS with an affine phi (ideal, stiffened gas) is not
//   used: the energy side is checked pointwise at every node the residual evaluates.
//   No maximum-principle or oscillation indicator (D25; for systems the DMP on conserved
//   variables is not a valid principle, L1-D note section 4.3).
//
// Loop (note section 6; D24 recovery): solve with frozen flags; on convergence detect;
// flag the troubled DG elements and re-solve; an inadmissible FV candidate or a failure with
// every element FV gets one PTC-only re-solve, then the opt-in subdivision of the slab;
// otherwise the march stops. An inadmissible candidate is never accepted. Flags are sticky:
// a flagged element is released when its slab-end polynomial passes the DG test (certified
// functionals and valid status at the padded xi-nodes the next residual evaluates first).
//
// Solve level (D29): `roundoff` repeats every accepted solve from its iterate, with the D17
// scaling recomputed there, until KINSOL returns at the initial guess (KIN_INITIAL_GUESS_OK);
// `max_roundoff_repeats` is a path parameter (listed and reported, never asserted).

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stdg/cheb/bounds.hpp"
#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/dg/system_law.hpp"
#include "stdg/dg/system_slab.hpp"
#include "stdg/solver/kinsol_solver.hpp"

namespace stdg::dg {

/// A SystemLaw with linear admissibility functionals: L::n_positive functionals
/// l_i(q) = w . q + c (positive_functional(i) returns {w, c}); the hard conditions of D19 that
/// are linear in q (BN: alpha_k > 0, A alpha_k rho_k > 0; Euler: A rho > 0).
template <class L>
concept PositiveFunctionalLaw = SystemLaw<L> && requires(std::size_t i) {
  { L::n_positive } -> std::convertible_to<std::size_t>;
  { L::positive_functional(i) } -> std::same_as<std::pair<svec<L::m>, real>>;
};

struct SystemSubcellOptions {
  SlabSystem::Preconditioner preconditioner = SlabSystem::Preconditioner::line;
  /// KINSOL defaults (PLAN.md D16) with the PTC fallback of D24.
  solver::KinsolOptions kinsol = [] {
    solver::KinsolOptions o;
    o.ptc.mode = solver::PtcMode::fallback;
    return o;
  }();
  bool sticky = true;      ///< keep flags into the next slab until released (note section 4.4)
  bool ptc_retry = true;   ///< D24: one PTC-only re-solve of a candidate flags cannot repair
  bool halve_dt = false;   ///< D24 opt-in subdivision (path parameter)
  int max_subdivisions = 5;
  /// D29 solve level: false = one solve (default), true = `roundoff` (repeat to
  /// KIN_INITIAL_GUESS_OK). max_roundoff_repeats is a path parameter.
  bool roundoff = false;
  int max_roundoff_repeats = 20;
};

struct SystemSubcellStats {
  index_t slabs = 0;
  long solves = 0, newton = 0, krylov = 0, failed_solves = 0, max_solves_per_slab = 0;
  long troubled_element_slabs = 0;  ///< sum over accepted slabs of the number of FV elements
  index_t refuted = 0;              ///< DG elements flagged: a functional refuted
  index_t undecided = 0;            ///< DG elements flagged: certificate undecided (cost cap)
  index_t nonfinite = 0;            ///< elements with a non-finite unknown
  index_t node_invalid = 0;         ///< DG elements flagged: status invalid at a grid node
  index_t fv_inadmissible = 0;      ///< FV elements with an inadmissible subcell value
  index_t released = 0;
  long inadmissible_candidates = 0, ptc_retries = 0, subdivisions = 0;
  long roundoff_repeats = 0;        ///< extra solves of the roundoff level
  long roundoff_unreached = 0;      ///< slabs where max_roundoff_repeats was exhausted
  long extended_states = 0;         ///< reported (D19): evaluated states with status extended
  bool converged = true;
  std::string first_failure;
  real max_fnorm = 0;               ///< max ||R||_inf of the accepted slabs
};

/// Outcome of the a-posteriori test of one candidate.
struct SystemDetection {
  std::vector<char> troubled;
  index_t refuted = 0, undecided = 0, nonfinite = 0, node_invalid = 0, fv_inadmissible = 0;
  [[nodiscard]] bool any() const noexcept {
    return std::any_of(troubled.begin(), troubled.end(), [](char c) { return c != 0; });
  }
  [[nodiscard]] bool inadmissible() const noexcept { return fv_inadmissible > 0; }
};

/// PAD detection and release for a SystemSlab (see the file comment).
template <PositiveFunctionalLaw Law, std::size_t N, std::size_t Mx = 2 * N + 1, std::size_t Mt = 2 * N + 1>
class SystemPad {
public:
  using Slab = SystemSlab<Law, N, Mx, Mt>;
  static constexpr std::size_t m = Law::m, n1 = N + 1, nc = n1 * n1, nb = m * nc;

  SystemPad() : cert2_(n1, n1), cert1_(n1, 1) {}

  /// Certificate of functional i on a series of nc (2D) or n1 (1D) coefficients per component.
  [[nodiscard]] cheb::Certificate certify(std::span<const real> Ue, std::size_t len, std::size_t i) {
    const auto [w, c0] = Law::positive_functional(i);
    std::vector<real> s(len, 0.0);
    for (std::size_t c = 0; c < m; ++c)
      if (w[c] != 0)
        for (std::size_t k = 0; k < len; ++k) s[k] += w[c] * Ue[c * len + k];
    s[0] += c0;
    return (len == nc ? cert2_ : cert1_).certify_above(s, 0.0);
  }

  [[nodiscard]] SystemDetection detect(const Slab& slab, std::span<const real> U) {
    const auto K = static_cast<std::size_t>(slab.elements());
    SystemDetection d;
    d.troubled.assign(K, 0);
    std::vector<char> bad_node(K, 0);
    const auto flags = slab.flags();
    // pointwise status at the padded grid nodes of DG elements (finite elements only)
    std::vector<char> finite(K, 1);
    for (std::size_t e = 0; e < K; ++e) {
      const auto Ue = U.subspan(e * nb, nb);
      finite[e] = std::all_of(Ue.begin(), Ue.end(), [](real x) { return std::isfinite(x); }) ? 1 : 0;
    }
    if (std::all_of(finite.begin(), finite.end(), [](char c) { return c != 0; }))
      slab.for_each_state(U, [&](const auto& q, const auto& a, index_t e, bool subcell) {
        if (!subcell && slab.law().status(q, a) == eos_status::invalid) bad_node[static_cast<std::size_t>(e)] = 1;
      });
    for (std::size_t e = 0; e < K; ++e) {
      const auto Ue = U.subspan(e * nb, nb);
      if (finite[e] == 0) ++d.nonfinite;
      if (flags[e] != 0) {
        bool ok = finite[e] != 0;
        if (ok) {
          const auto W = slab.subcell_values(U, static_cast<index_t>(e));
          const auto& ab = slab.subcell_fields(static_cast<index_t>(e));
          for (std::size_t k = 0; k < nc && ok; ++k)
            ok = slab.law().status(W[k], ab[k % n1]) != eos_status::invalid;
        }
        if (!ok) ++d.fv_inadmissible;
        continue;
      }
      if (finite[e] == 0) {
        d.troubled[e] = 1;
        continue;
      }
      bool refuted = false, undecided = false;
      for (std::size_t i = 0; i < Law::n_positive; ++i) {
        const auto c = certify(Ue, nc, i);
        refuted = refuted || c == cheb::Certificate::refuted;
        undecided = undecided || c == cheb::Certificate::undecided;
      }
      if (refuted) {
        d.troubled[e] = 1;
        ++d.refuted;
      } else if (undecided) {
        d.troubled[e] = 1;
        ++d.undecided;
      } else if (bad_node[e] != 0) {
        d.troubled[e] = 1;
        ++d.node_invalid;
      }
    }
    return d;
  }

  /// DG test of a slab-start trace polynomial: functionals certified on the element and a
  /// valid status at the padded xi-nodes (where the next residual evaluates it first).
  [[nodiscard]] bool trace_admissible(const Slab& slab, index_t e) {
    const auto tr = slab.trace(e);
    if (!std::all_of(tr.begin(), tr.end(), [](real x) { return std::isfinite(x); })) return false;
    for (std::size_t i = 0; i < Law::n_positive; ++i)
      if (certify(tr, n1, i) != cheb::Certificate::certified) return false;
    for (const real x : cheb::cgl_nodes<Mx>())
      if (slab.law().status(slab.value(e, x), slab.fields_at(e, x)) == eos_status::invalid) return false;
    return true;
  }

  /// Number of elements with inadmissible slab-start data (DG-encoded: trace_admissible;
  /// FV-encoded: every start subcell value valid).
  [[nodiscard]] index_t inadmissible_start(const Slab& slab) {
    index_t bad = 0;
    for (index_t e = 0; e < slab.elements(); ++e) {
      if (slab.start_encoding()[static_cast<std::size_t>(e)] != 0) {
        const auto w = slab.start_subcells(e);
        const auto& ab = slab.subcell_fields(e);
        for (std::size_t a = 0; a < n1; ++a)
          if (slab.law().status(w[a], ab[a]) == eos_status::invalid) {
            ++bad;
            break;
          }
      } else if (!trace_admissible(slab, e)) {
        ++bad;
      }
    }
    return bad;
  }

  /// ceil(dt lambda_max / min ds) in [1, K]: elements spanned by the domain of dependence,
  /// lambda_max = max of law.max_speed over the slab-start data (CGL nodes of DG-encoded,
  /// start subcells of FV-encoded elements). For BN with n >= 3 and Dalton forces max_speed
  /// is not an upper bound (D27); the radius only widens the flags after a failed solve.
  [[nodiscard]] index_t radius(const Slab& slab) const {
    real lmax = 0, dsmin = std::numeric_limits<real>::infinity();
    for (index_t e = 0; e < slab.elements(); ++e) {
      dsmin = std::min(dsmin, slab.ds(e));
      if (slab.start_encoding()[static_cast<std::size_t>(e)] != 0) {
        const auto w = slab.start_subcells(e);
        for (std::size_t a = 0; a < n1; ++a) lmax = std::max(lmax, slab.law().max_speed(w[a], slab.subcell_fields(e)[a]));
      } else {
        for (const real x : cheb::cgl_nodes<N>()) lmax = std::max(lmax, slab.law().max_speed(slab.value(e, x), slab.fields_at(e, x)));
      }
    }
    const real r = slab.dt() * lmax / dsmin;
    if (!std::isfinite(r)) return slab.elements();
    return std::clamp<index_t>(static_cast<index_t>(std::ceil(r)), 1, slab.elements());
  }

private:
  cheb::RangeCertifier cert2_, cert1_;
};

namespace detail {

template <PositiveFunctionalLaw Law, std::size_t N, std::size_t Mx, std::size_t Mt>
bool system_slab_attempt(solver::KinsolSolver& kin, SlabSystem& sys, SystemSlab<Law, N, Mx, Mt>& slab,
                         SystemPad<Law, N, Mx, Mt>& pad, const SystemSubcellOptions& mo,
                         std::vector<char>& flags, std::vector<real>& U, std::vector<real>& R,
                         SystemSubcellStats& st, std::string& why) {
  const std::size_t K = flags.size();
  long solves = 0;
  bool ptc_only = false, retried = false, last_used_ptc = false;
  auto finite = [](std::span<const real> v) {
    return std::all_of(v.begin(), v.end(), [](real x) { return std::isfinite(x); });
  };
  auto all_fv = [&] { return std::all_of(flags.begin(), flags.end(), [](char c) { return c != 0; }); };
  auto retry = [&](const std::string& reason) {
    const bool ptc_from_guess = last_used_ptc && mo.kinsol.ptc.restart_from_initial_guess;
    if (mo.ptc_retry && !retried && !ptc_from_guess) {
      retried = true;
      ptc_only = true;
      ++st.ptc_retries;
      return true;
    }
    why = reason;
    return false;
  };
  for (;;) {
    slab.set_flags(flags);
    slab.initial_guess(U);
    if (ptc_only) {
      solver::PtcOptions p = mo.kinsol.ptc;
      p.mode = solver::PtcMode::only;
      kin.set_ptc(p);
    }
    solver::SolveResult r = kin.solve(U);
    if (ptc_only) {
      kin.set_ptc(mo.kinsol.ptc);
      ptc_only = false;
    }
    last_used_ptc = r.used_ptc;
    ++solves;
    ++st.solves;
    st.newton += r.stats.nonlinear_iterations;
    st.krylov += r.stats.linear_iterations;
    st.max_solves_per_slab = std::max(st.max_solves_per_slab, solves);
    std::vector<char> add(K, 0);
    if (!r.converged()) {
      ++st.failed_solves;
      if (all_fv()) {
        if (retry("not converged with every element FV: " + r.message)) continue;
        return false;
      }
      if (finite(U)) {
        const auto d = pad.detect(slab, U);
        add = d.troubled;
        for (index_t w = 0; w < pad.radius(slab); ++w) {
          const std::vector<char> old = add;
          for (std::size_t e = 0; e < K; ++e) {
            const bool right = slab.periodic() || e + 1 < K;
            const bool left = slab.periodic() || e > 0;
            if ((right && old[(e + 1) % K] != 0) || (left && old[(e + K - 1) % K] != 0)) add[e] = 1;
          }
        }
      }
    } else {
      const auto d = pad.detect(slab, U);
      st.refuted += d.refuted;
      st.undecided += d.undecided;
      st.nonfinite += d.nonfinite;
      st.node_invalid += d.node_invalid;
      st.fv_inadmissible += d.fv_inadmissible;
      if (!d.any() && d.inadmissible()) {
        ++st.inadmissible_candidates;
        if (retry("inadmissible FV subcell values in " + std::to_string(d.fv_inadmissible) + " element(s)")) continue;
        return false;
      }
      if (!d.any()) {
        if (mo.roundoff) {  // D29: repeat from the returned iterate to KIN_INITIAL_GUESS_OK
          int rep = 0;
          while (r.stats.initial_guess_returns == 0 && rep < mo.max_roundoff_repeats) {
            const std::vector<real> keep = U;
            r = kin.solve(U);
            ++rep;
            ++st.roundoff_repeats;
            st.newton += r.stats.nonlinear_iterations;
            st.krylov += r.stats.linear_iterations;
            if (!r.converged() || pad.detect(slab, U).any()) {  // keep the accepted candidate
              U = keep;
              break;
            }
          }
          if (r.stats.initial_guess_returns == 0) ++st.roundoff_unreached;
        }
        sys.residual(U, R);
        real fn = 0;
        for (const real v : R) fn = std::max(fn, std::abs(v));
        st.max_fnorm = std::max(st.max_fnorm, fn);
        return true;
      }
      add = d.troubled;
    }
    bool grew = false;
    for (std::size_t e = 0; e < K; ++e)
      if (add[e] != 0 && flags[e] == 0) {
        flags[e] = 1;
        grew = true;
      }
    if (!grew) {
      if (all_fv()) {
        if (retry("no element left to flag")) continue;
        return false;
      }
      std::fill(flags.begin(), flags.end(), char{1});  // last resort: all FV
    }
  }
}

template <PositiveFunctionalLaw Law, std::size_t N, std::size_t Mx, std::size_t Mt>
bool system_advance(solver::KinsolSolver& kin, SlabSystem& sys, SystemSlab<Law, N, Mx, Mt>& slab,
                    SystemPad<Law, N, Mx, Mt>& pad, const SystemSubcellOptions& mo, std::vector<char>& flags,
                    std::vector<real>& U, std::vector<real>& R, SystemSubcellStats& st, real h, int level,
                    const std::function<void(std::span<const real>)>& on_slab) {
  const std::size_t K = flags.size();
  slab.set_dt(h);
  if (!mo.sticky) std::fill(flags.begin(), flags.end(), char{0});
  const std::vector<char> start = flags;
  std::string why;
  if (!system_slab_attempt(kin, sys, slab, pad, mo, flags, U, R, st, why)) {
    flags = start;
    slab.set_flags(flags);
    if (mo.halve_dt && level < mo.max_subdivisions) {
      ++st.subdivisions;
      return system_advance(kin, sys, slab, pad, mo, flags, U, R, st, h / 2, level + 1, on_slab) &&
             system_advance(kin, sys, slab, pad, mo, flags, U, R, st, h / 2, level + 1, on_slab);
    }
    st.converged = false;
    st.first_failure = "slab at t = " + std::to_string(slab.time()) + ", dt = " + std::to_string(h) + ": " + why;
    return false;
  }
  ++st.slabs;
  for (const char c : flags) st.troubled_element_slabs += c != 0 ? 1 : 0;
  st.extended_states += slab.status_report(U).extended;
  if (on_slab) on_slab(U);
  slab.accept(U);
  if (mo.sticky) {
    for (std::size_t e = 0; e < K; ++e)
      if (flags[e] != 0 && pad.trace_admissible(slab, static_cast<index_t>(e))) {
        flags[e] = 0;
        ++st.released;
      }
  } else {
    std::fill(flags.begin(), flags.end(), char{0});
  }
  // released elements are DG data from now on; the others stay FV-encoded
  slab.mark_start_encoding(flags);
  slab.set_flags(flags);
  return true;
}

}  // namespace detail

/// March nsteps slabs of size dt with the a-posteriori PAD loop (file comment). `on_slab(U)`
/// is called with each accepted slab vector before accept(), with the flags it was solved
/// with still set (slab.flags()). Inadmissible slab-start data stop the march before the
/// first solve (input error).
template <PositiveFunctionalLaw Law, std::size_t N, std::size_t Mx, std::size_t Mt>
SystemSubcellStats march_system_subcell(solver::Context& ctx, SystemSlab<Law, N, Mx, Mt>& slab, index_t nsteps,
                                        real dt, const SystemSubcellOptions& mo = {},
                                        const std::function<void(std::span<const real>)>& on_slab = {}) {
  expects(dt > 0, "march_system_subcell: dt > 0");
  SystemSubcellStats st;
  SystemPad<Law, N, Mx, Mt> pad;
  if (const index_t bad = pad.inadmissible_start(slab); bad > 0) {
    st.converged = false;
    st.first_failure = "inadmissible slab-start data in " + std::to_string(bad) + " element(s)";
    return st;
  }
  slab.set_dt(dt);
  SlabSystem sys;
  sys.add(slab);
  solver::KinsolSolver kin(ctx, sys.problem({mo.preconditioner, true}), mo.kinsol);
  const auto n = static_cast<std::size_t>(sys.size());
  std::vector<real> U(n), R(n);
  std::vector<char> flags(slab.flags().begin(), slab.flags().end());
  for (index_t s = 0; s < nsteps; ++s)
    if (!detail::system_advance(kin, sys, slab, pad, mo, flags, U, R, st, dt, 0, on_slab)) break;
  slab.set_dt(dt);
  return st;
}

}  // namespace stdg::dg
