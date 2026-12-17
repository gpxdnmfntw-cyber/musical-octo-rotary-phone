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
//   No maximum-principle or oscillation trigger (D25 decision 1). The discrete maximum
//   principle is reported (ADR 0025 decision 1, ADR 0057 decision 3): per DMP field of the
//   law (BN: each volume fraction and each phase density; otherwise the conserved
//   components), on every element of an accepted candidate, against the range of the
//   slab-start data over the domain of dependence (count, undecided count, largest excess
//   relative to the data range; SystemPad::dmp). For systems it is an indicator and not a
//   principle the scheme satisfies (L1-D note section 9.2).
//
// Loop (note section 6; D24 recovery): solve with frozen flags; on convergence detect;
// flag the troubled DG elements and re-solve; an inadmissible FV candidate or a failure with
// every element FV gets one PTC-only re-solve, then the opt-in subdivision of the slab;
// otherwise the march stops. An inadmissible candidate is never accepted. Flags are sticky:
// a flagged element is released when its slab-end polynomial passes the DG test (certified
// functionals and valid status at the padded xi-nodes the next residual evaluates first).
//
// Solve level (D29, ADR 0029 §3): `roundoff` repeats every accepted solve from its iterate,
// with the D17 scaling recomputed there, until KINSOL returns at the initial guess
// (KIN_INITIAL_GUESS_OK). The number of KINSOL calls is bounded by T8 Prop. 5.2: r + 2 with
// r = max over residual fields f of ceil(3 ln(B_f / (100 gamma_n T_f)) / ln(1/u)) (0 if
// B_f <= 100 gamma_n T_f), B_f the largest predictor residual of field f, T_f the largest
// term magnitude (|J| U)_i of field f at the predictor, u = eps (KINSOL's uround). A slab
// that does not return at the initial guess within the bound, or whose repeat fails, is not
// converged at this level: the D24 recovery applies as for any failed slab, and the status
// and max_i |F_i| / (gamma_n T_i) are reported (`roundoff_unreached`, `roundoff_ratio`).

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
#include "stdg/solver/scaling.hpp"

namespace stdg::dg {

/// A SystemLaw with linear admissibility functionals: L::n_positive functionals
/// l_i(q) = w . q + c (positive_functional(i) returns {w, c}); the hard conditions of D19 that
/// are linear in q (BN: alpha_k > 0, A alpha_k rho_k > 0; Euler: A rho > 0).
template <class L>
concept PositiveFunctionalLaw = SystemLaw<L> && requires(std::size_t i) {
  { L::n_positive } -> std::convertible_to<std::size_t>;
  { L::positive_functional(i) } -> std::same_as<std::pair<svec<L::m>, real>>;
};

/// Term magnitudes T = |J| U of every residual row (D17, ADR 0017): J the line Jacobian of the
/// slab at U (element and coupling blocks), U the D17 magnitudes of the slab.
template <class Slab>
std::vector<real> term_magnitudes(const Slab& s, std::span<const real> U) {
  constexpr std::size_t nb = Slab::nb;
  const auto K = static_cast<std::size_t>(s.elements());
  std::vector<real> mag(U.size());
  const std::array<index_t, 2> off{0, static_cast<index_t>(U.size())};
  (void)s.magnitude(SlabState(U, off), 0, mag);
  std::vector<real> T(U.size(), 0.0), B(nb * nb);
  for (std::size_t e = 0; e < K; ++e)
    for (int side : {0, -1, +1}) {
      if (side != 0 && !s.periodic() && ((side < 0 && e == 0) || (side > 0 && e + 1 == K))) continue;
      if (side == 0)
        s.element_jacobian(U, static_cast<index_t>(e), B);
      else
        s.element_coupling(U, static_cast<index_t>(e), side, B);
      const std::size_t col = (e + K + static_cast<std::size_t>(side + 1) - 1) % K;
      for (std::size_t r = 0; r < nb; ++r)
        for (std::size_t c = 0; c < nb; ++c) T[e * nb + r] += std::abs(B[r * nb + c]) * mag[col * nb + c];
    }
  return T;
}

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
  /// KIN_INITIAL_GUESS_OK within the bound of T8 Prop. 5.2; no count of its own).
  bool roundoff = false;
  /// Verification (ADR 0057 decision 5): every element on the subcell rows in every slab,
  /// no release. The all-FV companion run of a shock case.
  bool all_fv = false;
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
  long roundoff_bound_max = 0;      ///< largest T8 Prop. 5.2 call bound r + 2 of a slab
  long roundoff_unreached = 0;      ///< slab candidates not converged at the roundoff level
  real roundoff_ratio = 0;          ///< max over those of max_i |F_i| / (gamma_n T_i)
  // D25 reporting (ADR 0025 decision 1, ADR 0057 decision 3): discrete maximum principle of
  // the accepted candidates per DMP field (SystemPad::dmp; an indicator, not a principle of
  // the scheme for systems)
  index_t dmp_violations = 0;       ///< element-slabs with some field outside its range
  index_t dmp_undecided = 0;        ///< element-slabs with an undecided DMP certificate
  real dmp_max_excess = 0;          ///< largest excess / data range over the fields
  std::vector<std::string> dmp_field;          ///< field names (BN: alpha_k, rho_k)
  std::vector<index_t> dmp_field_violations;   ///< per field: element-slabs outside the range
  std::vector<index_t> dmp_field_undecided;    ///< per field: undecided certificates
  std::vector<real> dmp_field_excess;          ///< per field: largest excess / data range
  std::vector<real> dmp_field_range;           ///< per field: largest data range (normalization)
  // ADR 0060 decision 5: solves with every element on the subcell rows that failed, and how
  // many of them ended on an inadmissible iterate (not finite or a subcell value `invalid`)
  long fv_all_failed = 0, fv_all_failed_inadmissible = 0;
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

  /// One field of the reported DMP: (num . q + num0) / ((den . q + den0) A^area).
  struct DmpField {
    svec<m> num{};
    real num0 = 0;
    svec<m> den{};
    real den0 = 1;
    bool area = false;
    std::string name;
  };
  static constexpr bool law_dmp_fields = requires(std::size_t j) {
    { Law::n_dmp } -> std::convertible_to<std::size_t>;
    Law::dmp(j);
  };
  /// The law's DMP fields (BN: each volume fraction and each phase density), otherwise the
  /// conserved components.
  static constexpr std::size_t n_dmp = [] {
    if constexpr (law_dmp_fields)
      return static_cast<std::size_t>(Law::n_dmp);
    else
      return m;
  }();
  [[nodiscard]] static DmpField dmp_field(std::size_t j) {
    DmpField f;
    if constexpr (law_dmp_fields) {
      const auto g = Law::dmp(j);
      f.num = g.num;
      f.num0 = g.num0;
      f.den = g.den;
      f.den0 = g.den0;
      f.area = g.area;
      f.name = g.name;
    } else {
      f.num[j] = 1;
      f.name = "q_" + std::to_string(j);
    }
    return f;
  }

  struct Dmp {
    index_t violations = 0, undecided = 0;  ///< element-slabs (any field)
    real excess = 0;                        ///< largest attained excess / data range, any field
    std::array<index_t, n_dmp> field_violations{}, field_undecided{};
    std::array<real, n_dmp> field_excess{};
    std::array<real, n_dmp> field_range{};  ///< the normalization of the excess
  };

  /// Reported discrete maximum principle (ADR 0025 decision 1, ADR 0057 decision 3; L1-D
  /// note section 4.2) of an accepted candidate, per DMP field. Start range [m_q, M_q] of
  /// element q: certified enclosure ends for DG-encoded data, subcell values for FV-encoded
  /// data. Element e violates for field j if a value outside the range over the elements
  /// within `radius`, widened by the certificate round-off estimate only, is attained: DG
  /// elements by a refuted certificate of num - M den (num - m den) on the space-time
  /// element (den > 0 on admissible states), FV elements at their subcell values. Undecided
  /// certificates are counted separately. The excess is the largest attained value outside
  /// the range (at the CGL points of degree 2N + 2 for DG elements), relative to the data
  /// range of the field over the slab; a range not larger than its round-off estimate (a
  /// field uniform to rounding) is replaced by the largest |value| of the field.
  [[nodiscard]] Dmp dmp(const Slab& slab, std::span<const real> U, index_t radius) {
    const auto K = static_cast<std::size_t>(slab.elements());
    const auto enc = slab.start_encoding();
    const auto flags = slab.flags();
    constexpr real eps = std::numeric_limits<real>::epsilon();
    constexpr real inf = std::numeric_limits<real>::infinity();
    std::array<DmpField, n_dmp> F;
    for (std::size_t j = 0; j < n_dmp; ++j) F[j] = dmp_field(j);
    // pointwise value of field j at state q with area A: {num, den}
    auto point = [&](std::size_t j, const svec<m>& q, real A) {
      real nu = F[j].num0, de = F[j].den0;
      for (std::size_t c = 0; c < m; ++c) {
        nu += F[j].num[c] * q[c];
        de += F[j].den[c] * q[c];
      }
      return std::pair<real, real>{nu, F[j].area ? de * A : de};
    };
    // series of num and den of field j on element e: nt time coefficients (1: the trace),
    // xi extent nx = 2N + 1 (den times the A series if F[j].area)
    auto series = [&](std::size_t j, index_t e, const real* Ue, std::size_t nt, std::vector<real>& nu,
                      std::vector<real>& de) {
      nu.assign(nx * nt, 0.0);
      de.assign(nx * nt, 0.0);
      std::vector<real> d(n1 * nt, 0.0);
      for (std::size_t k = 0; k < nt; ++k)
        for (std::size_t a = 0; a < n1; ++a) {
          real sn = 0, sd = 0;
          for (std::size_t c = 0; c < m; ++c) {
            sn += F[j].num[c] * Ue[c * n1 * nt + k * n1 + a];
            sd += F[j].den[c] * Ue[c * n1 * nt + k * n1 + a];
          }
          nu[k * nx + a] = sn;
          d[k * n1 + a] = sd;
        }
      nu[0] += F[j].num0;
      d[0] += F[j].den0;
      if (!F[j].area) {
        for (std::size_t k = 0; k < nt; ++k)
          for (std::size_t a = 0; a < n1; ++a) de[k * nx + a] = d[k * n1 + a];
        return;
      }
      const auto& A = slab.fields(e)[0];  // Chebyshev product T_i T_j = (T_{i+j} + T_{|i-j|}) / 2
      for (std::size_t k = 0; k < nt; ++k)
        for (std::size_t i = 0; i < n1; ++i)
          for (std::size_t a = 0; a < n1; ++a) {
            const real v = 0.5 * A[i] * d[k * n1 + a];
            de[k * nx + i + a] += v;
            de[k * nx + (i > a ? i - a : a - i)] += v;
          }
    };
    auto eval = [&](const std::vector<real>& c, std::size_t nt, real x, real t) {
      real v = 0;
      for (std::size_t k = 0; k < nt; ++k) {
        const real tk = nt == 1 ? 1.0 : std::cos(static_cast<real>(k) * std::acos(t));
        for (std::size_t a = 0; a < nx; ++a) v += c[k * nx + a] * tk * std::cos(static_cast<real>(a) * std::acos(x));
      }
      return v;
    };
    auto combo = [](const std::vector<real>& nu, const std::vector<real>& de, real L) {
      std::vector<real> p(nu.size());
      for (std::size_t i = 0; i < nu.size(); ++i) p[i] = nu[i] - L * de[i];
      return p;
    };
    auto roundoff = [&](const std::vector<real>& p) {
      real sabs = 0;
      for (const real v : p) sabs += std::abs(v);
      return 8 * eps * static_cast<real>(p.size()) * sabs;
    };
    const auto& xs = cheb::cgl_nodes<2 * N + 2>();
    // start ranges per element and field
    std::vector<real> lo(K * n_dmp, -inf), hi(K * n_dmp, inf);
    std::array<real, n_dmp> glo{}, ghi{}, gabs{}, grnd{};
    glo.fill(inf);
    ghi.fill(-inf);
    std::vector<real> nu, de;
    for (std::size_t e = 0; e < K; ++e) {
      const auto ei = static_cast<index_t>(e);
      for (std::size_t j = 0; j < n_dmp; ++j) {
        real& l = lo[e * n_dmp + j];
        real& h = hi[e * n_dmp + j];
        if (enc[e] != 0) {
          const auto w = slab.start_subcells(ei);
          const auto& ab = slab.subcell_fields(ei);
          l = inf;
          h = -inf;
          for (std::size_t a = 0; a < n1; ++a) {
            const auto [n0, d0] = point(j, w[a], ab[a][0]);
            l = std::min(l, n0 / d0);
            h = std::max(h, n0 / d0);
            gabs[j] = std::max(gabs[j], std::abs(n0 / d0));
            grnd[j] = std::max(grnd[j], 8 * eps * std::abs(n0 / d0));
          }
        } else {
          // enclosure of the rational r = num / den on [-1, 1]: from an attained value r0
          // (sampled) and the enclosure E of min (num - r0 den), r >= r0 + E.lo / min den
          // (num - L den >= min(num - r0 den) + (r0 - L) min den for L <= r0); the same for
          // the maximum. A non-positive enclosure of min den leaves the range open.
          const auto tr = slab.trace(ei);
          series(j, ei, tr.data(), 1, nu, de);
          real smin = inf, smax = -inf;
          for (const real x : xs) {
            const real r = eval(nu, 1, x, 0) / eval(de, 1, x, 0);
            smin = std::min(smin, r);
            smax = std::max(smax, r);
          }
          const real dmin = cert1x_.min(de).lo;
          if (dmin > 0 && std::isfinite(smin) && std::isfinite(smax)) {
            const auto pl = combo(nu, de, smin), ph = combo(nu, de, smax);
            l = smin + std::min(0.0, cert1x_.min(pl).lo) / dmin;
            h = smax + std::max(0.0, cert1x_.max(ph).hi) / dmin;
            // round-off scale of a value of the ratio: that of num and of L den, over min den
            real sn = 0, sd = 0;
            for (const real v : nu) sn += std::abs(v);
            for (const real v : de) sd += std::abs(v);
            const real L = std::max(std::abs(smin), std::abs(smax));
            grnd[j] = std::max(grnd[j], 8 * eps * static_cast<real>(nu.size()) * (sn + L * sd) / dmin);
          }
          gabs[j] = std::max({gabs[j], std::abs(smin), std::abs(smax)});
        }
        if (std::isfinite(l)) glo[j] = std::min(glo[j], l);
        if (std::isfinite(h)) ghi[j] = std::max(ghi[j], h);
      }
    }
    std::array<real, n_dmp> range{};
    for (std::size_t j = 0; j < n_dmp; ++j) {
      range[j] = ghi[j] - glo[j];
      if (!(range[j] > grnd[j])) range[j] = gabs[j];
      if (!(range[j] > 0)) range[j] = 1;
    }
    Dmp d;
    d.field_range = range;
    const auto r = static_cast<std::ptrdiff_t>(radius);
    for (std::size_t e = 0; e < K; ++e) {
      const auto ei = static_cast<index_t>(e);
      bool viol = false, und = false;
      for (std::size_t j = 0; j < n_dmp; ++j) {
        real mn = inf, mx = -inf;
        for (std::ptrdiff_t o = -r; o <= r; ++o) {
          auto q = static_cast<std::ptrdiff_t>(e) + o;
          if (slab.periodic()) {
            q = ((q % static_cast<std::ptrdiff_t>(K)) + static_cast<std::ptrdiff_t>(K)) % static_cast<std::ptrdiff_t>(K);
          } else if (q < 0 || q >= static_cast<std::ptrdiff_t>(K)) {
            continue;
          }
          mn = std::min(mn, lo[static_cast<std::size_t>(q) * n_dmp + j]);
          mx = std::max(mx, hi[static_cast<std::size_t>(q) * n_dmp + j]);
        }
        bool fv = false, fu = false;
        real ex = 0;
        if (flags[e] != 0) {  // FV element: its subcell values
          const auto W = slab.subcell_values(U, ei);
          const auto& ab = slab.subcell_fields(ei);
          for (std::size_t k = 0; k < nc; ++k) {
            const auto [n0, d0] = point(j, W[k], ab[k % n1][0]);
            const real rv = n0 / d0, w = 8 * eps * std::abs(rv);
            if (rv < mn - w || rv > mx + w) {
              fv = true;
              ex = std::max({ex, mn - rv, rv - mx});
            }
          }
        } else {
          series(j, ei, U.data() + e * nb, n1, nu, de);
          cheb::Certificate bl = cheb::Certificate::certified, bu = cheb::Certificate::certified;
          if (std::isfinite(mn)) {
            const auto p = combo(nu, de, mn);
            bl = cert2x_.certify_above(p, -roundoff(p));
          }
          if (std::isfinite(mx)) {
            const auto p = combo(nu, de, mx);
            bu = cert2x_.certify_below(p, roundoff(p));
          }
          if (bl == cheb::Certificate::refuted || bu == cheb::Certificate::refuted) {
            fv = true;
            for (const real x : xs)
              for (const real t : xs) {
                const real rv = eval(nu, n1, x, t) / eval(de, n1, x, t);
                ex = std::max({ex, mn - rv, rv - mx});
              }
          } else if (bl == cheb::Certificate::undecided || bu == cheb::Certificate::undecided) {
            fu = true;
          }
        }
        if (fv) {
          ++d.field_violations[j];
          d.field_excess[j] = std::max(d.field_excess[j], ex / range[j]);
          d.excess = std::max(d.excess, ex / range[j]);
        } else if (fu) {
          ++d.field_undecided[j];
        }
        viol = viol || fv;
        und = und || fu;
      }
      if (viol)
        ++d.violations;
      else if (und)
        ++d.undecided;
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
  static constexpr std::size_t nx = 2 * N + 1;  ///< xi extent of the DMP series (den times A)
  cheb::RangeCertifier cert2_, cert1_, cert2x_{nx, N + 1}, cert1x_{nx, 1};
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
        ++st.fv_all_failed;
        if (!finite(U) || pad.detect(slab, U).fv_inadmissible > 0) ++st.fv_all_failed_inadmissible;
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
          // bound of T8 Prop. 5.2 from the predictor of the accepted flag pattern
          std::vector<real> P(U.size()), RP(U.size()), Tp;
          slab.initial_guess(P);
          sys.residual(P, RP);  // the solve evaluated it: admissible
          Tp = term_magnitudes(slab, std::span<const real>(P));
          std::vector<index_t> field(U.size(), 0);
          slab.residual_fields(field);
          const real g = solver::rounding_bound(slab.operation_count());
          index_t nf = 0;
          for (const index_t f : field) nf = std::max(nf, f + 1);
          std::vector<real> Bf(static_cast<std::size_t>(nf), 0.0), Tf(static_cast<std::size_t>(nf), 0.0);
          for (std::size_t i = 0; i < U.size(); ++i) {
            const auto f = static_cast<std::size_t>(field[i]);
            Bf[f] = std::max(Bf[f], std::abs(RP[i]));
            Tf[f] = std::max(Tf[f], Tp[i]);
          }
          const real lu = std::log(1 / std::numeric_limits<real>::epsilon());
          long rb = 0;
          for (std::size_t f = 0; f < Bf.size(); ++f)
            if (Tf[f] > 0 && Bf[f] > 100 * g * Tf[f])
              rb = std::max(rb, static_cast<long>(std::ceil(3 * std::log(Bf[f] / (100 * g * Tf[f])) / lu)));
          const long calls = rb + 2;  // the first (default) solve included
          st.roundoff_bound_max = std::max(st.roundoff_bound_max, calls);
          long done = 1;
          bool failed = false;
          while (r.stats.initial_guess_returns == 0 && done < calls) {
            r = kin.solve(U);
            ++done;
            ++st.roundoff_repeats;
            st.newton += r.stats.nonlinear_iterations;
            st.krylov += r.stats.linear_iterations;
            if (!r.converged() || pad.detect(slab, U).any()) {
              failed = true;
              break;
            }
          }
          if (failed || r.stats.initial_guess_returns == 0) {
            ++st.roundoff_unreached;
            real ratio = std::numeric_limits<real>::infinity();
            if (finite(U)) {
              try {
                sys.residual(U, R);
                ratio = 0;
                for (std::size_t i = 0; i < U.size(); ++i)
                  if (Tp[i] > 0) ratio = std::max(ratio, std::abs(R[i]) / (g * Tp[i]));
              } catch (const InadmissibleState&) {
              }
            }
            st.roundoff_ratio = std::max(st.roundoff_ratio, ratio);
            if (retry("not converged at the roundoff level (D29): " + std::to_string(done) + " of " +
                      std::to_string(calls) + " KINSOL calls (T8 Prop. 5.2), max |F_i| / (gamma_n T_i) = " +
                      std::to_string(ratio)))
              continue;
            return false;
          }
        }
        {
          const auto dm = pad.dmp(slab, U, pad.radius(slab));
          st.dmp_violations += dm.violations;
          st.dmp_undecided += dm.undecided;
          st.dmp_max_excess = std::max(st.dmp_max_excess, dm.excess);
          constexpr std::size_t nd = SystemPad<Law, N, Mx, Mt>::n_dmp;
          if (st.dmp_field.empty()) {
            for (std::size_t j = 0; j < nd; ++j) st.dmp_field.push_back(SystemPad<Law, N, Mx, Mt>::dmp_field(j).name);
            st.dmp_field_violations.assign(nd, 0);
            st.dmp_field_undecided.assign(nd, 0);
            st.dmp_field_excess.assign(nd, 0.0);
            st.dmp_field_range.assign(nd, 0.0);
          }
          for (std::size_t j = 0; j < nd; ++j) {
            st.dmp_field_violations[j] += dm.field_violations[j];
            st.dmp_field_undecided[j] += dm.field_undecided[j];
            st.dmp_field_excess[j] = std::max(st.dmp_field_excess[j], dm.field_excess[j]);
            st.dmp_field_range[j] = std::max(st.dmp_field_range[j], dm.field_range[j]);
          }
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
  if (mo.all_fv)
    std::fill(flags.begin(), flags.end(), char{1});
  else if (!mo.sticky)
    std::fill(flags.begin(), flags.end(), char{0});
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
  if (mo.all_fv) {
    // no release: every element stays on the subcell rows
  } else if (mo.sticky) {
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
