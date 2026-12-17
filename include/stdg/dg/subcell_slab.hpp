#pragma once
// Implicit space-time Chebyshev DG slab for a scalar conservation law with an a-posteriori
// subcell finite-volume fallback. Owner: WP L1-D. Design note: docs/theory/L1D-robustness.md.
//
// Every element carries the Chebyshev coefficients U[b * (N+1) + a] of T_a(xi) T_b(tau)
// (as ScalarSlab, L0-D). An element is either
//   * DG:  rows = strong-form space-time DG residual (T1 C5) with exact padded products,
//          Rusanov fluctuations collocated at the padded tau-CGL nodes; or
//   * FV (troubled, flag set): the SAME unknowns are read through their subcell values
//          W[b][a] = xi-average over subcell a at time level b (cheb/subcell.hpp), and the
//          rows are the first-order implicit finite-volume equations
//            W[b][a] - W[b-1][a] + nu (h_b / h_a) (F[b][a+1/2] - F[b][a-1/2]) = 0,
//          W[-1] = subcell averages of the slab-start data, Rusanov fluxes of the subcell
//          values (backward Euler on the tau-subcells: monotone for every dt).
// Faces: DG|DG as in L0-D. A face with at least one FV side carries one flux value per
// tau-subcell, G_b = G(a_L[b], a_R[b]), where a DG side contributes the exact tau-subcell
// average of its trace; the FV side uses G_b directly, the DG side its L2 projection in tau
// (subcell_constant_projection_matrix), whose tau-integral is sum_b h_b G_b. The flux is
// therefore single valued, and Delta mass = residual mass is an exact identity for any flag
// pattern and any iterate; the accepted slab conserves mass to its residual mean.
//
// D15 exception (note section 1.4; recorded in PLAN.md D15 and ADR 0015 by D25, ADR 0025
// decision 4): the FV rows and mixed faces evaluate the flux f at subcell averages, not at
// (padded) CGL nodes. The averages come from the stored Chebyshev series by the exact
// operator of stdg/cheb/subcell.hpp and are internal to the residual. The unknowns, the
// stored and exchanged data and the maps A, E, P stay Chebyshev; only this first-order flux
// evaluation deviates from D15's rule for nonlinear terms.
//
// Admissibility (PLAN.md D19, note section 4): only exact conditions act. A DG element whose
// admissibility certificate fails is switched to FV rows; an FV element with an inadmissible
// subcell value makes the candidate inadmissible, and march_subcell recovers by the PTC retry
// and optional slab subdivision of D24 or stops with a failure. It never accepts it.
//
// Flags are data of the component: they are constant during a Newton solve (T1 C10) and
// changed only by the a-posteriori loop march_subcell between solves.
//
// Jacobians are exact: the element kernel is written once for a scalar type T and run with
// T = real (residual) and T = Dual (forward-mode derivative; the max/abs branches of the
// Rusanov flux are differentiated on the branch selected by the current iterate, i.e.
// frozen within a linear solve). This gives the exact J v, the element blocks and the
// block-tridiagonal couplings for the preconditioners of L0-D.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stdg/cheb/bounds.hpp"
#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/subcell.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/operators.hpp"
#include "stdg/dg/scalar_law.hpp"
#include "stdg/dg/scalar_slab.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/dg/troubled.hpp"

namespace stdg::dg {

namespace detail {

/// Forward-mode dual number (value, directional derivative).
struct Dual {
  real v = 0;
  real d = 0;
};
constexpr Dual operator+(Dual a, Dual b) noexcept { return {a.v + b.v, a.d + b.d}; }
constexpr Dual operator-(Dual a, Dual b) noexcept { return {a.v - b.v, a.d - b.d}; }
constexpr Dual operator*(real s, Dual a) noexcept { return {s * a.v, s * a.d}; }
constexpr Dual operator*(Dual a, Dual b) noexcept { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
constexpr Dual& operator+=(Dual& a, Dual b) noexcept {
  a.v += b.v;
  a.d += b.d;
  return a;
}

template <ScalarLaw Law>
real law_flux(const Law& law, real u) noexcept { return law.flux(u); }
template <ScalarLaw Law>
Dual law_flux(const Law& law, Dual u) noexcept {
  return {law.flux(u.v), law.flux_derivative(u.v) * u.d};
}
template <ScalarLaw Law>
real law_speed(const Law& law, real u) noexcept { return law.max_speed(u); }
template <ScalarLaw Law>
Dual law_speed(const Law& law, Dual u) noexcept {
  return {law.max_speed(u.v), law.max_speed_derivative(u.v) * u.d};
}
inline real larger(real a, real b) noexcept { return a >= b ? a : b; }
inline Dual larger(Dual a, Dual b) noexcept { return a.v >= b.v ? a : b; }

/// Rusanov flux G(uL, uR) = (f_L + f_R)/2 - s (uR - uL)/2, s = max(speed(uL), speed(uR)).
template <ScalarLaw Law, class T>
T rusanov(const Law& law, T uL, T uR) noexcept {
  const T s = larger(law_speed(law, uL), law_speed(law, uR));
  return 0.5 * (law_flux(law, uL) + law_flux(law, uR)) - 0.5 * (s * (uR - uL));
}

}  // namespace detail

template <ScalarLaw Law, std::size_t N>
class SubcellScalarSlab final : public SlabComponent {
public:
  static_assert(N >= 1);
  static constexpr std::size_t n1 = N + 1;
  static constexpr std::size_t nb = n1 * n1;
  static constexpr std::size_t G = Law::flux_degree >= 1 ? Law::flux_degree * N : 2 * N;
  static constexpr std::size_t g1 = G + 1;

  SubcellScalarSlab(Law law, PeriodicMesh mesh)
      : law_(law),
        mesh_(mesh),
        prev_(static_cast<std::size_t>(mesh.elements) * n1),
        flag_(static_cast<std::size_t>(mesh.elements), 0),
        enc_fv_(static_cast<std::size_t>(mesh.elements), 0),
        cert2_(n1, n1),
        cert1_(n1, 1) {
    expects(mesh.elements >= 3, "SubcellScalarSlab: at least 3 elements");
    expects(mesh.length > 0, "SubcellScalarSlab: length > 0");
    const auto& lp = cheb::lift_plus<N>();
    const auto& lm = cheb::lift_minus<N>();
    std::copy(lp.begin(), lp.end(), lp_.begin());
    std::copy(lm.begin(), lm.end(), lm_.begin());
    Vg_ = padded_vandermonde<N, G>();
    const auto& W = cheb::values_to_coeffs_matrix<G>();
    const auto& P = l2_projection_matrix<G, N>();
    At_ = cheb::multiply(P, W);
    Ax_ = cheb::multiply(P, cheb::multiply(cheb::derivative_matrix<G>(), W));
    A_ = cheb::subcell_average_matrix<N>();
    E_ = cheb::subcell_level_matrix<N>();
    Pc_ = cheb::subcell_constant_projection_matrix<N>();
    h_ = cheb::subcell_sizes<N>();
  }

  // ------------------------------------------------------------------ state
  [[nodiscard]] const PeriodicMesh& mesh() const noexcept { return mesh_; }
  [[nodiscard]] index_t elements() const noexcept { return mesh_.elements; }
  [[nodiscard]] real dt() const noexcept { return dt_; }
  [[nodiscard]] real time() const noexcept { return t_; }
  void set_dt(real dt) {
    expects(dt > 0, "SubcellScalarSlab::set_dt: dt > 0");
    dt_ = dt;
  }
  /// Slab-start data: the tau = +1 trace polynomial of every element (Chebyshev, D15).
  /// For an FV-encoded element (start_encoding()[e] == 1) this polynomial is the encoding of
  /// its subcell averages and is NOT admissible data: it may leave the range of those
  /// averages and the admissible range (note section 5.1). Read such elements through
  /// start_subcells(e); only DG-encoded traces are certified admissible.
  [[nodiscard]] std::span<const real> trace() const noexcept { return prev_; }
  [[nodiscard]] std::span<const real> trace(index_t e) const noexcept {
    return std::span<const real>(prev_).subspan(static_cast<std::size_t>(e) * n1, n1);
  }
  /// Troubled flags used by the residual (1 = subcell FV rows).
  [[nodiscard]] std::span<const char> flags() const noexcept { return flag_; }
  void set_flags(std::span<const char> f) {
    expects(f.size() == flag_.size(), "SubcellScalarSlab::set_flags: size");
    std::copy(f.begin(), f.end(), flag_.begin());
  }
  /// Encoding of the slab-start data: 1 = subcell data (element was FV in the last slab).
  [[nodiscard]] std::span<const char> start_encoding() const noexcept { return enc_fv_; }

  /// Declare the encoding of the slab-start data (used when flagged elements are released).
  void mark_start_encoding(std::span<const char> enc) {
    expects(enc.size() == enc_fv_.size(), "SubcellScalarSlab::mark_start_encoding: size");
    std::copy(enc.begin(), enc.end(), enc_fv_.begin());
  }

  /// Optional admissible set lower < u < upper (open, as the hard conditions of PLAN.md D19,
  /// e.g. A rho > 0; for a scalar law also the invariant region of its entropy solutions).
  /// A non-finite value is always inadmissible. Certified on the whole space-time element
  /// for DG elements, checked at every subcell value for FV elements.
  void set_admissible_range(std::optional<real> lower, std::optional<real> upper) {
    expects(!(lower && upper) || *lower < *upper, "set_admissible_range: lower < upper");
    lower_ = lower;
    upper_ = upper;
  }
  /// Exact pointwise admissibility of a value (D19): finite and strictly inside the range.
  [[nodiscard]] bool admissible_value(real v) const noexcept {
    return std::isfinite(v) && (!lower_ || v > *lower_) && (!upper_ || v < *upper_);
  }
  /// Value range of the slab-start data (enclosure ends for DG-encoded elements, subcell
  /// averages for FV-encoded ones), each end moved outwards by the certificate round-off
  /// estimate of its element. For a scalar law the entropy solution from these data stays
  /// in [lo, hi], so (lo, hi) is an admissible set that contains the data.
  [[nodiscard]] std::pair<real, real> data_range() const {
    std::vector<real> lo(ne()), hi(ne());
    start_ranges(lo, hi);
    real a = std::numeric_limits<real>::infinity(), b = -a;
    for (std::size_t e = 0; e < ne(); ++e) {
      const real rnd = round_off(std::span<const real>(prev_).subspan(e * n1, n1));
      a = std::min(a, lo[e] - rnd);
      b = std::max(b, hi[e] + rnd);
    }
    return {a, b};
  }

  /// Slab-start data: unweighted L2 projection of u0 on every element (as ScalarSlab).
  void set_initial_project(const std::function<real(real)>& u0, real t0 = 0) {
    constexpr std::size_t Mi = 64;
    const auto& x = cheb::cgl_nodes<Mi>();
    const auto& W = cheb::values_to_coeffs_matrix<Mi>();
    const auto& P = l2_projection_matrix<Mi, N>();
    for (index_t e = 0; e < elements(); ++e) {
      std::array<real, Mi + 1> v{};
      for (std::size_t k = 0; k <= Mi; ++k) v[k] = u0(mesh_.x(e, x[k]));
      const auto c = cheb::matvec(P, cheb::matvec(W, v));
      std::copy(c.begin(), c.end(), prev_.begin() + static_cast<std::ptrdiff_t>(off1(e)));
    }
    std::fill(enc_fv_.begin(), enc_fv_.end(), char{0});
    t_ = t0;
  }

  /// Initial guess: the slab-start data, constant in time (valid for both encodings).
  void initial_guess(std::span<real> U) const {
    expects(U.size() == static_cast<std::size_t>(size()), "SubcellScalarSlab::initial_guess");
    std::fill(U.begin(), U.end(), 0.0);
    for (std::size_t e = 0; e < ne(); ++e)
      for (std::size_t a = 0; a < n1; ++a) U[e * nb + a] = prev_[e * n1 + a];
  }

  /// Accept a slab vector (march_subcell accepts only converged, admissible candidates): its
  /// tau = +1 trace becomes the slab-start data, with the encoding given by the flags it was
  /// solved with.
  void accept(std::span<const real> U) {
    expects(U.size() == static_cast<std::size_t>(size()), "SubcellScalarSlab::accept: size");
    for (std::size_t e = 0; e < ne(); ++e) {
      const auto tr = tau_end_trace<N>(U.subspan(e * nb, nb));
      std::copy(tr.begin(), tr.end(), prev_.begin() + static_cast<std::ptrdiff_t>(e * n1));
    }
    enc_fv_ = flag_;
    t_ += dt_;
  }

  /// Total mass (dx/2) sum_e int u_e of the slab-start data.
  [[nodiscard]] real mass() const noexcept {
    constexpr auto w = cheb::integral_weights<n1>();
    real s = 0;
    for (std::size_t k = 0; k < prev_.size(); ++k) s += w[k % n1] * prev_[k];
    return 0.5 * mesh_.dx() * s;
  }

  /// Mass change implied by a residual R of the current flag pattern:
  /// Delta mass = residual_mass(R) is an exact identity (to round-off) for ANY iterate,
  /// because the face fluxes are single valued; the mass is therefore conserved to the
  /// residual mean of the accepted candidate (KINSOL tolerance), not exactly. DG rows: (dx/2) int int R; FV rows: (dx/2) sum_b sum_a h_a R.
  [[nodiscard]] real residual_mass(std::span<const real> R) const {
    real s = 0;
    for (std::size_t e = 0; e < ne(); ++e) {
      const auto Re = R.subspan(e * nb, nb);
      if (flag_[e] == 0) {
        s += element_integral<N>(Re);
      } else {
        for (std::size_t b = 0; b < n1; ++b)
          for (std::size_t a = 0; a < n1; ++a) s += h_[a] * Re[b * n1 + a];
      }
    }
    return 0.5 * mesh_.dx() * s;
  }

  /// Subcell values W[b * (N+1) + a] of element e of a slab vector.
  [[nodiscard]] std::array<real, nb> subcell_values(std::span<const real> U, index_t e) const {
    std::array<real, nb> W{};
    subcells(U.data() + off(e), W.data());
    return W;
  }
  /// Subcell averages of the slab-start data of element e.
  [[nodiscard]] std::array<real, n1> start_subcells(index_t e) const {
    std::array<real, n1> w{};
    for (std::size_t a = 0; a < n1; ++a)
      for (std::size_t j = 0; j < n1; ++j) w[a] += A_(a, j) * prev_[off1(e) + j];
    return w;
  }

  // ------------------------------------------------------------------ SlabComponent
  [[nodiscard]] index_t size() const override { return mesh_.elements * static_cast<index_t>(nb); }
  [[nodiscard]] std::vector<index_t> block_sizes() const override {
    return std::vector<index_t>(ne(), static_cast<index_t>(nb));
  }
  void residual(const SlabState& u, index_t self, std::span<real> r) const override {
    residual(u.of(self), r);
  }
  void block_jacobian(const SlabState& u, index_t self, solver::BlockJacobi& P,
                      index_t first_block) const override {
    const auto U = u.of(self);
    for (index_t e = 0; e < elements(); ++e) element_block(U, e, 0, P.block(first_block + e));
  }
  [[nodiscard]] LineShape line_shape() const override { return {true, true}; }
  void line_jacobian(const SlabState& u, index_t self, BlockTridiagonal& T) const override {
    const auto U = u.of(self);
    for (index_t e = 0; e < elements(); ++e) {
      element_block(U, e, 0, T.diag(e));
      element_block(U, e, -1, T.lower(e));
      element_block(U, e, +1, T.upper(e));
    }
  }
  bool jacobian_times_vector(const SlabState& u, const SlabState& v, index_t self,
                             std::span<real> jv) const override {
    tangent(u.of(self), v.of(self), jv);
    return true;
  }
  /// KINSOL scaling, the hook of ScalarSlab (L0-D, PLAN.md D16) applied to both row sets:
  ///   u_scale = 1/s,  s = max(|u^n|, |U0|) over the slab;
  ///   f_scale_e = uround^(1/3) / rho_e,  rho_e = gamma_nb ||J_e||_inf s,
  /// with J_e the exact diagonal element block at U0 (DG or FV rows, per the current flags)
  /// and gamma_n = n u / (1 - n u). The default fnormtol = uround^(1/3) then stops when
  /// |R_i| <= rho_e, the a-priori rounding level of the row. Without it KINSOL measures the
  /// residual absolutely (|R| <= 6e-6), which is above the data near vacuum.
  void scaling(const SlabState& u0, index_t self, std::span<real> u_scale,
               std::span<real> f_scale) const override {
    const auto U = u0.of(self);
    real smag = 0;
    for (const real x : prev_) smag = std::max(smag, std::abs(x));
    for (const real x : U) smag = std::max(smag, std::abs(x));
    if (!(smag > 0) || !std::isfinite(smag)) smag = 1;  // zero data: residual measured absolutely
    std::fill(u_scale.begin(), u_scale.end(), 1 / smag);
    constexpr real u = std::numeric_limits<real>::epsilon() / 2;
    constexpr real gamma = static_cast<real>(nb) * u / (1 - static_cast<real>(nb) * u);
    const real fnormtol = std::cbrt(std::numeric_limits<real>::epsilon());  // KINSOL uround^(1/3)
    std::vector<real> B(nb * nb);
    for (index_t e = 0; e < elements(); ++e) {
      element_block(U, e, 0, B);
      real nrm = 0;
      for (std::size_t r = 0; r < nb; ++r) {
        real row = 0;
        for (std::size_t c = 0; c < nb; ++c) row += std::abs(B[r * nb + c]);
        nrm = std::max(nrm, row);
      }
      const real rho = gamma * nrm * smag;
      const real fs = rho > 0 && std::isfinite(rho) ? fnormtol / rho : 1;
      std::fill_n(f_scale.begin() + static_cast<std::ptrdiff_t>(off(e)), nb, fs);
    }
  }

  // ------------------------------------------------------------------ residual, Jacobians
  void residual(std::span<const real> U, std::span<real> r) const {
    expects(U.size() == static_cast<std::size_t>(size()) && r.size() == U.size(),
            "SubcellScalarSlab::residual: sizes");
    for (std::size_t e = 0; e < ne(); ++e)
      element_residual<real>(U.data() + left(e) * nb, U.data() + e * nb, U.data() + right(e) * nb,
                             e, r.data() + e * nb);
  }

  /// Exact directional derivative J(U) V.
  void tangent(std::span<const real> U, std::span<const real> V, std::span<real> jv) const {
    expects(U.size() == static_cast<std::size_t>(size()) && V.size() == U.size() &&
                jv.size() == U.size(),
            "SubcellScalarSlab::tangent: sizes");
    std::array<detail::Dual, nb> m{}, c{}, p{}, r{};
    for (std::size_t e = 0; e < ne(); ++e) {
      load(U, V, left(e), m, true);
      load(U, V, e, c, true);
      load(U, V, right(e), p, true);
      element_residual<detail::Dual>(m.data(), c.data(), p.data(), e, r.data());
      for (std::size_t i = 0; i < nb; ++i) jv[e * nb + i] = r[i].d;
    }
  }

  /// Exact block d R_e / d U_{e + which}, which in {-1, 0, +1}; row-major nb x nb.
  void element_block(std::span<const real> U, index_t e, int which, std::span<real> block) const {
    expects(block.size() == nb * nb, "SubcellScalarSlab::element_block: block size");
    const auto i = static_cast<std::size_t>(e);
    std::array<detail::Dual, nb> m{}, c{}, p{}, r{};
    load(U, U, left(i), m, false);
    load(U, U, i, c, false);
    load(U, U, right(i), p, false);
    auto& seed = which < 0 ? m : (which > 0 ? p : c);
    for (std::size_t col = 0; col < nb; ++col) {
      seed[col].d = 1;
      element_residual<detail::Dual>(m.data(), c.data(), p.data(), i, r.data());
      seed[col].d = 0;
      for (std::size_t row = 0; row < nb; ++row) block[row * nb + col] = r[row].d;
    }
  }

  // ------------------------------------------------------------------ detection
  /// Outcome of the a-posteriori test of a slab vector (note section 4). Only exact
  /// conditions (PLAN.md D19) make an element troubled or the candidate inadmissible; the
  /// discrete maximum principle is reported (D16).
  struct Detection {
    std::vector<char> troubled;   ///< DG elements to switch to the subcell fallback
    index_t refuted = 0;          ///< DG: an attained value outside the admissible range
    index_t undecided = 0;        ///< DG: certificate undecided (cost cap); flagged, safe side
    index_t nonfinite = 0;        ///< elements with a non-finite unknown (DG: flagged)
    index_t fv_inadmissible = 0;  ///< FV: a subcell value outside the admissible range or
                                  ///< not finite; flagging cannot repair it (candidate inadmissible)
    // reported only:
    index_t dmp_violations = 0;  ///< DG: an attained value outside the data range of the domain
                                 ///< of dependence (beyond the certificate round-off)
    index_t dmp_undecided = 0;   ///< DG: maximum-principle certificate undecided
    real dmp_excess = 0;         ///< max attained excess over that data range (lower bound)
    index_t radius = 1;          ///< domain-of-dependence radius used (elements)
    [[nodiscard]] bool any() const noexcept {
      return std::any_of(troubled.begin(), troubled.end(), [](char c) { return c != 0; });
    }
    /// An FV element has an inadmissible subcell value. With troubled DG elements present
    /// this may be caused by their traces at mixed faces; otherwise flags cannot repair it.
    [[nodiscard]] bool inadmissible() const noexcept { return fv_inadmissible > 0; }
  };

  /// A-posteriori detection on a slab vector U solved with the current flags.
  ///   DG element: admissible range certified on the whole space-time element (exact up to the
  ///               certificate's round-off estimate); refuted or undecided -> troubled.
  ///   FV element: every subcell value W[b][a] (all time levels) strictly inside the range and
  ///               finite; otherwise the candidate is inadmissible (D19).
  ///   Reported: the maximum principle over the domain of dependence (radius()).
  [[nodiscard]] Detection detect(std::span<const real> U) const {
    expects(U.size() == static_cast<std::size_t>(size()), "SubcellScalarSlab::detect: size");
    Detection d;
    d.troubled.assign(ne(), 0);
    std::vector<real> lo(ne()), hi(ne());
    start_ranges(lo, hi);
    d.radius = radius(U);
    const auto r = static_cast<std::size_t>(d.radius);
    for (std::size_t e = 0; e < ne(); ++e) {
      const auto Ue = U.subspan(e * nb, nb);
      const bool finite = std::all_of(Ue.begin(), Ue.end(), [](real x) { return std::isfinite(x); });
      if (!finite) ++d.nonfinite;
      if (flag_[e] != 0) {
        bool ok = finite;
        if (ok) {
          const auto W = subcell_values(U, static_cast<index_t>(e));
          for (const real w : W) ok = ok && admissible_value(w);
        }
        if (!ok) ++d.fv_inadmissible;
        continue;
      }
      if (!finite) {
        d.troubled[e] = 1;
        continue;
      }
      const cheb::Certificate cl = lower_ ? cert2_.certify_above(Ue, *lower_) : cheb::Certificate::certified;
      const cheb::Certificate cu = upper_ ? cert2_.certify_below(Ue, *upper_) : cheb::Certificate::certified;
      if (cl == cheb::Certificate::refuted || cu == cheb::Certificate::refuted) {
        d.troubled[e] = 1;
        ++d.refuted;
        continue;
      }
      if (cl == cheb::Certificate::undecided || cu == cheb::Certificate::undecided) {
        d.troubled[e] = 1;
        ++d.undecided;
        continue;
      }
      // reported: maximum principle over the domain of dependence, widened by the round-off
      // estimates of the data range and of the candidate only (no algebraic-error term)
      real m = std::numeric_limits<real>::infinity(), M = -m;
      for (std::size_t s = 0; s <= 2 * r && s < ne(); ++s) {
        const std::size_t q = (e + ne() - (r % ne()) + s) % ne();
        m = std::min(m, lo[q]);
        M = std::max(M, hi[q]);
      }
      const real rnd = round_off(Ue);
      const auto bl = cert2_.certify_above(Ue, m - rnd);
      const auto bu = cert2_.certify_below(Ue, M + rnd);
      if (bl == cheb::Certificate::refuted || bu == cheb::Certificate::refuted) {
        ++d.dmp_violations;
        if (bl == cheb::Certificate::refuted) d.dmp_excess = std::max(d.dmp_excess, m - cert2_.min(Ue).hi);
        if (bu == cheb::Certificate::refuted) d.dmp_excess = std::max(d.dmp_excess, cert2_.max(Ue).lo - M);
      } else if (bl == cheb::Certificate::undecided || bu == cheb::Certificate::undecided) {
        ++d.dmp_undecided;
      }
    }
    return d;
  }

  /// Admissibility of the slab-start data (input check): DG-encoded elements by the
  /// certificate on the trace polynomial, FV-encoded elements by their subcell averages.
  /// Returns the number of elements with a refuted certificate or an inadmissible or
  /// non-finite subcell value; `undecided` receives the number of undecided certificates.
  [[nodiscard]] index_t inadmissible_start(index_t* undecided = nullptr) const {
    index_t bad = 0, und = 0;
    for (std::size_t e = 0; e < ne(); ++e) {
      if (enc_fv_[e] != 0) {
        const auto w = start_subcells(static_cast<index_t>(e));
        if (!std::all_of(w.begin(), w.end(), [&](real x) { return admissible_value(x); })) ++bad;
        continue;
      }
      const auto c = std::span<const real>(prev_).subspan(e * n1, n1);
      const auto cl = lower_ ? cert1_.certify_above(c, *lower_) : cheb::Certificate::certified;
      const auto cu = upper_ ? cert1_.certify_below(c, *upper_) : cheb::Certificate::certified;
      const bool finite = std::all_of(c.begin(), c.end(), [](real x) { return std::isfinite(x); });
      if (!finite || cl == cheb::Certificate::refuted || cu == cheb::Certificate::refuted)
        ++bad;
      else if (cl == cheb::Certificate::undecided || cu == cheb::Certificate::undecided)
        ++und;
    }
    if (undecided != nullptr) *undecided = und;
    return bad;
  }

  /// Flagged elements whose slab-end polynomial (after accept) is admissible DG data: the
  /// admissible range is certified on the whole element (the same exact test as for DG
  /// candidates; undecided keeps the flag).
  [[nodiscard]] std::vector<char> releasable() const {
    std::vector<char> rel(ne(), 0);
    for (std::size_t e = 0; e < ne(); ++e) {
      if (flag_[e] == 0) continue;
      const auto c = std::span<const real>(prev_).subspan(e * n1, n1);
      const bool finite = std::all_of(c.begin(), c.end(), [](real x) { return std::isfinite(x); });
      const bool adm =
          finite &&
          (!lower_ || cert1_.certify_above(c, *lower_) == cheb::Certificate::certified) &&
          (!upper_ || cert1_.certify_below(c, *upper_) == cheb::Certificate::certified);
      rel[e] = adm ? 1 : 0;
    }
    return rel;
  }

  /// ceil(nu lambda_max): number of elements spanned by the physical domain of dependence of
  /// a slab. lambda_max = max(max_speed(lo), max_speed(hi)) over the value range [lo, hi] of
  /// the slab-start data and of U, which bounds max_speed on [lo, hi] when max_speed is
  /// convex in u (|f'| for a convex or linear flux: Burgers, linear advection). Value
  /// ranges: enclosure ends for DG polynomials, subcell values for FV elements and
  /// FV-encoded start data (their polynomials are not data, note section 5.1).
  [[nodiscard]] index_t radius(std::span<const real> U) const {
    std::vector<real> lo(ne()), hi(ne());
    start_ranges(lo, hi);
    real vmin = *std::min_element(lo.begin(), lo.end());
    real vmax = *std::max_element(hi.begin(), hi.end());
    for (std::size_t e = 0; e < ne(); ++e) {
      const auto Ue = U.subspan(e * nb, nb);
      if (flag_[e] != 0) {
        for (const real w : subcell_values(U, static_cast<index_t>(e))) {
          vmin = std::min(vmin, w);
          vmax = std::max(vmax, w);
        }
      } else {
        vmin = std::min(vmin, cert2_.min(Ue).lo);
        vmax = std::max(vmax, cert2_.max(Ue).hi);
      }
    }
    const real smax = std::max(law_.max_speed(vmin), law_.max_speed(vmax));
    const real cfl = dt_ / mesh_.dx() * smax;
    if (!std::isfinite(cfl)) return elements();
    return std::clamp<index_t>(static_cast<index_t>(std::ceil(cfl)), 1, elements());
  }

private:
  [[nodiscard]] std::size_t ne() const noexcept { return static_cast<std::size_t>(mesh_.elements); }
  [[nodiscard]] std::size_t left(std::size_t e) const noexcept { return (e + ne() - 1) % ne(); }
  [[nodiscard]] std::size_t right(std::size_t e) const noexcept { return (e + 1) % ne(); }
  [[nodiscard]] std::size_t off(index_t e) const noexcept { return static_cast<std::size_t>(e) * nb; }
  [[nodiscard]] std::size_t off1(index_t e) const noexcept { return static_cast<std::size_t>(e) * n1; }
  [[nodiscard]] static real round_off(std::span<const real> c) noexcept {
    real s = 0;
    for (const real v : c) s += std::abs(v);
    return 8 * std::numeric_limits<real>::epsilon() * static_cast<real>(c.size()) * s;
  }

  static void load(std::span<const real> U, std::span<const real> V, std::size_t e,
                   std::array<detail::Dual, nb>& out, bool seed) noexcept {
    for (std::size_t i = 0; i < nb; ++i) out[i] = {U[e * nb + i], seed ? V[e * nb + i] : 0.0};
  }

  /// Range of the slab-start data per element: subcell values (FV encoding) or the
  /// enclosure ends of the polynomial (DG encoding).
  void start_ranges(std::vector<real>& lo, std::vector<real>& hi) const {
    for (std::size_t e = 0; e < ne(); ++e) {
      if (enc_fv_[e] != 0) {
        const auto w = start_subcells(static_cast<index_t>(e));
        lo[e] = *std::min_element(w.begin(), w.end());
        hi[e] = *std::max_element(w.begin(), w.end());
      } else {
        const auto c = std::span<const real>(prev_).subspan(e * n1, n1);
        lo[e] = cert1_.min(c).lo;
        hi[e] = cert1_.max(c).hi;
      }
    }
  }

  /// W[b][a] = sum_{k,j} E(b,k) A(a,j) U[k][j].
  template <class T>
  void subcells(const T* U, T* W) const noexcept {
    std::array<T, nb> tmp{};
    for (std::size_t k = 0; k < n1; ++k)
      for (std::size_t a = 0; a < n1; ++a) {
        T s{};
        for (std::size_t j = 0; j < n1; ++j) s += A_(a, j) * U[k * n1 + j];
        tmp[k * n1 + a] = s;
      }
    for (std::size_t b = 0; b < n1; ++b)
      for (std::size_t a = 0; a < n1; ++a) {
        T s{};
        for (std::size_t k = 0; k < n1; ++k) s += E_(b, k) * tmp[k * n1 + a];
        W[b * n1 + a] = s;
      }
  }

  /// tau-series of the xi = +1 (side > 0) or xi = -1 trace.
  template <class T>
  static void xi_trace_t(const T* U, int side, T* t) noexcept {
    for (std::size_t b = 0; b < n1; ++b) {
      T s{};
      for (std::size_t a = 0; a < n1; ++a)
        s += ((side < 0 && a % 2 == 1) ? -1.0 : 1.0) * U[b * n1 + a];
      t[b] = s;
    }
  }

  /// Pi_N^tau of f(trace) (exact padded product), tau-series.
  template <class T>
  void trace_flux(const T* t, T* out) const noexcept {
    std::array<T, g1> f{};
    for (std::size_t k = 0; k < g1; ++k) {
      T u{};
      for (std::size_t b = 0; b < n1; ++b) u += Vg_(k, b) * t[b];
      f[k] = detail::law_flux(law_, u);
    }
    for (std::size_t b = 0; b < n1; ++b) {
      T s{};
      for (std::size_t k = 0; k < g1; ++k) s += At_(b, k) * f[k];
      out[b] = s;
    }
  }

  /// Numerical flux of the face between UL (flag fL) and UR (flag fR):
  /// Fc = its tau-series for DG rows; Fpc = its value per tau-subcell (if a side is FV).
  template <class T>
  void face(const T* UL, const T* UR, bool fL, bool fR, T* Fc, T* Fpc) const noexcept {
    std::array<T, n1> tL{}, tR{};
    xi_trace_t(UL, +1, tL.data());
    xi_trace_t(UR, -1, tR.data());
    if (!fL && !fR) {
      std::array<T, g1> F{};
      for (std::size_t k = 0; k < g1; ++k) {
        T uL{}, uR{};
        for (std::size_t b = 0; b < n1; ++b) {
          uL += Vg_(k, b) * tL[b];
          uR += Vg_(k, b) * tR[b];
        }
        F[k] = detail::rusanov(law_, uL, uR);
      }
      for (std::size_t b = 0; b < n1; ++b) {
        T s{};
        for (std::size_t k = 0; k < g1; ++k) s += At_(b, k) * F[k];
        Fc[b] = s;
      }
      return;
    }
    std::array<T, nb> W{};
    std::array<T, n1> aL{}, aR{};
    if (fL) {
      subcells(UL, W.data());
      for (std::size_t b = 0; b < n1; ++b) aL[b] = W[b * n1 + N];
    } else {
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t k = 0; k < n1; ++k) aL[b] += A_(b, k) * tL[k];
    }
    if (fR) {
      subcells(UR, W.data());
      for (std::size_t b = 0; b < n1; ++b) aR[b] = W[b * n1];
    } else {
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t k = 0; k < n1; ++k) aR[b] += A_(b, k) * tR[k];
    }
    for (std::size_t b = 0; b < n1; ++b) Fpc[b] = detail::rusanov(law_, aL[b], aR[b]);
    for (std::size_t i = 0; i < n1; ++i) {
      T s{};
      for (std::size_t b = 0; b < n1; ++b) s += Pc_(i, b) * Fpc[b];
      Fc[i] = s;
    }
  }

  /// Rows of element e from its own unknowns U and those of its neighbours Um, Up.
  template <class T>
  void element_residual(const T* Um, const T* U, const T* Up, std::size_t e, T* R) const noexcept {
    const bool f = flag_[e] != 0;
    const real nu = dt_ / mesh_.dx();
    std::array<T, n1> FcL{}, FpL{}, FcR{}, FpR{};
    face(Um, U, flag_[left(e)] != 0, f, FcL.data(), FpL.data());
    face(U, Up, f, flag_[right(e)] != 0, FcR.data(), FpR.data());
    if (f) {
      std::array<T, nb> W{};
      subcells(U, W.data());
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t a = 0; a < n1; ++a) {
          T old{};
          if (b == 0) {
            real w0 = 0;
            for (std::size_t j = 0; j < n1; ++j) w0 += A_(a, j) * prev_[e * n1 + j];
            old = T{w0};
          } else {
            old = W[(b - 1) * n1 + a];
          }
          const T Fl = a == 0 ? FpL[b] : detail::rusanov(law_, W[b * n1 + a - 1], W[b * n1 + a]);
          const T Fr = a == N ? FpR[b] : detail::rusanov(law_, W[b * n1 + a], W[b * n1 + a + 1]);
          R[b * n1 + a] = W[b * n1 + a] - old + (nu * h_[b] / h_[a]) * (Fr - Fl);
        }
      return;
    }
    // --- DG rows: time part L_tau u - l^-(tau) u^n
    const auto& Lt = cheb::time_dg_operator<N>();
    for (std::size_t b = 0; b < n1; ++b)
      for (std::size_t a = 0; a < n1; ++a) {
        T s{};
        for (std::size_t k = 0; k < n1; ++k) s += Lt(b, k) * U[k * n1 + a];
        R[b * n1 + a] = s - T{lm_[b] * prev_[e * n1 + a]};
      }
    // --- volume: Pi_N d/dxi f(u), exact padded product, differentiate then project (C5)
    std::array<T, g1 * n1> half{};  // values in tau (g1) x coefficients in xi (n1)
    for (std::size_t kt = 0; kt < g1; ++kt)
      for (std::size_t a = 0; a < n1; ++a) {
        T s{};
        for (std::size_t b = 0; b < n1; ++b) s += Vg_(kt, b) * U[b * n1 + a];
        half[kt * n1 + a] = s;
      }
    std::array<T, g1 * g1> fl{};
    for (std::size_t kt = 0; kt < g1; ++kt)
      for (std::size_t kx = 0; kx < g1; ++kx) {
        T u{};
        for (std::size_t a = 0; a < n1; ++a) u += Vg_(kx, a) * half[kt * n1 + a];
        fl[kt * g1 + kx] = detail::law_flux(law_, u);
      }
    std::array<T, g1 * n1> vx{};  // values in tau x Pi_N d/dxi coefficients
    for (std::size_t kt = 0; kt < g1; ++kt)
      for (std::size_t a = 0; a < n1; ++a) {
        T s{};
        for (std::size_t kx = 0; kx < g1; ++kx) s += Ax_(a, kx) * fl[kt * g1 + kx];
        vx[kt * n1 + a] = s;
      }
    // --- faces: D^- = G_right - f(u(+1)), D^+ = f(u(-1)) - G_left
    std::array<T, n1> tR{}, tL{}, fR{}, fL{};
    xi_trace_t(U, +1, tR.data());
    xi_trace_t(U, -1, tL.data());
    trace_flux(tR.data(), fR.data());
    trace_flux(tL.data(), fL.data());
    for (std::size_t b = 0; b < n1; ++b) {
      const T Dm = FcR[b] - fR[b];
      const T Dp = fL[b] - FcL[b];
      for (std::size_t a = 0; a < n1; ++a) {
        T vol{};
        for (std::size_t kt = 0; kt < g1; ++kt) vol += At_(b, kt) * vx[kt * n1 + a];
        R[b * n1 + a] += nu * (vol + lp_[a] * Dm + lm_[a] * Dp);
      }
    }
  }

  Law law_;
  PeriodicMesh mesh_;
  real dt_ = 0, t_ = 0;
  std::vector<real> prev_;
  std::vector<char> flag_, enc_fv_;
  std::optional<real> lower_, upper_;
  mutable cheb::RangeCertifier cert2_, cert1_;
  std::array<real, n1> lp_{}, lm_{}, h_{};
  matrix<g1, n1> Vg_{};
  matrix<n1, g1> At_{}, Ax_{};
  matrix<n1, n1> A_{}, E_{}, Pc_{};
};

// ====================================================================== a-posteriori march
struct SubcellMarchOptions {
  SlabSystem::Preconditioner preconditioner = SlabSystem::Preconditioner::line;
  /// Keep the flags of the previous slab as the first guess and release elements whose
  /// slab-end polynomial is certified admissible (true), or start every slab unflagged.
  bool sticky = true;
  /// KINSOL options. The defaults are KINSOL's own tolerances (PLAN.md D16) with the
  /// pseudo-transient continuation fallback of the solver module switched on (D24).
  solver::KinsolOptions kinsol = [] {
    solver::KinsolOptions o;
    o.ptc.mode = solver::PtcMode::fallback;
    return o;
  }();
  /// D24 recovery of a candidate that more flags cannot repair (not converged with every
  /// element FV, or an inadmissible FV subcell value): one re-solve with PTC from the
  /// initial guess (PtcMode::only; same equations, same tests). On by default; skipped when
  /// the failed solve already ran PTC from the initial guess (the `fallback` mode above).
  bool ptc_retry = true;
  /// D24 opt-in: if the slab still fails, split it into two slabs of half the size, at most
  /// `max_subdivisions` levels deep. Path parameters: they change how a slab is reached,
  /// never what is accepted.
  bool halve_dt = false;
  int max_subdivisions = 5;
};

struct SubcellMarchStats {
  index_t slabs = 0;           ///< accepted slabs (sub-slabs of a subdivision count singly)
  long solves = 0;             ///< Newton solves (>= slabs; extra ones are re-solves)
  long newton = 0;             ///< nonlinear iterations, all solves
  long krylov = 0;             ///< Krylov iterations, all solves
  long failed_solves = 0;      ///< solves that did not converge
  long max_solves_per_slab = 0;
  long troubled_element_slabs = 0;  ///< sum over accepted slabs of the number of FV elements
  // detection, summed over all tested candidates (Detection)
  index_t refuted = 0;          ///< DG elements flagged: admissibility refuted (exact)
  index_t undecided = 0;        ///< DG elements flagged: certificate undecided (cost cap)
  index_t nonfinite = 0;        ///< elements with non-finite unknowns
  index_t fv_inadmissible = 0;  ///< FV elements with an inadmissible subcell value
  index_t dmp_violations = 0;   ///< reported: DG elements outside the domain-of-dependence range
  index_t dmp_undecided = 0;    ///< reported
  real dmp_max_excess = 0;      ///< reported: largest attained excess, accepted candidates
  index_t released = 0;
  // recovery (D24)
  long inadmissible_candidates = 0;  ///< converged candidates rejected as inadmissible
  long ptc_retries = 0;
  long subdivisions = 0;             ///< slabs split in two
  long start_undecided = 0;          ///< undecided certificates of the initial data (reported)
  /// System changes between solves (flags, start encoding, dt) that invalidated the held
  /// preconditioner and linearizations (KinsolOptions::reuse; SlabSystem::invalidate_linearization)
  long invalidations = 0;
  bool converged = true;  ///< every slab was accepted
  std::string first_failure;
  real max_mass_defect = 0;    ///< max |Delta mass - residual_mass(R)| over slabs (round-off)
  real max_residual_mass = 0;  ///< max |residual_mass(R)| over slabs (solver tolerance)
  real max_fnorm = 0;          ///< max ||R||_inf of the accepted slabs
};

namespace detail {

/// The system of the solver changes between solves: drop the held preconditioner and the
/// held linearizations (KinsolOptions::reuse, SlabSystem::invalidate_linearization).
inline void system_changed(solver::KinsolSolver& kin, const SlabSystem& sys) {
  kin.invalidate_preconditioner();
  sys.invalidate_linearization();
}

/// slab.set_flags(f), invalidating held linearizations if the flags change (FV rows).
template <ScalarLaw Law, std::size_t N>
void set_flags(solver::KinsolSolver& kin, const SlabSystem& sys, SubcellScalarSlab<Law, N>& slab,
               std::span<const char> f) {
  const auto old = slab.flags();
  const bool changed = !std::equal(f.begin(), f.end(), old.begin(), old.end());
  slab.set_flags(f);
  if (changed) system_changed(kin, sys);
}

/// slab.set_dt(h), invalidating held linearizations if dt changes.
template <ScalarLaw Law, std::size_t N>
void set_dt(solver::KinsolSolver& kin, const SlabSystem& sys, SubcellScalarSlab<Law, N>& slab,
            real h) {
  const bool changed = slab.dt() != h;
  slab.set_dt(h);
  if (changed) system_changed(kin, sys);
}

/// One slab of size slab.dt() with the a-posteriori loop; flags in/out. Returns true and
/// leaves the accepted candidate in U, or false (flags undefined, message in `why`).
template <ScalarLaw Law, std::size_t N>
bool subcell_slab_attempt(solver::KinsolSolver& kin, SlabSystem& sys,
                          SubcellScalarSlab<Law, N>& slab, const SubcellMarchOptions& mo,
                          std::vector<char>& flags, std::vector<real>& U, std::vector<real>& R,
                          SubcellMarchStats& st, std::string& why) {
  const std::size_t K = flags.size();
  long solves = 0;
  bool ptc_only = false, retried = false;
  auto finite = [](std::span<const real> v) {
    return std::all_of(v.begin(), v.end(), [](real x) { return std::isfinite(x); });
  };
  auto all_fv = [&] { return std::all_of(flags.begin(), flags.end(), [](char c) { return c != 0; }); };
  // Recovery of a candidate that flags cannot repair: one PTC-only re-solve (D24), unless
  // the failed solve already went through PTC from the initial guess (fallback mode).
  bool last_used_ptc = false;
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
    set_flags(kin, sys, slab, flags);
    slab.initial_guess(U);
    if (ptc_only) {
      solver::PtcOptions p = mo.kinsol.ptc;
      p.mode = solver::PtcMode::only;
      kin.set_ptc(p);
    }
    const solver::SolveResult r = kin.solve(U);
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
      // Detection on the last iterate (not a solution; its radius is that of the iterate).
      if (finite(U)) {
        const auto d = slab.detect(U);
        add = d.troubled;
        for (index_t w = 0; w < d.radius; ++w) {
          const std::vector<char> old = add;
          for (std::size_t e = 0; e < K; ++e)
            if (old[(e + 1) % K] != 0 || old[(e + K - 1) % K] != 0) add[e] = 1;
        }
      }
    } else {
      const auto d = slab.detect(U);
      st.refuted += d.refuted;
      st.undecided += d.undecided;
      st.nonfinite += d.nonfinite;
      st.fv_inadmissible += d.fv_inadmissible;
      st.dmp_violations += d.dmp_violations;
      st.dmp_undecided += d.dmp_undecided;
      // An FV element can be inadmissible because a DG neighbour of the same candidate is
      // (its trace enters the mixed face): flag the troubled DG elements first. Only when no
      // DG element is troubled is the candidate inadmissible beyond repair by flags.
      if (!d.any() && d.inadmissible()) {
        ++st.inadmissible_candidates;
        if (retry("inadmissible FV subcell values in " + std::to_string(d.fv_inadmissible) +
                  " element(s)"))
          continue;
        return false;
      }
      if (!d.any()) {
        sys.residual(U, R);
        real fn = 0;
        for (const real v : R) fn = std::max(fn, std::abs(v));
        st.max_fnorm = std::max(st.max_fnorm, fn);
        st.dmp_max_excess = std::max(st.dmp_max_excess, d.dmp_excess);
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
    if (!grew) std::fill(flags.begin(), flags.end(), char{1});  // last resort: all FV
  }
}

/// Advance by one slab of size h; on failure split it (opt-in, D24).
template <ScalarLaw Law, std::size_t N>
bool subcell_advance(solver::KinsolSolver& kin, SlabSystem& sys, SubcellScalarSlab<Law, N>& slab,
                     const SubcellMarchOptions& mo, std::vector<char>& flags, std::vector<real>& U,
                     std::vector<real>& R, SubcellMarchStats& st, real h, int level,
                     const std::function<void(std::span<const real>)>& on_slab) {
  const std::size_t K = flags.size();
  set_dt(kin, sys, slab, h);
  if (!mo.sticky) std::fill(flags.begin(), flags.end(), char{0});
  const std::vector<char> start = flags;
  std::string why;
  if (!subcell_slab_attempt(kin, sys, slab, mo, flags, U, R, st, why)) {
    flags = start;
    set_flags(kin, sys, slab, flags);
    if (mo.halve_dt && level < mo.max_subdivisions) {
      ++st.subdivisions;
      return subcell_advance(kin, sys, slab, mo, flags, U, R, st, h / 2, level + 1, on_slab) &&
             subcell_advance(kin, sys, slab, mo, flags, U, R, st, h / 2, level + 1, on_slab);
    }
    st.converged = false;
    st.first_failure = "slab at t = " + std::to_string(slab.time()) + ", dt = " +
                       std::to_string(h) + ": " + why;
    return false;
  }
  ++st.slabs;
  for (const char c : flags) st.troubled_element_slabs += c != 0 ? 1 : 0;
  if (on_slab) on_slab(U);
  sys.residual(U, R);
  const real m0 = slab.mass();
  const real dm_res = slab.residual_mass(R);
  slab.accept(U);
  const real dm = slab.mass() - m0;
  st.max_residual_mass = std::max(st.max_residual_mass, std::abs(dm_res));
  st.max_mass_defect = std::max(st.max_mass_defect, std::abs(dm - dm_res));
  if (mo.sticky) {
    const auto rel = slab.releasable();
    for (std::size_t e = 0; e < K; ++e)
      if (rel[e] != 0) {
        flags[e] = 0;
        ++st.released;
      }
    // released elements are DG data from now on
    set_flags(kin, sys, slab, flags);
    const auto enc = slab.start_encoding();
    if (!std::equal(enc.begin(), enc.end(), flags.begin(), flags.end())) system_changed(kin, sys);
    slab.mark_start_encoding(flags);
  }
  return true;
}

}  // namespace detail

/// March nsteps slabs of size dt with the a-posteriori troubled-cell loop:
///   solve with frozen flags -> detect -> flag the newly troubled DG elements -> re-solve.
/// Flags only grow within a slab attempt, so at most (elements + 1) solves are needed. A
/// candidate on which the solver fails flags what the detector finds on the last iterate,
/// widened by the domain of dependence (if nothing, everything). A candidate that flags
/// cannot repair (inadmissible FV subcell values, or no convergence with every element FV)
/// is never accepted: D24 recovery (PTC retry, then optional subdivision), else the march
/// stops with converged = false. Inadmissible slab-start data stop the march before the
/// first solve (input error).
template <ScalarLaw Law, std::size_t N>
SubcellMarchStats march_subcell(
    solver::Context& ctx, SubcellScalarSlab<Law, N>& slab, index_t nsteps, real dt,
    const SubcellMarchOptions& mo = {},
    const std::function<void(std::span<const real>)>& on_slab = {}) {
  expects(dt > 0, "march_subcell: dt > 0");
  SubcellMarchStats st;
  index_t und = 0;
  if (const index_t bad = slab.inadmissible_start(&und); bad > 0) {
    st.converged = false;
    st.first_failure = "inadmissible slab-start data in " + std::to_string(bad) + " element(s)";
    return st;
  }
  st.start_undecided = und;
  slab.set_dt(dt);
  SlabSystem sys;
  sys.add(slab);
  solver::KinsolSolver kin(ctx, sys.problem({mo.preconditioner, true}), mo.kinsol);
  const auto n = static_cast<std::size_t>(sys.size());
  std::vector<real> U(n), R(n);
  std::vector<char> flags(slab.flags().begin(), slab.flags().end());
  for (index_t s = 0; s < nsteps; ++s)
    if (!detail::subcell_advance(kin, sys, slab, mo, flags, U, R, st, dt, 0, on_slab)) break;
  slab.set_dt(dt);
  st.invalidations = sys.linearization_stats().invalidations;
  return st;
}

}  // namespace stdg::dg
