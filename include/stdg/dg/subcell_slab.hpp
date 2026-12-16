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
// therefore single valued and the scheme conservative for any flag pattern.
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

  /// Optional admissible range of u (physical admissibility, e.g. u >= 0): certified on the
  /// whole space-time element by the detector.
  void set_admissible_range(std::optional<real> lower, std::optional<real> upper) {
    lower_ = lower;
    upper_ = upper;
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

  /// Accept a converged slab: its tau = +1 trace becomes the slab-start data, with the
  /// encoding given by the flags it was solved with.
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
  /// Delta mass = residual_mass(R) exactly (round-off) for ANY iterate, because the face
  /// fluxes are single valued. DG rows: (dx/2) int int R; FV rows: (dx/2) sum_b sum_a h_a R.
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
  struct Detection {
    std::vector<char> troubled;  ///< newly troubled elements (among the unflagged ones)
    index_t admissibility = 0;   ///< admissible-range certificate failed
    index_t dmp_rough = 0;       ///< maximum principle violated and coefficients rough
    index_t dmp_smooth = 0;      ///< maximum principle violated but smooth: accepted
    index_t radius = 1;          ///< stencil radius used (elements)
    [[nodiscard]] bool any() const noexcept {
      return std::any_of(troubled.begin(), troubled.end(), [](char c) { return c != 0; });
    }
  };

  /// A-posteriori detection on a slab vector U solved with the current flags.
  /// `algebraic_error`: max-norm of the slab residual at U (units of u).
  [[nodiscard]] Detection detect(std::span<const real> U, real algebraic_error) const {
    Detection d;
    d.troubled.assign(ne(), 0);
    std::vector<real> lo(ne()), hi(ne());
    start_ranges(lo, hi);
    d.radius = radius(U);
    const auto r = static_cast<std::size_t>(d.radius);
    for (std::size_t e = 0; e < ne(); ++e) {
      if (flag_[e] != 0) continue;
      const auto Ue = U.subspan(e * nb, nb);
      if ((lower_ && cert2_.certify_above(Ue, *lower_) != cheb::Certificate::certified) ||
          (upper_ && cert2_.certify_below(Ue, *upper_) != cheb::Certificate::certified)) {
        d.troubled[e] = 1;
        ++d.admissibility;
        continue;
      }
      real m = std::numeric_limits<real>::infinity(), M = -m;
      for (std::size_t s = 0; s <= 2 * r && s < ne(); ++s) {
        const std::size_t q = (e + ne() - (r % ne()) + s) % ne();
        m = std::min(m, lo[q]);
        M = std::max(M, hi[q]);
      }
      const real delta = algebraic_error;
      if (cert2_.certify_above(Ue, m - delta) == cheb::Certificate::certified &&
          cert2_.certify_below(Ue, M + delta) == cheb::Certificate::certified)
        continue;
      if (decay_rough(Ue, n1, n1).rough) {
        d.troubled[e] = 1;
        ++d.dmp_rough;
      } else {
        ++d.dmp_smooth;
      }
    }
    return d;
  }

  /// Flagged elements whose slab-start polynomial (after accept) is a legitimate DG datum:
  /// admissible, inside the range of the data of itself and its two neighbours, not rough.
  [[nodiscard]] std::vector<char> releasable() const {
    std::vector<char> rel(ne(), 0);
    std::vector<real> lo(ne()), hi(ne());
    start_ranges(lo, hi);
    for (std::size_t e = 0; e < ne(); ++e) {
      if (flag_[e] == 0) continue;
      const auto c = std::span<const real>(prev_).subspan(e * n1, n1);
      const real m = std::min({lo[left(e)], lo[e], lo[right(e)]});
      const real M = std::max({hi[left(e)], hi[e], hi[right(e)]});
      const bool adm =
          (!lower_ || cert1_.certify_above(c, *lower_) == cheb::Certificate::certified) &&
          (!upper_ || cert1_.certify_below(c, *upper_) == cheb::Certificate::certified);
      // closed range test via the enclosure ends (the subcell values attain m and M)
      const bool in_range = cert1_.min(c).lo >= m - round_off(c) && cert1_.max(c).hi <= M + round_off(c);
      rel[e] = (adm && in_range && !decay_rough(c, n1).rough) ? 1 : 0;
    }
    return rel;
  }

  /// ceil(CFL): number of elements spanned by the physical domain of dependence of a slab,
  /// from the wave-speed bound at the padded nodes of U and of the slab-start data.
  [[nodiscard]] index_t radius(std::span<const real> U) const {
    real smax = 0;
    for (std::size_t e = 0; e < ne(); ++e) {
      for (std::size_t kt = 0; kt < g1; ++kt)
        for (std::size_t kx = 0; kx < g1; ++kx) {
          real u = 0;
          for (std::size_t b = 0; b < n1; ++b)
            for (std::size_t a = 0; a < n1; ++a) u += Vg_(kt, b) * Vg_(kx, a) * U[e * nb + b * n1 + a];
          smax = std::max(smax, law_.max_speed(u));
        }
      for (std::size_t kx = 0; kx < g1; ++kx) {
        real u = 0;
        for (std::size_t a = 0; a < n1; ++a) u += Vg_(kx, a) * prev_[e * n1 + a];
        smax = std::max(smax, law_.max_speed(u));
      }
    }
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

  /// Range of the slab-start data per element: subcell values (FV encoding) or the rigorous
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
  /// data became a legitimate DG datum (true), or start every slab unflagged (false).
  bool sticky = true;
  /// KINSOL options. The defaults are KINSOL's own tolerances (PLAN.md D16) with the
  /// pseudo-transient continuation fallback of the solver module switched on.
  solver::KinsolOptions kinsol = [] {
    solver::KinsolOptions o;
    o.ptc.mode = solver::PtcMode::fallback;
    return o;
  }();
};

struct SubcellMarchStats {
  index_t slabs = 0;
  long solves = 0;             ///< Newton solves (>= slabs; extra ones are re-solves)
  long newton = 0;             ///< nonlinear iterations, all solves
  long krylov = 0;             ///< Krylov iterations, all solves
  long failed_solves = 0;      ///< candidates rejected because the solver did not converge
  long max_solves_per_slab = 0;
  long troubled_element_slabs = 0;  ///< sum over slabs of the number of FV elements
  index_t admissibility = 0, dmp_rough = 0, dmp_smooth = 0, released = 0;
  bool converged = true;       ///< every slab was accepted
  std::string first_failure;
  real max_mass_defect = 0;    ///< max |Delta mass - residual_mass(R)| over slabs (round-off)
  real max_residual_mass = 0;  ///< max |residual_mass(R)| over slabs (solver tolerance)
  real max_fnorm = 0;          ///< max ||R||_inf of the accepted slabs
};

/// March nsteps slabs of size dt with the a-posteriori troubled-cell loop:
///   solve with frozen flags -> detect -> flag the new troubled elements -> re-solve.
/// Flags only grow within a slab, so at most (elements + 1) solves are needed; a candidate
/// on which the solver fails is treated as inadmissible (flag what the detector finds on
/// the last iterate, widened by the domain of dependence; if nothing, flag everything).
template <ScalarLaw Law, std::size_t N>
SubcellMarchStats march_subcell(
    solver::Context& ctx, SubcellScalarSlab<Law, N>& slab, index_t nsteps, real dt,
    const SubcellMarchOptions& mo = {},
    const std::function<void(std::span<const real>)>& on_slab = {}) {
  slab.set_dt(dt);
  SlabSystem sys;
  sys.add(slab);
  solver::KinsolSolver kin(ctx, sys.problem({mo.preconditioner, true}), mo.kinsol);
  const auto n = static_cast<std::size_t>(sys.size());
  const auto K = static_cast<std::size_t>(slab.elements());
  std::vector<real> U(n), R(n);
  std::vector<char> flags(K, 0);
  SubcellMarchStats st;
  auto finite = [](std::span<const real> v) {
    return std::all_of(v.begin(), v.end(), [](real x) { return std::isfinite(x); });
  };
  for (index_t s = 0; s < nsteps; ++s) {
    if (!mo.sticky) std::fill(flags.begin(), flags.end(), char{0});
    long solves = 0;
    bool accepted = false;
    while (!accepted) {
      slab.set_flags(flags);
      slab.initial_guess(U);
      const solver::SolveResult r = kin.solve(U);
      ++solves;
      ++st.solves;
      st.newton += r.stats.nonlinear_iterations;
      st.krylov += r.stats.linear_iterations;
      const bool all = std::all_of(flags.begin(), flags.end(), [](char c) { return c != 0; });
      std::vector<char> add(K, 0);
      if (!r.converged()) {
        ++st.failed_solves;
        if (all) {
          st.converged = false;
          st.first_failure = r.message;
          return st;
        }
        if (finite(U)) {
          const auto d = slab.detect(U, 0.0);
          add = d.troubled;
          for (index_t w = 0; w < d.radius; ++w) {
            const std::vector<char> old = add;
            for (std::size_t e = 0; e < K; ++e)
              if (old[(e + 1) % K] != 0 || old[(e + K - 1) % K] != 0) add[e] = 1;
          }
        }
      } else {
        sys.residual(U, R);
        real fn = 0;
        for (const real v : R) fn = std::max(fn, std::abs(v));
        const auto d = slab.detect(U, fn);
        st.admissibility += d.admissibility;
        st.dmp_rough += d.dmp_rough;
        st.dmp_smooth += d.dmp_smooth;
        if (!d.any()) {
          st.max_fnorm = std::max(st.max_fnorm, fn);
          accepted = true;
          break;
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
    st.max_solves_per_slab = std::max(st.max_solves_per_slab, solves);
    ++st.slabs;
    for (const char c : flags) st.troubled_element_slabs += c != 0 ? 1 : 0;
    if (on_slab) on_slab(U);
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
      slab.set_flags(flags);
      slab.mark_start_encoding(flags);
    }
  }
  return st;
}

}  // namespace stdg::dg
