#pragma once
// Implicit space-time Chebyshev DG slab for a 1D scalar conservation law on a periodic
// uniform mesh. Owner: WP L0-D (issue #4). Design and formulas: docs/dg.md.
//
// Element K_i x [t^n, t^n + dt], x = x_i + (dx/2) xi, t = t^n + (dt/2)(1 + tau). Unknowns:
// Chebyshev coefficients U_i[b (N+1) + a] of T_a(xi) T_b(tau) (element-blocked, xi fastest).
// Residual (strong form multiplied by dt/2, nu = dt/dx):
//
//   R_i = L_tau U_i - l^-(tau) u_i^n(xi)
//       + nu [ V_i + l^+(xi) D^-_{i+1/2}(tau) + l^-(xi) D^+_{i-1/2}(tau) ],
//   L_tau = d/dtau + l^-(tau) ev_{tau=-1},
//
// with u_i^n the slab-end trace of the previous slab (upwind time coupling) and the
// Legendre-test lifting vectors l^+- of stdg/cheb/lifting.hpp. Volume term V and the
// fluctuations D^-+ are:
//   * VolumeIntegration::projection (default, issue #29 item 3; flux_degree p >= 1):
//       V = Pi_N d_xi f(u) with f(u) in P_{pN} x P_{pN} formed exactly,
//       D^- = Pi_N^tau [G - f(u_L)],  D^+ = Pi_N^tau [f(u_R) - G],
//     where u_L, u_R are the exact state traces. Integrating d_xi f by parts shows that this
//     is the weak form with exact integration; Pi_N^tau G is exact when G is polynomial in
//     tau (Rusanov with FaceSpeed::slab_max), and CGL-interpolated otherwise.
//   * VolumeIntegration::interpolation (CGL collocation, PLAN.md D3, the P0 prototype):
//       V = d_xi I_N f(u),  D^-+ = I_N^tau [...] at the tau-CGL nodes.
// Both are conservative: sum_i int u_i dx changes by (dx/2) sum_i int int R_i, i.e. by
// round-off at a converged slab (tested).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/operators.hpp"
#include "stdg/dg/scalar_law.hpp"
#include "stdg/dg/slab_system.hpp"

namespace stdg::dg {

enum class VolumeIntegration {
  projection,     ///< exact flux, L^2 projection Pi_N (issue #29); needs a polynomial flux
  interpolation,  ///< CGL interpolation I_N (collocation + DCT)
};

enum class NumericalFlux {
  rusanov,  ///< G = (f_L + f_R)/2 - s (u_R - u_L)/2
  godunov,  ///< exact Riemann flux (law must provide godunov()); collocated in tau
};

enum class FaceSpeed {
  slab_max,   ///< one Rusanov speed per face and slab (max over tau-CGL nodes): G polynomial
  pointwise,  ///< s(tau_k) = max(|f'(u_L)|, |f'(u_R)|) at each tau-CGL node, I_N^tau
};

struct SlabOptions {
  VolumeIntegration volume = VolumeIntegration::projection;
  NumericalFlux flux = NumericalFlux::rusanov;
  FaceSpeed speed = FaceSpeed::slab_max;
};

/// Uniform periodic mesh of [x0, x0 + length].
struct PeriodicMesh {
  index_t elements = 0;
  real length = 1.0;
  real x0 = 0.0;
  [[nodiscard]] real dx() const noexcept { return length / static_cast<real>(elements); }
  /// Physical coordinate of reference point xi in element e.
  [[nodiscard]] real x(index_t e, real xi) const noexcept {
    return x0 + (static_cast<real>(e) + 0.5 * (1.0 + xi)) * dx();
  }
};

namespace detail {

/// out(R x T) = A(R x C) in(C x T) along the fastest axis (xi) of a (C x T) array:
/// adapter from dynamic spans to cheb::apply_axis_into (NaN/Inf propagate, no allocation).
template <std::size_t R, std::size_t C, std::size_t T>
void apply_xi(const matrix<R, C>& A, std::span<const real> in, std::span<real> out) {
  cheb::apply_axis_into<0, C, T>(A, std::span<const real, C * T>(in.data(), C * T),
                                 std::span<real, R * T>(out.data(), R * T));
}

/// out(X x R) = A(R x C) applied along the slow axis (tau) of in(X x C).
template <std::size_t R, std::size_t C, std::size_t X>
void apply_tau(const matrix<R, C>& A, std::span<const real> in, std::span<real> out) {
  cheb::apply_axis_into<1, X, C>(A, std::span<const real, X * C>(in.data(), X * C),
                                 std::span<real, X * R>(out.data(), X * R));
}

template <std::size_t R, std::size_t K, std::size_t C>
matrix<R, C> mat_mul(const matrix<R, K>& A, const matrix<K, C>& B) {
  return cheb::multiply(A, B);
}

}  // namespace detail

/// Space-time DG slab component for a scalar law (one KINSOL block per element).
template <ScalarLaw Law, std::size_t N>
class ScalarSlab final : public SlabComponent {
public:
  static_assert(N >= 1);
  static constexpr std::size_t n1 = N + 1;
  static constexpr std::size_t nb = n1 * n1;  ///< unknowns per element = block size
  /// Degree of the grid on which the volume flux is formed: pN (projection), N (interp.).
  static constexpr std::size_t G = Law::flux_degree >= 1 ? Law::flux_degree * N : N;
  static constexpr std::size_t g1 = G + 1;
  /// Degree of the padded tau-grid for NON-polynomial face terms (Godunov flux, pointwise
  /// Rusanov dissipation) in projection mode, issue #29 amendment: Pi_N I_M with
  /// M >= max(pN, 2N+1). In interpolation mode those terms use the N-grid (I_N).
  static constexpr std::size_t Mf = G > 2 * N + 1 ? G : 2 * N + 1;
  static constexpr std::size_t mf1 = Mf + 1;

  ScalarSlab(Law law, PeriodicMesh mesh, SlabOptions opt = {})
      : law_(law), mesh_(mesh), opt_(opt), prev_(static_cast<std::size_t>(mesh.elements) * n1) {
    expects(mesh.elements >= 2, "ScalarSlab: at least 2 elements");
    expects(mesh.length > 0, "ScalarSlab: length > 0");
    if (opt_.volume == VolumeIntegration::projection)
      expects(Law::flux_degree >= 1, "ScalarSlab: projection needs a polynomial flux");
    if (opt_.flux == NumericalFlux::godunov) {
      if constexpr (!ScalarLawWithGodunov<Law>)
        throw contract_violation("ScalarSlab: law has no Godunov flux");
    }
    build_operators();
  }

  // ---------------------------------------------------------------- setup / state
  [[nodiscard]] const Law& law() const noexcept { return law_; }
  [[nodiscard]] const PeriodicMesh& mesh() const noexcept { return mesh_; }
  [[nodiscard]] const SlabOptions& options() const noexcept { return opt_; }
  [[nodiscard]] index_t elements() const noexcept { return mesh_.elements; }
  [[nodiscard]] real dt() const noexcept { return dt_; }
  [[nodiscard]] real time() const noexcept { return t_; }
  void set_dt(real dt) {
    expects(dt > 0, "ScalarSlab::set_dt: dt > 0");
    dt_ = dt;
  }

  /// Previous-slab end trace (xi coefficients, n1 per element): the current solution u^n.
  [[nodiscard]] std::span<const real> trace() const noexcept { return prev_; }
  [[nodiscard]] std::span<const real> trace(index_t e) const noexcept {
    return std::span<const real>(prev_).subspan(static_cast<std::size_t>(e) * n1, n1);
  }

  /// u^0 = I_N u0 (CGL interpolation per element).
  void set_initial_interpolate(const std::function<real(real)>& u0, real t0 = 0) {
    const auto& x = cheb::cgl_nodes<N>();
    const auto& W = cheb::values_to_coeffs_matrix<N>();
    for (index_t e = 0; e < elements(); ++e) {
      std::array<real, n1> v{};
      for (std::size_t k = 0; k < n1; ++k) v[k] = u0(mesh_.x(e, x[k]));
      const auto c = cheb::matvec(W, v);
      std::copy(c.begin(), c.end(), prev_.begin() + static_cast<std::ptrdiff_t>(off1(e)));
    }
    t_ = t0;
  }

  /// u^0 = Pi_N I_64 u0: L^2 projection of a degree-64 interpolant (spectrally close to
  /// Pi_N u0 for smooth data; a non-polynomial u0 needs some sampling).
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
    t_ = t0;
  }

  /// Set u^n directly (xi coefficients, n1 per element).
  void set_trace(std::span<const real> tr, real t) {
    expects(tr.size() == prev_.size(), "ScalarSlab::set_trace: size");
    std::copy(tr.begin(), tr.end(), prev_.begin());
    t_ = t;
  }

  /// Initial guess for the slab: u^n extended constantly in time.
  void initial_guess(std::span<real> U) const {
    expects(U.size() == static_cast<std::size_t>(size()), "ScalarSlab::initial_guess: size");
    std::fill(U.begin(), U.end(), 0.0);
    for (index_t e = 0; e < elements(); ++e)
      for (std::size_t a = 0; a < n1; ++a) U[off(e) + a] = prev_[off1(e) + a];
  }

  /// Accept a converged slab: u^{n+1} = U(., tau = 1), t += dt.
  void accept(std::span<const real> U) {
    expects(U.size() == static_cast<std::size_t>(size()), "ScalarSlab::accept: size");
    for (index_t e = 0; e < elements(); ++e) {
      const auto tr = tau_end_trace<N>(U.subspan(off(e), nb));
      std::copy(tr.begin(), tr.end(), prev_.begin() + static_cast<std::ptrdiff_t>(off1(e)));
    }
    t_ += dt_;
  }

  // ---------------------------------------------------------------- SlabComponent
  [[nodiscard]] index_t size() const override {
    return mesh_.elements * static_cast<index_t>(nb);
  }
  [[nodiscard]] std::vector<index_t> block_sizes() const override {
    return std::vector<index_t>(static_cast<std::size_t>(mesh_.elements),
                                static_cast<index_t>(nb));
  }
  void residual(const SlabState& u, index_t self, std::span<real> r) const override {
    residual(u.of(self), r);
  }
  void block_jacobian(const SlabState& u, index_t self, solver::BlockJacobi& P,
                      index_t first_block) const override {
    const auto U = u.of(self);
    for (index_t e = 0; e < elements(); ++e) element_jacobian(U, e, P.block(first_block + e));
  }
  [[nodiscard]] LineShape line_shape() const override {
    return {elements() >= 3, true};
  }
  void line_jacobian(const SlabState& u, index_t self, BlockTridiagonal& T) const override {
    const auto U = u.of(self);
    for (index_t e = 0; e < elements(); ++e) {
      element_jacobian(U, e, T.diag(e));
      element_coupling(U, e, -1, T.lower(e));
      element_coupling(U, e, +1, T.upper(e));
    }
  }
  bool jacobian_times_vector(const SlabState& u, const SlabState& v, index_t self,
                             std::span<real> jv) const override {
    tangent(u.of(self), v.of(self), jv);
    return true;
  }
  /// KINSOL scaling (PLAN.md D16: default tolerances, scaling from the discretization).
  ///   u_scale = 1/s,  s = max(|u^n|, |U0|) over the slab (state magnitude; scsteptol =
  ///                    uround^(2/3) is then a relative Newton step of 3.7e-11);
  ///   f_scale_e = uround^(1/3) / rho_e,  rho_e = gamma_nb ||J_e||_inf s,
  /// where J_e is the exact element block at U0, gamma_n = n u / (1 - n u), u = eps/2 the
  /// unit roundoff and uround = eps KINSOL's constant.
  /// rho_e is the standard a priori bound of the rounding error of evaluating a residual
  /// with terms of size |J_e| |U| (inner dimension nb; N.J. Higham, "Accuracy and
  /// Stability of Numerical Algorithms", 2nd ed., SIAM 2002, Ch. 3). The default
  /// fnormtol = uround^(1/3) therefore stops exactly when |R_i| <= rho_e: the slab equations
  /// hold to the accuracy with which they can be evaluated. No tolerance is chosen.
  void scaling(const SlabState& u0, index_t self, std::span<real> u_scale,
               std::span<real> f_scale) const override {
    const auto U = u0.of(self);
    real smag = 0;
    for (const real x : prev_) smag = std::max(smag, std::abs(x));
    for (const real x : U) smag = std::max(smag, std::abs(x));
    if (!(smag > 0)) smag = 1;  // zero data: any scale; residual then measured absolutely
    std::fill(u_scale.begin(), u_scale.end(), 1 / smag);
    constexpr real u = std::numeric_limits<real>::epsilon() / 2;
    constexpr real gamma = static_cast<real>(nb) * u / (1 - static_cast<real>(nb) * u);
    // KINSOL's uround is the machine epsilon (SUN_UNIT_ROUNDOFF = DBL_EPSILON).
    const real fnormtol = std::cbrt(std::numeric_limits<real>::epsilon());
    std::vector<real> B(nb * nb);
    for (index_t e = 0; e < elements(); ++e) {
      element_jacobian(U, e, B);
      real nrm = 0;
      for (std::size_t r = 0; r < nb; ++r) {
        real row = 0;
        for (std::size_t c = 0; c < nb; ++c) row += std::abs(B[r * nb + c]);
        nrm = std::max(nrm, row);
      }
      const real rho = gamma * nrm * smag;
      std::fill_n(f_scale.begin() + static_cast<std::ptrdiff_t>(off(e)), nb, fnormtol / rho);
    }
  }

  // ---------------------------------------------------------------- kernels
  /// r <- R(U).
  void residual(std::span<const real> U, std::span<real> r) const {
    check_sizes(U, r);
    const std::size_t ne = static_cast<std::size_t>(elements());
    std::vector<series<N>> Dm(ne), Dp(ne);  // at face j = right face of element j
    for (std::size_t j = 0; j < ne; ++j) {
      const auto uL = xi_trace<N>(elem(U, j), +1);
      const auto uR = xi_trace<N>(elem(U, (j + 1) % ne), -1);
      face_residual(uL, uR, Dm[j], Dp[j]);
    }
    for (std::size_t i = 0; i < ne; ++i) {
      auto Ri = r.subspan(i * nb, nb);
      const auto Ui = elem(U, i);
      time_part(Ui, Ri);
      for (std::size_t a = 0; a < n1; ++a)
        for (std::size_t b = 0; b < n1; ++b) Ri[b * n1 + a] -= lm_[b] * prev_[i * n1 + a];
      element_coeffs<N> V{};
      volume(Ui, V);
      add_space(Ri, V, Dm[i], Dp[(i + ne - 1) % ne]);
    }
  }

  /// jv <- R'(U) V (exact directional derivative).
  void tangent(std::span<const real> U, std::span<const real> V, std::span<real> jv) const {
    check_sizes(U, jv);
    expects(V.size() == U.size(), "ScalarSlab::tangent: size");
    const std::size_t ne = static_cast<std::size_t>(elements());
    std::vector<series<N>> dDm(ne), dDp(ne);
    for (std::size_t j = 0; j < ne; ++j) {
      const std::size_t k = (j + 1) % ne;
      FaceLin fl;
      linearize_face(xi_trace<N>(elem(U, j), +1), xi_trace<N>(elem(U, k), -1), fl);
      face_tangent(fl, xi_trace<N>(elem(V, j), +1), xi_trace<N>(elem(V, k), -1), dDm[j], dDp[j]);
    }
    for (std::size_t i = 0; i < ne; ++i) {
      auto Ji = jv.subspan(i * nb, nb);
      time_part(elem(V, i), Ji);
      VolLin vl;
      linearize_volume(elem(U, i), vl);
      element_coeffs<N> dV{};
      volume_tangent(vl, elem(V, i), dV);
      add_space(Ji, dV, dDm[i], dDp[(i + ne - 1) % ne]);
    }
  }

  /// Exact diagonal block dR_e/dU_e, row-major nb x nb (column c = response to unit
  /// coefficient c of element e).
  void element_jacobian(std::span<const real> U, index_t e, std::span<real> block) const {
    expects(block.size() == nb * nb, "ScalarSlab::element_jacobian: block size");
    const std::size_t ne = static_cast<std::size_t>(elements());
    const auto i = static_cast<std::size_t>(e);
    const auto Ui = elem(U, i);
    VolLin vl;
    linearize_volume(Ui, vl);
    FaceLin right, left;  // face i+1/2 (element i is its left state), face i-1/2 (right state)
    linearize_face(xi_trace<N>(Ui, +1), xi_trace<N>(elem(U, (i + 1) % ne), -1), right);
    linearize_face(xi_trace<N>(elem(U, (i + ne - 1) % ne), +1), xi_trace<N>(Ui, -1), left);
    const series<N> zero{};
    element_coeffs<N> E{}, col{}, dV{};
    for (std::size_t c = 0; c < nb; ++c) {
      E.fill(0);
      E[c] = 1;
      time_part(E, col);
      volume_tangent(vl, E, dV);
      series<N> dDm{}, dDp{}, tmp{};
      face_tangent(right, xi_trace<N>(E, +1), zero, dDm, tmp);
      face_tangent(left, zero, xi_trace<N>(E, -1), tmp, dDp);
      add_space(col, dV, dDm, dDp);
      for (std::size_t rr = 0; rr < nb; ++rr) block[rr * nb + c] = col[rr];
    }
  }

  /// Exact coupling block dR_e/dU_{e+side} (side = -1: left neighbour, +1: right), row-major
  /// nb x nb. It acts only through the neighbour's face trace (rank <= N+1, T1 Prop. 5.2).
  void element_coupling(std::span<const real> U, index_t e, int side, std::span<real> block) const {
    expects(block.size() == nb * nb, "ScalarSlab::element_coupling: block size");
    expects(side == -1 || side == 1, "ScalarSlab::element_coupling: side = +-1");
    const std::size_t ne = static_cast<std::size_t>(elements());
    const auto i = static_cast<std::size_t>(e);
    const real nu = dt_ / mesh_.dx();
    FaceLin fl;
    if (side > 0)
      linearize_face(xi_trace<N>(elem(U, i), +1), xi_trace<N>(elem(U, (i + 1) % ne), -1), fl);
    else
      linearize_face(xi_trace<N>(elem(U, (i + ne - 1) % ne), +1), xi_trace<N>(elem(U, i), -1), fl);
    const series<N> zero{};
    element_coeffs<N> E{};
    for (std::size_t c = 0; c < nb; ++c) {
      E.fill(0);
      E[c] = 1;
      series<N> dDm{}, dDp{};
      if (side > 0)
        face_tangent(fl, zero, xi_trace<N>(E, -1), dDm, dDp);  // neighbour is the right state
      else
        face_tangent(fl, xi_trace<N>(E, +1), zero, dDm, dDp);  // neighbour is the left state
      for (std::size_t b = 0; b < n1; ++b)
        for (std::size_t a = 0; a < n1; ++a)
          block[(b * n1 + a) * nb + c] = nu * (side > 0 ? lp_[a] * dDm[b] : lm_[a] * dDp[b]);
    }
  }

  // ---------------------------------------------------------------- diagnostics
  /// int u^n dx over the domain (exact).
  [[nodiscard]] real mass() const noexcept {
    constexpr auto w = cheb::integral_weights<n1>();
    real s = 0;
    for (std::size_t k = 0; k < prev_.size(); ++k) s += w[k % n1] * prev_[k];
    return 0.5 * mesh_.dx() * s;
  }
  /// (dx/2) sum_i int int R_i: the change of mass() produced by accept(U) when R = R(U).
  [[nodiscard]] real residual_mass(std::span<const real> R) const {
    real s = 0;
    for (index_t e = 0; e < elements(); ++e) s += element_integral<N>(R.subspan(off(e), nb));
    return 0.5 * mesh_.dx() * s;
  }

  /// int_{-1}^{1} Phi_j dtau of the numerical flux at face j (right face of element j),
  /// evaluated from the left, P f(u_L) + D^-, and from the right, P f(u_R) - D^+, where P is
  /// the representation of the volume flux traces (T1 hypothesis (H): both must agree).
  [[nodiscard]] std::pair<real, real> face_flux_integrals(std::span<const real> U,
                                                          index_t j) const {
    const std::size_t ne = static_cast<std::size_t>(elements());
    const auto jj = static_cast<std::size_t>(j);
    const auto uL = xi_trace<N>(elem(U, jj), +1);
    const auto uR = xi_trace<N>(elem(U, (jj + 1) % ne), -1);
    series<N> Dm{}, Dp{};
    face_residual(uL, uR, Dm, Dp);
    std::array<real, g1> fL{}, fR{};
    face_grid(uL, fL);
    face_grid(uR, fR);
    for (std::size_t k = 0; k < g1; ++k) {
      fL[k] = law_.flux(fL[k]);
      fR[k] = law_.flux(fR[k]);
    }
    const auto PfL = project_face(fL);
    const auto PfR = project_face(fR);
    constexpr auto w = cheb::integral_weights<n1>();
    real left = 0, right = 0;
    for (std::size_t b = 0; b < n1; ++b) {
      left += w[b] * (PfL[b] + Dm[b]);
      right += w[b] * (PfR[b] - Dp[b]);
    }
    return {left, right};
  }

  /// L^2 error of u^n against exact(x), Clenshaw-Curtis on Q+1 = 49 CGL points per element.
  [[nodiscard]] real l2_error(const std::function<real(real)>& exact) const {
    constexpr std::size_t Q = 48;
    const auto& V = padded_vandermonde<N, Q>();
    const auto& w = cc_weights<Q>();
    const auto& x = cheb::cgl_nodes<Q>();
    real s = 0;
    for (index_t e = 0; e < elements(); ++e) {
      const auto tr = trace(e);
      for (std::size_t k = 0; k <= Q; ++k) {
        real uh = 0;
        for (std::size_t a = 0; a < n1; ++a) uh += V(k, a) * tr[a];
        const real d = uh - exact(mesh_.x(e, x[k]));
        s += w[k] * d * d;
      }
    }
    return std::sqrt(0.5 * mesh_.dx() * s);
  }

  /// Squared space-time L^2 error over the slab [t, t + dt] of the slab solution U
  /// (call before accept(U)), Clenshaw-Curtis with 25 x 25 points per element.
  [[nodiscard]] real slab_l2_error_sq(std::span<const real> U,
                                      const std::function<real(real, real)>& exact) const {
    constexpr std::size_t Q = 24;
    const auto& V = padded_vandermonde<N, Q>();
    const auto& w = cc_weights<Q>();
    const auto& x = cheb::cgl_nodes<Q>();
    std::array<real, n1 * (Q + 1)> tmp{};
    std::array<real, (Q + 1) * (Q + 1)> val{};
    real s = 0;
    for (index_t e = 0; e < elements(); ++e) {
      detail::apply_xi<Q + 1, n1, n1>(V, U.subspan(off(e), nb), tmp);
      detail::apply_tau<Q + 1, n1, Q + 1>(V, tmp, val);
      for (std::size_t b = 0; b <= Q; ++b) {
        const real t = t_ + 0.5 * dt_ * (1 + x[b]);
        for (std::size_t a = 0; a <= Q; ++a) {
          const real d = val[b * (Q + 1) + a] - exact(mesh_.x(e, x[a]), t);
          s += w[a] * w[b] * d * d;
        }
      }
    }
    return 0.25 * mesh_.dx() * dt_ * s;
  }

private:
  struct VolLin {
    std::array<real, g1 * g1> df{};  ///< f'(u) on the G-grid
  };
  struct FaceLin {
    std::array<real, g1> dfL{}, dfR{};  ///< f'(u_L), f'(u_R) on the tau G-grid (flux traces)
    std::array<real, n1> uL{}, uR{};    ///< traces at the tau N-grid (slab-max speed)
    // non-polynomial terms, on the tau grid of nonpoly_values (Mf-grid or N-grid)
    std::array<real, mf1> qL{}, qR{};            ///< traces
    std::array<real, mf1> fqL{}, fqR{};          ///< f'(u_L), f'(u_R)
    std::array<real, mf1> s{}, ds_dL{}, ds_dR{};  ///< pointwise speed and derivatives
    std::array<real, mf1> gL{}, gR{};            ///< Godunov dG/du_L, dG/du_R
    series<N> du{};                     ///< u_R - u_L (series)
    real smax = 0;                      ///< slab-max speed (over the tau N-grid)
    std::size_t kmax = 0;               ///< N-grid node attaining smax
    bool max_left = true;               ///< ... on the left (true) or right state
  };

  [[nodiscard]] std::size_t off(index_t e) const noexcept { return static_cast<std::size_t>(e) * nb; }
  [[nodiscard]] std::size_t off1(index_t e) const noexcept { return static_cast<std::size_t>(e) * n1; }
  [[nodiscard]] static std::span<const real> elem(std::span<const real> U, std::size_t e) noexcept {
    return U.subspan(e * nb, nb);
  }
  void check_sizes(std::span<const real> U, std::span<real> r) const {
    expects(U.size() == static_cast<std::size_t>(size()) && r.size() == U.size(),
            "ScalarSlab: vector sizes");
  }

  template <std::size_t Q>
  static const std::array<real, Q + 1>& cc_weights() {
    // Clenshaw-Curtis weights w_k = sum_n W(n, k) int T_n (exact for degree <= Q).
    static const std::array<real, Q + 1> w = [] {
      std::array<real, Q + 1> r{};
      const auto& W = cheb::values_to_coeffs_matrix<Q>();
      constexpr auto I = cheb::integral_weights<Q + 1>();
      for (std::size_t k = 0; k <= Q; ++k)
        for (std::size_t n = 0; n <= Q; ++n) r[k] += W(n, k) * I[n];
      return r;
    }();
    return w;
  }

  void build_operators() {
    const auto& lp = cheb::lift_plus<N>();
    const auto& lm = cheb::lift_minus<N>();
    std::copy(lp.begin(), lp.end(), lp_.begin());
    std::copy(lm.begin(), lm.end(), lm_.begin());
    Vg_ = padded_vandermonde<N, G>();
    Vf_ = padded_vandermonde<N, Mf>();
    Pf_ = detail::mat_mul(l2_projection_matrix<Mf, N>(), cheb::values_to_coeffs_matrix<Mf>());
    // A_tau = Pi_{G->N} W_G (projection) or W_N (interpolation, G may still be > N when the
    // law is polynomial; then the grid is the N-grid).
    if (opt_.volume == VolumeIntegration::projection) {
      const auto& W = cheb::values_to_coeffs_matrix<G>();
      const auto& P = l2_projection_matrix<G, N>();
      At_ = detail::mat_mul(P, W);
      Ax_ = detail::mat_mul(P, detail::mat_mul(cheb::derivative_matrix<G>(), W));
    }
  }

  [[nodiscard]] bool projection() const noexcept {
    return opt_.volume == VolumeIntegration::projection;
  }

  // R <- L_tau U
  static void time_part(std::span<const real> U, std::span<real> R) {
    detail::apply_tau<n1, n1, n1>(cheb::time_dg_operator<N>(), U, R);
  }

  // R += nu [V + l^+(xi) Dm(tau) + l^-(xi) Dp(tau)]
  void add_space(std::span<real> R, const element_coeffs<N>& V, const series<N>& Dm,
                 const series<N>& Dp) const noexcept {
    const real nu = dt_ / mesh_.dx();
    for (std::size_t b = 0; b < n1; ++b)
      for (std::size_t a = 0; a < n1; ++a)
        R[b * n1 + a] += nu * (V[b * n1 + a] + lp_[a] * Dm[b] + lm_[a] * Dp[b]);
  }

  // ------------------------------------------------ volume term
  void volume(std::span<const real> U, element_coeffs<N>& Vout) const {
    if (projection()) {
      std::array<real, g1 * g1> v{};
      grid_values<G>(Vg_, U, v);
      for (auto& x : v) x = law_.flux(x);
      from_grid_projected(v, Vout);
    } else {
      std::array<real, nb> v{};
      grid_values<N>(cheb::coeffs_to_values_matrix<N>(), U, v);
      for (auto& x : v) x = law_.flux(x);
      from_grid_interp(v, Vout);
    }
  }
  void linearize_volume(std::span<const real> U, VolLin& vl) const {
    if (projection()) {
      grid_values<G>(Vg_, U, vl.df);
      for (std::size_t k = 0; k < g1 * g1; ++k) vl.df[k] = law_.flux_derivative(vl.df[k]);
    } else {
      std::array<real, nb> v{};
      grid_values<N>(cheb::coeffs_to_values_matrix<N>(), U, v);
      for (std::size_t k = 0; k < nb; ++k) vl.df[k] = law_.flux_derivative(v[k]);
    }
  }
  void volume_tangent(const VolLin& vl, std::span<const real> dU, element_coeffs<N>& Vout) const {
    if (projection()) {
      std::array<real, g1 * g1> v{};
      grid_values<G>(Vg_, dU, v);
      for (std::size_t k = 0; k < g1 * g1; ++k) v[k] *= vl.df[k];
      from_grid_projected(v, Vout);
    } else {
      std::array<real, nb> v{};
      grid_values<N>(cheb::coeffs_to_values_matrix<N>(), dU, v);
      for (std::size_t k = 0; k < nb; ++k) v[k] *= vl.df[k];
      from_grid_interp(v, Vout);
    }
  }
  template <std::size_t M>
  static void grid_values(const matrix<M + 1, n1>& V, std::span<const real> U,
                          std::span<real> out) {
    std::array<real, (M + 1) * n1> tmp{};
    detail::apply_xi<M + 1, n1, n1>(V, U, tmp);
    detail::apply_tau<M + 1, n1, M + 1>(V, tmp, out);
  }
  // V = Pi_N d_xi (coefficients of the G-grid values), both axes projected.
  void from_grid_projected(std::span<const real> v, element_coeffs<N>& Vout) const {
    std::array<real, g1 * n1> tmp{};
    detail::apply_tau<n1, g1, g1>(At_, v, tmp);
    detail::apply_xi<n1, g1, n1>(Ax_, tmp, Vout);
  }
  // V = d_xi I_N (values on the N-grid).
  static void from_grid_interp(std::span<const real> v, element_coeffs<N>& Vout) {
    static const auto DW =
        detail::mat_mul(cheb::derivative_matrix<N>(), cheb::values_to_coeffs_matrix<N>());
    std::array<real, nb> tmp{};
    detail::apply_tau<n1, n1, n1>(cheb::values_to_coeffs_matrix<N>(), v, tmp);
    detail::apply_xi<n1, n1, n1>(DW, tmp, Vout);
  }

  // ------------------------------------------------ face terms
  // Series of (1/2)(g_R - g_L) from tau-grid values (projected or interpolated).
  void half_difference(const std::array<real, g1>& gL, const std::array<real, g1>& gR,
                       series<N>& out) const noexcept {
    std::array<real, g1> d{};
    for (std::size_t k = 0; k < g1; ++k) d[k] = 0.5 * (gR[k] - gL[k]);
    out = project_face(d);
  }
  // tau-grid values of the trace series t on the flux grid (G-grid or N-grid).
  void face_grid(const series<N>& t, std::array<real, g1>& out) const noexcept {
    out.fill(0);
    if (projection()) {
      out = cheb::matvec(Vg_, t);
    } else {
      const auto v = cheb::matvec(cheb::coeffs_to_values_matrix<N>(), t);
      std::copy(v.begin(), v.end(), out.begin());
    }
  }

  /// Values of a tau-series on the grid of the non-polynomial face terms: the padded
  /// Mf-grid (projection) or the N-grid (interpolation); returns the number of nodes.
  std::size_t nonpoly_values(const series<N>& t, std::array<real, mf1>& out) const noexcept {
    out.fill(0);
    if (projection()) {
      out = cheb::matvec(Vf_, t);
      return mf1;
    }
    const auto v = cheb::matvec(cheb::coeffs_to_values_matrix<N>(), t);
    std::copy(v.begin(), v.end(), out.begin());
    return n1;
  }
  /// Pi_N I_Mf (projection) or I_N (interpolation) of values on that grid.
  [[nodiscard]] series<N> nonpoly_coeffs(const std::array<real, mf1>& v) const noexcept {
    if (projection()) return cheb::matvec(Pf_, v);
    std::array<real, n1> w{};
    std::copy(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n1), w.begin());
    return cheb::matvec(cheb::values_to_coeffs_matrix<N>(), w);
  }

  void face_residual(const series<N>& uL, const series<N>& uR, series<N>& Dm,
                     series<N>& Dp) const {
    if (opt_.flux == NumericalFlux::godunov) {
      if constexpr (ScalarLawWithGodunov<Law>) {
        // D^- = P [G - f(u_L)], D^+ = P [f(u_R) - G] with P = Pi_N I_Mf (projection) or
        // I_N. Pi_N I_Mf f(u_L) = Pi_N f(u_L) exactly (deg f(u_L) = pN <= Mf), so the flux
        // traces keep the volume representation (H).
        std::array<real, mf1> qL{}, qR{}, m{}, p{};
        const std::size_t nq = nonpoly_values(uL, qL);
        nonpoly_values(uR, qR);
        for (std::size_t k = 0; k < nq; ++k) {
          const real g = law_.godunov(qL[k], qR[k]).g;
          m[k] = g - law_.flux(qL[k]);
          p[k] = law_.flux(qR[k]) - g;
        }
        Dm = nonpoly_coeffs(m);
        Dp = nonpoly_coeffs(p);
      }
      return;
    }
    std::array<real, g1> fL{}, fR{};
    face_grid(uL, fL);
    face_grid(uR, fR);
    const std::size_t ng = projection() ? g1 : n1;
    for (std::size_t k = 0; k < ng; ++k) {
      fL[k] = law_.flux(fL[k]);
      fR[k] = law_.flux(fR[k]);
    }
    series<N> c{};
    half_difference(fL, fR, c);
    series<N> diss{};  // (1/2) s (u_R - u_L)
    if (opt_.speed == FaceSpeed::slab_max) {
      const auto& Vn = cheb::coeffs_to_values_matrix<N>();
      const auto vL = cheb::matvec(Vn, uL);
      const auto vR = cheb::matvec(Vn, uR);
      real s = 0;
      for (std::size_t k = 0; k < n1; ++k)
        s = std::max({s, law_.max_speed(vL[k]), law_.max_speed(vR[k])});
      for (std::size_t b = 0; b < n1; ++b) diss[b] = 0.5 * s * (uR[b] - uL[b]);
    } else {
      std::array<real, mf1> qL{}, qR{}, d{};
      const std::size_t nq = nonpoly_values(uL, qL);
      nonpoly_values(uR, qR);
      for (std::size_t k = 0; k < nq; ++k)
        d[k] = 0.5 * std::max(law_.max_speed(qL[k]), law_.max_speed(qR[k])) * (qR[k] - qL[k]);
      diss = nonpoly_coeffs(d);
    }
    for (std::size_t b = 0; b < n1; ++b) {
      Dm[b] = c[b] - diss[b];
      Dp[b] = c[b] + diss[b];
    }
  }

  // Pi_N^tau or I_N^tau of grid values.
  [[nodiscard]] series<N> project_face(const std::array<real, g1>& g) const noexcept {
    if (projection()) return cheb::matvec(At_, g);
    std::array<real, n1> v{};
    std::copy(g.begin(), g.begin() + static_cast<std::ptrdiff_t>(n1), v.begin());
    return cheb::matvec(cheb::values_to_coeffs_matrix<N>(), v);
  }

  void linearize_face(const series<N>& uL, const series<N>& uR, FaceLin& fl) const {
    face_grid(uL, fl.dfL);
    face_grid(uR, fl.dfR);
    const std::size_t ng = projection() ? g1 : n1;
    for (std::size_t k = 0; k < ng; ++k) {
      fl.dfL[k] = law_.flux_derivative(fl.dfL[k]);
      fl.dfR[k] = law_.flux_derivative(fl.dfR[k]);
    }
    // slab-max speed over the tau N-grid; the tangent uses one element of the generalized
    // Jacobian at ties (first arg-max node, left state preferred).
    const auto& Vn = cheb::coeffs_to_values_matrix<N>();
    fl.uL = cheb::matvec(Vn, uL);
    fl.uR = cheb::matvec(Vn, uR);
    for (std::size_t b = 0; b < n1; ++b) fl.du[b] = uR[b] - uL[b];
    fl.smax = -1;
    for (std::size_t k = 0; k < n1; ++k) {
      const real sl = law_.max_speed(fl.uL[k]);
      const real sr = law_.max_speed(fl.uR[k]);
      const real sk = std::max(sl, sr);
      if (sk > fl.smax) {
        fl.smax = sk;
        fl.kmax = k;
        fl.max_left = sl >= sr;
      }
    }
    // non-polynomial terms
    const std::size_t nq = nonpoly_values(uL, fl.qL);
    nonpoly_values(uR, fl.qR);
    for (std::size_t k = 0; k < nq; ++k) {
      const real ql = fl.qL[k], qr = fl.qR[k];
      fl.fqL[k] = law_.flux_derivative(ql);
      fl.fqR[k] = law_.flux_derivative(qr);
      const real sl = law_.max_speed(ql);
      const real sr = law_.max_speed(qr);
      if (sl >= sr) {
        fl.s[k] = sl;
        fl.ds_dL[k] = law_.max_speed_derivative(ql);
        fl.ds_dR[k] = 0;
      } else {
        fl.s[k] = sr;
        fl.ds_dL[k] = 0;
        fl.ds_dR[k] = law_.max_speed_derivative(qr);
      }
      if constexpr (ScalarLawWithGodunov<Law>) {
        if (opt_.flux == NumericalFlux::godunov) {
          const FluxValue g = law_.godunov(ql, qr);
          fl.gL[k] = g.dg_duL;
          fl.gR[k] = g.dg_duR;
        }
      }
    }
  }

  void face_tangent(const FaceLin& fl, const series<N>& duL, const series<N>& duR,
                    series<N>& dDm, series<N>& dDp) const {
    std::array<real, mf1> vL{}, vR{};
    if (opt_.flux == NumericalFlux::godunov) {
      const std::size_t nq = nonpoly_values(duL, vL);
      nonpoly_values(duR, vR);
      std::array<real, mf1> m{}, p{};
      for (std::size_t k = 0; k < nq; ++k) {
        const real dg = fl.gL[k] * vL[k] + fl.gR[k] * vR[k];
        m[k] = dg - fl.fqL[k] * vL[k];
        p[k] = fl.fqR[k] * vR[k] - dg;
      }
      dDm = nonpoly_coeffs(m);
      dDp = nonpoly_coeffs(p);
      return;
    }
    std::array<real, g1> gL{}, gR{};
    face_grid(duL, gL);
    face_grid(duR, gR);
    const std::size_t ng = projection() ? g1 : n1;
    for (std::size_t k = 0; k < ng; ++k) {
      gL[k] *= fl.dfL[k];
      gR[k] *= fl.dfR[k];
    }
    series<N> c{};
    half_difference(gL, gR, c);
    series<N> diss{};
    if (opt_.speed == FaceSpeed::slab_max) {
      const std::size_t k = fl.kmax;
      const auto& Vn = cheb::coeffs_to_values_matrix<N>();
      const auto& row = fl.max_left ? duL : duR;
      real dv = 0;
      for (std::size_t b = 0; b < n1; ++b) dv += Vn(k, b) * row[b];
      const real ds = law_.max_speed_derivative(fl.max_left ? fl.uL[k] : fl.uR[k]) * dv;
      for (std::size_t b = 0; b < n1; ++b)
        diss[b] = 0.5 * (ds * fl.du[b] + fl.smax * (duR[b] - duL[b]));
    } else {
      const std::size_t nq = nonpoly_values(duL, vL);
      nonpoly_values(duR, vR);
      std::array<real, mf1> d{};
      for (std::size_t k = 0; k < nq; ++k) {
        const real ds = fl.ds_dL[k] * vL[k] + fl.ds_dR[k] * vR[k];
        d[k] = 0.5 * (ds * (fl.qR[k] - fl.qL[k]) + fl.s[k] * (vR[k] - vL[k]));
      }
      diss = nonpoly_coeffs(d);
    }
    for (std::size_t b = 0; b < n1; ++b) {
      dDm[b] = c[b] - diss[b];
      dDp[b] = c[b] + diss[b];
    }
  }

  Law law_;
  PeriodicMesh mesh_;
  SlabOptions opt_;
  real dt_ = 0;
  real t_ = 0;
  std::vector<real> prev_;
  series<N> lp_{}, lm_{};
  matrix<g1, n1> Vg_{};
  matrix<n1, g1> At_{}, Ax_{};
  matrix<mf1, n1> Vf_{};
  matrix<n1, mf1> Pf_{};
};

}  // namespace stdg::dg
