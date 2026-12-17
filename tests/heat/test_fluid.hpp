#pragma once
// Test fluid for the heat-structure coupling tests (WP-HS, issue #96; tests only).
//
// Single-phase liquid in a pipe of constant area A at fixed pressure p0 with constant mass
// flow rate mdot > 0; the unknown is the specific enthalpy h(z, t) (J/kg):
//   rho0 A dh/dt + mdot dh/dz = q'(z, t),   q' = sum over attached walls of P_s q''_s,
// with rho0 a constant heat capacity density (the inlet density): the energy content
// int rho0 A h dz is then the conserved quantity and the only coupling to the EOS is through
// the closure inputs y = (rho, rho u, rho E)(h, p0). This is the smallest fluid that exercises
// the coupling interface (FluidPort, surface_flux*, Jacobian blocks, conservation, steady
// heat-up mdot (h_out - h_in) = Q) without the Baer-Nunziato system.
//
// Space-time DG (as dg::ScalarSlab, upwind in z and t, strong form times dt/2):
//   R_e = rho0 A [L_tau h - l^-(tau) h^n] + mdot nu [d_xi h + l^-(xi)(h(xi=-1) - h_up)]
//         - (dt/2) I[q'],      nu = dt/dz_e,
// with I the CGL interpolant in xi of the nodal source at the stations (every CGL node of
// every element) and, in tau, the projection P = Pi_N V_M^{-1} of the source at the padded
// time nodes (TimeOps, D32 §8): the same nodal fluxes and the same projection as the wall. Steady: mdot [d_xi h + l^-(h(-1) - h_up)]
// - (dz/2) I[q'] = 0. Unknown layout per element: U[m (N+1) + a] (xi fastest).

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

#include "heat/heat_test_util.hpp"
#include "stdg/eos/surrogate_a/surrogate_a.hpp"

namespace stdg::heat::testing {

class EnthalpyPipe final : public dg::SlabComponent, public FluidPort {
public:
  struct Wall {
    const HeatStructure* hs;
    Side side;
  };

  EnthalpyPipe(const eos::surrogate_a::entropy_eos& eos, std::size_t elements, std::size_t N,
               std::size_t Nt, bool steady, real length, real area, real mdot, real p0, real h_in)
      : eos_(eos), ne_(elements), N_(N), xi_(N), top_(TimeOps::of(Nt, steady)), L_(length),
        A_(area), mdot_(mdot), p0_(p0), hin_(h_in) {
    const std::size_t n1 = N + 1;
    dz_ = L_ / static_cast<real>(ne_);
    // l^- in xi: M0^{-1} e_-, M0 = int T_i T_j (Legendre-test lifting)
    std::vector<real> M0(n1 * n1), em(n1);
    for (std::size_t i = 0; i < n1; ++i) {
      em[i] = (i % 2 == 0) ? 1.0 : -1.0;
      for (std::size_t j = 0; j < n1; ++j) M0[i * n1 + j] = detail::triple_integral(0, i, j);
    }
    lmx_ = dense_solve(M0, em);
    D_.assign(n1 * n1, 0.0);  // D[a][p]: coefficient a of d/dxi T_p
    std::vector<real> e(n1), d(n1);
    for (std::size_t p = 0; p < n1; ++p) {
      e.assign(n1, 0.0);
      e[p] = 1;
      cheb::derivative(e, d);
      for (std::size_t a = 0; a < n1; ++a) D_[a * n1 + p] = d[a];
    }
    wx_.assign(n1, 0.0);  // nodal integral weights int I[f] dxi = sum_j wx_j f_j
    for (std::size_t j = 0; j < n1; ++j)
      for (std::size_t k = 0; k < n1; ++k) wx_[j] += detail::cheb_integral(k) * xi_.Vinv[k * n1 + j];
    hn_.assign(ne_ * n1, 0.0);
    for (std::size_t el = 0; el < ne_; ++el) hn_[el * n1] = hin_;
    rho0_ = density(h_in);
  }

  void attach(const HeatStructure& hs, Side side) {
    expects(hs.time_nodes() == top_.nq, "EnthalpyPipe::attach: wall and fluid share the padded time nodes");
    walls_.push_back({&hs, side});
  }
  void set_component_index(index_t c) noexcept { self_ = c; }
  void set_dt(real dt) { dt_ = dt; }
  [[nodiscard]] real rho0() const noexcept { return rho0_; }
  [[nodiscard]] real area() const noexcept { return A_; }
  [[nodiscard]] real mdot() const noexcept { return mdot_; }
  [[nodiscard]] real h_in() const noexcept { return hin_; }
  [[nodiscard]] std::size_t n1() const noexcept { return N_ + 1; }
  [[nodiscard]] std::size_t block() const noexcept { return top_.n1 * n1(); }

  /// Density at (h, p0): Newton on p(rho, h - p0/rho) = p0 in real arithmetic, then one exact
  /// Newton correction in the scalar type S (first-order exact derivative).
  template <class S>
  [[nodiscard]] S density_s(const S& h) const {
    const real hr = value(h);
    real rho = 700;
    for (int it = 0; it < 60; ++it) {
      const auto st = eos_.state<real>(rho, hr - p0_ / rho);
      const real F = st.p - p0_, dF = st.p_rho + st.p_e * p0_ / (rho * rho);
      const real step = F / dF;
      rho -= step;
      if (std::abs(step) <= 4 * std::numeric_limits<real>::epsilon() * rho) break;
    }
    const auto st = eos_.state<S>(S(rho), h - p0_ / rho);
    const real dF = value(st.p_rho) + value(st.p_e) * p0_ / (rho * rho);
    return S(rho) - (st.p - p0_) / dF;
  }
  [[nodiscard]] real density(real h) const { return density_s<real>(h); }
  /// Closure inputs (rho, rho u, rho E) at enthalpy h.
  template <class S>
  void inputs(const S& h, std::span<S> y) const {
    const S rho = density_s<S>(h);
    const real G = mdot_ / A_;
    y[0] = rho;
    y[1] = S(G);
    y[2] = rho * (h - p0_ / rho) + S(0.5 * G * G) / rho;
  }

  // ------------------------------------------------------------------ state
  void initial_guess(std::span<real> U) const {
    std::fill(U.begin(), U.end(), 0.0);
    for (std::size_t el = 0; el < ne_; ++el)
      for (std::size_t a = 0; a < n1(); ++a) U[el * block() + a] = hn_[el * n1() + a];
  }
  void accept(std::span<const real> U) {
    for (std::size_t el = 0; el < ne_; ++el)
      for (std::size_t a = 0; a < n1(); ++a) {
        real v = 0;
        for (std::size_t m = 0; m < top_.n1; ++m) v += U[el * block() + m * n1() + a];
        hn_[el * n1() + a] = v;
      }
    if (!top_.steady) t_ += dt_;
  }
  void set_state(std::span<const real> h) { std::copy(h.begin(), h.end(), hn_.begin()); }
  void set_uniform(real h) {
    std::fill(hn_.begin(), hn_.end(), 0.0);
    for (std::size_t el = 0; el < ne_; ++el) hn_[el * n1()] = h;
  }
  /// Fluid energy int rho0 A h dz at the current state.
  [[nodiscard]] real energy() const { return energy_of(hn_); }
  [[nodiscard]] real energy_of(std::span<const real> h) const {
    real E = 0;
    for (std::size_t el = 0; el < ne_; ++el)
      for (std::size_t a = 0; a < n1(); ++a) E += detail::cheb_integral(a) * h[el * n1() + a];
    return rho0_ * A_ * 0.5 * dz_ * E;
  }
  /// Outlet enthalpy tau-coefficients of the slab state U.
  [[nodiscard]] std::vector<real> outlet(std::span<const real> U) const {
    std::vector<real> o(top_.n1, 0.0);
    for (std::size_t m = 0; m < top_.n1; ++m)
      for (std::size_t a = 0; a < n1(); ++a) o[m] += U[(ne_ - 1) * block() + m * n1() + a];
    return o;
  }
  [[nodiscard]] const TimeOps& time_ops() const noexcept { return top_; }
  [[nodiscard]] std::span<const real> state() const noexcept { return hn_; }
  [[nodiscard]] real dt() const noexcept { return dt_; }
  [[nodiscard]] real dz() const noexcept { return dz_; }
  [[nodiscard]] std::size_t elements() const noexcept { return ne_; }
  [[nodiscard]] std::size_t degree() const noexcept { return N_; }
  [[nodiscard]] real length() const noexcept { return L_; }
  /// The fluid's integral weight of node s: int I[g] dz = sum_s weight(s) g_s. The source of
  /// an attached wall is integrated with these weights; a coincident structure has station
  /// measures equal to them (ADR 0051 §2).
  [[nodiscard]] real weight(std::size_t s) const { return 0.5 * dz_ * wx_[s % n1()]; }

  // ------------------------------------------------------------------ FluidPort
  [[nodiscard]] std::size_t num_stations() const override { return ne_ * n1(); }
  void trace(const dg::SlabState& u, std::size_t s, std::size_t nv, std::span<const real> tau,
             std::span<real> y) const override {
    expects(nv == 3, "EnthalpyPipe::trace: liquid closure inputs");
    const auto U = u.of(self_);
    for (std::size_t q = 0; q < tau.size(); ++q) inputs<real>(nodal_at(U, s, tau[q]), y.subspan(q * 3, 3));
  }
  void trace_tangent(const dg::SlabState& u, const dg::SlabState& v, std::size_t s, std::size_t nv,
                     std::span<const real> tau, std::span<real> ydot) const override {
    expects(nv == 3, "EnthalpyPipe::trace_tangent: liquid closure inputs");
    const auto U = u.of(self_), V = v.of(self_);
    for (std::size_t q = 0; q < tau.size(); ++q) {
      dual1 h(nodal_at(U, s, tau[q]));
      h.d[0] = nodal_at(V, s, tau[q]);
      std::array<dual1, 3> y;
      inputs<dual1>(h, y);
      for (std::size_t k = 0; k < 3; ++k) ydot[q * 3 + k] = y[k].d[0];
    }
  }
  /// D17 magnitudes of the fluid columns behind each input (D32 §9): y_k depends on the
  /// enthalpy coefficients U_{m,a} of the station's element through h(xi_j, tau_q), so
  /// sum |d y_k/d U| U_h = |d y_k/d h| U_h sum_{m,a} |T_m(tau_q) T_a(xi_j)|, U_h the fluid's
  /// own magnitude (max |h| of the slab-start state, as in scaling()).
  bool input_magnitudes(const dg::SlabState& u0, std::size_t s, std::size_t nv, std::span<const real> tau,
                        std::span<real> mag) const override {
    expects(nv == 3, "EnthalpyPipe::input_magnitudes: liquid closure inputs");
    const auto U = u0.of(self_);
    const std::size_t j = s % n1();
    real sx = 0;
    for (std::size_t a = 0; a < n1(); ++a) sx += std::abs(xi_.V[j * n1() + a]);
    for (std::size_t q = 0; q < tau.size(); ++q) {
      real st = 0;
      std::vector<real> e(top_.n1);
      for (std::size_t m = 0; m < top_.n1; ++m) {
        e.assign(top_.n1, 0.0);
        e[m] = 1;
        st += std::abs(cheb::eval(e, tau[q]));
      }
      dual1 h(nodal_at(U, s, tau[q]));
      h.d[0] = 1;
      std::array<dual1, 3> y;
      inputs<dual1>(h, y);
      for (std::size_t k = 0; k < 3; ++k) mag[q * 3 + k] = std::abs(y[k].d[0]) * state_magnitude() * sx * st;
    }
    return true;
  }
  /// D17 magnitude of the fluid unknowns: max |h| of the slab-start state and the inlet.
  [[nodiscard]] real state_magnitude() const {
    real Um = std::abs(hin_);
    for (const real x : hn_) Um = std::max(Um, std::abs(x));
    return Um;
  }

  // ------------------------------------------------------------------ SlabComponent
  [[nodiscard]] index_t size() const override { return static_cast<index_t>(ne_ * block()); }
  [[nodiscard]] std::vector<index_t> block_sizes() const override {
    return std::vector<index_t>(ne_, static_cast<index_t>(block()));
  }
  void residual(const dg::SlabState& u, index_t self, std::span<real> r) const override {
    const auto U = u.of(self);
    for (std::size_t el = 0; el < ne_; ++el) {
      auto R = r.subspan(el * block(), block());
      std::vector<real> up = upstream(U, el);
      linear_part(U.subspan(el * block(), block()), up, R);
      if (!top_.steady)
        for (std::size_t b = 0; b < top_.n1; ++b)
          for (std::size_t a = 0; a < n1(); ++a) R[b * n1() + a] -= rho0_ * A_ * top_.lm[b] * hn_[el * n1() + a];
      std::vector<real> qn(top_.nq * n1(), 0.0);  // nodal q'(j, q) at the padded time nodes
      for (const Wall& w : walls_) {
        std::vector<WallFlux<real>> f(top_.nq);
        for (std::size_t j = 0; j < n1(); ++j) {
          w.hs->surface_flux(u, el * n1() + j, w.side, f);
          for (std::size_t q = 0; q < top_.nq; ++q) qn[q * n1() + j] += w.hs->wetted_perimeter(w.side) * f[q].total();
        }
      }
      add_source(qn, R);
    }
  }
  void block_jacobian(const dg::SlabState& u, index_t self, solver::BlockJacobi& P,
                      index_t first_block) const override {
    const auto U = u.of(self);
    for (std::size_t el = 0; el < ne_; ++el) element_jacobian(u, U, el, P.block(first_block + static_cast<index_t>(el)));
  }
  bool jacobian_times_vector(const dg::SlabState& u, const dg::SlabState& v, index_t self,
                             std::span<real> jv) const override {
    const auto V = v.of(self);
    for (std::size_t el = 0; el < ne_; ++el) {
      auto R = jv.subspan(el * block(), block());
      std::vector<real> up = upstream(V, el, true);
      linear_part(V.subspan(el * block(), block()), up, R);
      std::vector<real> qn(top_.nq * n1(), 0.0);
      for (const Wall& w : walls_) {
        std::vector<WallFlux<real>> f(top_.nq);
        for (std::size_t j = 0; j < n1(); ++j) {
          w.hs->surface_flux_tangent(u, v, el * n1() + j, w.side, f);
          for (std::size_t q = 0; q < top_.nq; ++q) qn[q * n1() + j] += w.hs->wetted_perimeter(w.side) * f[q].total();
        }
      }
      add_source(qn, R);
    }
    return true;
  }
  /// D17 scaling: U = max |h| of the slab-start state, S = max(B, 100 gamma_n T/uround^(1/3)).
  void scaling(const dg::SlabState& u0, index_t self, std::span<real> u_scale,
               std::span<real> f_scale) const override {
    const real Um = state_magnitude();
    std::fill(u_scale.begin(), u_scale.end(), 1 / Um);
    // predictor residual (h^n held in time) with the other components at u0
    const auto own = u0.of(self);
    std::vector<real> pred(own.size()), R(own.size());
    initial_guess(pred);
    residual_with_own(u0, self, pred, R);
    real B = 0;
    for (const real r : R) B = std::max(B, std::abs(r));
    const std::size_t nb = block();
    std::vector<real> J(nb * nb);
    real T = 0;
    for (std::size_t el = 0; el < ne_; ++el) {
      element_jacobian(u0, own, el, J);
      for (std::size_t r = 0; r < nb; ++r) {
        real row = 0;
        for (std::size_t c = 0; c < nb; ++c) row += std::abs(J[r * nb + c]);
        T = std::max(T, row * Um);
      }
    }
    constexpr real uu = std::numeric_limits<real>::epsilon() / 2;
    const real n = static_cast<real>(nb), gamma = n * uu / (1 - n * uu);
    real S = std::max(B, 100 * gamma * T / std::cbrt(std::numeric_limits<real>::epsilon()));
    if (!(S > 0)) S = 1;
    std::fill(f_scale.begin(), f_scale.end(), 1 / S);
  }

  /// Nodal enthalpy of station s (element s / (N+1), node s % (N+1)) at padded time node q.
  [[nodiscard]] real nodal(std::span<const real> U, std::size_t s, std::size_t q) const {
    return nodal_at(U, s, top_.tau[q]);
  }
  /// Enthalpy of station s at time tau in [-1, 1].
  [[nodiscard]] real nodal_at(std::span<const real> U, std::size_t s, real tau) const {
    const std::size_t el = s / n1(), j = s % n1();
    std::vector<real> c(top_.n1);
    for (std::size_t m = 0; m < top_.n1; ++m) {
      real hx = 0;
      for (std::size_t a = 0; a < n1(); ++a) hx += U[el * block() + m * n1() + a] * xi_.V[j * n1() + a];
      c[m] = hx;
    }
    return cheb::eval(c, tau);
  }

private:
  /// Residual with the own slice replaced by `own` (other components from u).
  void residual_with_own(const dg::SlabState& u, index_t self, std::span<const real> own,
                         std::span<real> R) const {
    std::vector<real> all(u.all().begin(), u.all().end());
    const auto cur = u.of(self);
    const std::size_t o = static_cast<std::size_t>(cur.data() - u.all().data());
    std::copy(own.begin(), own.end(), all.begin() + static_cast<std::ptrdiff_t>(o));
    // offsets: reconstruct the component boundaries of the view through of()
    std::vector<index_t> offs;
    for (index_t c = 0;; ++c) {
      const auto sl = u.of(c);
      offs.push_back(static_cast<index_t>(sl.data() - u.all().data()));
      if (sl.data() + sl.size() == u.all().data() + u.all().size()) {
        offs.push_back(static_cast<index_t>(u.all().size()));
        break;
      }
    }
    residual(dg::SlabState(all, offs), self, R);
  }
  /// tau-coefficients of the upstream state of element el (inlet: h_in; linear: 0 at inlet).
  [[nodiscard]] std::vector<real> upstream(std::span<const real> U, std::size_t el, bool linear = false) const {
    std::vector<real> up(top_.n1, 0.0);
    if (el == 0) {
      if (!linear) up[0] = hin_;
      return up;
    }
    for (std::size_t m = 0; m < top_.n1; ++m)
      for (std::size_t a = 0; a < n1(); ++a) up[m] += U[(el - 1) * block() + m * n1() + a];
    return up;
  }
  /// Linear operator of one element: time part (no h^n) + advection with upstream data.
  void linear_part(std::span<const real> Ue, std::span<const real> up, std::span<real> R) const {
    const std::size_t nx = n1(), nt = top_.n1;
    std::fill(R.begin(), R.end(), 0.0);
    const real c = top_.steady ? mdot_ : mdot_ * dt_ / dz_;
    for (std::size_t b = 0; b < nt; ++b) {
      if (!top_.steady)
        for (std::size_t m = 0; m < nt; ++m) {
          const real l = top_.L[b * nt + m];
          if (l != 0)
            for (std::size_t a = 0; a < nx; ++a) R[b * nx + a] += rho0_ * A_ * l * Ue[m * nx + a];
        }
      real tm = 0;  // h(xi = -1) at tau-coefficient b
      for (std::size_t p = 0; p < nx; ++p) tm += (p % 2 == 0) ? Ue[b * nx + p] : -Ue[b * nx + p];
      for (std::size_t a = 0; a < nx; ++a) {
        real d = 0;
        for (std::size_t p = 0; p < nx; ++p) d += D_[a * nx + p] * Ue[b * nx + p];
        R[b * nx + a] += c * (d + lmx_[a] * (tm - up[b]));
      }
    }
  }
  /// R -= factor * (I_xi x P_tau)[q'] (coefficients of the nodal source at the padded time
  /// nodes), factor dt/2 or dz/2 (steady).
  void add_source(std::span<const real> qn, std::span<real> R) const {
    const std::size_t nx = n1(), nt = top_.n1, nq = top_.nq;
    const real f = top_.steady ? 0.5 * dz_ : 0.5 * dt_;
    for (std::size_t b = 0; b < nt; ++b)
      for (std::size_t a = 0; a < nx; ++a) {
        real s = 0;
        for (std::size_t q = 0; q < nq; ++q)
          for (std::size_t j = 0; j < nx; ++j) s += top_.P[b * nq + q] * xi_.Vinv[a * nx + j] * qn[q * nx + j];
        R[b * nx + a] -= f * s;
      }
  }
  /// Exact element block: linear part + d(source)/dU through the closure inputs.
  void element_jacobian(const dg::SlabState& u, std::span<const real> U, std::size_t el,
                        std::span<real> block_out) const {
    const std::size_t nx = n1(), nt = top_.n1, nq = top_.nq, nb = block();
    // G[q][j] = sum_walls P_s dq''/dy . dy/dh at the node (padded time nodes)
    std::vector<real> G(nq * nx, 0.0);
    for (const Wall& w : walls_)
      for (std::size_t j = 0; j < nx; ++j)
        for (std::size_t q = 0; q < nq; ++q) {
          std::array<WallFlux<real>, 3> d;
          w.hs->surface_flux_partials(u, el * nx + j, w.side, q, d);
          dual1 h(nodal(U, el * nx + j, q));
          h.d[0] = 1;
          std::array<dual1, 3> y;
          inputs<dual1>(h, y);
          real g = 0;
          for (std::size_t k = 0; k < 3; ++k) g += d[k].total() * y[k].d[0];
          G[q * nx + j] += w.hs->wetted_perimeter(w.side) * g;
        }
    std::vector<real> E(nb), col(nb), zero(nt, 0.0), qn(nq * nx);
    for (std::size_t c = 0; c < nb; ++c) {
      std::fill(E.begin(), E.end(), 0.0);
      E[c] = 1;
      linear_part(E, zero, col);
      const std::size_t m = c / nx, a = c % nx;
      for (std::size_t q = 0; q < nq; ++q)
        for (std::size_t j = 0; j < nx; ++j) qn[q * nx + j] = G[q * nx + j] * xi_.V[j * nx + a] * top_.E[q * nt + m];
      add_source(qn, col);
      for (std::size_t r = 0; r < nb; ++r) block_out[r * nb + c] = col[r];
    }
  }

  const eos::surrogate_a::entropy_eos& eos_;
  std::size_t ne_, N_;
  DegreeOps xi_;
  TimeOps top_;
  real L_, A_, mdot_, p0_, hin_, dz_ = 0, rho0_ = 0;
  std::vector<real> lmx_, D_, wx_, hn_;
  std::vector<Wall> walls_;
  index_t self_ = 0;
  real dt_ = 1, t_ = 0;
};

}  // namespace stdg::heat::testing
