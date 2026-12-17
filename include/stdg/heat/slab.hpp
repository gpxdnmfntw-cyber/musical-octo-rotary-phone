#pragma once
// Heat structure as a component of the monolithic slab system (dg::SlabComponent).
// Owner: WP-HS (issue #96). Theory: T5 §6, §7, §9; docs/heat.md.
//
// Unknowns. For every station s, time coefficient m = 0..N_t and wall degree of freedom i
// (element-blocked radial Chebyshev coefficients of the volumetric enthalpy H, J/m^3):
//   W[s][m][i]  at  (s * (N_t+1) + m) * n_w + i,
// one preconditioner block per station (size (N_t+1) n_w). SI unknowns (D17).
//
// Slab residual (strong form in time, as dg::ScalarSlab; T5 §7 multiplied by M_tau^{-1}):
//   R[a] = sum_m L_tau[a][m] M W_m - l^-[a] M H^n + (dt/2) sum_q P[a][q] S(H_q, y_q, t_q),
//   H_q = sum_m T_m(tau_q) W_m,
// with S the spatial residual of RadialModel (source, boundary data, Theta(H), k, gap
// conductance, surface closures) at the M_t + 1 PADDED CGL time nodes tau_q, M_t >= 2 N_t + 1
// (default 2 N_t + 1, Options::time_padding), and P = Pi_N V_M^{-1} the projection onto P_N
// (D15, D32 §8, T1 §6.4; as dg::ScalarSlab and the fluid faces). L_tau is the upwind time
// operator, l^- its lifting. Row 0 of the weak form (= the integral weights times R) is the
// enthalpy balance of T5 Prop. 7.2, with the time integral of the padded interpolant
// (int Pi_N g = int g). With N_t + 1 collocation nodes the slab-end order was N_t + 1 (odd
// N_t) or N_t + 2 (even N_t) for time-dependent data and nonlinear terms (ADR 0032 E4); with
// the padding it is 2 N_t + 1. In steady mode (Options::steady) there is one time level and
// R = S(H, y, t).
//
// Time nodes shared with the fluid. The closure inputs are read and the surface fluxes are
// returned at the same padded nodes (time_nodes()): FluidPort::trace receives them, and
// surface_flux* return one value per padded node. The fluid integrates the same nodal
// fluxes with the same projection P (time_ops()), so wall + fluid enthalpy is conserved
// (T5 Prop. 9.1, T6 Prop. 4.2).
//
// Jacobian. Station blocks dR_s/dW_s are exact: the residual is evaluated in forward-mode
// dual numbers, 8 columns per pass (heat/scalar.hpp); the safeguard factor and the
// extension branches are frozen at the current state (T5 §5.2). J v is exact, including
// the fluid direction through FluidPort::trace_tangent.
//
// Scaling (D17, ADR 0017; D32 §9): u_scale = 1/U with U = max over the slab-start nodes of
// rho c_p(T) |T| (the magnitude of the enthalpy content; H is defined up to a constant),
// f_scale = 1/S with S = max(B, 100 gamma_n T / uround^(1/3)), B the largest residual of the
// predictor (H^n held constant in time, fluid inputs of the initial guess), T = max row of
// |J| U, gamma_n = n u/(1-n u), n = station block size, u = eps/2. The own-block T is for the
// stand-alone structure only. In the coupled assembly T includes the fluid columns: the
// FluidPort supplies, per closure input, the magnitude sum_j |d y_k / d U_j| U_j of the fluid
// columns it depends on (FluidPort::input_magnitudes), and compute_scaling adds
// sum_k |dR_r / dy_k| times that to every wall row (fluid_row_magnitudes).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

#include "stdg/cheb/cheb.hpp"
#include "stdg/core.hpp"
#include "stdg/dg/slab_system.hpp"
#include "stdg/heat/axial.hpp"
#include "stdg/heat/closure.hpp"
#include "stdg/heat/coupling.hpp"
#include "stdg/heat/structure.hpp"

namespace stdg::heat {

/// Time operators of the slab (runtime copy of the compile-time ones of stdg::cheb) and the
/// padded time collocation of D32 §8 (D15, T1 §6.4, as dg::ScalarSlab and the fluid faces):
/// data and nonlinear terms are evaluated at the M_t + 1 CGL nodes tau_q of degree
/// M_t >= 2 N_t + 1 and projected onto P_{N_t} with Pi_N (unweighted L^2):
///   P = Pi_N V_M^{-1}   ((N_t+1) x (M_t+1)),   E[q][m] = T_m(tau_q)   ((M_t+1) x (N_t+1)).
/// Because int Pi_N g = int g, row 0 keeps the enthalpy identity of T5 Prop. 7.2 with the
/// time integral of the padded interpolant: sum_a w_a P[a][q] = qw[q], the weights of the
/// (M_t+1)-node CGL quadrature (exact for degree M_t (odd M_t) or M_t + 1 (even M_t)).
struct TimeOps {
  std::size_t n1 = 1;   ///< N_t + 1 time coefficients
  std::size_t nq = 1;   ///< M_t + 1 padded time nodes
  bool steady = true;
  std::vector<real> L, lm;     ///< upwind time operator (n1 x n1) and its lifting l^-
  std::vector<real> weights;   ///< int T_m dtau (n1)
  std::vector<real> tau;       ///< padded CGL nodes (nq), tau_0 = 1
  std::vector<real> E;         ///< E[q * n1 + m] = T_m(tau_q)
  std::vector<real> P;         ///< P[a * nq + q] = (Pi_N V_M^{-1})[a][q]
  std::vector<real> qw;        ///< qw[q] = sum_a weights[a] P[a][q] (quadrature weights)

  template <std::size_t N>
  static TimeOps make(std::size_t Mt) {
    TimeOps o;
    o.n1 = N + 1;
    o.steady = false;
    const auto& Lt = cheb::time_dg_operator<N>();
    const auto& lmt = cheb::lift_minus<N>();
    o.L.assign(Lt.a.begin(), Lt.a.end());
    o.lm.assign(lmt.begin(), lmt.end());
    for (std::size_t m = 0; m < o.n1; ++m) o.weights.push_back(detail::cheb_integral(m));
    o.pad(Mt);
    return o;
  }

  /// Steady (one level, no time operator) or time degree N_t = 1..8 with padded degree
  /// M_t (0: the default 2 N_t + 1; otherwise M_t >= 2 N_t + 1 is required, D32 §8).
  static TimeOps of(std::size_t Nt, bool steady, std::size_t Mt = 0) {
    if (steady) {
      TimeOps o;
      o.L = {0.0};
      o.lm = {0.0};
      o.weights = {2.0};
      o.tau = {1.0};
      o.E = {1.0};
      o.P = {1.0};
      o.qw = {2.0};
      return o;
    }
    if (Mt == 0) Mt = 2 * Nt + 1;
    expects(Mt >= 2 * Nt + 1 && Mt <= 64, "heat::TimeOps: padded time degree 2 N_t + 1 <= M_t <= 64 (D32)");
    switch (Nt) {
      case 1: return make<1>(Mt);
      case 2: return make<2>(Mt);
      case 3: return make<3>(Mt);
      case 4: return make<4>(Mt);
      case 5: return make<5>(Mt);
      case 6: return make<6>(Mt);
      case 7: return make<7>(Mt);
      case 8: return make<8>(Mt);
      default: throw contract_violation("heat::TimeOps: time degree 1..8");
    }
  }

private:
  /// Padded nodes, evaluation matrix E and P = Pi_N V_M^{-1}. Pi_N on a series of length
  /// M_t + 1 solves G c = B g with G = int T_i T_j (i, j <= N_t) and B = int T_i T_k
  /// (k <= M_t) in long double; columns k <= N_t of Pi_N are the identity exactly.
  void pad(std::size_t Mt) {
    nq = Mt + 1;
    tau.resize(nq);
    cheb::cgl_nodes(Mt, tau);
    E.assign(nq * n1, 0.0);
    std::vector<real> e(n1);
    for (std::size_t q = 0; q < nq; ++q)
      for (std::size_t m = 0; m < n1; ++m) {
        e.assign(n1, 0.0);
        e[m] = 1;
        E[q * n1 + m] = cheb::eval(e, tau[q]);
      }
    // Pi_N in coefficient space ((n1) x (nq)).
    std::vector<real> Pi(n1 * nq, 0.0);
    for (std::size_t a = 0; a < n1; ++a) Pi[a * nq + a] = 1;
    {
      auto I = [](std::size_t i, std::size_t j) -> long double {
        return 0.5L * (static_cast<long double>(detail::cheb_integral(i + j)) +
                       static_cast<long double>(detail::cheb_integral(i > j ? i - j : j - i)));
      };
      for (std::size_t k = n1; k < nq; ++k) {
        std::vector<long double> G(n1 * n1), b(n1);
        for (std::size_t i = 0; i < n1; ++i) {
          for (std::size_t j = 0; j < n1; ++j) G[i * n1 + j] = I(i, j);
          b[i] = I(i, k);
        }
        // Gaussian elimination with partial pivoting (n1 <= 9).
        for (std::size_t c = 0; c < n1; ++c) {
          std::size_t piv = c;
          for (std::size_t r = c + 1; r < n1; ++r)
            if (std::fabs(G[r * n1 + c]) > std::fabs(G[piv * n1 + c])) piv = r;
          if (piv != c) {
            for (std::size_t j = 0; j < n1; ++j) std::swap(G[c * n1 + j], G[piv * n1 + j]);
            std::swap(b[c], b[piv]);
          }
          for (std::size_t r = c + 1; r < n1; ++r) {
            const long double f = G[r * n1 + c] / G[c * n1 + c];
            for (std::size_t j = c; j < n1; ++j) G[r * n1 + j] -= f * G[c * n1 + j];
            b[r] -= f * b[c];
          }
        }
        for (std::size_t c = n1; c-- > 0;) {
          long double v = b[c];
          for (std::size_t j = c + 1; j < n1; ++j) v -= G[c * n1 + j] * b[j];
          b[c] = v / G[c * n1 + c];
        }
        for (std::size_t a = 0; a < n1; ++a) Pi[a * nq + k] = static_cast<real>(b[a]);
      }
    }
    // V_M^{-1} (DCT-I) column by column, then P = Pi V_M^{-1}.
    std::vector<real> Vinv(nq * nq), f(nq), c(nq);
    for (std::size_t q = 0; q < nq; ++q) {
      f.assign(nq, 0.0);
      f[q] = 1;
      cheb::values_to_coeffs(f, c);
      for (std::size_t k = 0; k < nq; ++k) Vinv[k * nq + q] = c[k];
    }
    P.assign(n1 * nq, 0.0);
    for (std::size_t a = 0; a < n1; ++a)
      for (std::size_t q = 0; q < nq; ++q) {
        real s = 0;
        for (std::size_t k = 0; k < nq; ++k) s += Pi[a * nq + k] * Vinv[k * nq + q];
        P[a * nq + q] = s;
      }
    qw.assign(nq, 0.0);
    for (std::size_t q = 0; q < nq; ++q)
      for (std::size_t a = 0; a < n1; ++a) qw[q] += weights[a] * P[a * nq + q];
  }
};

/// Power deposited in one layer: fraction of the linear power and radial shape g(r).
struct LayerPower {
  std::size_t layer = 0;
  real fraction = 1.0;
  std::function<real(real)> shape = [](real) { return 1.0; };
};

class HeatStructure final : public dg::SlabComponent {
public:
  struct Options {
    std::size_t time_degree = 2;
    bool steady = false;
    std::size_t time_padding = 0;  ///< padded time degree M_t >= 2 N_t + 1 (0: 2 N_t + 1), D32 §8
  };

  /// The structure owns its axial mesh and stations (D51, ADR 0051 §1): one radial wall per
  /// station of `axial`, with the station measures as axial weights.
  HeatStructure(RadialModel model, AxialMesh axial, Options opt)
      : model_(std::move(model)), axial_(std::move(axial)), nst_(axial_.size()), opt_(opt),
        top_(TimeOps::of(opt.time_degree, opt.steady, opt.time_padding)), nw_(model_.dofs()),
        Hn_(nst_ * model_.dofs(), 0.0), lengths_(axial_.measures().begin(), axial_.measures().end()) {
    expects(nst_ >= 1, "heat::HeatStructure: at least one station");
  }

  // ------------------------------------------------------------------ setup
  [[nodiscard]] const RadialModel& model() const noexcept { return model_; }
  [[nodiscard]] std::size_t stations() const noexcept { return nst_; }
  /// Curve, interval, elements, degree, station positions and measures (ADR 0051 §1).
  [[nodiscard]] const AxialMesh& axial() const noexcept { return axial_; }
  [[nodiscard]] std::size_t wall_dofs() const noexcept { return nw_; }
  [[nodiscard]] std::size_t time_levels() const noexcept { return top_.n1; }
  /// Number of padded time nodes M_t + 1 at which closures, sources and fluxes are evaluated.
  [[nodiscard]] std::size_t time_nodes() const noexcept { return top_.nq; }
  /// The padded time nodes tau_q in [-1, 1] (tau_0 = 1), shared with the fluid.
  [[nodiscard]] std::span<const real> time_node_tau() const noexcept { return top_.tau; }
  [[nodiscard]] const TimeOps& time_ops() const noexcept { return top_; }
  [[nodiscard]] bool steady() const noexcept { return top_.steady; }
  [[nodiscard]] std::size_t block_size() const noexcept { return top_.n1 * nw_; }

  /// Surface closure (nullptr: adiabatic) and the fluid port it reads (needed when the
  /// closure has inputs). The attachment is coincident (ADR 0051 §2): station s of the
  /// structure is station s of the port; the port's station count must equal stations()
  /// (a contract check only: the measures are the structure's own).
  void set_surface(Side side, std::shared_ptr<const SurfaceClosure> closure,
                   const FluidPort* port = nullptr) {
    const std::size_t sd = side == Side::inner ? 0 : 1;
    if (side == Side::inner)
      expects(model_.has_inner_surface(), "heat::HeatStructure: a solid rod has no inner surface");
    if (closure && closure->num_inputs() > 0)
      expects(port != nullptr, "heat::HeatStructure: closure with fluid inputs needs a port");
    if (port) expects(port->num_stations() == nst_, "heat::HeatStructure: port station count");
    closure_[sd] = std::move(closure);
    port_[sd] = port;
  }
  /// Axial measure l_s (m) of station s (AxialMesh::measure).
  [[nodiscard]] real station_length(std::size_t s) const { return lengths_.at(s); }
  /// Index of this component in the slab system (needed by surface_flux*).
  void set_component_index(index_t c) noexcept { self_ = c; }
  [[nodiscard]] index_t component_index() const noexcept { return self_; }

  void set_dt(real dt) {
    expects(dt > 0, "heat::HeatStructure::set_dt: dt > 0");
    dt_ = dt;
  }
  [[nodiscard]] real dt() const noexcept { return dt_; }
  void set_time(real t) noexcept { t_ = t; }
  [[nodiscard]] real time() const noexcept { return t_; }

  /// Volumetric source q'''(station, layer, r, t) in W/m^3 (CGL-interpolated in r and t).
  void set_volumetric_source(std::function<real(std::size_t, std::size_t, real, real)> q) {
    source_ = std::move(q);
  }
  /// Linear power P(station, t) (W/m) deposited in layers with fractions and radial shapes;
  /// each shape is renormalised on the discrete space so that 2 pi sum_e (M_e Vinv g)[0] = 1
  /// (T5 §8), hence the deposited power per unit length is exactly sum fraction * P.
  void set_power(std::vector<LayerPower> layers, std::function<real(std::size_t, real)> P) {
    std::vector<real> norm(model_.geometry().layers.size(), 0.0);
    for (const LayerPower& lp : layers) {
      expects(lp.layer < norm.size(), "heat::HeatStructure::set_power: layer index");
      std::vector<real> f(nw_, 0.0);
      model_.add_load(
          [&](const Element& e, std::size_t j) { return e.layer == lp.layer ? lp.shape(e.r_nodes[j]) : 0.0; },
          1.0, f);
      real n = 0;
      for (const Element& e : model_.elements())
        if (e.layer == lp.layer) n += f[e.offset];
      n *= 2 * std::numbers::pi;
      expects(n > 0, "heat::HeatStructure::set_power: shape integral must be positive");
      norm[lp.layer] = n;
    }
    source_ = [layers = std::move(layers), norm, P = std::move(P)](std::size_t s, std::size_t l,
                                                                   real r, real t) {
      real q = 0;
      for (const LayerPower& lp : layers)
        if (lp.layer == l) q += lp.fraction * lp.shape(r) / norm[l];
      return q == 0 ? 0.0 : q * P(s, t);
    };
  }

  /// H^n from a temperature field T(station, r) (CGL interpolation of e(T(r_j))).
  void set_temperature(const std::function<real(std::size_t, real)>& T) {
    for (std::size_t s = 0; s < nst_; ++s)
      model_.interpolate(
          [&](const Element& e, std::size_t j) {
            return model_.material(e.layer).enthalpy<real>(T(s, e.r_nodes[j]));
          },
          station_hn(s));
  }
  /// H^n as the mass-weighted projection of e(T(station, r)) (RadialModel::project).
  void set_temperature_projected(const std::function<real(std::size_t, real)>& T) {
    for (std::size_t s = 0; s < nst_; ++s)
      model_.project(
          [&](const Element& e, real r) { return model_.material(e.layer).enthalpy<real>(T(s, r)); },
          station_hn(s));
  }
  void set_uniform_temperature(real T) {
    set_temperature([T](std::size_t, real) { return T; });
  }
  /// Current wall state H^n (coefficients, stations() * wall_dofs()).
  [[nodiscard]] std::span<const real> state() const noexcept { return Hn_; }
  void set_state(std::span<const real> H) {
    expects(H.size() == Hn_.size(), "heat::HeatStructure::set_state: size");
    std::copy(H.begin(), H.end(), Hn_.begin());
  }

  /// Initial guess: H^n held constant in time.
  void initial_guess(std::span<real> W) const {
    expects(W.size() == static_cast<std::size_t>(size()), "heat::HeatStructure::initial_guess: size");
    std::fill(W.begin(), W.end(), 0.0);
    for (std::size_t s = 0; s < nst_; ++s)
      std::copy_n(Hn_.begin() + static_cast<std::ptrdiff_t>(s * nw_), nw_,
                  W.begin() + static_cast<std::ptrdiff_t>(s * block_size()));
  }
  /// Accept the slab: H^{n+1} = W(tau = 1) = sum_m W_m; t += dt (steady: H = W).
  void accept(std::span<const real> W) {
    expects(W.size() == static_cast<std::size_t>(size()), "heat::HeatStructure::accept: size");
    for (std::size_t s = 0; s < nst_; ++s) end_state(W, s, station_hn(s));
    if (!steady()) t_ += dt_;
  }
  /// H at tau = 1 of station s of the slab unknowns W.
  void end_state(std::span<const real> W, std::size_t s, std::span<real> H) const {
    for (std::size_t i = 0; i < nw_; ++i) {
      real v = 0;
      for (std::size_t m = 0; m < top_.n1; ++m) v += W[(s * top_.n1 + m) * nw_ + i];
      H[i] = v;
    }
  }

  // ------------------------------------------------------------------ SlabComponent
  [[nodiscard]] index_t size() const override { return static_cast<index_t>(nst_ * block_size()); }
  [[nodiscard]] std::vector<index_t> block_sizes() const override {
    return std::vector<index_t>(nst_, static_cast<index_t>(block_size()));
  }
  void residual(const dg::SlabState& u, index_t self, std::span<real> r) const override {
    const auto W = u.of(self);
    std::array<std::vector<real>, 2> y;
    for (std::size_t s = 0; s < nst_; ++s) {
      gather_inputs(u, s, y);
      station_residual<real>(s, station(W, s), y, station(r, s));
    }
  }
  void block_jacobian(const dg::SlabState& u, index_t self, solver::BlockJacobi& P,
                      index_t first_block) const override {
    const auto W = u.of(self);
    for (std::size_t s = 0; s < nst_; ++s)
      station_jacobian(u, station(W, s), s, P.block(first_block + static_cast<index_t>(s)));
  }
  bool jacobian_times_vector(const dg::SlabState& u, const dg::SlabState& v, index_t self,
                             std::span<real> jv) const override {
    const auto W = u.of(self), dW = v.of(self);
    const std::size_t nb = block_size();
    std::vector<dual1> Wd(nb), Rd(nb);
    std::array<std::vector<real>, 2> y, ydot;
    std::array<std::vector<dual1>, 2> yd;
    for (std::size_t s = 0; s < nst_; ++s) {
      gather_inputs(u, s, y);
      gather_tangents(u, v, s, ydot);
      for (std::size_t sd = 0; sd < 2; ++sd) {
        yd[sd].resize(y[sd].size());
        for (std::size_t k = 0; k < y[sd].size(); ++k) {
          yd[sd][k] = dual1(y[sd][k]);
          yd[sd][k].d[0] = ydot[sd][k];
        }
      }
      const auto Ws = station(W, s), dWs = station(dW, s);
      for (std::size_t k = 0; k < nb; ++k) {
        Wd[k] = dual1(Ws[k]);
        Wd[k].d[0] = dWs[k];
      }
      station_residual<dual1>(s, Wd, yd, Rd);
      auto out = station(jv, s);
      for (std::size_t k = 0; k < nb; ++k) out[k] = Rd[k].d[0];
    }
    return true;
  }
  void scaling(const dg::SlabState& u0, index_t self, std::span<real> u_scale,
               std::span<real> f_scale) const override {
    const auto& sc = compute_scaling(u0, self);
    std::fill(u_scale.begin(), u_scale.end(), 1.0 / sc.U);
    std::fill(f_scale.begin(), f_scale.end(), 1.0 / sc.S);
  }

  /// Scaling magnitudes of ADR 0017 (exposed for reporting). T_own is the row magnitude of
  /// the own station blocks; T includes the fluid columns when the ports provide them
  /// (fluid_columns = true), otherwise T = T_own (stand-alone structure only, D32 §9).
  struct ScalingInfo {
    real U = 1, B = 0, T = 0, T_own = 0, S = 1, gamma = 0;
    bool fluid_columns = false;
  };
  [[nodiscard]] ScalingInfo compute_scaling(const dg::SlabState& u0, index_t self) const {
    ScalingInfo sc;
    real U = 0;
    for (std::size_t s = 0; s < nst_; ++s) {
      const auto H = std::span<const real>(Hn_).subspan(s * nw_, nw_);
      for (const Element& e : model_.elements()) {
        const Material& mat = model_.material(e.layer);
        for (std::size_t j = 0; j < e.n1(); ++j) {
          real Hj = 0;
          for (std::size_t m = 0; m < e.n1(); ++m) Hj += e.ops->V[j * e.n1() + m] * H[e.offset + m];
          const real T = mat.temperature_real(Hj);
          U = std::max(U, mat.rhocp<real>(T) * std::abs(T));
        }
      }
    }
    sc.U = U > 0 ? U : 1.0;
    const std::size_t nb = block_size();
    std::vector<real> pred(nb), R(nb), J(nb * nb), rows(nb);
    std::array<std::vector<real>, 2> y;
    const auto W0 = u0.of(self);
    sc.fluid_columns = true;
    bool any_port = false;
    for (std::size_t s = 0; s < nst_; ++s) {
      gather_inputs(u0, s, y);
      std::fill(pred.begin(), pred.end(), 0.0);
      std::copy_n(Hn_.begin() + static_cast<std::ptrdiff_t>(s * nw_), nw_, pred.begin());
      station_residual<real>(s, pred, y, R);
      for (const real r : R) sc.B = std::max(sc.B, std::abs(r));
      station_jacobian(u0, station(W0, s), s, J);
      for (std::size_t r = 0; r < nb; ++r) {
        real row = 0;
        for (std::size_t c = 0; c < nb; ++c) row += std::abs(J[r * nb + c]);
        rows[r] = row * sc.U;
        sc.T_own = std::max(sc.T_own, rows[r]);
      }
      bool provided = false;
      if (fluid_row_magnitudes(u0, s, station(W0, s), rows, provided)) any_port = true;
      if (!provided) sc.fluid_columns = false;
      for (const real r : rows) sc.T = std::max(sc.T, r);
    }
    if (!any_port) sc.fluid_columns = false;
    constexpr real u = std::numeric_limits<real>::epsilon() / 2;
    const real n = static_cast<real>(nb);
    sc.gamma = n * u / (1 - n * u);
    const real fnormtol = std::cbrt(std::numeric_limits<real>::epsilon());
    sc.S = std::max(sc.B, 100 * sc.gamma * sc.T / fnormtol);
    if (!(sc.S > 0)) sc.S = 1;
    return sc;
  }

  /// Adds to rows[r] (r = 0..block_size()-1, the own-block row magnitudes of station s) the
  /// magnitude of the fluid columns, sum_{q,k} |dR_r / d y_{q,k}| mag_{q,k}, with mag from
  /// FluidPort::input_magnitudes (D32 §9). Returns true if a side has closure inputs;
  /// `provided` is false if such a side's port does not supply the magnitudes.
  bool fluid_row_magnitudes(const dg::SlabState& u0, std::size_t s, std::span<const real> Ws,
                            std::span<real> rows, bool& provided) const {
    provided = true;
    bool any = false;
    const std::size_t nb = block_size();
    std::array<std::vector<real>, 2> y;
    gather_inputs(u0, s, y);
    for (std::size_t sd = 0; sd < 2; ++sd) {
      const std::size_t nv = closure_[sd] ? closure_[sd]->num_inputs() : 0;
      if (nv == 0) continue;
      any = true;
      std::vector<real> mag(nv * top_.nq, 0.0);
      if (!port_[sd]->input_magnitudes(u0, s, nv, top_.tau, mag)) {
        provided = false;
        continue;
      }
      // |dR/dy| in chunks of jac_chunk input columns (exact, dual numbers)
      std::array<std::vector<dualc>, 2> yd;
      for (std::size_t k = 0; k < 2; ++k) yd[k].assign(y[k].begin(), y[k].end());
      std::vector<dualc> Wd(Ws.begin(), Ws.end()), Rd(nb);
      const std::size_t ny = y[sd].size();
      for (std::size_t c0 = 0; c0 < ny; c0 += jac_chunk) {
        for (std::size_t k = 0; k < ny; ++k) {
          yd[sd][k] = dualc(y[sd][k]);
          if (k >= c0 && k < c0 + jac_chunk) yd[sd][k].d[k - c0] = 1;
        }
        station_residual<dualc>(s, Wd, yd, Rd);
        for (std::size_t r = 0; r < nb; ++r)
          for (std::size_t k = 0; k < jac_chunk && c0 + k < ny; ++k) rows[r] += std::abs(Rd[r].d[k]) * mag[c0 + k];
      }
    }
    return any;
  }

  // ------------------------------------------------------------------ kernels
  /// Residual of station s (generic scalar). W: block_size() unknowns; y[side]: closure
  /// inputs at the padded time nodes (time_nodes() * nv entries); R: block_size() rows. If
  /// `flux` is given it receives the surface fluxes per padded time node.
  template <class S>
  void station_residual(std::size_t s, std::span<const S> W, const std::array<std::vector<S>, 2>& y,
                        std::span<S> R,
                        std::vector<std::array<WallFlux<S>, 2>>* flux = nullptr) const {
    const std::size_t n1 = top_.n1, nq = top_.nq;
    std::fill(R.begin(), R.end(), S(0.0));
    std::vector<S> Hq(nw_), Sq(nw_);
    std::vector<real> load;
    std::vector<typename RadialModel::template ElemState<S>> es;
    const SurfaceClosure* cl[2] = {closure_[0].get(), closure_[1].get()};
    if (flux) flux->resize(nq);
    for (std::size_t q = 0; q < nq; ++q) {
      for (std::size_t i = 0; i < nw_; ++i) {
        S h(0.0);
        for (std::size_t m = 0; m < n1; ++m) h += W[m * nw_ + i] * top_.E[q * n1 + m];
        Hq[i] = h;
      }
      const real t = node_time(q);
      load_vector(s, t, load);
      SurfaceIO<S> io;
      for (std::size_t sd = 0; sd < 2; ++sd) {
        const std::size_t nv = cl[sd] ? cl[sd]->num_inputs() : 0;
        io.y[sd] = nv ? std::span<const S>(y[sd]).subspan(q * nv, nv) : std::span<const S>{};
      }
      std::fill(Sq.begin(), Sq.end(), S(0.0));
      model_.spatial_residual<S>(Hq, load, cl, io, t, Sq, es);
      if (flux) (*flux)[q] = {io.flux[0], io.flux[1]};
      if (steady()) {
        std::copy(Sq.begin(), Sq.end(), R.begin());
        return;
      }
      for (std::size_t a = 0; a < n1; ++a) {
        const real c = 0.5 * dt_ * top_.P[a * nq + q];
        if (c == 0) continue;
        for (std::size_t i = 0; i < nw_; ++i) R[a * nw_ + i] += Sq[i] * c;
      }
    }
    // time part: sum_m L[a][m] M W_m - l^-[a] M H^n
    std::vector<S> MW(n1 * nw_, S(0.0));
    for (std::size_t m = 0; m < n1; ++m) apply_mass<S>(W.subspan(m * nw_, nw_), std::span<S>(MW).subspan(m * nw_, nw_));
    std::vector<real> MH(nw_, 0.0);
    apply_mass<real>(std::span<const real>(Hn_).subspan(s * nw_, nw_), MH);
    for (std::size_t a = 0; a < n1; ++a) {
      for (std::size_t m = 0; m < n1; ++m) {
        const real c = top_.L[a * n1 + m];
        if (c == 0) continue;
        for (std::size_t i = 0; i < nw_; ++i) R[a * nw_ + i] += MW[m * nw_ + i] * c;
      }
      for (std::size_t i = 0; i < nw_; ++i) R[a * nw_ + i] -= top_.lm[a] * MH[i];
    }
  }

  /// Exact station block dR_s/dW_s (row-major, block_size()^2).
  void station_jacobian(const dg::SlabState& u, std::span<const real> Ws, std::size_t s,
                        std::span<real> block) const {
    const std::size_t nb = block_size();
    std::array<std::vector<real>, 2> y;
    gather_inputs(u, s, y);
    std::array<std::vector<dualc>, 2> yd;
    for (std::size_t sd = 0; sd < 2; ++sd) yd[sd].assign(y[sd].begin(), y[sd].end());
    std::vector<dualc> Wd(nb), Rd(nb);
    for (std::size_t c0 = 0; c0 < nb; c0 += jac_chunk) {
      for (std::size_t k = 0; k < nb; ++k) {
        Wd[k] = dualc(Ws[k]);
        if (k >= c0 && k < c0 + jac_chunk) Wd[k].d[k - c0] = 1;
      }
      station_residual<dualc>(s, Wd, yd, Rd);
      for (std::size_t r = 0; r < nb; ++r)
        for (std::size_t k = 0; k < jac_chunk && c0 + k < nb; ++k) block[r * nb + c0 + k] = Rd[r].d[k];
    }
  }

  // ------------------------------------------------------------------ coupling outputs
  /// Wetted perimeter 2 pi r_s (m).
  [[nodiscard]] real wetted_perimeter(Side side) const {
    return 2 * std::numbers::pi * model_.surface_radius(side);
  }
  /// Surface heat flux q'' (W/m^2, out of the wall) at the padded time nodes of the slab
  /// (time_nodes() values), station s.
  void surface_flux(const dg::SlabState& u, std::size_t s, Side side,
                    std::span<WallFlux<real>> out) const {
    std::array<std::vector<real>, 2> y;
    gather_inputs(u, s, y);
    const auto W = station(u.of(self_), s);
    surface_eval<real>(s, W, y, side, out);
  }
  /// Directional derivative of surface_flux at u in the direction v (wall and fluid parts).
  void surface_flux_tangent(const dg::SlabState& u, const dg::SlabState& v, std::size_t s,
                            Side side, std::span<WallFlux<real>> out) const {
    std::array<std::vector<real>, 2> y, ydot;
    gather_inputs(u, s, y);
    gather_tangents(u, v, s, ydot);
    std::array<std::vector<dual1>, 2> yd;
    for (std::size_t sd = 0; sd < 2; ++sd) {
      yd[sd].resize(y[sd].size());
      for (std::size_t k = 0; k < y[sd].size(); ++k) {
        yd[sd][k] = dual1(y[sd][k]);
        yd[sd][k].d[0] = ydot[sd][k];
      }
    }
    const auto W = station(u.of(self_), s), dW = station(v.of(self_), s);
    std::vector<dual1> Wd(W.size());
    for (std::size_t k = 0; k < W.size(); ++k) {
      Wd[k] = dual1(W[k]);
      Wd[k].d[0] = dW[k];
    }
    std::vector<WallFlux<dual1>> f(top_.nq);
    surface_eval<dual1>(s, Wd, yd, side, f);
    for (std::size_t q = 0; q < top_.nq; ++q)
      out[q] = {f[q].to_liquid.d[0], f[q].to_vapour.d[0], f[q].to_evaporation.d[0]};
  }
  /// Partial derivatives of q'' at padded time node q with respect to the closure inputs y_q
  /// (num_inputs() entries; for the fluid's own diagonal block).
  void surface_flux_partials(const dg::SlabState& u, std::size_t s, Side side, std::size_t q,
                             std::span<WallFlux<real>> d_dy) const {
    const std::size_t sd = side == Side::inner ? 0 : 1;
    const SurfaceClosure* c = closure_[sd].get();
    const std::size_t nv = c ? c->num_inputs() : 0;
    expects(nv <= jac_chunk && d_dy.size() == nv && q < top_.nq, "heat::surface_flux_partials: size");
    if (nv == 0) return;
    std::array<std::vector<real>, 2> y;
    gather_inputs(u, s, y);
    const auto W = station(u.of(self_), s);
    std::array<std::vector<dualc>, 2> yd;
    for (std::size_t k = 0; k < 2; ++k) yd[k].assign(y[k].begin(), y[k].end());
    for (std::size_t k = 0; k < nv; ++k) yd[sd][q * nv + k].d[k] = 1;
    std::vector<dualc> Wd(W.begin(), W.end());
    std::vector<WallFlux<dualc>> f(top_.nq);
    surface_eval<dualc>(s, Wd, yd, side, f);
    for (std::size_t k = 0; k < nv; ++k)
      d_dy[k] = {f[q].to_liquid.d[k], f[q].to_vapour.d[k], f[q].to_evaporation.d[k]};
  }

  /// Surface temperature and flux at the padded time nodes (generic scalar). Only the
  /// boundary element is touched: the surface is a CGL node, so T_s = Theta(H(xi_s)).
  template <class S>
  void surface_eval(std::size_t /*s*/, std::span<const S> W, const std::array<std::vector<S>, 2>& y,
                    Side side, std::span<WallFlux<S>> out, std::span<S> Ts = {}) const {
    const std::size_t sd = side == Side::inner ? 0 : 1;
    const Element& e = sd == 0 ? model_.elements().front() : model_.elements().back();
    const Material& mat = model_.material(e.layer);
    const SurfaceClosure* c = closure_[sd].get();
    const std::size_t nv = c ? c->num_inputs() : 0;
    for (std::size_t q = 0; q < top_.nq; ++q) {
      S Hs(0.0);
      for (std::size_t m = 0; m < top_.n1; ++m) {
        S tr(0.0);
        for (std::size_t i = 0; i < e.n1(); ++i) {
          const S w = W[m * nw_ + e.offset + i];
          tr += (sd == 1 || i % 2 == 0) ? w : -w;
        }
        Hs += tr * top_.E[q * top_.n1 + m];
      }
      const S T = mat.temperature(Hs);
      if (!Ts.empty()) Ts[q] = T;
      out[q] = c ? c->eval(T, nv ? std::span<const S>(y[sd]).subspan(q * nv, nv) : std::span<const S>{},
                           node_time(q))
                 : WallFlux<S>{};
    }
  }

  /// Chebyshev tau-series (time_levels() coefficients) of the surface temperature and of
  /// the total surface heat flux of station s at the slab state u: Pi_N of the padded
  /// interpolant of the nodal values (the projection the residual uses).
  void surface_series(const dg::SlabState& u, std::size_t s, Side side, std::span<real> T_tau,
                      std::span<real> q_tau) const {
    std::array<std::vector<real>, 2> y;
    gather_inputs(u, s, y);
    const std::size_t n1 = top_.n1, nq = top_.nq;
    std::vector<WallFlux<real>> f(nq);
    std::vector<real> Tn(nq);
    surface_eval<real>(s, station(u.of(self_), s), y, side, f, Tn);
    for (std::size_t a = 0; a < n1; ++a) {
      real tv = 0, qv = 0;
      for (std::size_t q = 0; q < nq; ++q) {
        tv += top_.P[a * nq + q] * Tn[q];
        qv += top_.P[a * nq + q] * f[q].total();
      }
      T_tau[a] = tv;
      q_tau[a] = qv;
    }
  }

  // ------------------------------------------------------------------ diagnostics
  /// Wall enthalpy per radian of station s at the current state H^n.
  [[nodiscard]] real energy(std::size_t s) const {
    return model_.energy(std::span<const real>(Hn_).subspan(s * nw_, nw_));
  }
  /// Wall enthalpy (J) of the whole structure: 2 pi sum_s length_s E_s.
  [[nodiscard]] real total_energy() const {
    real E = 0;
    for (std::size_t s = 0; s < nst_; ++s) E += lengths_[s] * energy(s);
    return 2 * std::numbers::pi * E;
  }
  /// Temperature T_h(r) of station s at the current state (interpolant of nodal T).
  [[nodiscard]] real temperature(std::size_t s, real r) const {
    const Element* e = model_.element_at(r);
    expects(e != nullptr, "heat::HeatStructure::temperature: r not in a layer");
    const auto H = std::span<const real>(Hn_).subspan(s * nw_ + e->offset, e->n1());
    typename RadialModel::template ElemState<real> st;
    model_.eval_element<real>(*e, H, st);
    return cheb::eval(st.Tc, RadialModel::xi_of(*e, r));
  }
  [[nodiscard]] real surface_temperature(std::size_t s, Side side) const {
    return temperature(s, model_.surface_radius(side));
  }
  /// Number of (station, time node, element) evaluations at u where the safeguard of
  /// T5 §5.2 is active (diagnostic for under-resolution).
  [[nodiscard]] std::size_t damped_elements(const dg::SlabState& u) const {
    std::size_t count = 0;
    const auto W = u.of(self_);
    std::vector<real> Hq(nw_);
    typename RadialModel::template ElemState<real> st;
    for (std::size_t s = 0; s < nst_; ++s)
      for (std::size_t q = 0; q < top_.nq; ++q) {
        for (std::size_t i = 0; i < nw_; ++i) {
          real h = 0;
          for (std::size_t m = 0; m < top_.n1; ++m) h += W[(s * top_.n1 + m) * nw_ + i] * top_.E[q * top_.n1 + m];
          Hq[i] = h;
        }
        for (const Element& e : model_.elements()) {
          model_.eval_element<real>(e, std::span<const real>(Hq).subspan(e.offset, e.n1()), st);
          if (st.damp < 1) ++count;
        }
      }
    return count;
  }
  /// Load vector of the volumetric source of station s at time t (empty if no source).
  void load_vector(std::size_t s, real t, std::vector<real>& load) const {
    if (!source_) {
      load.clear();
      return;
    }
    load.assign(nw_, 0.0);
    model_.add_load([&](const Element& e, std::size_t j) { return source_(s, e.layer, e.r_nodes[j], t); },
                    1.0, load);
  }
  /// Time of padded node q of the current slab (steady: the current time).
  [[nodiscard]] real node_time(std::size_t q) const noexcept {
    return steady() ? t_ : t_ + 0.5 * dt_ * (1 + top_.tau[q]);
  }
  template <class S>
  void apply_mass(std::span<const S> H, std::span<S> out) const {
    for (const Element& e : model_.elements()) {
      const std::size_t n1 = e.n1();
      for (std::size_t i = 0; i < n1; ++i) {
        S v(0.0);
        for (std::size_t j = 0; j < n1; ++j) v += H[e.offset + j] * e.M[i * n1 + j];
        out[e.offset + i] = v;
      }
    }
  }
  /// Closure inputs of station s at u (per side, padded-time-node major).
  void gather_inputs(const dg::SlabState& u, std::size_t s, std::array<std::vector<real>, 2>& y) const {
    for (std::size_t sd = 0; sd < 2; ++sd) {
      const std::size_t nv = closure_[sd] ? closure_[sd]->num_inputs() : 0;
      y[sd].assign(nv * top_.nq, 0.0);
      if (nv) port_[sd]->trace(u, s, nv, top_.tau, y[sd]);
    }
  }
  void gather_tangents(const dg::SlabState& u, const dg::SlabState& v, std::size_t s,
                       std::array<std::vector<real>, 2>& yd) const {
    for (std::size_t sd = 0; sd < 2; ++sd) {
      const std::size_t nv = closure_[sd] ? closure_[sd]->num_inputs() : 0;
      yd[sd].assign(nv * top_.nq, 0.0);
      if (nv) port_[sd]->trace_tangent(u, v, s, nv, top_.tau, yd[sd]);
    }
  }

private:
  std::span<real> station_hn(std::size_t s) { return std::span<real>(Hn_).subspan(s * nw_, nw_); }
  template <class T>
  [[nodiscard]] std::span<T> station(std::span<T> all, std::size_t s) const {
    return all.subspan(s * block_size(), block_size());
  }

  RadialModel model_;
  AxialMesh axial_;
  std::size_t nst_;
  Options opt_;
  TimeOps top_;
  std::size_t nw_;
  std::vector<real> Hn_;
  std::vector<real> lengths_;
  std::shared_ptr<const SurfaceClosure> closure_[2];
  const FluidPort* port_[2] = {nullptr, nullptr};
  std::function<real(std::size_t, std::size_t, real, real)> source_;
  index_t self_ = 0;
  real dt_ = 1.0, t_ = 0.0;
};

}  // namespace stdg::heat
