#pragma once
// One time slab of the point-kinetics block: exact-Galerkin residual, exact Jacobian, and the
// border blocks to a coupled (thermal-hydraulic) system. Covers T4 sections 5.1 and 6.2E.
// WP L2b-PK (#57).
//
// Unknowns: the Chebyshev coefficients (degree N, D15) of every state variable over the slab,
// variable-major: Y[v (N+1) + k] multiplies T_k(xi) of variable v (layout in model.hpp).
// The rows are (galerkin.hpp)  E_v [K u_v - L u_v^-] - (h/2) int T_i F_v(u) dxi,  with
// E_n = Lambda (n-row scaled by Lambda, T4 1.2, regular as Lambda -> 0) and E_v = 1 otherwise.
//
// The reactivity in the n-row is (T4 2.1)
//   rho(t) = I_M[rho_ext + sum_r R_r(z_r)](t) - w_X chi(t) - w_S sigma(t).
// Here I_M is the interpolant at the 2N+1 padded CGL nodes of the slab. rho_ext(t) is any
// function; a Chebyshev series of degree <= 2N on the slab is reproduced exactly. The
// observables z_r are supplied by the coupled system as Chebyshev coefficients over the slab
// (degree N). The feedback functions R_r are evaluated at the padded nodes. The product
// rho * n and the bilinear burn-up terms Phi n chi, Phi n sigma are tested exactly.
//
// Bordered structure (T4 6.3). With K = kinetics and P = coupled unknowns:
//   J_KK                 jacobian() (dense) or Factorization (structured, exact solve);
//   J_KP = dR_K/dz dz/dU jacobian_observables() gives dR_K/dz over the observable coefficients;
//   J_PK                 the heat source is linear in Y; power() and power_jacobian() give
//                        the fission and decay-heat power series and their constant Jacobian.
// J_KK is block lower triangular: core (n, d, poisons) | actinide chain | each decay-heat
// group. The groups and the chain depend on n only. Factorization therefore solves J_KK
// exactly by one dense LU of the core plus small LUs.

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <span>
#include <vector>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/typed.hpp"
#include "stdg/core.hpp"
#include "stdg/kinetics/galerkin.hpp"
#include "stdg/kinetics/model.hpp"
#include "stdg/solver/dense_lu.hpp"

namespace stdg::kinetics {

/// Reactivity feedback R_r(z) of one observable (T4 2.1), with its exact derivative.
struct Feedback {
  std::function<real(real)> value;
  std::function<real(real)> derivative;
  /// Optional analytic continuation, used only by complex-step verification.
  std::function<std::complex<real>(std::complex<real>)> value_complex;
};

template <std::size_t N>
class KineticsSlab {
public:
  using Ops = GalerkinOps<N>;
  using cplx = std::complex<real>;
  static constexpr std::size_t n1 = N + 1;
  static constexpr std::size_t np = 2 * N + 1;

  KineticsSlab(KineticsModel model, std::function<real(real)> rho_ext,
               std::vector<Feedback> feedback = {})
      : model_(std::move(model)), rho_ext_(std::move(rho_ext)), fb_(std::move(feedback)) {
    model_.validate();
    lay_ = model_.layout();
    expects(static_cast<bool>(rho_ext_), "KineticsSlab: rho_ext required");
    for (const auto& f : fb_) expects(f.value && f.derivative, "KineticsSlab: feedback value and derivative");
    m_ = static_cast<std::size_t>(lay_.size());
    ym_.assign(m_, 0.0);
    mag_ = model_.magnitudes();
  }

  /// Prescribe the amplitude n(t) instead of solving the point-kinetics equation: the n-row
  /// becomes the exact L2 projection of the padded interpolant of n(t). Feedback, delayed
  /// neutrons and the poison reactivity are then not used for n. An empty function switches back.
  void set_prescribed_amplitude(std::function<real(real)> n_of_t) { n_presc_ = std::move(n_of_t); }
  [[nodiscard]] bool prescribed_amplitude() const noexcept { return static_cast<bool>(n_presc_); }

  [[nodiscard]] const KineticsModel& model() const noexcept { return model_; }
  [[nodiscard]] const Layout& layout() const noexcept { return lay_; }
  [[nodiscard]] index_t num_vars() const noexcept { return lay_.size(); }
  [[nodiscard]] index_t size() const noexcept { return lay_.size() * static_cast<index_t>(n1); }
  [[nodiscard]] index_t num_observables() const noexcept { return static_cast<index_t>(fb_.size()); }
  /// Length of the observable coefficient vector z: num_observables() (N+1).
  [[nodiscard]] index_t observable_size() const noexcept { return num_observables() * static_cast<index_t>(n1); }
  [[nodiscard]] real t0() const noexcept { return t0_; }
  [[nodiscard]] real h() const noexcept { return h_; }
  [[nodiscard]] std::span<const real> upwind_state() const noexcept { return ym_; }
  [[nodiscard]] real rho_ext(real t) const { return rho_ext_(t); }
  [[nodiscard]] const std::vector<Feedback>& feedback() const noexcept { return fb_; }

  /// Set the slab [t0, t0 + h] and the upwind state y^- (end value of the previous slab).
  void set_slab(real t0, real h, std::span<const real> y_minus) {
    expects(h > 0, "KineticsSlab::set_slab: h > 0");
    expects(y_minus.size() == m_, "KineticsSlab::set_slab: y_minus size");
    t0_ = t0;
    h_ = h;
    std::copy(y_minus.begin(), y_minus.end(), ym_.begin());
    const auto& x = Ops::nodes();
    for (std::size_t q = 0; q < np; ++q) rho_ext_nodes_[q] = rho_ext_(time(x[q]));
    if (n_presc_) {
      for (std::size_t q = 0; q < np; ++q) n_presc_nodes_[q] = n_presc_(time(x[q]));
      const auto c = padded_interpolant<N>(n_presc_, t0_, h_);
      for (std::size_t p = 0; p < np; ++p) npresc_[p] = c[p];
    }
    const auto& dh = model_.decay_heat;
    has_G_ = dh && static_cast<bool>(dh->capture_correction);
    if (has_G_) {
      const auto c = padded_interpolant<N>(dh->capture_correction, t0_, h_);
      for (std::size_t p = 0; p < np; ++p) Ghat_[p] = c[p];
    }
  }

  /// Time of the reference coordinate xi in the current slab.
  [[nodiscard]] real time(real xi) const noexcept { return t0_ + 0.5 * h_ * (xi + 1); }

  /// Initial guess: the upwind state, constant in time (prescribed n: its projection).
  void initial_guess(std::span<real> Y) const {
    expects(Y.size() == static_cast<std::size_t>(size()), "KineticsSlab::initial_guess: size");
    std::fill(Y.begin(), Y.end(), 0.0);
    for (std::size_t v = 0; v < m_; ++v) Y[v * n1] = ym_[v];
    if (n_presc_)
      for (std::size_t k = 0; k < n1; ++k) Y[k] = npresc_[k];
  }

  /// Value of variable v at reference coordinate xi.
  [[nodiscard]] real value(std::span<const real> Y, index_t v, real xi) const {
    return cheb::eval(Y.subspan(static_cast<std::size_t>(v) * n1, n1), xi);
  }
  /// Slab-end values u(t_{n+1}^-) (T4 5.4: the default output; no recovery).
  [[nodiscard]] std::vector<real> end_values(std::span<const real> Y) const {
    std::vector<real> y(m_);
    for (std::size_t v = 0; v < m_; ++v) {
      real s = 0;
      for (std::size_t k = 0; k < n1; ++k) s += Y[v * n1 + k];
      y[v] = s;
    }
    return y;
  }

  // ------------------------------------------------------------------ residual

  /// R(Y; z): z = observable Chebyshev coefficients (observable_size(); empty if none).
  void residual(std::span<const real> Y, std::span<const real> z, std::span<real> R) const {
    check_sizes(Y.size(), z.size(), R.size());
    std::array<real, np> rfb{};
    feedback_nodes(z, rfb, [](const Feedback& f, real v) { return f.value(v); });
    residual_impl<real>(Y, rfb, R);
  }

  /// Complex-step version (verification only): needs Feedback::value_complex for every
  /// observable.
  void residual_complex(std::span<const cplx> Y, std::span<const cplx> z, std::span<cplx> R) const {
    check_sizes(Y.size(), z.size(), R.size());
    std::array<cplx, np> rfb{};
    feedback_nodes(z, rfb, [](const Feedback& f, cplx v) {
      expects(static_cast<bool>(f.value_complex), "KineticsSlab::residual_complex: value_complex");
      return f.value_complex(v);
    });
    residual_impl<cplx>(Y, rfb, R);
  }

  // ------------------------------------------------------------------ Jacobians

  /// Dense J_KK = dR/dY, row-major size()^2.
  void jacobian(std::span<const real> Y, std::span<const real> z, std::span<real> J) const {
    const auto S = static_cast<std::size_t>(size());
    expects(J.size() == S * S, "KineticsSlab::jacobian: size");
    std::fill(J.begin(), J.end(), 0.0);
    const std::size_t nc = static_cast<std::size_t>(lay_.core()) * n1;
    std::vector<real> C(nc * nc);
    core_jacobian(Y, z, C);
    for (std::size_t r = 0; r < nc; ++r)
      for (std::size_t c = 0; c < nc; ++c) J[r * S + c] = C[r * nc + c];
    for_each_linear_block([&](std::size_t row0, std::size_t col0, std::size_t ncol0, const real* blk,
                              std::size_t bsz, real a_n) {
      for (std::size_t i = 0; i < bsz; ++i)
        for (std::size_t c = 0; c < bsz; ++c) J[(row0 + i) * S + col0 + c] = blk[i * bsz + c];
      // coupling of the first variable of the block to n (columns 0..N)
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) J[(row0 + i) * S + ncol0 + k] = -0.5 * h_ * a_n * ops().m(i, k);
    });
  }

  /// dR/dz, row-major size() x observable_size(). Only the n-row depends on z.
  void jacobian_observables(std::span<const real> Y, std::span<const real> z, std::span<real> Jz) const {
    const auto S = static_cast<std::size_t>(size());
    const auto Z = static_cast<std::size_t>(observable_size());
    expects(Jz.size() == S * Z && z.size() == Z, "KineticsSlab::jacobian_observables: size");
    std::fill(Jz.begin(), Jz.end(), 0.0);
    if (n_presc_ || Z == 0) return;
    const Ops& o = ops();
    const auto& V = cheb::values_to_coeffs_matrix<2 * N>();
    const auto& Pd = cheb::padded_values_matrix<N, 2 * N>();
    std::array<real, n1 * np> W{};  // W_ip = sum_k T3_ikp n_k
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t p = 0; p < np; ++p) {
        real s = 0;
        for (std::size_t k = 0; k < n1; ++k) s += o.t3(i, k, p) * Y[k];
        W[i * np + p] = s;
      }
    for (std::size_t r = 0; r < fb_.size(); ++r) {
      std::array<real, np> dR{};
      for (std::size_t q = 0; q < np; ++q) {
        real zq = 0;
        for (std::size_t l = 0; l < n1; ++l) zq += Pd(q, l) * z[r * n1 + l];
        dR[q] = fb_[r].derivative(zq);
      }
      for (std::size_t l = 0; l < n1; ++l) {
        std::array<real, np> dr{};  // d rhat_p / d z_{r,l}
        for (std::size_t p = 0; p < np; ++p) {
          real s = 0;
          for (std::size_t q = 0; q < np; ++q) s += V(p, q) * dR[q] * Pd(q, l);
          dr[p] = s;
        }
        for (std::size_t i = 0; i < n1; ++i) {
          real s = 0;
          for (std::size_t p = 0; p < np; ++p) s += W[i * np + p] * dr[p];
          Jz[i * Z + r * n1 + l] = -0.5 * h_ * s;
        }
      }
    }
  }

  // ------------------------------------------------------------------ heat source (J_PK)

  /// Chebyshev coefficients (degree N) over the slab of the fission power P_fis/P0 =
  /// prompt_fraction n and of the decay power P_dh/P0 = Pi_N[G sum_j h_j] + h_U + h_Np.
  /// Without a decay-heat model: P_fis/P0 = n, P_dh = 0. Linear in Y.
  void power(std::span<const real> Y, std::span<real> fission, std::span<real> decay) const {
    expects(fission.size() == n1 && decay.size() == n1, "KineticsSlab::power: size");
    std::vector<real> Jp(2 * n1 * static_cast<std::size_t>(size()));
    power_jacobian(Jp);
    const auto S = static_cast<std::size_t>(size());
    for (std::size_t r = 0; r < 2 * n1; ++r) {
      real s = 0;
      for (std::size_t c = 0; c < S; ++c) s += Jp[r * S + c] * Y[c];
      (r < n1 ? fission[r] : decay[r - n1]) = s;
    }
  }

  /// Constant Jacobian of power(): rows 0..N fission, N+1..2N+1 decay; row-major
  /// 2(N+1) x size().
  void power_jacobian(std::span<real> Jp) const {
    const auto S = static_cast<std::size_t>(size());
    expects(Jp.size() == 2 * n1 * S, "KineticsSlab::power_jacobian: size");
    std::fill(Jp.begin(), Jp.end(), 0.0);
    const auto& dh = model_.decay_heat;
    const real pf = dh ? dh->prompt_fraction : 1.0;
    for (std::size_t k = 0; k < n1; ++k) Jp[k * S + k] = pf;
    if (!dh) return;
    if (lay_.actinides)
      for (const index_t v : {lay_.hU(), lay_.hNp()})
        for (std::size_t k = 0; k < n1; ++k) Jp[(n1 + k) * S + static_cast<std::size_t>(v) * n1 + k] = 1.0;
    // Pi_N[G s]: solve M_N c = b, b_i = sum_{k,p} T3_ikp G_p s_k (or c = s without G).
    std::array<real, n1 * n1> P{};
    if (has_G_) {
      std::array<real, n1 * n1> B{};
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) {
          real s = 0;
          for (std::size_t p = 0; p < np; ++p) s += ops().t3(i, k, p) * Ghat_[p];
          B[i * n1 + k] = s;
        }
      P = mass_inverse_times(B);
    } else {
      for (std::size_t k = 0; k < n1; ++k) P[k * n1 + k] = 1.0;
    }
    for (index_t j = 0; j < lay_.J; ++j) {
      const std::size_t c0 = static_cast<std::size_t>(lay_.group(j)) * n1;
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) Jp[(n1 + i) * S + c0 + k] = P[i * n1 + k];
    }
  }

  // ------------------------------------------------------------------ structured J_KK

  /// Exact factorization of J_KK exploiting its block lower-triangular structure.
  class Factorization {
  public:
    explicit Factorization(const KineticsSlab& s) : s_(&s) {}

    /// Internal equilibration (D17): the LUs factor diag(row) J diag(col) and the solve maps
    /// back, so the pivots and the solve error are measured in the solver's scaled units.
    /// Empty spans: none. Takes effect at the next assemble().
    void set_equilibration(std::span<const real> row, std::span<const real> col) {
      er_.assign(row.begin(), row.end());
      ec_.assign(col.begin(), col.end());
    }

    void assemble(std::span<const real> Y, std::span<const real> z) {
      const KineticsSlab& s = *s_;
      nc_ = static_cast<std::size_t>(s.lay_.core()) * n1;
      core_.assign(nc_ * nc_, 0.0);
      s.core_jacobian(Y, z, core_);
      core_lu_ = core_;
      if (!er_.empty())
        for (std::size_t r = 0; r < nc_; ++r)
          for (std::size_t c = 0; c < nc_; ++c) core_lu_[r * nc_ + c] *= er_[r] * ec_[c];
      piv_.assign(nc_, 0);
      info_ = solver::lu_factor(core_lu_, static_cast<index_t>(nc_), piv_);
      blocks_.clear();
      s.for_each_linear_block([&](std::size_t row0, std::size_t, std::size_t, const real* blk,
                                  std::size_t bsz, real a_n) {
        Block b;
        b.row0 = row0;
        b.size = bsz;
        b.a_n = a_n;
        b.a.assign(blk, blk + bsz * bsz);
        b.lu = b.a;
        if (!er_.empty())
          for (std::size_t r = 0; r < bsz; ++r)
            for (std::size_t c = 0; c < bsz; ++c) b.lu[r * bsz + c] *= er_[row0 + r] * ec_[row0 + c];
        b.piv.assign(bsz, 0);
        const index_t inf = solver::lu_factor(b.lu, static_cast<index_t>(bsz), b.piv);
        if (inf != 0 && info_ == 0) info_ = static_cast<index_t>(row0) + inf;
        blocks_.push_back(std::move(b));
      });
    }
    /// 0 if every block LU succeeded (else as lu_factor: first zero/non-finite pivot + 1).
    [[nodiscard]] index_t info() const noexcept { return info_; }

    /// v <- J^{-1} v (exact block forward substitution).
    void solve_in_place(std::span<real> v) const {
      const bool eq = !er_.empty();
      if (eq)
        for (std::size_t r = 0; r < nc_; ++r) v[r] *= er_[r];
      solver::lu_solve(core_lu_, static_cast<index_t>(nc_), piv_, v.subspan(0, nc_));
      if (eq)
        for (std::size_t r = 0; r < nc_; ++r) v[r] *= ec_[r];
      const real hh = 0.5 * s_->h_;
      for (const Block& b : blocks_) {
        auto x = v.subspan(b.row0, b.size);
        for (std::size_t i = 0; i < n1; ++i) {
          real s = 0;
          for (std::size_t k = 0; k < n1; ++k) s += s_->ops().m(i, k) * v[k];
          x[i] += hh * b.a_n * s;
        }
        if (eq)
          for (std::size_t i = 0; i < b.size; ++i) x[i] *= er_[b.row0 + i];
        solver::lu_solve(b.lu, static_cast<index_t>(b.size), b.piv, x);
        if (eq)
          for (std::size_t i = 0; i < b.size; ++i) x[i] *= ec_[b.row0 + i];
      }
    }
    /// out <- J v.
    void apply(std::span<const real> v, std::span<real> out) const {
      for (std::size_t r = 0; r < nc_; ++r) {
        real s = 0;
        for (std::size_t c = 0; c < nc_; ++c) s += core_[r * nc_ + c] * v[c];
        out[r] = s;
      }
      const real hh = 0.5 * s_->h_;
      for (const Block& b : blocks_) {
        for (std::size_t i = 0; i < b.size; ++i) {
          real s = 0;
          for (std::size_t c = 0; c < b.size; ++c) s += b.a[i * b.size + c] * v[b.row0 + c];
          if (i < n1)
            for (std::size_t k = 0; k < n1; ++k) s -= hh * b.a_n * s_->ops().m(i, k) * v[k];
          out[b.row0 + i] = s;
        }
      }
    }
    /// Absolute row sums of J D^{-1}, D = diag(1/col_magnitude) (for residual scaling).
    void scaled_row_norms(std::span<const real> col_mag, std::span<real> out) const {
      for (std::size_t r = 0; r < nc_; ++r) {
        real s = 0;
        for (std::size_t c = 0; c < nc_; ++c) s += std::abs(core_[r * nc_ + c]) * col_mag[c];
        out[r] = s;
      }
      const real hh = 0.5 * s_->h_;
      for (const Block& b : blocks_)
        for (std::size_t i = 0; i < b.size; ++i) {
          real s = 0;
          for (std::size_t c = 0; c < b.size; ++c) s += std::abs(b.a[i * b.size + c]) * col_mag[b.row0 + c];
          if (i < n1)
            for (std::size_t k = 0; k < n1; ++k) s += hh * b.a_n * std::abs(s_->ops().m(i, k)) * col_mag[k];
          out[b.row0 + i] = s;
        }
    }
    /// Dense core block (row-major, (core vars (N+1))^2) of the last assembly.
    [[nodiscard]] std::span<const real> core() const noexcept { return core_; }

  private:
    struct Block {
      std::size_t row0 = 0, size = 0;
      real a_n = 0;
      std::vector<real> a, lu;
      std::vector<index_t> piv;
    };
    const KineticsSlab* s_;
    std::size_t nc_ = 0;
    std::vector<real> core_, core_lu_;
    std::vector<index_t> piv_;
    std::vector<Block> blocks_;
    std::vector<real> er_, ec_;
    index_t info_ = 0;
  };

  /// Declared operation count of one residual row (D17): K u over N+1 coefficients, the upwind
  /// term, and at most every variable's padded-node products (2N+1 nodes, N+1 coefficients),
  /// each a multiply and an add.
  [[nodiscard]] std::size_t residual_operation_count() const noexcept { return 2 * (n1 + 2 + m_ * n1 * np); }

  /// Unknown magnitude per entry. For each variable the largest of
  ///   - |y^-|, its upwind value (the slab's own size: quantities that decay over many decades
  ///     stay resolved relative to themselves);
  ///   - its equilibrium at the slab's amplitude scale n_ref (|n^-|, or max |n| over the padded
  ///     nodes when n is prescribed): the size the slab can drive it to from zero;
  ///   - eps times its equilibrium magnitude at n = 1 (double resolution at the model's scale;
  ///     keeps the scaled norms finite when everything has decayed to zero).
  [[nodiscard]] std::vector<real> unknown_magnitudes() const {
    constexpr real eps = std::numeric_limits<real>::epsilon();
    real nref = std::abs(ym_[0]);
    if (n_presc_)
      for (std::size_t q = 0; q < np; ++q) nref = std::max(nref, std::abs(n_presc_nodes_[q]));
    std::vector<real> base(m_);
    for (std::size_t v = 0; v < m_; ++v) base[v] = mag_[v] * nref;  // linear in n
    if (model_.poisons) {
      const auto e = model_.poisons->equilibrium(nref);
      for (std::size_t c = 0; c < 4; ++c) base[static_cast<std::size_t>(lay_.iota()) + c] = e[c];
    }
    std::vector<real> s(static_cast<std::size_t>(size()));
    for (std::size_t v = 0; v < m_; ++v) {
      real mv = std::max(base[v], eps * mag_[v]);
      if (std::isfinite(ym_[v])) mv = std::max(mv, std::abs(ym_[v]));
      if (!(std::isfinite(mv) && mv > 0)) mv = mag_[v];
      for (std::size_t k = 0; k < n1; ++k) s[v * n1 + k] = mv;
    }
    return s;
  }

  [[nodiscard]] static const Ops& ops() { return Ops::get(); }

private:
  void check_sizes(std::size_t y, std::size_t z, std::size_t r) const {
    expects(y == static_cast<std::size_t>(size()) && r == y, "KineticsSlab: Y/R size");
    expects(z == static_cast<std::size_t>(observable_size()), "KineticsSlab: observable size");
  }

  template <class T, class Fn>
  void feedback_nodes(std::span<const T> z, std::array<T, np>& rfb, Fn&& eval) const {
    const auto& Pd = cheb::padded_values_matrix<N, 2 * N>();
    for (std::size_t q = 0; q < np; ++q) rfb[q] = T(0);
    for (std::size_t r = 0; r < fb_.size(); ++r)
      for (std::size_t q = 0; q < np; ++q) {
        T zq = T(0);
        for (std::size_t l = 0; l < n1; ++l) zq += Pd(q, l) * z[r * n1 + l];
        rfb[q] += eval(fb_[r], zq);
      }
  }

  /// Degree-2N coefficients of rho = I_M[rho_ext + rho_fb] - beta - w_X chi - w_S sigma.
  template <class T>
  std::array<T, np> rho_coeffs(std::span<const T> Y, const std::array<T, np>& rfb) const {
    const auto& V = cheb::values_to_coeffs_matrix<2 * N>();
    std::array<T, np> r{};
    for (std::size_t p = 0; p < np; ++p) {
      T s = T(0);
      for (std::size_t q = 0; q < np; ++q) s += V(p, q) * (rho_ext_nodes_[q] + rfb[q]);
      r[p] = s;
    }
    r[0] -= model_.dn.beta_total();
    if (model_.poisons) {
      const auto& P = *model_.poisons;
      const auto ch = static_cast<std::size_t>(lay_.chi()) * n1, sg = static_cast<std::size_t>(lay_.sigma()) * n1;
      for (std::size_t k = 0; k < n1; ++k) r[k] -= P.w_X * Y[ch + k] + P.w_S * Y[sg + k];
    }
    return r;
  }

  template <class T>
  void residual_impl(std::span<const T> Y, const std::array<T, np>& rfb, std::span<T> R) const {
    const Ops& o = ops();
    const real hh = 0.5 * h_;
    auto var = [&](index_t v) { return Y.subspan(static_cast<std::size_t>(v) * n1, n1); };
    auto Mv = [&](std::span<const T> u, std::size_t i) {
      T s = T(0);
      for (std::size_t k = 0; k < n1; ++k) s += o.m(i, k) * u[k];
      return s;
    };
    auto dg = [&](index_t v, real E, std::size_t i) {  // E [K u - L u^-]_i
      auto u = var(v);
      T s = T(0);
      for (std::size_t k = 0; k < n1; ++k) s += o.k(i, k) * u[k];
      return E * (s - o.L[i] * ym_[static_cast<std::size_t>(v)]);
    };
    auto bil = [&](std::span<const T> a, std::span<const T> b, std::size_t i) {  // int T_i a b
      T s = T(0);
      for (std::size_t j = 0; j < n1; ++j)
        for (std::size_t k = 0; k < n1; ++k) s += o.t3(i, j, k) * a[j] * b[k];
      return s;
    };
    auto row = [&](index_t v, std::size_t i) -> T& { return R[static_cast<std::size_t>(v) * n1 + i]; };
    const auto n = var(0);
    const auto& dn = model_.dn;

    // amplitude row
    if (n_presc_) {
      for (std::size_t i = 0; i < n1; ++i) {
        T s = Mv(n, i);
        for (std::size_t p = 0; p < np; ++p) s -= o.m(i, p) * npresc_[p];
        row(0, i) = s;
      }
    } else {
      const auto r = rho_coeffs<T>(Y, rfb);
      for (std::size_t i = 0; i < n1; ++i) {
        T f = T(0);
        for (std::size_t k = 0; k < n1; ++k)
          for (std::size_t p = 0; p < np; ++p) f += o.t3(i, k, p) * r[p] * n[k];
        for (index_t g = 0; g < lay_.G; ++g) f += dn.lambda[static_cast<std::size_t>(g)] * Mv(var(lay_.d(g)), i);
        f += dn.Lambda * model_.q * o.I[i];
        row(0, i) = dg(0, dn.Lambda, i) - hh * f;
      }
    }
    // precursors
    for (index_t g = 0; g < lay_.G; ++g) {
      const auto gi = static_cast<std::size_t>(g);
      for (std::size_t i = 0; i < n1; ++i)
        row(lay_.d(g), i) = dg(lay_.d(g), 1.0, i) - hh * (dn.beta[gi] * Mv(n, i) - dn.lambda[gi] * Mv(var(lay_.d(g)), i));
    }
    // poisons (T4 4.3)
    if (model_.poisons) {
      const auto& P = *model_.poisons;
      const auto io = var(lay_.iota()), ch = var(lay_.chi()), pm = var(lay_.pi()), sg = var(lay_.sigma());
      for (std::size_t i = 0; i < n1; ++i) {
        const T Mn = Mv(n, i);
        row(lay_.iota(), i) = dg(lay_.iota(), 1.0, i) - hh * (P.gamma_I / P.nu * P.Phi_X * Mn - P.lambda_I * Mv(io, i));
        row(lay_.chi(), i) = dg(lay_.chi(), 1.0, i) -
                             hh * (P.gamma_X / P.nu * P.Phi_X * Mn + P.lambda_I * Mv(io, i) - P.lambda_X * Mv(ch, i) -
                                   P.Phi_X * bil(n, ch, i));
        row(lay_.pi(), i) = dg(lay_.pi(), 1.0, i) - hh * (P.gamma_P / P.nu * P.Phi_S * Mn - P.lambda_P * Mv(pm, i));
        row(lay_.sigma(), i) = dg(lay_.sigma(), 1.0, i) - hh * (P.lambda_P * Mv(pm, i) - P.Phi_S * bil(n, sg, i));
      }
    }
    // decay heat (T4 3.1, 3.2)
    if (model_.decay_heat) {
      const auto& D = *model_.decay_heat;
      for (std::size_t i = 0; i < n1; ++i) {
        const T Mn = Mv(n, i);
        if (lay_.actinides) {
          row(lay_.hU(), i) = dg(lay_.hU(), 1.0, i) - hh * (D.a_U * Mn - D.lambda_U * Mv(var(lay_.hU()), i));
          row(lay_.hNp(), i) = dg(lay_.hNp(), 1.0, i) -
                               hh * (D.lambda_Np * D.e_ratio * Mv(var(lay_.hU()), i) - D.lambda_Np * Mv(var(lay_.hNp()), i));
        }
        for (index_t j = 0; j < lay_.J; ++j) {
          const auto jj = static_cast<std::size_t>(j);
          row(lay_.group(j), i) = dg(lay_.group(j), 1.0, i) - hh * (D.a[jj] * Mn - D.lambda[jj] * Mv(var(lay_.group(j)), i));
        }
      }
    }
  }

  /// Dense Jacobian of the core rows (n, d, poisons) with respect to the core unknowns.
  void core_jacobian(std::span<const real> Y, std::span<const real> z, std::span<real> C) const {
    const Ops& o = ops();
    const std::size_t nc = static_cast<std::size_t>(lay_.core()) * n1;
    std::fill(C.begin(), C.end(), 0.0);
    const real hh = 0.5 * h_;
    auto at = [&](index_t rv, std::size_t i, index_t cv, std::size_t k) -> real& {
      return C[(static_cast<std::size_t>(rv) * n1 + i) * nc + static_cast<std::size_t>(cv) * n1 + k];
    };
    auto var = [&](index_t v) { return Y.subspan(static_cast<std::size_t>(v) * n1, n1); };
    auto Tn = [&](std::span<const real> u, std::size_t i, std::size_t k) {  // sum_j T3_ijk u_j
      real s = 0;
      for (std::size_t j = 0; j < n1; ++j) s += o.t3(i, j, k) * u[j];
      return s;
    };
    const auto n = var(0);
    const auto& dn = model_.dn;
    if (n_presc_) {
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) at(0, i, 0, k) = o.m(i, k);
    } else {
      std::array<real, np> rfb{};
      feedback_nodes(z, rfb, [](const Feedback& f, real v) { return f.value(v); });
      const auto r = rho_coeffs<real>(Y, rfb);
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) {
          real s = 0;
          for (std::size_t p = 0; p < np; ++p) s += o.t3(i, k, p) * r[p];
          at(0, i, 0, k) = dn.Lambda * o.k(i, k) - hh * s;
          for (index_t g = 0; g < lay_.G; ++g) at(0, i, lay_.d(g), k) = -hh * dn.lambda[static_cast<std::size_t>(g)] * o.m(i, k);
          if (model_.poisons) {
            const real tn = Tn(n, i, k);
            at(0, i, lay_.chi(), k) = hh * model_.poisons->w_X * tn;
            at(0, i, lay_.sigma(), k) = hh * model_.poisons->w_S * tn;
          }
        }
    }
    for (index_t g = 0; g < lay_.G; ++g) {
      const auto gi = static_cast<std::size_t>(g);
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) {
          at(lay_.d(g), i, lay_.d(g), k) = o.k(i, k) + hh * dn.lambda[gi] * o.m(i, k);
          at(lay_.d(g), i, 0, k) = -hh * dn.beta[gi] * o.m(i, k);
        }
    }
    if (model_.poisons) {
      const auto& P = *model_.poisons;
      const auto ch = var(lay_.chi()), sg = var(lay_.sigma());
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) {
          const real mk = o.m(i, k), kk = o.k(i, k), tn = Tn(n, i, k);
          at(lay_.iota(), i, lay_.iota(), k) = kk + hh * P.lambda_I * mk;
          at(lay_.iota(), i, 0, k) = -hh * P.gamma_I / P.nu * P.Phi_X * mk;
          at(lay_.chi(), i, lay_.chi(), k) = kk + hh * (P.lambda_X * mk + P.Phi_X * tn);
          at(lay_.chi(), i, lay_.iota(), k) = -hh * P.lambda_I * mk;
          at(lay_.chi(), i, 0, k) = -hh * (P.gamma_X / P.nu * P.Phi_X * mk - P.Phi_X * Tn(ch, i, k));
          at(lay_.pi(), i, lay_.pi(), k) = kk + hh * P.lambda_P * mk;
          at(lay_.pi(), i, 0, k) = -hh * P.gamma_P / P.nu * P.Phi_S * mk;
          at(lay_.sigma(), i, lay_.sigma(), k) = kk + hh * P.Phi_S * tn;
          at(lay_.sigma(), i, lay_.pi(), k) = -hh * P.lambda_P * mk;
          at(lay_.sigma(), i, 0, k) = hh * P.Phi_S * Tn(sg, i, k);
        }
    }
  }

  /// Calls fn(row0, col0, ncol0, block, bsz, a_n) for the actinide chain and each decay-heat
  /// group: block = diagonal block (bsz x bsz, row-major); the first variable of the block is
  /// fed by n with rate a_n (off-diagonal block -(h/2) a_n M at columns ncol0 = 0).
  template <class Fn>
  void for_each_linear_block(Fn&& fn) const {
    if (!model_.decay_heat) return;
    const Ops& o = ops();
    const auto& D = *model_.decay_heat;
    const real hh = 0.5 * h_;
    if (lay_.actinides) {
      const std::size_t b = 2 * n1;
      std::vector<real> A(b * b, 0.0);
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) {
          A[i * b + k] = o.k(i, k) + hh * D.lambda_U * o.m(i, k);
          A[(n1 + i) * b + k] = -hh * D.lambda_Np * D.e_ratio * o.m(i, k);
          A[(n1 + i) * b + n1 + k] = o.k(i, k) + hh * D.lambda_Np * o.m(i, k);
        }
      fn(static_cast<std::size_t>(lay_.hU()) * n1, static_cast<std::size_t>(lay_.hU()) * n1, std::size_t{0},
         A.data(), b, D.a_U);
    }
    std::array<real, n1 * n1> A{};
    for (index_t j = 0; j < lay_.J; ++j) {
      const real lam = D.lambda[static_cast<std::size_t>(j)];
      for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t k = 0; k < n1; ++k) A[i * n1 + k] = o.k(i, k) + hh * lam * o.m(i, k);
      const std::size_t r0 = static_cast<std::size_t>(lay_.group(j)) * n1;
      fn(r0, r0, std::size_t{0}, A.data(), n1, D.a[static_cast<std::size_t>(j)]);
    }
  }

  /// M_N^{-1} B for the square mass matrix M_N = (M_ik), i, k <= N (Gauss-Jordan, long double).
  static std::array<real, n1 * n1> mass_inverse_times(const std::array<real, n1 * n1>& B) {
    std::array<long double, n1 * n1> A{}, X{};
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t k = 0; k < n1; ++k) {
        A[i * n1 + k] = ops().m(i, k);
        X[i * n1 + k] = B[i * n1 + k];
      }
    for (std::size_t c = 0; c < n1; ++c) {
      std::size_t pr = c;
      for (std::size_t r = c + 1; r < n1; ++r)
        if (std::abs(A[r * n1 + c]) > std::abs(A[pr * n1 + c])) pr = r;
      for (std::size_t k = 0; k < n1; ++k) {
        std::swap(A[c * n1 + k], A[pr * n1 + k]);
        std::swap(X[c * n1 + k], X[pr * n1 + k]);
      }
      const long double d = A[c * n1 + c];
      for (std::size_t r = 0; r < n1; ++r) {
        if (r == c) continue;
        const long double f = A[r * n1 + c] / d;
        for (std::size_t k = 0; k < n1; ++k) {
          A[r * n1 + k] -= f * A[c * n1 + k];
          X[r * n1 + k] -= f * X[c * n1 + k];
        }
      }
    }
    std::array<real, n1 * n1> out{};
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t k = 0; k < n1; ++k) out[i * n1 + k] = static_cast<real>(X[i * n1 + k] / A[i * n1 + i]);
    return out;
  }

  KineticsModel model_;
  std::function<real(real)> rho_ext_;
  std::vector<Feedback> fb_;
  std::function<real(real)> n_presc_;
  Layout lay_;
  std::size_t m_ = 0;
  std::vector<real> ym_, mag_;
  real t0_ = 0, h_ = 1;
  std::array<real, np> rho_ext_nodes_{}, npresc_{}, n_presc_nodes_{}, Ghat_{};
  bool has_G_ = false;
};

/// Bernstein lower bound (T4 5.6, remedy 1; report only): the smallest Bernstein coefficient
/// on [0, 1] of the degree-N polynomial with Chebyshev coefficients c (on xi = 2s - 1), and the
/// largest absolute Bernstein coefficient. min <= min_s u(s), max >= max_s |u(s)|.
struct BernsteinBounds {
  real min = 0, max_abs = 0;
};
[[nodiscard]] BernsteinBounds bernstein_bounds(std::span<const real> c);

}  // namespace stdg::kinetics
