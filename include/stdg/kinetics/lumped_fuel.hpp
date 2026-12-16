#pragma once
// Lumped fuel-temperature model: a minimal Coupling for verification and for the standalone
// driver. It is not a plant model. WP L2b-PK (#57).
//
//   theta' = a (P(t)/P0 - 1) - b theta,     P/P0 = fission + decay power (KineticsSlab::power)
//
// theta is a dimensionless temperature rise. It is the single observable (z = theta) for a
// reactivity feedback R(theta), e.g. Doppler -a_D (sqrt(1 + theta) - 1) (T4 5.4 test). The time
// discretisation is the same upwind DG(N) in Chebyshev coefficients as the kinetics block
// (galerkin.hpp).

#include <span>
#include <vector>

#include "stdg/kinetics/galerkin.hpp"
#include "stdg/kinetics/march.hpp"

namespace stdg::kinetics {

template <std::size_t N>
class LumpedFuel final : public Coupling<N> {
public:
  static constexpr std::size_t n1 = N + 1;
  LumpedFuel(real a, real b, real theta0 = 0) : a_(a), b_(b), theta_(theta0) {
    expects(a > 0 && b > 0, "LumpedFuel: a, b > 0");
  }
  [[nodiscard]] index_t size() const override { return static_cast<index_t>(n1); }
  [[nodiscard]] std::vector<real> magnitudes() const override { return std::vector<real>(n1, a_ / b_); }
  /// One row: K x, M x and M (p_fis + p_dh) over N+1 coefficients, plus the source terms.
  [[nodiscard]] std::size_t operation_count() const override { return 2 * (4 * n1 + 4); }
  void set_slab(real t0, real h) override {
    t0_ = t0;
    h_ = h;
  }
  void initial_guess(std::span<real> X) const override {
    for (std::size_t k = 0; k < n1; ++k) X[k] = k == 0 ? theta_ : 0.0;
  }
  void accept(std::span<const real> X) override {
    real s = 0;
    for (std::size_t k = 0; k < n1; ++k) s += X[k];
    theta_ = s;
  }
  void observables(std::span<const real> X, std::span<real> z, std::span<real> dzdX) const override {
    for (std::size_t k = 0; k < n1; ++k) {
      z[k] = X[k];
      for (std::size_t j = 0; j < n1; ++j) dzdX[k * n1 + j] = k == j ? 1.0 : 0.0;
    }
  }
  void residual(std::span<const real> X, std::span<const real> pf, std::span<const real> pd,
                std::span<real> R) const override {
    const auto& o = GalerkinOps<N>::get();
    for (std::size_t i = 0; i < n1; ++i) {
      real kx = 0, mx = 0, mp = 0;
      for (std::size_t k = 0; k < n1; ++k) {
        kx += o.k(i, k) * X[k];
        mx += o.m(i, k) * X[k];
        mp += o.m(i, k) * (pf[k] + pd[k]);
      }
      R[i] = kx - o.L[i] * theta_ - 0.5 * h_ * (a_ * (mp - o.I[i]) - b_ * mx);
    }
  }
  void jacobian(std::span<const real>, std::span<const real>, std::span<const real>, std::span<real> JXX,
                std::span<real> JXp) const override {
    const auto& o = GalerkinOps<N>::get();
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t k = 0; k < n1; ++k) {
        JXX[i * n1 + k] = o.k(i, k) + 0.5 * h_ * b_ * o.m(i, k);
        JXp[i * 2 * n1 + k] = -0.5 * h_ * a_ * o.m(i, k);
        JXp[i * 2 * n1 + n1 + k] = -0.5 * h_ * a_ * o.m(i, k);
      }
  }
  [[nodiscard]] real theta() const noexcept { return theta_; }

private:
  real a_, b_, theta_;
  real t0_ = 0, h_ = 1;
};

}  // namespace stdg::kinetics
