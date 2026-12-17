// Rounding error of the pointwise residual entries of stdg::bn::law against the a priori
// bound gamma_n T of PLAN.md D17 (D27 ruling 10, ADR 0027): n = law::pointwise_operation_count
// (declared by inspection), gamma_n = n u_r / (1 - n u_r), and T_i = (|J| U)_i the size of
// the terms of entry i (J the exact Jacobian of the kernel, U the D17 magnitudes,
// law::magnitude; for the fluctuations J is that of both D^- and D^+, see below). The reference is the same kernel evaluated in long double from the same
// double input. Asserted: error <= gamma_n T for every entry of flux, non-conservative
// product, relaxation source and both fluctuations; the margin max error / (gamma_n T) is
// printed, together with the smallest operation count that the measurement would allow.

#include <limits>

#include "bn_test_util.hpp"
#include "stdg/solver/scaling.hpp"

using namespace stdg;
using namespace stdg::bn;
using namespace stdg::bn::test;

namespace {

using ld = long double;

template <std::size_t m>
std::array<ld, m> widen(const std::array<real, m>& x) {
  std::array<ld, m> y{};
  for (std::size_t i = 0; i < m; ++i) y[i] = x[i];
  return y;
}

/// Largest error / (u_r T) over the entries of one kernel (T_i = 0: the entry must be 0).
struct tally {
  real worst = 0;     ///< max |got - ref| / (u_r T)
  bool zero_ok = true;
  template <std::size_t m>
  void add(const std::array<real, m>& got, const std::array<ld, m>& ref, const std::array<real, m>& T) {
    for (std::size_t i = 0; i < m; ++i) {
      const real err = static_cast<real>(std::fabs(static_cast<ld>(got[i]) - ref[i]));
      if (T[i] > 0) worst = std::max(worst, err / (solver::unit_roundoff * T[i]));
      else zero_ok = zero_ok && got[i] == 0;
    }
  }
};

template <std::size_t m>
std::array<real, m> term_size(const std::array<std::array<real, m>, m>& J, const std::array<real, m>& U) {
  std::array<real, m> T{};
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < m; ++j) T[i] += std::abs(J[i][j]) * U[j];
  return T;
}

template <class Law>
void check(Law L, const char* name, unsigned long long seed) {
  constexpr std::size_t n = Law::n;
  constexpr std::size_t m = Law::m;
  if constexpr (n >= 2) {
    L.relax.kappa_p = relaxation<n>::uniform(1e-4);
    L.relax.kappa_u = relaxation<n>::uniform(3e3);
    L.relax.kappa_t = relaxation<n>::uniform(2e5);
    L.relax.kappa_g = 5.0;
    L.relax.diffusivity = relaxation<n>::uniform(1e-5);
    if constexpr (n >= 3) {
      L.relax.lock_off = false;
      L.relax.tau_star = 1e-4;  // alpha_min: the D19 default
    }
  }
  constexpr long nops = Law::pointwise_operation_count;
  const real gamma = solver::rounding_bound(nops);
  rng r{seed};
  tally tf, tn, ts, tm, tp;
  for (int it = 0; it < 40; ++it) {
    const primitive_data<n> pl = random_state<n>(r), pr = random_state<n>(r);
    const std::array<real, 2> al{r(0.5, 2.0), r(-5, 5)}, ar{r(0.5, 2.0), r(-5, 5)};
    const auto ql = to_conservative(L.eos, pl, al[0]), qr = to_conservative(L.eos, pr, ar[0]);
    const auto Ul = L.magnitude(ql, al), Ur = L.magnitude(qr, ar);
    const auto qlL = widen(ql), qrL = widen(qr);
    const state<ld, n> wL = to_primitive(L.eos, qlL, al[0]);
    STDG_CHECK(wL.valid());
    // flux
    tf.add(L.flux(ql, al), bn::flux(wL, qlL), term_size(L.flux_jacobian(ql, al), Ul));
    // non-conservative product for dq = q_R - q_L, da = a_R - a_L
    std::array<real, m> dq{}, adq{};
    for (std::size_t i = 0; i < m; ++i) {
      dq[i] = qr[i] - ql[i];
      adq[i] = std::abs(dq[i]);
    }
    const std::array<real, 2> da{ar[0] - al[0], ar[1] - al[1]};
    {
      const auto NJ = L.nonconservative_jacobian(ql, dq, al, da);
      auto T = term_size(NJ.dq, Ul);
      const auto T2 = term_size(NJ.ddq, adq);
      for (std::size_t i = 0; i < m; ++i) T[i] += T2[i];
      tn.add(L.nonconservative(ql, dq, al, da), bn::nonconservative(wL, qlL, widen(dq), da[0], da[1], L.options.dalton), T);
    }
    // relaxation source
    if constexpr (Law::has_source) {
      ts.add(L.source(ql, al), relaxation_source(wL, L.relax).s, term_size(L.source_jacobian(ql, al), Ul));
    }
    // fluctuations
    {
      const auto FJ = L.fluctuation_jacobian(ql, qr, al, ar);
      const auto ref = L.template fluctuations_t<ld>(qlL, qrL, al, ar);
      const auto D = L.fluctuations(ql, qr, al, ar);
      // D^-/+ = central -/+ d/2 with central = (D^+ + D^-)/2 and d = D^+ - D^-: the terms of
      // either entry are bounded by the sizes of both, (|J^-| + |J^+|) U. (An upwinded entry
      // is a cancellation central - d/2 whose own Jacobian vanishes.)
      std::array<real, m> T{};
      for (const auto* J : {&FJ.dm_dql, &FJ.dp_dql}) {
        const auto t = term_size(*J, Ul);
        for (std::size_t i = 0; i < m; ++i) T[i] += t[i];
      }
      for (const auto* J : {&FJ.dm_dqr, &FJ.dp_dqr}) {
        const auto t = term_size(*J, Ur);
        for (std::size_t i = 0; i < m; ++i) T[i] += t[i];
      }
      tm.add(D.dm, ref.dm, T);
      tp.add(D.dp, ref.dp, T);
    }
  }
  const real worst = std::max({tf.worst, tn.worst, ts.worst, tm.worst, tp.worst});
  std::printf("  %s: declared n = %ld, gamma_n = %.2e; error / (u_r T): flux %.1f, ncp %.1f, source %.1f, "
              "D- %.1f, D+ %.1f; margin max error / (gamma_n T) = %.3f\n",
              name, nops, gamma, tf.worst, tn.worst, ts.worst, tm.worst, tp.worst,
              worst * solver::unit_roundoff / gamma);
  STDG_CHECK(tf.zero_ok && tn.zero_ok && ts.zero_ok && tm.zero_ok && tp.zero_ok);
  STDG_CHECK(worst * solver::unit_roundoff <= gamma);
  // the bound is not vacuous: the measurement is resolved (some error is seen)
  STDG_CHECK(worst > 0);
}

}  // namespace

STDG_TEST(residual_entries_round_within_gamma_n_T) {
  if (std::numeric_limits<ld>::digits <= std::numeric_limits<real>::digits) {
    std::printf("  long double is not wider than double on this platform: test skipped\n");
    return;
  }
  STDG_CHECK(law1::pointwise_operation_count == 32 + 48);
  STDG_CHECK(law3::pointwise_operation_count == 344);  // D27 alpha_min discussion: "344 of n = 3"
  check(make_law1(), "n = 1", 1);
  check(make_law2(), "n = 2", 2);
  check(make_law3(), "n = 3", 3);
  check(make_law4(), "n = 4", 4);
}

int main() { return stdg::test::run_all(); }
