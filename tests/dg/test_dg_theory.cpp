// T1 Sect. 9 tests 3, 6 and 7 for the space-time slab (WP L0-D):
//   3. y' = -y^2: slab-end order of the time DG with exact product + Pi_N vs CGL collocation;
//   6. linear advection: the slab-end map equals R_{N,N+1}(dt L_h), the subdiagonal Pade
//      approximant of exp evaluated at the semi-discrete DG operator (T1 Prop. 7.2);
//   7. the strong-form residual (liftings) has the same moments as the weak form with exact
//      integration, on a random state, N = 1..8 (T1 Prop. 2.6).
// Neither test calls the nonlinear solver: the slab-end map comes from a dense solve with
// the exact Jacobian, and the weak form is evaluated independently by quadrature exact
// for the polynomial integrands.

#include <cmath>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

#include "stdg/dg/dg.hpp"
#include "stdg/solver/dense_lu.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::dg;

namespace {

std::mt19937 rng(12345);
real rnd(real a = 1) { return std::uniform_real_distribution<real>(-a, a)(rng); }

using Dense = std::vector<real>;  // row-major n x n

Dense mat_mul(const Dense& A, const Dense& B, std::size_t n) {
  Dense C(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < n; ++k)
      for (std::size_t j = 0; j < n; ++j) C[i * n + j] += A[i * n + k] * B[k * n + j];
  return C;
}

real norm_inf(const Dense& A, std::size_t n) {
  real m = 0;
  for (std::size_t i = 0; i < n; ++i) {
    real s = 0;
    for (std::size_t j = 0; j < n; ++j) s += std::abs(A[i * n + j]);
    m = std::max(m, s);
  }
  return m;
}

/// Polynomial sum_j c_j A^j by Horner.
Dense poly(const std::vector<real>& c, const Dense& A, std::size_t n) {
  Dense P(n * n, 0.0);
  for (std::size_t j = c.size(); j-- > 0;) {
    P = mat_mul(P, A, n);
    for (std::size_t i = 0; i < n; ++i) P[i * n + i] += c[j];
  }
  return P;
}

real fact(std::size_t k) {
  real f = 1;
  for (std::size_t i = 2; i <= k; ++i) f *= static_cast<real>(i);
  return f;
}

// ------------------------------------------------------------------ test 6
// [k/l] Pade approximant of exp, k = N, l = N + 1 (Hairer & Wanner II, Sect. IV.3):
//   P(z) = sum_j (k+l-j)! k! / ((k+l)! j! (k-j)!) z^j,
//   Q(z) = sum_j (k+l-j)! l! / ((k+l)! j! (l-j)!) (-z)^j.
// Check: the normwise residual of Q(A) M = P(A),
//   ||Q M - P|| / (||Q|| ||M|| + ||P||) <= 1e-13 (a priori; Q, P formed in floating point).
template <std::size_t N>
void slab_map_is_pade(real cfl) {
  constexpr index_t K = 4;
  constexpr std::size_t n1 = N + 1, nb = n1 * n1;
  constexpr auto nK = static_cast<std::size_t>(K);
  constexpr std::size_t m = nK * n1, n = nK * nb;
  ScalarSlab<LinearAdvection, N> s(LinearAdvection{1.0}, PeriodicMesh{K, 1.0, 0.0}, SlabOptions{});
  const real dt = cfl * s.mesh().dx();
  s.set_dt(dt);

  // dt L_h: for U = v (x) T_0(tau) and u^n = v, R = nu S(v) (x) T_0 and dv/dt = -(2/dt) nu S v.
  Dense A(m * m, 0.0);
  std::vector<real> v(m), U(n), R(n);
  real higher = 0;
  for (std::size_t j = 0; j < m; ++j) {
    std::fill(v.begin(), v.end(), 0.0);
    v[j] = 1;
    s.set_trace(v, 0);
    s.initial_guess(U);
    s.residual(U, R);
    for (std::size_t e = 0; e < nK; ++e) {
      for (std::size_t a = 0; a < n1; ++a) A[(e * n1 + a) * m + j] = -2 * R[e * nb + a];
      for (std::size_t c = n1; c < nb; ++c) higher = std::max(higher, std::abs(R[e * nb + c]));
    }
  }
  STDG_CHECK(higher <= 1e-14);  // S maps time-constant states to time-constant residuals

  // Slab-end map: R(U; u^n) = J U - B u^n is linear; J from tangent columns at U = 0.
  Dense J(n * n);
  std::vector<real> zero(n, 0.0), col(n);
  std::fill(v.begin(), v.end(), 0.0);
  s.set_trace(v, 0);
  for (std::size_t c = 0; c < n; ++c) {
    std::vector<real> ec(n, 0.0);
    ec[c] = 1;
    s.tangent(zero, ec, col);
    for (std::size_t r = 0; r < n; ++r) J[r * n + c] = col[r];
  }
  std::vector<index_t> piv(n);
  STDG_CHECK(solver::lu_factor(J, static_cast<index_t>(n), piv) == 0);
  Dense M(m * m);
  for (std::size_t j = 0; j < m; ++j) {
    std::fill(v.begin(), v.end(), 0.0);
    v[j] = 1;
    s.set_trace(v, 0);
    s.residual(zero, R);  // = -B e_j
    for (auto& x : R) x = -x;
    solver::lu_solve(J, static_cast<index_t>(n), piv, R);
    for (std::size_t e = 0; e < nK; ++e) {
      const auto tr = tau_end_trace<N>(std::span<const real>(R).subspan(e * nb, nb));
      for (std::size_t a = 0; a < n1; ++a) M[(e * n1 + a) * m + j] = tr[a];
    }
  }

  constexpr std::size_t k = N, l = N + 1;
  std::vector<real> p(k + 1), q(l + 1);
  for (std::size_t j = 0; j <= k; ++j)
    p[j] = fact(k + l - j) * fact(k) / (fact(k + l) * fact(j) * fact(k - j));
  for (std::size_t j = 0; j <= l; ++j)
    q[j] = (j % 2 ? -1 : 1) * fact(k + l - j) * fact(l) / (fact(k + l) * fact(j) * fact(l - j));
  const Dense P = poly(p, A, m), Q = poly(q, A, m);
  const Dense QM = mat_mul(Q, M, m);
  Dense D(m * m);
  for (std::size_t i = 0; i < m * m; ++i) D[i] = QM[i] - P[i];
  const real eta = norm_inf(D, m) / (norm_inf(Q, m) * norm_inf(M, m) + norm_inf(P, m));
  std::printf("  N=%zu CFL=%g: ||dt L_h|| %.1e, ||M|| %.2f, Pade residual %.1e\n", N, cfl,
              norm_inf(A, m), norm_inf(M, m), eta);
  STDG_CHECK(eta <= 1e-13);
}

// ------------------------------------------------------------------ test 7
constexpr std::size_t Mq = 64;  // CGL quadrature (I_64 + exact integration): exact to degree 64

const std::vector<real>& quad_weights() {
  static const std::vector<real> q = [] {
    const auto& W = cheb::values_to_coeffs_matrix<Mq>();
    constexpr auto w = cheb::integral_weights<Mq + 1>();
    std::vector<real> r(Mq + 1, 0.0);
    for (std::size_t k = 0; k <= Mq; ++k)
      for (std::size_t c = 0; c <= Mq; ++c) r[k] += w[c] * W(c, k);
    return r;
  }();
  return q;
}

real cheb_T(std::size_t a, real x) { return std::cos(static_cast<real>(a) * std::acos(x)); }
real cheb_dT(std::size_t a, real x) {  // T_a'(x) = a U_{a-1}(x), via the recurrence
  real u0 = 1, u1 = 2 * x, d = 0;
  if (a == 0) return 0;
  if (a == 1) return 1;
  for (std::size_t i = 2; i < a; ++i) {
    d = 2 * x * u1 - u0;
    u0 = u1;
    u1 = d;
  }
  return static_cast<real>(a) * u1;
}

template <std::size_t N>
real eval2(std::span<const real> U, real xi, real tau) {
  real s = 0;
  for (std::size_t b = 0; b <= N; ++b)
    for (std::size_t a = 0; a <= N; ++a) s += U[b * (N + 1) + a] * cheb_T(a, xi) * cheb_T(b, tau);
  return s;
}
template <std::size_t N>
real eval1(std::span<const real> c, real x) {
  real s = 0;
  for (std::size_t a = 0; a <= N; ++a) s += c[a] * cheb_T(a, x);
  return s;
}

/// Weak-form moments W_i(phi), phi = T_a(xi) T_b(tau), in the units of R:
///   int int d_tau u phi + int [u(xi,-1) - u^n] phi(xi,-1)
///   + nu [ -int int f(u) d_xi phi + int F_{i+1/2} phi(1,.) - int F_{i-1/2} phi(-1,.) ],
/// F = Rusanov with one speed per face and slab (max over the tau-CGL nodes).
/// Strong-form moments: int int R phi from the series R. Check |W - S| <= 1e-13 * scale.
template <class Law, std::size_t N>
void strong_equals_weak(const Law& law, real nu) {
  constexpr index_t K = 3;
  constexpr std::size_t n1 = N + 1, nb = n1 * n1;
  ScalarSlab<Law, N> s(law, PeriodicMesh{K, 1.0, 0.0}, SlabOptions{});
  s.set_dt(nu * s.mesh().dx());
  std::vector<real> un(static_cast<std::size_t>(K) * n1), U(static_cast<std::size_t>(s.size())),
      R(U.size());
  for (auto& x : un) x = rnd();
  for (auto& x : U) x = rnd();
  s.set_trace(un, 0);
  s.residual(U, R);

  const auto& x = cheb::cgl_nodes<Mq>();
  const auto& w = quad_weights();
  const auto& xn = cheb::cgl_nodes<N>();
  auto elem = [&](std::size_t e) { return std::span<const real>(U).subspan(e * nb, nb); };
  // numerical flux at face e + 1/2 (between e and e + 1), at tau
  auto smax = [&](std::size_t e) {
    const std::size_t r = (e + 1) % static_cast<std::size_t>(K);
    real sm = 0;
    for (std::size_t k = 0; k <= N; ++k)
      sm = std::max({sm, law.max_speed(eval2<N>(elem(e), 1, xn[k])),
                     law.max_speed(eval2<N>(elem(r), -1, xn[k]))});
    return sm;
  };
  auto Fhat = [&](std::size_t e, real sm, real tau) {
    const std::size_t r = (e + 1) % static_cast<std::size_t>(K);
    const real qL = eval2<N>(elem(e), 1, tau), qR = eval2<N>(elem(r), -1, tau);
    return 0.5 * (law.flux(qL) + law.flux(qR)) - 0.5 * sm * (qR - qL);
  };

  // tables T_a, T_a' at the quadrature nodes; grid values per element
  constexpr std::size_t nq = Mq + 1;
  std::vector<real> T(n1 * nq), dT(n1 * nq);
  for (std::size_t c = 0; c <= N; ++c)
    for (std::size_t i = 0; i < nq; ++i) {
      T[c * nq + i] = cheb_T(c, x[i]);
      dT[c * nq + i] = cheb_dT(c, x[i]);
    }
  auto grid = [&](std::span<const real> C, bool dtau) {  // C(xi_i, tau_j) -> g[i * nq + j]
    std::vector<real> tmp(n1 * nq, 0.0), g(nq * nq, 0.0);
    for (std::size_t b = 0; b <= N; ++b)
      for (std::size_t a = 0; a <= N; ++a)
        for (std::size_t i = 0; i < nq; ++i) tmp[b * nq + i] += C[b * n1 + a] * T[a * nq + i];
    const auto& Tt = dtau ? dT : T;
    for (std::size_t i = 0; i < nq; ++i)
      for (std::size_t b = 0; b <= N; ++b)
        for (std::size_t j = 0; j < nq; ++j) g[i * nq + j] += tmp[b * nq + i] * Tt[b * nq + j];
    return g;
  };

  real worst = 0, scale = 0;
  for (std::size_t e = 0; e < static_cast<std::size_t>(K); ++e) {
    const std::size_t l = (e + static_cast<std::size_t>(K) - 1) % static_cast<std::size_t>(K);
    const real sR = smax(e), sL = smax(l);
    const auto gR = grid(std::span<const real>(R).subspan(e * nb, nb), false);
    const auto gu = grid(elem(e), false);
    const auto gut = grid(elem(e), true);
    const auto une = std::span<const real>(un).subspan(e * n1, n1);
    std::vector<real> FR(nq), FL(nq), jump(nq);
    for (std::size_t i = 0; i < nq; ++i) {
      FR[i] = Fhat(e, sR, x[i]);
      FL[i] = Fhat(l, sL, x[i]);
      jump[i] = eval2<N>(elem(e), x[i], -1) - eval1<N>(une, x[i]);
    }
    for (std::size_t b = 0; b <= N; ++b)
      for (std::size_t a = 0; a <= N; ++a) {
        real S = 0, Wt = 0, Wv = 0, Wf = 0;
        for (std::size_t i = 0; i < nq; ++i) {
          for (std::size_t j = 0; j < nq; ++j) {
            const real ww = w[i] * w[j];
            const real phi = T[a * nq + i] * T[b * nq + j];
            S += ww * gR[i * nq + j] * phi;
            Wt += ww * gut[i * nq + j] * phi;
            Wv -= ww * law.flux(gu[i * nq + j]) * dT[a * nq + i] * T[b * nq + j];
          }
          // time face tau = -1 (integral over xi) and space faces (integral over tau)
          Wt += w[i] * jump[i] * T[a * nq + i] * cheb_T(b, -1);
          Wf += w[i] * (FR[i] * cheb_T(a, 1) - FL[i] * cheb_T(a, -1)) * T[b * nq + i];
        }
        const real W = Wt + nu * (Wv + Wf);
        worst = std::max(worst, std::abs(S - W));
        scale = std::max({scale, std::abs(Wt), std::abs(nu * Wv), std::abs(nu * Wf)});
      }
  }
  std::printf("  %s N=%zu nu=%g: max |strong - weak| %.1e (scale %.1e)\n",
              Law::flux_degree == 1 ? "advection" : "burgers", N, nu, worst, scale);
  STDG_CHECK(worst <= 1e-13 * scale);
}

template <std::size_t... Ns>
void strong_weak_all(std::index_sequence<Ns...>) {
  (strong_equals_weak<Burgers, Ns + 1>(Burgers{}, 0.7), ...);
  (strong_equals_weak<LinearAdvection, Ns + 1>(LinearAdvection{1.0}, 3.0), ...);
}

// ------------------------------------------------------------------ test 3
// y' = -y^2, y(0) = 1, y = 1/(1+t), integrated to T = 1 with n slabs. Slab residual
//   L_tau u + (h/2) G(u) - l^- y_prev = 0,  G = Pi_N(u u) (exact product + projection, the
//   default of the PDE kernel) or I_N(u^2) (CGL collocation).
// Expected slab-end orders (T1 Rem. 4.6): >= 2N+1 for Pi_N; N+1 (odd N) / N+2 (even N) for I_N.
template <std::size_t N>
real riccati_error(int nslabs, bool exact) {
  constexpr std::size_t n1 = N + 1;
  const auto& L = cheb::time_dg_operator<N>();
  const auto& lm = cheb::lift_minus<N>();
  const auto& V = cheb::coeffs_to_values_matrix<N>();
  const auto& Wv = cheb::values_to_coeffs_matrix<N>();
  const real h = 1.0 / nslabs;
  auto G = [&](const cheb::coeffs<N>& u, const cheb::coeffs<N>& v) {  // symmetric bilinear u*v
    if (exact) return cheb::l2_project<N>(cheb::product(u, v));
    const auto uv = cheb::matvec(V, u), vv = cheb::matvec(V, v);
    cheb::coeffs<N> pv{};
    for (std::size_t k = 0; k < n1; ++k) pv[k] = uv[k] * vv[k];
    return cheb::matvec(Wv, pv);
  };
  real y = 1;
  for (int sl = 0; sl < nslabs; ++sl) {
    cheb::coeffs<N> u{};
    u[0] = y;
    for (int it = 0; it < 30; ++it) {
      const auto g = G(u, u);
      std::vector<real> F(n1), Jm(n1 * n1);
      for (std::size_t i = 0; i < n1; ++i) {
        F[i] = -lm[i] * y + 0.5 * h * g[i];
        for (std::size_t j = 0; j < n1; ++j) F[i] += L(i, j) * u[j];
      }
      for (std::size_t c = 0; c < n1; ++c) {
        cheb::coeffs<N> ec{};
        ec[c] = 1;
        const auto dg = G(u, ec);
        for (std::size_t i = 0; i < n1; ++i) Jm[i * n1 + c] = L(i, c) + h * dg[i];
      }
      std::vector<index_t> piv(n1);
      if (solver::lu_factor(Jm, static_cast<index_t>(n1), piv) != 0) return -1;
      solver::lu_solve(Jm, static_cast<index_t>(n1), piv, F);
      real du = 0;
      for (std::size_t i = 0; i < n1; ++i) {
        u[i] -= F[i];
        du = std::max(du, std::abs(F[i]));
      }
      if (du <= 1e-16) break;
    }
    y = 0;
    for (std::size_t i = 0; i < n1; ++i) y += u[i];
  }
  return std::abs(y - 0.5);
}

template <std::size_t N>
void riccati_orders(int n0) {
  const real ea = riccati_error<N>(n0, true), eb = riccati_error<N>(2 * n0, true);
  const real ca = riccati_error<N>(n0, false), cb = riccati_error<N>(2 * n0, false);
  const real oe = std::log2(ea / eb), oc = std::log2(ca / cb);
  const real expect_c = N % 2 ? static_cast<real>(N) + 1 : static_cast<real>(N) + 2;
  std::printf("  N=%zu n=%d->%d: Pi_N %.2e -> %.2e order %.2f (>= %zu); I_N %.2e -> %.2e order %.2f (%g)\n",
              N, n0, 2 * n0, ea, eb, oe, 2 * N + 1, ca, cb, oc, expect_c);
  STDG_CHECK(oe >= 2 * static_cast<real>(N) + 0.75);
  STDG_CHECK(std::abs(oc - expect_c) <= 0.3);
}

}  // namespace

STDG_TEST(riccati_exact_product_vs_collocation) {
  riccati_orders<1>(16);
  riccati_orders<2>(8);
  riccati_orders<3>(4);
  riccati_orders<4>(2);
}

STDG_TEST(slab_end_map_is_subdiagonal_pade) {
  for (real cfl : {0.25, 1.0}) {
    slab_map_is_pade<1>(cfl);
    slab_map_is_pade<2>(cfl);
    slab_map_is_pade<3>(cfl);
    slab_map_is_pade<4>(cfl);
  }
}

STDG_TEST(strong_form_moments_equal_weak_form) { strong_weak_all(std::make_index_sequence<8>{}); }

int main() { return stdg::test::run_all(); }
