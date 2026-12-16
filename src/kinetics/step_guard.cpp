// Step guard ingredients (T4 5.3), eigenvalues, Bernstein bounds (T4 5.6). WP L2b-PK (#57).
#include "stdg/kinetics/step_guard.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "stdg/kinetics/slab.hpp"

namespace stdg::kinetics {

namespace {
long double factorial(std::size_t n) {
  long double f = 1;
  for (std::size_t i = 2; i <= n; ++i) f *= static_cast<long double>(i);
  return f;
}
long double horner(const std::vector<long double>& c, long double z) {
  long double s = 0;
  for (std::size_t i = c.size(); i-- > 0;) s = s * z + c[i];
  return s;
}
}  // namespace

std::vector<long double> pade_numerator(std::size_t N) {
  std::vector<long double> c(N + 1);
  for (std::size_t i = 0; i <= N; ++i)
    c[i] = factorial(2 * N + 1 - i) * factorial(N) / (factorial(2 * N + 1) * factorial(i) * factorial(N - i));
  return c;
}

std::vector<long double> pade_denominator(std::size_t N) {
  std::vector<long double> c(N + 2);
  for (std::size_t i = 0; i <= N + 1; ++i) {
    const long double a = factorial(2 * N + 1 - i) * factorial(N + 1) / (factorial(2 * N + 1) * factorial(i) * factorial(N + 1 - i));
    c[i] = (i % 2 == 0) ? a : -a;
  }
  return c;
}

real pade_real_pole(std::size_t N) {
  const auto q = pade_denominator(N);
  // Cauchy bound on the roots: 1 + max |q_i / q_lead|.
  long double B = 0;
  for (std::size_t i = 0; i + 1 < q.size(); ++i) B = std::max(B, std::abs(q[i] / q.back()));
  B += 1;
  // Q(0) = 1 > 0; scan for the first sign change on (0, B].
  const int nscan = 4096;
  long double lo = 0, hi = -1;
  for (int k = 1; k <= nscan; ++k) {
    const long double z = B * static_cast<long double>(k) / nscan;
    if (horner(q, z) <= 0) {
      hi = z;
      lo = B * static_cast<long double>(k - 1) / nscan;
      break;
    }
  }
  if (hi < 0) return std::numeric_limits<real>::quiet_NaN();
  for (int it = 0; it < 200; ++it) {
    const long double mid = 0.5L * (lo + hi);
    (horner(q, mid) > 0 ? lo : hi) = mid;
  }
  return static_cast<real>(0.5L * (lo + hi));
}

namespace detail {

long double cheb_eval_ld(const long double* c, std::size_t n, long double x) {
  long double b1 = 0, b2 = 0;
  for (std::size_t k = n; k-- > 1;) {
    const long double b0 = c[k] + 2 * x * b1 - b2;
    b2 = b1;
    b1 = b0;
  }
  return c[0] + x * b1 - b2;
}

long double poly_min_on_interval(const long double* c, std::size_t n) {
  // Dense sampling of [-1, 1], then golden-section refinement in the bracket of the best
  // sample (a polynomial of degree <= 16 has at most one local minimum per bracket of the grid).
  const int ns = 4096;
  int best = 0;
  long double fbest = cheb_eval_ld(c, n, -1);
  for (int k = 1; k <= ns; ++k) {
    const long double x = -1 + 2 * static_cast<long double>(k) / ns;
    const long double f = cheb_eval_ld(c, n, x);
    if (f < fbest) {
      fbest = f;
      best = k;
    }
  }
  long double a = -1 + 2 * static_cast<long double>(std::max(best - 1, 0)) / ns;
  long double b = -1 + 2 * static_cast<long double>(std::min(best + 1, ns)) / ns;
  const long double g = 0.6180339887498948482L;
  long double x1 = b - g * (b - a), x2 = a + g * (b - a);
  long double f1 = cheb_eval_ld(c, n, x1), f2 = cheb_eval_ld(c, n, x2);
  for (int it = 0; it < 120; ++it) {
    if (f1 < f2) {
      b = x2; x2 = x1; f2 = f1; x1 = b - g * (b - a); f1 = cheb_eval_ld(c, n, x1);
    } else {
      a = x1; x1 = x2; f1 = f2; x2 = a + g * (b - a); f2 = cheb_eval_ld(c, n, x2);
    }
  }
  return std::min({fbest, f1, f2, cheb_eval_ld(c, n, -1), cheb_eval_ld(c, n, 1)});
}

}  // namespace detail

// ------------------------------------------------------------------ eigenvalues
std::vector<std::complex<real>> eigenvalues(std::span<const real> a_in, std::size_t n) {
  expects(a_in.size() == n * n, "eigenvalues: size");
  std::vector<real> a(a_in.begin(), a_in.end());
  auto A = [&](std::size_t i, std::size_t j) -> real& { return a[i * n + j]; };
  // Householder reduction to upper Hessenberg form.
  for (std::size_t k = 0; k + 2 < n; ++k) {
    real nrm = 0;
    for (std::size_t i = k + 1; i < n; ++i) nrm = std::hypot(nrm, A(i, k));
    if (nrm == 0) continue;
    std::vector<real> v(n - k - 1);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = A(k + 1 + i, k);
    const real alpha = v[0] > 0 ? -nrm : nrm;
    v[0] -= alpha;
    real vn = 0;
    for (const real x : v) vn = std::hypot(vn, x);
    if (vn == 0) continue;
    for (real& x : v) x /= vn;
    for (std::size_t j = 0; j < n; ++j) {
      real s = 0;
      for (std::size_t i = 0; i < v.size(); ++i) s += v[i] * A(k + 1 + i, j);
      for (std::size_t i = 0; i < v.size(); ++i) A(k + 1 + i, j) -= 2 * v[i] * s;
    }
    for (std::size_t i = 0; i < n; ++i) {
      real s = 0;
      for (std::size_t j = 0; j < v.size(); ++j) s += A(i, k + 1 + j) * v[j];
      for (std::size_t j = 0; j < v.size(); ++j) A(i, k + 1 + j) -= 2 * s * v[j];
    }
    for (std::size_t i = k + 2; i < n; ++i) A(i, k) = 0;
  }
  // Francis double-shift QR on the Hessenberg matrix (EISPACK hqr scheme).
  std::vector<std::complex<real>> ev(n);
  real anorm = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = (i > 0 ? i - 1 : 0); j < n; ++j) anorm += std::abs(A(i, j));
  auto sgn = [](real x, real s) { return s >= 0 ? std::abs(x) : -std::abs(x); };
  long nn = static_cast<long>(n) - 1;
  real t = 0;
  auto H = [&](long i, long j) -> real& { return A(static_cast<std::size_t>(i), static_cast<std::size_t>(j)); };
  while (nn >= 0) {
    int its = 0;
    long l = 0;
    do {
      for (l = nn; l >= 1; --l) {
        real s = std::abs(H(l - 1, l - 1)) + std::abs(H(l, l));
        if (s == 0) s = anorm;
        if (std::abs(H(l, l - 1)) + s == s) {
          H(l, l - 1) = 0;
          break;
        }
      }
      real x = H(nn, nn);
      if (l == nn) {
        ev[static_cast<std::size_t>(nn)] = {x + t, 0};
        --nn;
      } else {
        real y = H(nn - 1, nn - 1);
        real w = H(nn, nn - 1) * H(nn - 1, nn);
        if (l == nn - 1) {
          const real p = 0.5 * (y - x);
          const real q = p * p + w;
          real z = std::sqrt(std::abs(q));
          x += t;
          if (q >= 0) {
            z = p + sgn(z, p);
            ev[static_cast<std::size_t>(nn - 1)] = ev[static_cast<std::size_t>(nn)] = {x + z, 0};
            if (z != 0) ev[static_cast<std::size_t>(nn)] = {x - w / z, 0};
          } else {
            ev[static_cast<std::size_t>(nn - 1)] = {x + p, z};
            ev[static_cast<std::size_t>(nn)] = {x + p, -z};
          }
          nn -= 2;
        } else {
          if (its == 60) throw std::runtime_error("eigenvalues: QR iteration did not deflate");
          if (its == 10 || its == 20 || its == 40) {  // exceptional shift
            t += x;
            for (long i = 0; i <= nn; ++i) H(i, i) -= x;
            const real s = std::abs(H(nn, nn - 1)) + std::abs(H(nn - 1, nn - 2));
            y = x = 0.75 * s;
            w = -0.4375 * s * s;
          }
          ++its;
          long m = nn - 2;
          real p = 0, q = 0, r = 0, z = 0;
          for (; m >= l; --m) {
            z = H(m, m);
            r = x - z;
            const real s0 = y - z;
            p = (r * s0 - w) / H(m + 1, m) + H(m, m + 1);
            q = H(m + 1, m + 1) - z - r - s0;
            r = H(m + 2, m + 1);
            const real s = std::abs(p) + std::abs(q) + std::abs(r);
            p /= s;
            q /= s;
            r /= s;
            if (m == l) break;
            const real u = std::abs(H(m, m - 1)) * (std::abs(q) + std::abs(r));
            const real v = std::abs(p) * (std::abs(H(m - 1, m - 1)) + std::abs(z) + std::abs(H(m + 1, m + 1)));
            if (u + v == v) break;
          }
          for (long i = m; i <= nn - 2; ++i) {
            H(i + 2, i) = 0;
            if (i != m) H(i + 2, i - 1) = 0;
          }
          for (long k = m; k <= nn - 1; ++k) {
            if (k != m) {
              p = H(k, k - 1);
              q = H(k + 1, k - 1);
              r = 0;
              if (k + 1 != nn) r = H(k + 2, k - 1);
              x = std::abs(p) + std::abs(q) + std::abs(r);
              if (x != 0) {
                p /= x;
                q /= x;
                r /= x;
              }
            }
            const real s = sgn(std::sqrt(p * p + q * q + r * r), p);
            if (s != 0) {
              if (k == m) {
                if (l != m) H(k, k - 1) = -H(k, k - 1);
              } else {
                H(k, k - 1) = -s * x;
              }
              p += s;
              x = p / s;
              y = q / s;
              z = r / s;
              q /= p;
              r /= p;
              for (long j = k; j <= nn; ++j) {
                p = H(k, j) + q * H(k + 1, j);
                if (k + 1 != nn) {
                  p += r * H(k + 2, j);
                  H(k + 2, j) -= p * z;
                }
                H(k + 1, j) -= p * y;
                H(k, j) -= p * x;
              }
              const long mmin = nn < k + 3 ? nn : k + 3;
              for (long i = l; i <= mmin; ++i) {
                p = x * H(i, k) + y * H(i, k + 1);
                if (k + 1 != nn) {
                  p += z * H(i, k + 2);
                  H(i, k + 2) -= p * r;
                }
                H(i, k + 1) -= p * q;
                H(i, k) -= p;
              }
            }
          }
        }
      }
    } while (l < nn - 1);
  }
  return ev;
}

GrowthRate growth_rate(std::span<const real> a, std::size_t n) {
  GrowthRate g;
  for (const auto& e : eigenvalues(a, n)) {
    g.max_real_part = std::max(g.max_real_part, e.real());
    if (e.imag() == 0) g.omega_real = std::max(g.omega_real, e.real());
  }
  return g;
}

std::vector<real> core_linearisation(const KineticsModel& m, std::span<const real> y, real rho, std::size_t& dim) {
  const Layout L = m.layout();
  const auto nc = static_cast<std::size_t>(L.core());
  std::vector<real> J(nc * nc, 0.0);
  auto at = [&](index_t r, index_t c) -> real& { return J[static_cast<std::size_t>(r) * nc + static_cast<std::size_t>(c)]; };
  auto Y = [&](index_t v) { return y[static_cast<std::size_t>(v)]; };
  const auto& dn = m.dn;
  real rho_tot = rho;
  if (m.poisons) rho_tot -= m.poisons->w_X * Y(L.chi()) + m.poisons->w_S * Y(L.sigma());
  at(0, 0) = rho_tot - dn.beta_total();
  for (index_t g = 0; g < L.G; ++g) {
    const auto gi = static_cast<std::size_t>(g);
    at(0, L.d(g)) = dn.lambda[gi];
    at(L.d(g), 0) = dn.beta[gi];
    at(L.d(g), L.d(g)) = -dn.lambda[gi];
  }
  if (m.poisons) {
    const auto& P = *m.poisons;
    const real n = Y(0);
    at(0, L.chi()) = -P.w_X * n;
    at(0, L.sigma()) = -P.w_S * n;
    at(L.iota(), 0) = P.gamma_I / P.nu * P.Phi_X;
    at(L.iota(), L.iota()) = -P.lambda_I;
    at(L.chi(), 0) = P.gamma_X / P.nu * P.Phi_X - P.Phi_X * Y(L.chi());
    at(L.chi(), L.iota()) = P.lambda_I;
    at(L.chi(), L.chi()) = -(P.lambda_X + P.Phi_X * n);
    at(L.pi(), 0) = P.gamma_P / P.nu * P.Phi_S;
    at(L.pi(), L.pi()) = -P.lambda_P;
    at(L.sigma(), 0) = -P.Phi_S * Y(L.sigma());
    at(L.sigma(), L.pi()) = P.lambda_P;
    at(L.sigma(), L.sigma()) = -P.Phi_S * n;
  }
  if (dn.Lambda > 0) {
    for (std::size_t c = 0; c < nc; ++c) J[c] /= dn.Lambda;
    dim = nc;
    return J;
  }
  // Lambda = 0: eliminate n from the algebraic row 0 = J_00 n + J_0r y_r (T4 5.5).
  expects(J[0] != 0, "core_linearisation: rho = beta in the prompt-jump limit");
  dim = nc - 1;
  std::vector<real> R(dim * dim);
  for (std::size_t i = 1; i < nc; ++i)
    for (std::size_t j = 1; j < nc; ++j) R[(i - 1) * dim + j - 1] = J[i * nc + j] - J[i * nc] * J[j] / J[0];
  return R;
}

BernsteinBounds bernstein_bounds(std::span<const real> c) {
  const std::size_t n = c.size();
  expects(n >= 1, "bernstein_bounds: empty series");
  const std::size_t N = n - 1;
  // Power-basis coefficients in s of sum_k c_k T_k(2s - 1) (recurrence on polynomials in s).
  std::vector<long double> a(n, 0.0L), tkm1(n, 0.0L), tk(n, 0.0L), tkp1(n, 0.0L);
  tkm1[0] = 1;                           // T_0
  if (N >= 1) { tk[0] = -1; tk[1] = 2; }  // T_1 = 2s - 1
  a[0] += c[0];
  if (N >= 1)
    for (std::size_t i = 0; i < n; ++i) a[i] += c[1] * tk[i];
  for (std::size_t k = 1; k < N; ++k) {
    std::fill(tkp1.begin(), tkp1.end(), 0.0L);
    for (std::size_t i = 0; i < n; ++i) {
      tkp1[i] += -2 * tk[i] - tkm1[i];
      if (i + 1 < n) tkp1[i + 1] += 4 * tk[i];
    }
    for (std::size_t i = 0; i < n; ++i) a[i] += c[k + 1] * tkp1[i];
    tkm1 = tk;
    tk = tkp1;
  }
  auto binom = [](std::size_t m, std::size_t k) {
    long double b = 1;
    for (std::size_t i = 1; i <= k; ++i) b = b * static_cast<long double>(m - k + i) / static_cast<long double>(i);
    return b;
  };
  BernsteinBounds r{std::numeric_limits<real>::infinity(), 0};
  for (std::size_t j = 0; j <= N; ++j) {
    long double b = 0;
    for (std::size_t i = 0; i <= j; ++i) b += binom(j, i) / binom(N, i) * a[i];
    r.min = std::min(r.min, static_cast<real>(b));
    r.max_abs = std::max(r.max_abs, static_cast<real>(std::abs(b)));
  }
  return r;
}

}  // namespace stdg::kinetics
