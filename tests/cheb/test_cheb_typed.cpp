// Strong coefficient / nodal types (issue #34): no mixing at compile time, zero overhead,
// padded evaluation, DCT-I round trip, padded products exact up to degree M, projection,
// 2D tensor variants. All degrees N <= 16 (split across two translation units).
//
// Tolerances follow cheb_test_util.hpp: c * n * eps * (sum of |terms|), with S the l1 norm
// of the coefficients involved.
#include <array>
#include <cmath>
#include <random>
#include <type_traits>

#include "cheb_test_util.hpp"
#include "stdg/cheb/cheb.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;
using stdg::real;
namespace cheb = stdg::cheb;
namespace ty = stdg::cheb::typed;

// ---- compile-fail-style checks: representations never mix (no implicit conversions) ----
namespace {
using C4 = ty::coeffs<4>;
using C5 = ty::coeffs<5>;
using V4 = ty::nodal<4>;
using C44 = ty::coeffs2<4, 4>;
using V44 = ty::nodal2<4, 4>;
using Arr5 = std::array<real, 5>;

static_assert(!std::is_convertible_v<C4, V4> && !std::is_convertible_v<V4, C4>);
static_assert(!std::is_constructible_v<C4, V4> && !std::is_constructible_v<V4, C4>);
static_assert(!std::is_assignable_v<C4&, V4> && !std::is_assignable_v<V4&, C4>);
static_assert(!std::is_convertible_v<C4, C5> && !std::is_convertible_v<C5, C4>);
static_assert(!std::is_constructible_v<C4, C5>);
static_assert(!std::is_convertible_v<Arr5, C4> && !std::is_convertible_v<C4, Arr5>);
static_assert(!std::is_convertible_v<Arr5, V4> && !std::is_convertible_v<V4, Arr5>);
static_assert(!std::is_convertible_v<C44, C4> && !std::is_convertible_v<C4, C44>);
static_assert(!std::is_convertible_v<C44, V44> && !std::is_convertible_v<V44, C44>);
static_assert(!std::is_same_v<C4, V4> && !std::is_same_v<C44, ty::coeffs<24>>);
// +, - only within one representation and degree
template <class A, class B>
concept can_add = requires(A a, B b) { a + b; };
static_assert(can_add<C4, C4> && !can_add<C4, V4> && !can_add<C4, C5> && !can_add<V4, C4>);
// conversions accept only the right input type
template <class T>
concept can_to_nodes = requires(const T& t) { ty::to_nodes<8>(t); };
template <class T>
concept can_from_nodes = requires(const T& t) { ty::from_nodes(t); };
template <class T>
concept can_project = requires(const T& t) { ty::project<3>(t); };
static_assert(can_to_nodes<C4> && !can_to_nodes<V4> && !can_to_nodes<Arr5>);
static_assert(can_from_nodes<V4> && !can_from_nodes<C4> && !can_from_nodes<Arr5>);
static_assert(can_project<C4> && !can_project<V4> && !can_project<Arr5>);
template <class T>
concept can_to_nodes_lower = requires(const T& t) { ty::to_nodes<2>(t); };
static_assert(!can_to_nodes_lower<C4>);  // padding degree below the series degree
// pointwise product only for nodal values
template <class A>
concept can_pointwise = requires(A a) { a* a; };
static_assert(can_pointwise<V4> && !can_pointwise<C4>);

// zero overhead
static_assert(sizeof(C4) == sizeof(std::array<real, 5>) && sizeof(V4) == sizeof(C4));
static_assert(sizeof(C44) == sizeof(std::array<real, 25>));
static_assert(std::is_trivially_copyable_v<C4> && std::is_standard_layout_v<C4>);
static_assert(std::is_trivially_copyable_v<V44> && std::is_standard_layout_v<V44>);
static_assert(std::is_nothrow_default_constructible_v<C4>);
}  // namespace

STDG_TEST(typed_basic_access_and_views) {
  ty::coeffs<3> c;
  for (std::size_t i = 0; i < 4; ++i) STDG_CHECK(c[i] == 0.0);
  c[2] = 5;
  STDG_CHECK(c.view().size() == 4 && c.view()[2] == 5.0);
  std::array<real, 4> raw{1, 2, 3, 4};
  const auto d = ty::coeffs<3>(raw);
  const auto e = ty::coeffs<3>::from_view(std::span<const real, 4>(raw));
  STDG_CHECK(d == e);
  std::array<real, 4> out{};
  (d + d).store(out);
  STDG_CHECK(out[3] == 8.0);
  STDG_CHECK(((2.0 * d - d) == d) && ((-d)[0] == -1.0));
  ty::coeffs2<2, 3> c2;  // 3 x 4, axis 0 fastest
  c2(1, 2) = 7;
  STDG_CHECK(c2[2 * 3 + 1] == 7.0 && c2.view().size() == 12);
  ty::nodal<2> a, b;
  a[1] = 3;
  b[1] = 4;
  STDG_CHECK((a * b)[1] == 12.0);
  STDG_CHECK(ty::map([](real v) { return v + 1; }, a)[0] == 1.0);
}

STDG_TEST(typed_padded_values_matrix_is_chebyshev_vandermonde) {
  for_each_test_degree<1, 16>([]<std::size_t N>() {
    // M = N: the usual coefficients -> values matrix, bitwise
    const auto& V = padded_values_matrix<N, N>();
    const auto& V0 = coeffs_to_values_matrix<N>();
    for (std::size_t i = 0; i < (N + 1) * (N + 1); ++i) STDG_CHECK(V.a[i] == V0.a[i]);
    // M = N + 3: V(k, n) = T_n(cos(pi k / M))
    constexpr std::size_t M = N + 3;
    const auto& P = padded_values_matrix<N, M>();
    for (std::size_t k = 0; k <= M; ++k)
      for (std::size_t n = 0; n <= N; ++n) {
        const long double x = std::cos(std::numbers::pi_v<long double> * static_cast<long double>(k) /
                                       static_cast<long double>(M));
        STDG_CHECK_CLOSE(P(k, n), static_cast<double>(cheb_T(n, x)), 8.0 * (M + 1) * eps);
      }
  });
}

STDG_TEST(typed_to_nodes_evaluates_series_and_roundtrips) {
  std::mt19937_64 rng(21);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    const ty::coeffs<N> c(random_coeffs<N + 1>(rng));
    const double S = abs_sum(std::array<real, N + 1>(
        [&] { std::array<real, N + 1> a{}; for (std::size_t i = 0; i <= N; ++i) a[i] = c[i]; return a; }()));
    // padded evaluation at M = N, N+1, 2N: equals the Clenshaw value at the M-nodes
    auto check_pad = [&]<std::size_t M>() {
      const auto v = ty::to_nodes<M>(c);
      const auto& x = cgl_nodes<M>();
      for (std::size_t k = 0; k <= M; ++k)
        STDG_CHECK_CLOSE(v[k], ty::eval(c, x[k]), 8.0 * (N + 2) * eps * (1 + S));
      // round trip: from_nodes recovers the series, padded by exact zeros up to rounding
      const auto back = ty::from_nodes(v);
      for (std::size_t n = 0; n <= M; ++n)
        STDG_CHECK_CLOSE(back[n], n <= N ? c[n] : 0.0, 16.0 * (M + 2) * eps * (1 + S));
      // projection back to P_N is the identity on P_N
      const auto p = ty::project<N>(back);
      for (std::size_t n = 0; n <= N; ++n) STDG_CHECK_CLOSE(p[n], c[n], 16.0 * (M + 2) * eps * (1 + S));
    };
    check_pad.template operator()<N>();
    check_pad.template operator()<N + 1>();
    check_pad.template operator()<2 * N>();
    // from_nodes of nodal samples of the polynomial is the identity map (DCT-I)
    const auto f = ty::sample<N>([&](real x) { return ty::eval(c, x); });
    const auto cf = ty::from_nodes(f);
    for (std::size_t n = 0; n <= N; ++n) STDG_CHECK_CLOSE(cf[n], c[n], 8.0 * (N + 2) * eps * (1 + S));
  });
}

STDG_TEST(typed_padded_products_are_exact_up_to_degree_M) {
  std::mt19937_64 rng(23);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    const auto ra = random_coeffs<N + 1>(rng), rb = random_coeffs<N + 1>(rng);
    const ty::coeffs<N> a(ra), b(rb);
    const double tol = 16.0 * (2 * N + 2) * eps * (1 + abs_sum(ra)) * (1 + abs_sum(rb));
    // M = 2N: the product of two degree-N series (degree 2N) is represented exactly
    const auto prod = ty::from_nodes(ty::to_nodes<2 * N>(a) * ty::to_nodes<2 * N>(b));
    const auto ref = cheb::product(ra, rb);
    for (std::size_t n = 0; n <= 2 * N; ++n) STDG_CHECK_CLOSE(prod[n], ref[n], tol);
    // then projection onto P_N equals the library L2 projection of the exact product
    const auto pn = ty::project<N>(prod);
    const auto pr = l2_project<N, 2 * N + 1>(ref);
    for (std::size_t n = 0; n <= N; ++n) STDG_CHECK_CLOSE(pn[n], pr[n], tol);
    // a cubic nonlinearity needs M = 3N
    const auto cube = ty::from_nodes(ty::to_nodes<3 * N>(a) * ty::to_nodes<3 * N>(a) * ty::to_nodes<3 * N>(a));
    const auto ref3 = cheb::product(cheb::product(ra, ra), ra);
    for (std::size_t n = 0; n <= 3 * N; ++n)
      STDG_CHECK_CLOSE(cube[n], ref3[n], 16.0 * (3 * N + 2) * eps * std::pow(1 + abs_sum(ra), 3));
  });
}

STDG_TEST(typed_project_is_l2_projection) {
  std::mt19937_64 rng(25);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    constexpr std::size_t K = N + 4;
    const auto r = random_coeffs<K + 1>(rng);
    const ty::coeffs<K> g(r);
    const auto p = ty::project<N>(g);
    const auto ref = l2_project<N, K + 1>(r);
    for (std::size_t n = 0; n <= N; ++n) STDG_CHECK(p[n] == ref[n]);
    // idempotent, and zero-padding when the degree is already <= N
    const auto pp = ty::project<N>(p);
    for (std::size_t n = 0; n <= N; ++n) STDG_CHECK(pp[n] == p[n]);
    const auto up = ty::project<N + 2>(p);
    for (std::size_t n = 0; n <= N + 2; ++n) STDG_CHECK(up[n] == (n <= N ? p[n] : 0.0));
    // integral preserved: int g = int Pi_N g
    STDG_CHECK_CLOSE(cheb::integral(ref), cheb::integral(r), 16.0 * (K + 2) * eps * (1 + abs_sum(r)));
  });
}

STDG_TEST(typed_derivative_and_eval) {
  for_each_test_degree<1, 16>([]<std::size_t N>() {
    ty::coeffs<N> e;
    e[N] = 1;  // T_N
    const auto d = ty::derivative(e);
    for (double x : test_points)
      STDG_CHECK_CLOSE(ty::eval(d, x), static_cast<double>(N) * static_cast<double>(cheb_U(N - 1, x)),
                       16.0 * N * N * eps);
  });
}

STDG_TEST(typed_2d_layout_conversions_and_products) {
  std::mt19937_64 rng(27);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    constexpr std::size_t N1 = (N % 3) + 1;  // anisotropic degrees
    const auto raw = random_coeffs<(N + 1) * (N1 + 1)>(rng);
    const ty::coeffs2<N, N1> c(raw);
    const double S = abs_sum(raw);
    // axis 0 fastest: c(i, j) == flat[j (N+1) + i]
    STDG_CHECK(c(N, N1) == raw[N1 * (N + 1) + N] && c(1, 0) == raw[1]);
    // padded evaluation = tensor-product Clenshaw sum c_ij T_i(x_k) T_j(y_l)
    constexpr std::size_t M0 = N + 2, M1 = N1 + 1;
    const auto v = ty::to_nodes<M0, M1>(c);
    const auto& x = cgl_nodes<M0>();
    const auto& y = cgl_nodes<M1>();
    for (std::size_t l = 0; l <= M1; ++l)
      for (std::size_t k = 0; k <= M0; ++k) {
        long double ref = 0;
        for (std::size_t j = 0; j <= N1; ++j)
          for (std::size_t i = 0; i <= N; ++i) ref += c(i, j) * cheb_T(i, x[k]) * cheb_T(j, y[l]);
        STDG_CHECK_CLOSE(v(k, l), static_cast<double>(ref), 16.0 * (N + 2) * eps * (1 + S));
      }
    // 2D DCT-I round trip, then projection back
    const auto back = ty::from_nodes(v);
    for (std::size_t j = 0; j <= M1; ++j)
      for (std::size_t i = 0; i <= M0; ++i)
        STDG_CHECK_CLOSE(back(i, j), (i <= N && j <= N1) ? c(i, j) : 0.0,
                         32.0 * (M0 + 2) * eps * (1 + S));
    const auto pr = ty::project<N, N1>(back);
    for (std::size_t i = 0; i < pr.size; ++i) STDG_CHECK_CLOSE(pr[i], raw[i], 32.0 * (M0 + 2) * eps * (1 + S));
    // sample + from_nodes reproduces a separable polynomial exactly
    const auto s = ty::sample<N, N1>([&](real xx, real yy) {
      long double r = 0;
      for (std::size_t j = 0; j <= N1; ++j)
        for (std::size_t i = 0; i <= N; ++i) r += c(i, j) * cheb_T(i, xx) * cheb_T(j, yy);
      return static_cast<real>(r);
    });
    const auto cs = ty::from_nodes(s);
    for (std::size_t i = 0; i < cs.size; ++i) STDG_CHECK_CLOSE(cs[i], raw[i], 32.0 * (N + 2) * eps * (1 + S));
    // product of two 2D fields: exact at padding 2N x 2N1
    const auto raw2 = random_coeffs<(N + 1) * (N1 + 1)>(rng);
    const ty::coeffs2<N, N1> c2(raw2);
    const auto pq = ty::from_nodes(ty::to_nodes<2 * N, 2 * N1>(c) * ty::to_nodes<2 * N, 2 * N1>(c2));
    // reference: sum over pairs of the 1D linearisation T_i T_p = (T_{i+p} + T_{|i-p|})/2
    std::array<long double, (2 * N + 1) * (2 * N1 + 1)> ref{};
    auto add = [&](std::size_t a0, std::size_t b0, long double w) { ref[b0 * (2 * N + 1) + a0] += w; };
    for (std::size_t j = 0; j <= N1; ++j)
      for (std::size_t i = 0; i <= N; ++i)
        for (std::size_t q = 0; q <= N1; ++q)
          for (std::size_t p = 0; p <= N; ++p) {
            const long double w = static_cast<long double>(c(i, j)) * c2(p, q) / 4;
            for (std::size_t sx : {i + p, i > p ? i - p : p - i})
              for (std::size_t sy : {j + q, j > q ? j - q : q - j}) add(sx, sy, w);
          }
    const double tol = 64.0 * (2 * N + 2) * eps * (1 + S) * (1 + abs_sum(raw2));
    for (std::size_t i = 0; i < pq.size; ++i) STDG_CHECK_CLOSE(pq[i], static_cast<double>(ref[i]), tol);
  });
}

STDG_TEST(typed_2d_project_is_separable) {
  std::mt19937_64 rng(29);
  for_each_test_degree<1, 16>([&]<std::size_t N>() {
    constexpr std::size_t K = N + 2;
    const auto a = random_coeffs<K + 1>(rng), b = random_coeffs<K + 1>(rng);
    ty::coeffs2<K, K> g;
    for (std::size_t j = 0; j <= K; ++j)
      for (std::size_t i = 0; i <= K; ++i) g(i, j) = a[i] * b[j];
    const auto p = ty::project<N, N>(g);
    const auto pa = l2_project<N, K + 1>(a), pb = l2_project<N, K + 1>(b);
    const double tol = 16.0 * (K + 2) * eps * (1 + abs_sum(a)) * (1 + abs_sum(b));
    for (std::size_t j = 0; j <= N; ++j)
      for (std::size_t i = 0; i <= N; ++i) STDG_CHECK_CLOSE(p(i, j), pa[i] * pb[j], tol);
    // degrees <= N in the input: pure zero padding / identity
    const auto q = ty::project<K, K>(ty::project<N, N>(g));
    const auto qq = ty::project<N, N>(q);
    for (std::size_t i = 0; i < qq.size; ++i) STDG_CHECK(qq[i] == p[i]);
  });
}

int main() { return stdg::test::run_all(); }
