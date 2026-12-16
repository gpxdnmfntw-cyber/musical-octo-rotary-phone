// Tensor-product application of 1D operators along an axis (WP L0-A).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include "cheb_test_util.hpp"
#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/cheb/product.hpp"
#include "stdg/cheb/tensor.hpp"
#include "test_util.hpp"

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

namespace {

template <std::size_t R, std::size_t C>
matrix<R, C> random_matrix(std::mt19937_64& rng) {
  matrix<R, C> A{};
  A.a = random_coeffs<R * C>(rng);
  return A;
}

template <std::size_t... Ext>
tensor<Ext...> random_tensor(std::mt19937_64& rng) {
  return tensor<Ext...>{random_coeffs<tensor_size<Ext...>>(rng)};
}

// Detection of the constrained tensor overloads (layout errors must not compile).
template <std::size_t Axis, class M, class T>
concept can_apply = requires(const M& A, const T& t) { apply_axis<Axis>(A, t); };
template <std::size_t Axis, class M, class T, class U>
concept can_apply_into = requires(const M& A, const T& t, U& u) { apply_axis_into<Axis>(A, t, u); };
template <std::size_t Axis, class M, class T>
concept can_apply_inplace = requires(const M& A, T& t) { apply_axis_inplace<Axis>(A, t); };

}  // namespace

STDG_TEST(one_dimensional_is_matvec) {
  std::mt19937_64 rng(51);
  const auto A = random_matrix<6, 4>(rng);
  const auto v = random_coeffs<4>(rng);
  const auto r = apply_axis<0, 4>(A, v);
  STDG_CHECK(r == matvec(A, v));
}

STDG_TEST(three_dimensional_against_index_loops) {
  // Extents (n0, n1, n2) = (3, 4, 5), layout c[(k * n1 + j) * n0 + i]; rectangular
  // operators change the extent of the axis they act on. Reference: explicit loops with
  // the same summation order, so results must agree bitwise.
  std::mt19937_64 rng(52);
  constexpr std::size_t n0 = 3, n1 = 4, n2 = 5;
  const auto c = random_coeffs<n0 * n1 * n2>(rng);
  auto at = [&](std::size_t i, std::size_t j, std::size_t k) { return c[(k * n1 + j) * n0 + i]; };

  const auto A0 = random_matrix<2, n0>(rng);
  const auto r0 = apply_axis<0, n0, n1, n2>(A0, c);
  static_assert(r0.size() == 2 * n1 * n2);
  for (std::size_t k = 0; k < n2; ++k)
    for (std::size_t j = 0; j < n1; ++j)
      for (std::size_t r = 0; r < 2; ++r) {
        double s = 0;
        for (std::size_t i = 0; i < n0; ++i) s += A0(r, i) * at(i, j, k);
        STDG_CHECK(r0[(k * n1 + j) * 2 + r] == s);
      }

  const auto A1 = random_matrix<6, n1>(rng);
  const auto r1 = apply_axis<1, n0, n1, n2>(A1, c);
  static_assert(r1.size() == n0 * 6 * n2);
  for (std::size_t k = 0; k < n2; ++k)
    for (std::size_t r = 0; r < 6; ++r)
      for (std::size_t i = 0; i < n0; ++i) {
        double s = 0;
        for (std::size_t j = 0; j < n1; ++j) s += A1(r, j) * at(i, j, k);
        STDG_CHECK(r1[(k * 6 + r) * n0 + i] == s);
      }

  const auto A2 = random_matrix<n2, n2>(rng);
  const auto r2 = apply_axis<2, n0, n1, n2>(A2, c);
  for (std::size_t r = 0; r < n2; ++r)
    for (std::size_t j = 0; j < n1; ++j)
      for (std::size_t i = 0; i < n0; ++i) {
        double s = 0;
        for (std::size_t k = 0; k < n2; ++k) s += A2(r, k) * at(i, j, k);
        STDG_CHECK(r2[(r * n1 + j) * n0 + i] == s);
      }
}

STDG_TEST(separable_derivative_and_mul_xi_2d) {
  // For c = a (x) b (c[j * n0 + i] = a_i b_j): D along axis 1 gives a (x) Db, and
  // multiplication by xi along axis 0 gives (xi a) (x) b; both exact (one product each).
  std::mt19937_64 rng(53);
  constexpr std::size_t N = 5;
  const auto a = random_coeffs<N + 1>(rng);
  const auto b = random_coeffs<N + 1>(rng);
  std::array<double, (N + 1) * (N + 1)> c{};
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t i = 0; i <= N; ++i) c[j * (N + 1) + i] = a[i] * b[j];

  const auto dy = apply_axis<1, N + 1, N + 1>(derivative_matrix<N>(), c);
  const auto db = derivative(b);
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t i = 0; i <= N; ++i) {
      // Exact derivative coefficients are integer combinations; tolerance is the
      // accumulation bound over at most N+1 terms of size 2N|a_i b_k|.
      double S = 0;
      for (std::size_t k = 0; k <= N; ++k) S += 2 * static_cast<double>(k) * std::abs(a[i] * b[k]);
      STDG_CHECK_CLOSE(dy[j * (N + 1) + i], a[i] * db[j], 2 * static_cast<double>(N + 2) * eps * S);
    }

  const auto xa = apply_axis<0, N + 1, N + 1>(mul_xi_matrix<N>(), c);
  static_assert(xa.size() == (N + 2) * (N + 1));
  const auto ma = mul_xi(a);
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t i = 0; i <= N + 1; ++i)
      STDG_CHECK_CLOSE(xa[j * (N + 2) + i], ma[i] * b[j],
                       4 * eps * (std::abs(ma[i]) + abs_sum(a)) * std::abs(b[j]));
}

STDG_TEST(apply_axis_is_constexpr) {
  constexpr matrix<2, 2> S{{0.0, 1.0, 1.0, 0.0}};  // swap
  constexpr std::array<double, 4> c{1.0, 2.0, 3.0, 4.0};  // extents (2, 2)
  constexpr auto s0 = apply_axis<0, 2, 2>(S, c);
  constexpr auto s1 = apply_axis<1, 2, 2>(S, c);
  static_assert(s0 == std::array<double, 4>{2.0, 1.0, 4.0, 3.0});
  static_assert(s1 == std::array<double, 4>{3.0, 4.0, 1.0, 2.0});
  STDG_CHECK(true);
}

STDG_TEST(tensor_indexing_and_layout) {
  tensor<3, 4, 5> t{};
  for (std::size_t f = 0; f < t.size; ++f) t[f] = static_cast<double>(f);
  for (std::size_t k = 0; k < 5; ++k)
    for (std::size_t j = 0; j < 4; ++j)
      for (std::size_t i = 0; i < 3; ++i) STDG_CHECK(t(i, j, k) == static_cast<double>((k * 4 + j) * 3 + i));
  static_assert(tensor<3, 4, 5>::rank == 3 && tensor<3, 4, 5>::size == 60);
  static_assert(std::is_same_v<tensor_with_extent<1, 7, 3, 4, 5>, tensor<3, 7, 5>>);
}

STDG_TEST(tensor_overloads_check_layout_at_compile_time) {
  // A 2 x 4 matrix applies along an axis of extent 4 only: (3, 4) along axis 1 is fine,
  // the transposed layout (4, 3) along axis 1 and any axis out of range are rejected,
  // whereas the flat-array overload cannot tell (3, 4) from (4, 3) data.
  using M24 = matrix<2, 4>;
  static_assert(can_apply<1, M24, tensor<3, 4>>);
  static_assert(can_apply<0, M24, tensor<4, 3>>);
  static_assert(!can_apply<1, M24, tensor<4, 3>>);
  static_assert(!can_apply<0, M24, tensor<3, 4>>);
  static_assert(!can_apply<2, M24, tensor<3, 4>>);
  static_assert(can_apply_into<1, M24, tensor<3, 4>, tensor<3, 2>>);
  static_assert(!can_apply_into<1, M24, tensor<3, 4>, tensor<2, 3>>);
  static_assert(!can_apply_into<1, M24, tensor<3, 4>, tensor<3, 4>>);
  static_assert(can_apply_inplace<1, matrix<4, 4>, tensor<3, 4>>);
  static_assert(!can_apply_inplace<0, matrix<4, 4>, tensor<3, 4>>);
  static_assert(!can_apply_inplace<1, matrix<4, 4>, const tensor<3, 4>>);
  STDG_CHECK(true);
}

STDG_TEST(all_variants_agree_bitwise) {
  // Tensor, output-tensor, raw-span and in-place variants share the summation order of
  // the flat-array overload, so all results must be identical, on every axis.
  std::mt19937_64 rng(54);
  constexpr std::size_t n0 = 3, n1 = 4, n2 = 5;
  const auto t = random_tensor<n0, n1, n2>(rng);
  auto check_axis = [&]<std::size_t Axis, std::size_t C>(const matrix<C, C>& A) {
    const auto flat = apply_axis<Axis, n0, n1, n2>(A, t.data);
    const auto typed = apply_axis<Axis>(A, t);
    STDG_CHECK(typed.data == flat);
    tensor<n0, n1, n2> into{};
    into.data.fill(std::numeric_limits<double>::quiet_NaN());  // every entry must be overwritten
    apply_axis_into<Axis>(A, t, into);
    STDG_CHECK(into.data == flat);
    std::vector<double> buf(2 * t.size + 7, std::numeric_limits<double>::quiet_NaN());
    std::copy(t.data.begin(), t.data.end(), buf.begin() + 3);  // non-aligned slice of a larger vector
    apply_axis_into<Axis, n0, n1, n2>(A, std::span<const double, t.size>(buf.data() + 3, t.size),
                                      std::span<double, t.size>(buf.data() + 4 + t.size, t.size));
    STDG_CHECK(std::equal(flat.begin(), flat.end(), buf.begin() + 4 + static_cast<std::ptrdiff_t>(t.size)));
    auto inplace = t;
    apply_axis_inplace<Axis>(A, inplace);
    STDG_CHECK(inplace.data == flat);
    auto raw = t.data;
    apply_axis_inplace<Axis, n0, n1, n2>(A, std::span<double, t.size>(raw));
    STDG_CHECK(raw == flat);
  };
  check_axis.template operator()<0>(random_matrix<n0, n0>(rng));
  check_axis.template operator()<1>(random_matrix<n1, n1>(rng));
  check_axis.template operator()<2>(random_matrix<n2, n2>(rng));

  // Rectangular operators through the typed interfaces.
  const auto A = random_matrix<2, n1>(rng);
  const auto r = apply_axis<1>(A, t);
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(r)>, tensor<n0, 2, n2>>);
  STDG_CHECK(r.data == (apply_axis<1, n0, n1, n2>(A, t.data)));
  std::array<double, n0 * 2 * n2> out{};
  apply_axis_into<1, n0, n1, n2>(A, std::span<const double, t.size>(t.data), std::span<double, out.size()>(out));
  STDG_CHECK(out == r.data);
}

STDG_TEST(span_variant_rejects_overlap) {
  constexpr std::size_t n = 4;
  const auto& D = derivative_matrix<n - 1>();
  std::array<double, 2 * n> buf{};
  bool thrown = false;
  try {
    apply_axis_into<0, n>(D, std::span<const double, n>(buf.data(), n), std::span<double, n>(buf.data() + 2, n));
  } catch (const stdg::contract_violation&) {
    thrown = true;
  }
  STDG_CHECK(thrown);
  // Adjacent, non-overlapping ranges are accepted.
  apply_axis_into<0, n>(D, std::span<const double, n>(buf.data(), n), std::span<double, n>(buf.data() + n, n));
}

STDG_TEST(non_finite_inputs_propagate_through_zero_entries) {
  // The derivative matrix is strictly upper triangular, so row r has zeros in columns
  // <= r. A NaN or Inf in any coefficient of a fibre must still make every output of that
  // fibre non-finite (0 * NaN = 0 * Inf = NaN); other fibres stay finite. Checked on all
  // axes and all variants.
  constexpr std::size_t N = 4, n = N + 1;
  const auto& D = derivative_matrix<N>();
  for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
    for (std::size_t pos = 0; pos < n; ++pos) {
      // Extents (n, n, n); put the bad value at (i, j, k) = (pos, 1, 2).
      tensor<n, n, n> t{};
      for (std::size_t f = 0; f < t.size; ++f) t[f] = 0.25 * static_cast<double>(f % 7);
      t(pos, 1, 2) = bad;
      auto check = [&](const tensor<n, n, n>& r, std::size_t axis) {
        for (std::size_t k = 0; k < n; ++k)
          for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i) {
              const bool in_fibre = (axis == 0 && j == 1 && k == 2) || (axis == 1 && i == pos && k == 2) ||
                                    (axis == 2 && i == pos && j == 1);
              STDG_CHECK(std::isfinite(r(i, j, k)) != in_fibre);
            }
      };
      check(apply_axis<0>(D, t), 0);
      check(apply_axis<1>(D, t), 1);
      check(apply_axis<2>(D, t), 2);
      tensor<n, n, n> o{};
      apply_axis_into<0>(D, t, o);
      check(o, 0);
      auto ip = t;
      apply_axis_inplace<2>(D, ip);
      check(ip, 2);
      check(tensor<n, n, n>{apply_axis<1, n, n, n>(D, t.data)}, 1);
    }
  }
  // 1D: NaN in the top coefficient (column N only) reaches every derivative coefficient.
  coeffs<N> c{};
  c[N] = std::numeric_limits<double>::quiet_NaN();
  for (double v : apply_axis<0, n>(D, c)) STDG_CHECK(std::isnan(v));
  c[N] = 0;
  c[0] = std::numeric_limits<double>::quiet_NaN();  // T_0 has zero derivative: column 0 is zero
  for (double v : apply_axis<0, n>(D, c)) STDG_CHECK(std::isnan(v));
}

STDG_TEST(tensor_interfaces_are_constexpr) {
  constexpr matrix<2, 2> S{{0.0, 1.0, 1.0, 0.0}};  // swap
  constexpr tensor<2, 2> c{{1.0, 2.0, 3.0, 4.0}};
  constexpr auto s1 = apply_axis<1>(S, c);
  static_assert(s1.data == std::array<double, 4>{3.0, 4.0, 1.0, 2.0});
  constexpr auto s0 = [&] {
    auto t = c;
    apply_axis_inplace<0>(S, t);
    return t;
  }();
  static_assert(s0.data == std::array<double, 4>{2.0, 1.0, 4.0, 3.0});
  constexpr auto e = [&] {
    tensor<1, 2> r{};
    apply_axis_into<0>(matrix<1, 2>{{1.0, 1.0}}, c, r);
    return r;
  }();
  static_assert(e.data == std::array<double, 2>{3.0, 7.0});
  STDG_CHECK(true);
}

int main() { return stdg::test::run_all(); }
