// The per-element kernels must not allocate (issue #1). Global operator new/delete are
// replaced by counting versions; the count must not change while the kernels run.
#include <cstddef>
#include <cstdlib>
#include <new>
#include <random>

#include "cheb_test_util.hpp"
#include "stdg/cheb/cheb.hpp"
#include "test_util.hpp"

namespace {
std::size_t g_allocations = 0;
}

void* operator new(std::size_t n) {
  ++g_allocations;
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) {
  ++g_allocations;
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using namespace stdg::cheb;
using namespace stdg::cheb::testing;

STDG_TEST(kernels_do_not_allocate) {
  constexpr std::size_t N = 8;
  std::mt19937_64 rng(61);
  const auto a = random_coeffs<N + 1>(rng);
  const auto b = random_coeffs<N + 1>(rng);
  const auto c3 = random_coeffs<(N + 1) * (N + 1) * (N + 1)>(rng);
  // Initialise function-local statics (node and DCT tables) outside the measured region.
  (void)values_to_coeffs_matrix<N>();
  (void)coeffs_to_values_matrix<N>();

  const std::size_t before = g_allocations;
  double sink = 0;
  for (int rep = 0; rep < 10; ++rep) {
    sink += eval(a, 0.3) + trace_plus(a) + trace_minus(b) + integral(a);
    sink += derivative(a)[0] + antiderivative(a)[1];
    sink += product(a, b)[2 * N] + product_truncated<N>(a, b)[N] + mul_xi(a)[N + 1];
    sink += values_to_coeffs<N>(a)[0] + coeffs_to_values<N>(b)[0];
    sink += matvec(legendre_to_chebyshev<N>(), a)[0] + matvec(chebyshev_to_legendre<N>(), b)[0];
    sink += lift_plus<N>()[0] + lift_minus<N>()[1];
    sink += matvec(time_dg_inverse<N>(), a)[0] + matvec(time_dg_operator<N>(), b)[0];
    sink += apply_axis<0, N + 1, N + 1, N + 1>(derivative_matrix<N>(), c3)[0];
    sink += apply_axis<1, N + 1, N + 1, N + 1>(derivative_matrix<N>(), c3)[1];
    sink += apply_axis<2, N + 1, N + 1, N + 1>(mul_xi_matrix<N>(), c3)[2];
  }
  const std::size_t after = g_allocations;
  STDG_CHECK(after == before);
  STDG_CHECK(std::isfinite(sink));
}

STDG_TEST(counter_detects_allocation) {
  // Guard against a vacuous pass: the replacement operator new must be the one in use.
  const std::size_t before = g_allocations;
  int* volatile p = new int(1);
  delete p;
  STDG_CHECK(g_allocations == before + 1);
}

int main() { return stdg::test::run_all(); }
