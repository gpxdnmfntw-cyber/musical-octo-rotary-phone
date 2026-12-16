// The per-node geometric queries must not allocate (issue #3): global operator new is
// replaced by a counting version and must not be called by the query kernels.

#include <cstddef>
#include <cstdlib>
#include <new>

#include "geom_test_util.hpp"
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

using namespace stdg::geom;
using namespace stdg::geom::testing;

STDG_TEST(queries_do_not_allocate) {
  const Reference h = helix(1.0, 0.3, 2.0);
  const auto pts = sample_points(h, positions(h.length, 200));
  FitOptions o;
  o.tol = 1e-8;
  const Centerline cl = Centerline::fit(pts, o);
  const Vec3 g{0.0, 0.0, -9.81};
  double acc = 0.0;  // keep the calls observable
  const std::size_t before = g_allocations;
  for (int k = 0; k <= 1000; ++k) {
    const double s = cl.length() * k / 1000.0;
    const Sample q = cl.sample(s);
    acc += q.x[0] + q.t[1] + q.kappa + q.elevation() + q.dot_t(g);
    acc += cl.position(s)[2] + cl.tangent(s, Side::left)[0] + cl.curvature(s) + cl.elevation(s) +
           cl.g_dot_t(s, g) + cl.s_of_sigma(cl.sigma_of_s(s)) + cl.velocity_sigma(s)[0] +
           cl.acceleration_sigma(s)[1] + cl.position_sigma(s)[2];
  }
  const std::size_t after = g_allocations;
  STDG_CHECK(after == before);
  STDG_CHECK(std::isfinite(acc));
}

int main() { return stdg::test::run_all(); }
