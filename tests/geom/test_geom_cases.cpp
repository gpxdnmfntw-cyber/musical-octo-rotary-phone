#include "geom_test_util.hpp"
#include "test_util.hpp"

using stdg::real;
using namespace stdg::geom;
using namespace stdg::geom::testing;

STDG_TEST(explore_helix) {
  const Reference h = helix(1.0, 0.3, 2.0);
  const auto pts = sample_points(h, positions(h.length, 200, 0.6));
  for (real tol : {1e-3, 1e-5, 1e-7, 1e-9, 1e-11}) {
    FitOptions o;
    o.tol = tol;
    o.max_degree = 12;
    const Centerline cl = Centerline::fit(pts, o);
    const Errors e = measure(cl, h);
    std::printf("tol %.0e patches %zu deg %d res %.2e | len %.2e pos %.2e tan %.2e kap %.2e conv %d\n", tol,
                cl.num_patches(), cl.report().max_degree_used, cl.report().max_residual, e.length, e.pos, e.tan,
                e.kappa, cl.report().arclength_converged);
  }
}
int main() { return stdg::test::run_all(); }
