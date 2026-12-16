// Mapping of the centerline onto the 1D mesh (WP L0-B, issue #3).

#include <cmath>

#include "stdg/geom/centerline.hpp"
#include "stdg/geom/detail.hpp"

namespace stdg::geom {

std::vector<real> aligned_breakpoints(const Centerline& cl, real h_max) {
  expects(h_max > 0.0, "h_max must be positive");
  std::vector<real> span_edges;
  span_edges.push_back(0.0);
  for (real c : cl.corner_arclengths()) span_edges.push_back(c);
  span_edges.push_back(cl.length());
  std::vector<real> b;
  b.push_back(0.0);
  for (std::size_t k = 0; k + 1 < span_edges.size(); ++k) {
    const real a0 = span_edges[k], a1 = span_edges[k + 1];
    const auto ne = static_cast<std::size_t>(std::max(1.0, std::ceil((a1 - a0) / h_max * (1.0 - 1e-12))));
    for (std::size_t e = 1; e <= ne; ++e)
      b.push_back(e == ne ? a1 : a0 + (a1 - a0) * static_cast<real>(e) / static_cast<real>(ne));
  }
  return b;
}

MeshGeometry map_to_mesh(const Centerline& cl, std::span<const real> breaks, int degree,
                         const Vec3& gravity) {
  expects(degree >= 1, "element degree must be >= 1");
  expects(breaks.size() >= 2, "need at least one element");
  MeshGeometry m;
  m.num_elements = breaks.size() - 1;
  m.nodes = static_cast<std::size_t>(degree) + 1;
  m.breaks.assign(breaks.begin(), breaks.end());
  const std::size_t total = m.num_elements * m.nodes;
  m.s.resize(total);
  m.x.resize(total);
  m.t.resize(total);
  m.kappa.resize(total);
  m.elevation.resize(total);
  m.g_dot_t.resize(total);
  const auto xi = detail::cgl_nodes(m.nodes - 1);  // descending cos(pi k/N)
  for (std::size_t e = 0; e < m.num_elements; ++e) {
    const real a = breaks[e], b = breaks[e + 1];
    expects(b > a, "element breaks must be strictly increasing");
    for (std::size_t j = 0; j < m.nodes; ++j) {
      // ascending nodes: s = mid - half*cos(pi j/N), exact end values
      const real s = j == 0 ? a : (j + 1 == m.nodes ? b : 0.5 * (a + b) - 0.5 * (b - a) * xi[j]);
      const Side side = (j + 1 == m.nodes) ? Side::left : Side::right;
      const Sample q = cl.sample(s, side);
      const std::size_t k = m.index(e, j);
      m.s[k] = s;
      m.x[k] = q.x;
      m.t[k] = q.t;
      m.kappa[k] = q.kappa;
      m.elevation[k] = q.elevation();
      m.g_dot_t[k] = q.dot_t(gravity);
    }
  }
  return m;
}

}  // namespace stdg::geom
