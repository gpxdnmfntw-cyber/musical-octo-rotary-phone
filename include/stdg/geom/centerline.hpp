#pragma once
// Pipe centerlines as piecewise Chebyshev space curves fitted to 3D point sets
// (WP L0-B, issue #3; PLAN.md D7).
//
// Pipeline:
//   1. chord-length parameter sigma_i = sum |P_k - P_{k-1}| of the ordered points;
//   2. patches [sigma_a, sigma_b] with X(sigma) = sum_n c_n T_n(xi), xi in [-1,1], fitted
//      by (equality-constrained) least squares via Householder QR; the degree is the
//      smallest meeting the tolerance, patches are split adaptively; C0 (always) or C1
//      (option) continuity between patches; corners are patch breaks with no tangent
//      continuity;
//   3. arc length s(sigma) = int |X'| from the speed sampled at CGL nodes, with the degree
//      doubled until the Chebyshev tail has decayed (chebfun-style, Aurentz & Trefethen,
//      ACM TOMS 43(4) 2017, and Trefethen, "Approximation Theory and Approximation
//      Practice", 2013, for Chebyshev series and quadrature);
//   4. sigma(s) by safeguarded Newton (bisection fallback);
//   5. queries at arc length s and mapping onto the 1D mesh.
//
// Conventions: z is the elevation axis in the sense of elevation(); gravity enters only
// through g.t, so any gravity vector may be supplied. Tolerances are absolute, in the
// length unit of the input points (metres in the intended use).
//
// Hot-path queries (position, tangent, curvature, sample, ...) do not allocate.

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::geom {

using Vec3 = std::array<real, 3>;

[[nodiscard]] inline real dot(const Vec3& a, const Vec3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
[[nodiscard]] inline real norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

struct FitOptions {
  /// Max Euclidean distance between a data point and the fitted curve (absolute).
  real tol = 1e-8;
  int min_degree = 1;
  /// Maximum patch degree (>= 3). Patches are split when the tolerance is not met.
  int max_degree = 12;
  /// Least-squares mode: free coefficients of a patch are limited to rows/oversampling,
  /// where rows = data points not pinned by a constraint (prevents interpolating noise).
  real oversampling = 2.0;
  /// Exact interpolation of every point; the tolerance and max_degree are ignored and each
  /// patch carries `interp_points` points (degree interp_points-1, one more with C1).
  bool interpolate = false;
  int interp_points = 4;
  /// Require continuity of dX/dsigma across non-corner patch breaks.
  bool c1 = true;
  /// Pin the first/last patch to the first/last data point. Corners are always pinned.
  bool pin_endpoints = true;
  /// Correct chord lengths to circular-arc lengths using the Menger curvature of point
  /// triples (see centerline.cpp); false gives plain chord-length parametrization.
  bool arc_correction = true;
  /// Automatic corner detection: an interior point is a corner if the direction change
  /// between the chords of the windows to its left and right exceeds this angle (radians).
  /// The windows have length max(0, 10 tol / corner_angle) in least-squares mode (adjacent
  /// chords in interpolation mode), so noise of the size the tolerance allows cannot
  /// produce corners; within one window length only the sharpest candidate is kept.
  /// The default (1 rad) does not flag coarse smooth bends (a quarter circle through 3
  /// points turns by 0.785 rad per point); give genuine shallower corners in `corners`.
  /// A non-positive value disables detection.
  real corner_angle = 1.0;
  /// Additional corner point indices (interior points only).
  std::vector<std::size_t> corners;
  /// Interior point indices where a patch boundary is forced but the curve stays smooth
  /// (C0, and C1 if `c1`): e.g. the junction of a straight run and a circular bend, where
  /// curvature jumps and a single polynomial cannot resolve the kink in curvature.
  std::vector<std::size_t> breaks;
  /// Forced smooth breaks at arc-length positions from the first point (chord lengths
  /// corrected for curvature, i.e. the arc length of the data to O(h^4) with
  /// `arc_correction`), which need not coincide with data points: junctions between
  /// samples, e.g. straight length known from the design drawing. Interior positions only.
  std::vector<real> break_positions;
  /// Segments with fewer than this many points are interpolated instead of fitted in
  /// least squares (few exact design points rather than dense survey data).
  std::size_t min_ls_points = 12;
  /// Closed loop: the last point must coincide with the first (within 1e-9 of the
  /// polyline length). C0 and C1 (slope in the chord parameter, estimated from the data
  /// across the seam) are enforced at the seam; seam jumps of tangent and curvature are
  /// reported, but curvature periodicity is NOT enforced (see FitReport::seam_curvature_jump).
  /// s wraps modulo length(); s = 0 and s = length() are the same point.
  bool closed = false;
};

struct FitReport {
  std::size_t num_points = 0;
  std::size_t num_patches = 0;
  int max_degree_used = 0;
  real max_residual = 0.0;  ///< max point-to-curve distance at the data points
  real rms_residual = 0.0;
  std::size_t patches_over_tol = 0;  ///< patches where the tolerance could not be met
  bool arclength_converged = true;  ///< tail criterion met on every patch
  std::vector<std::size_t> corner_indices;  ///< point indices treated as corners
  /// True if corners number more than max(3, points/10): usually noise or over-dense data
  /// mistaken for corners (raise `corner_angle` or give `corners` explicitly).
  bool suspicious_corners = false;
  std::size_t sparse_segments = 0;  ///< segments interpolated for lack of points (min_ls_points)
  /// Curvature plausibility check: max |kappa_fit - kappa_data| / max kappa_fit at the
  /// points, with kappa_data the Menger curvature over a noise-adapted window (excluding
  /// windows that contain corners or forced breaks); -1 if not evaluated (too noisy/short).
  real curvature_misfit = -1.0;
  /// curvature_misfit > 0.1 (healthy fits measure < 0.06): the position tolerance was met but the curvature of the fit
  /// does not follow the data (typically an unresolved curvature jump; add `break_positions`).
  bool curvature_suspect = false;
  real min_speed_ratio = 1.0;  ///< min |X'| / max |X'| over all patches (0: stationary point)
  real seam_tangent_jump = 0.0;    ///< closed: |t(0+) - t(L-)|
  real seam_curvature_jump = 0.0;  ///< closed: |kappa(0+) - kappa(L-)|
};

/// Geometric data at one arc-length position.
struct Sample {
  real s = 0.0;
  Vec3 x{};          ///< position
  Vec3 t{};          ///< unit tangent (direction of increasing s)
  real kappa = 0.0;  ///< curvature |dt/ds| >= 0
  /// True if the speed |X'| vanished (t = 0, kappa = 0 returned instead of NaN).
  bool degenerate = false;
  /// Height against gravity: -g.x/|g|.
  real elevation(const Vec3& g) const { return -dot(g, x) / norm(g); }
  /// Special case g = (0,0,-g0): the z coordinate.
  real elevation() const { return x[2]; }
  real dot_t(const Vec3& g) const { return dot(g, t); }
};

/// Which side to use when s is exactly a patch break (tangent may be discontinuous).
enum class Side { right, left };

class Centerline {
public:
  /// Fit a centerline to ordered points. Preconditions (checked; violation throws
  /// contract_violation): at least two points; consecutive points must be distinct
  /// (zero chord length is rejected). Near-duplicate points (very short but non-zero
  /// chords) are NOT rejected by this check: they make the chord-length parametrization
  /// and the Menger-based arc correction unreliable and may degrade the fit or the
  /// curvature report, so the input should be decimated or cleaned upstream.
  /// Corners shallower than `FitOptions::corner_angle` (default 1 rad) are not detected
  /// automatically and must be given explicitly in `FitOptions::corners`.
  /// For closed loops the seam C0/C1 conditions are enforced, but curvature periodicity
  /// across the seam is only reported (`FitReport::seam_curvature_jump`), not enforced.
  [[nodiscard]] static Centerline fit(std::span<const Vec3> points, const FitOptions& opt = {});

  [[nodiscard]] real length() const { return length_; }
  [[nodiscard]] real chord_length() const { return patches_.back().sigma1; }
  [[nodiscard]] std::size_t num_patches() const { return patches_.size(); }
  [[nodiscard]] const FitReport& report() const { return report_; }
  /// Arc-length positions of the corners (excluding both ends).
  [[nodiscard]] const std::vector<real>& corner_arclengths() const { return corner_s_; }
  /// Arc-length positions of all patch breaks including both ends (size num_patches+1).
  [[nodiscard]] const std::vector<real>& patch_arclengths() const { return s_edge_; }

  /// Chord parameter <-> arc length (sigma in [0, chord_length()], s in [0, length()]).
  [[nodiscard]] real s_of_sigma(real sigma) const;
  [[nodiscard]] real sigma_of_s(real s, Side side = Side::right) const;

  /// All geometric data at arc length s (allocation-free). Throws contract_violation if s
  /// is outside [0, length()] (use wrap() for closed loops).

  [[nodiscard]] real wrap(real s) const {  ///< s modulo length() into [0, length())
    const real r = std::fmod(s, length_);
    return r < 0.0 ? r + length_ : r;
  }
  [[nodiscard]] Sample sample(real s, Side side = Side::right) const;
  [[nodiscard]] Vec3 position(real s) const { return sample(s).x; }
  [[nodiscard]] Vec3 tangent(real s, Side side = Side::right) const { return sample(s, side).t; }
  [[nodiscard]] real curvature(real s, Side side = Side::right) const {
    return sample(s, side).kappa;
  }
  /// Elevation z (gravity along -z) or, with a gravity vector, -g.x/|g|.
  [[nodiscard]] real elevation(real s) const { return sample(s).x[2]; }
  [[nodiscard]] real elevation(real s, const Vec3& g) const { return sample(s).elevation(g); }
  [[nodiscard]] bool closed() const { return closed_; }
  /// Arc-length positions of forced breaks (corners and smooth breaks), interior only.
  [[nodiscard]] const std::vector<real>& forced_break_arclengths() const { return forced_s_; }
  /// g . t with g the gravity vector (e.g. {0,0,-9.81}).
  [[nodiscard]] real g_dot_t(real s, const Vec3& g, Side side = Side::right) const {
    return dot(g, sample(s, side).t);
  }

  /// Raw curve in the chord parameter (allocation-free).
  [[nodiscard]] Vec3 position_sigma(real sigma) const;
  [[nodiscard]] Vec3 velocity_sigma(real sigma) const;      ///< dX/dsigma
  [[nodiscard]] Vec3 acceleration_sigma(real sigma) const;  ///< d2X/dsigma2

  struct Patch {
    real sigma0 = 0, sigma1 = 0;  ///< chord-parameter interval
    real s0 = 0, s1 = 0;          ///< arc-length interval
    int degree = 0;
    std::vector<real> c;   ///< position coefficients, [comp][0..degree]
    std::vector<real> d1;  ///< dX/dsigma coefficients, [comp][0..degree-1]
    std::vector<real> d2;  ///< d2X/dsigma2 coefficients, [comp][0..degree-2]
    std::vector<real> sc;  ///< s - s0 as series in xi (antiderivative of speed)
    std::size_t n_c() const { return static_cast<std::size_t>(degree) + 1; }
  };
  [[nodiscard]] const std::vector<Patch>& patches() const { return patches_; }

private:
  friend struct CenterlineBuilder;
  std::size_t patch_of_sigma(real sigma) const;
  std::size_t patch_of_s(real s, Side side) const;
  Sample sample_in_patch(std::size_t ip, real xi) const;
  real xi_of_s(const Patch& p, real s) const;

  std::vector<Patch> patches_;
  std::vector<real> s_edge_;
  std::vector<real> sigma_edge_;
  std::vector<real> corner_s_;
  std::vector<real> forced_s_;
  bool closed_ = false;
  real length_ = 0.0;
  FitReport report_;
};

/// Geometric data at the CGL nodes of every element of a 1D mesh (element-major,
/// nodes ascending in s; `nodes = degree+1` per element).
struct MeshGeometry {
  std::size_t num_elements = 0;
  std::size_t nodes = 0;
  std::vector<real> breaks;  ///< element boundaries in s (num_elements+1)
  std::vector<real> s;
  std::vector<Vec3> x, t;
  std::vector<real> kappa, elevation, g_dot_t;
  [[nodiscard]] std::size_t index(std::size_t e, std::size_t j) const { return e * nodes + j; }
};

/// Which curve breaks element boundaries must follow.
enum class Align {
  corners,  ///< corners only (tangent discontinuities)
  forced,   ///< corners and forced smooth breaks (curvature jumps)
  patches   ///< every patch break (default: curvature jumps even at C1 breaks)
};

/// Element breakpoints: every selected break is a breakpoint; each span between them is
/// split into the fewest equal elements of length <= h_max.
[[nodiscard]] std::vector<real> aligned_breakpoints(const Centerline& cl, real h_max,
                                                    Align align = Align::patches);

/// Sample geometry at the CGL nodes (polynomial degree `degree` >= 1) of each element
/// [breaks[e], breaks[e+1]]; `breaks` must start at 0, end at length() and contain every
/// corner (checked, contract_violation otherwise: an element straddling a corner would
/// silently take data from one side). If `gravity` is non-zero the elevation is
/// -g.x/|g| (so it cannot disagree with g.t). The last node of an element uses the left side of a break,
/// the others the right side, so corners aligned with element boundaries are exact.
[[nodiscard]] MeshGeometry map_to_mesh(const Centerline& cl, std::span<const real> breaks,
                                       int degree, const Vec3& gravity);

}  // namespace stdg::geom
