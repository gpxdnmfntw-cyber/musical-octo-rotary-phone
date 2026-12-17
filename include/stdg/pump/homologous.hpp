#pragma once
// Four-quadrant homologous pump curves (WP-PUMP, issue #82; theory: T6 §8.4).
//
// Variables: speed ratio a = omega/omega_R, flow ratio v = Q/Q_R, r^2 = a^2 + v^2 and the
// point (c, s) = (a, v)/r = (cos theta, sin theta) on the unit circle, theta = atan2(v, a)
// (the Suter angle; theta in (-pi, pi], equivalently [0, 2 pi)). The Suter form of a head or
// torque curve is
//     W_H(theta) = h/(a^2 + v^2),   W_B(theta) = beta/(a^2 + v^2),
// with h = H/H_R and beta = tau/tau_R, so that h = r^2 W_H and beta = r^2 W_B.
//
// Representation (T6 Definition 8.1, Proposition 8.2(a)). A curve is stored as two Chebyshev
// series in c,
//     W(c, s) = E(c) + s O(c),   E = sum_{n=0}^{M} e_n T_n(c),   O = sum_{n=1}^{M-1} o_n T_n'(c)/n,
// and since T_n(cos theta) = cos(n theta) and sin(theta) T_n'(cos theta)/n = sin(n theta),
// W is the trigonometric polynomial sum e_n cos(n theta) + o_n sin(n theta). This is how
// D15 is met for a periodic function: the data are Chebyshev coefficients (E and O are stored
// and evaluated as T_n series through stdg::cheb), evaluation needs (c, s) only, never
// theta, and periodicity in theta as well as continuity through the eight octant
// boundaries of the classical tables hold by construction (no seam at theta = +-pi).
// r^2 W is continuous with zero gradient at a = v = 0 (|r^2 W| <= r^2 max|W|).
//
// Fit (T6 Prop 8.2(a)). W is sampled at the M+1 CGL abscissae c_j = cos(pi j/M) on the
// upper (s_j >= 0) and the lower half circle. The even part (W+ + W-)/2 at c_j are the CGL
// values of E: DCT-I (cheb::values_to_coeffs). The odd part (W+ - W-)/2 = s O(c); multiplied
// by s_j it gives the CGL values of (1 - c^2) O(c), a polynomial of degree M, whose
// Chebyshev coefficients h_k are related to o_n by (1 - c^2) T_n'(c)/n = (T_{n-1} - T_{n+1})/2:
//     o_1 = 2 h_0,  o_2 = 2 h_1,  o_{k+1} = 2 h_k + o_{k-1}  (k >= 2).
// The fit is therefore the trigonometric interpolant of W at the 2M angles pi j/M,
// j = -M+1..M, i.e. exact for every trigonometric polynomial of degree <= M-1.
//
// Tabulated data (HomologousTable) are the eight classical octant tables HAN, HVN, HAD, HVD,
// HAT, HVT, HAR, HVR (head; B... for torque), "A" octants with abscissa x = v/a in [-1, 1] and
// ordinate y = h/a^2, "V" octants with x = a/v and y = h/v^2; modes N (a > 0, v >= 0), D
// (a > 0, v < 0), T (a < 0, v < 0), R (a < 0, v > 0). Between table points the ordinate is
// interpolated linearly in the octant's own abscissa (input preprocessing of raw data; the
// result is held only as the Chebyshev series above), and W = y / (1 + x^2).

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/pump/scalar.hpp"

namespace stdg::pump {

/// Operating mode of an octant: N normal pump, D energy dissipation, T normal turbine,
/// R reverse pump.
enum class Mode { N = 0, D = 1, T = 2, R = 3 };
/// Octant form: A (x = v/a, y = W (1 + x^2) = h/a^2) or V (x = a/v, y = h/v^2).
enum class Form { A = 0, V = 1 };

struct Octant {
  std::vector<real> x;  ///< ascending abscissae (v/a or a/v), within the octant's range
  std::vector<real> y;  ///< ordinates (h/a^2, h/v^2, beta/a^2 or beta/v^2)
  [[nodiscard]] bool empty() const { return x.empty(); }
};

/// One tabulated point mapped to the Suter form.
struct SuterPoint {
  real theta = 0;  ///< atan2(v, a)
  real c = 1, s = 0;
  real w = 0;      ///< y / (1 + x^2)
  Mode mode = Mode::N;
  Form form = Form::A;
};

/// Eight octant tables of one quantity (head or torque) with provenance.
struct HomologousTable {
  char quantity = 'H';  ///< 'H' head, 'B' torque
  std::array<std::array<Octant, 2>, 4> octants;  ///< [mode][form]
  std::string provenance;

  [[nodiscard]] Octant& at(Mode m, Form f) { return octants[static_cast<std::size_t>(m)][static_cast<std::size_t>(f)]; }
  [[nodiscard]] const Octant& at(Mode m, Form f) const {
    return octants[static_cast<std::size_t>(m)][static_cast<std::size_t>(f)];
  }
  /// Throws contract_violation listing every problem: missing octant, abscissae not ascending
  /// or outside the octant's range ([0,1] for N and T, [-1,0] for D and R), size mismatch.
  void validate() const;
  /// Every table entry in Suter form.
  [[nodiscard]] std::vector<SuterPoint> points() const;
  /// Largest |W| difference between two table entries at the same angle (shared octant
  /// boundaries); reported, not rejected (D16).
  [[nodiscard]] real boundary_mismatch() const;
  /// W at the point (c, s) of the unit circle, by linear interpolation in the abscissa of the
  /// octant that contains it (|s| <= |c|: A octant, else V octant). Requires finite (c, s),
  /// not both zero (contract_violation otherwise).
  [[nodiscard]] real w(real c, real s) const;
};

/// Name of an octant, e.g. "HAN".
[[nodiscard]] std::string octant_name(char quantity, Mode m, Form f);

/// Reads the head and torque tables from a text file. Format: '#' starts a comment; a line
/// "octant <NAME>" (NAME as HAN ... BVR) starts an octant; every following non-empty line holds
/// "x y" until the next "octant" line; lines "provenance <text>" are concatenated. Throws
/// std::runtime_error with the line number on a syntax error, then validates both tables.
struct HomologousData {
  HomologousTable head{'H', {}, {}};
  HomologousTable torque{'B', {}, {}};
};
[[nodiscard]] HomologousData read_homologous_tables(const std::string& path);

/// A homologous curve W(c, s) = E(c) + s O(c) as Chebyshev series (see the file comment).
class HomologousCurve {
public:
  HomologousCurve() = default;

  /// Interpolant of w(c, s) from samples at c_j = cos(pi j/M), s = +-sin(pi j/M). M is an
  /// input without a library default and must be a positive multiple of 4 (D31 section 2,
  /// ADR 0031): then theta = pi/4 is a sample angle and the curve takes the rated value
  /// there exactly up to round-off.
  [[nodiscard]] static HomologousCurve fit(const std::function<real(real c, real s)>& w,
                                           std::size_t M);
  /// From the cosine coefficients e_0..e_M and the sine coefficients o_1..o_{M-1}
  /// (sine.size() == cosine.size() - 2; trigonometric form sum e_n cos n theta + o_n sin n theta).
  [[nodiscard]] static HomologousCurve from_trigonometric(std::vector<real> cosine,
                                                          std::vector<real> sine);

  [[nodiscard]] std::size_t degree() const { return e_.empty() ? 0 : e_.size() - 1; }
  /// W(c, s) for a point on the unit circle.
  [[nodiscard]] real w(real c, real s) const;
  /// W(cos theta, sin theta).
  [[nodiscard]] real w_theta(real theta) const;
  /// dW/dtheta = -s dW/dc + c dW/ds along the circle.
  [[nodiscard]] real dw_dtheta(real theta) const;
  /// W, dW/dc and dW/ds with (c, s) treated as independent (W = E(c) + s O(c)).
  void w_grad(real c, real s, real& w, real& w_c, real& w_s) const;

  /// W(c, s) for any scalar type (exact first derivatives through lift()).
  template <class T>
  [[nodiscard]] T eval(const T& c, const T& s) const {
    real w0, wc, ws;
    w_grad(val(c), val(s), w0, wc, ws);
    if constexpr (std::is_same_v<T, real>) {
      return w0;
    } else {
      return T(w0) + wc * (c - T(val(c))) + ws * (s - T(val(s)));
    }
  }

  /// Chebyshev coefficients of E and O (T_n series in c).
  [[nodiscard]] const std::vector<real>& even_series() const { return e_; }
  [[nodiscard]] const std::vector<real>& odd_series() const { return o_; }
  /// Trigonometric coefficients: e_n (cos n theta, n = 0..M) and o_n (sin n theta, n = 1..M-1;
  /// sine()[n-1] = o_n).
  [[nodiscard]] const std::vector<real>& cosine() const { return e_; }
  [[nodiscard]] const std::vector<real>& sine() const { return sine_; }

private:
  void finish();
  std::vector<real> e_, sine_, o_, de_, do_;
};

/// Fit of a tabulated quantity: the curve and its error at the table points.
struct TableFit {
  HomologousCurve curve;
  real max_error = 0;   ///< max |W_fit - W_table| over the table points
  real rms_error = 0;
};
[[nodiscard]] TableFit fit_table(const HomologousTable& t, std::size_t M);

}  // namespace stdg::pump
