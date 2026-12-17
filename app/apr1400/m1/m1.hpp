#pragma once
// APR1400 primary loop, gate M1 (WP-S1, issue #89): primary side in single-phase liquid, with
// the steam generator secondary side and the pressurizer imposed and the walls in their steady
// limit (PLAN.md D22, docs/roadmap-dcd-steady.md, ADR 0069). Targets and metric:
// app/apr1400/validation/steady-state.md (D21, D23, D28). Rulings on the modelling choices:
// ADRs 0068 to 0072 (issue #89).
//
// The driver
//   1. reads the plant data (app/apr1400/plant.kv) and the network (app/apr1400/primary.net)
//      and builds the M1 network with one space-time degree N (WP-JCT needs one N),
//   2. computes the geometry checks G1-G8 (class G) from the built network,
//   3. maps the seven class C parameters of the M1 column (targets.json registry, D28) to
//      their places in the network,
//   4. checks every model component that M1 needs and names the work package that supplies a
//      missing one,
//   5. runs the WP-SS steady driver (continuation, staged calibration, certificate, null
//      transient) once every component is present, and
//   6. writes the results file of the WP-ACC checker (steady::Evidence, D48).
// While a component is missing, step 5 is not run. The results file then carries the
// outcome `failed`, the certificate `not_certified` with no solve (calls = 0,
// max_scaled_residual null, D48), no null transient, and the class G quantities only. The
// checker then fails the gate and lists every missing quantity. Nothing is estimated in
// place of a model result.

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "stdg/core.hpp"
#include "stdg/net/network.hpp"
#include "stdg/steady/evidence.hpp"

namespace stdg::apr1400 {

// ------------------------------------------------------------------------- plant data

/// One line of plant.kv: `key = value | unit | source | note`.
struct PlantEntry {
  std::string key, value, unit, source, note;
  int line = 0;
  [[nodiscard]] bool not_public() const { return value == "not_public"; }
};

/// The plant data file (app/apr1400/plant.kv, WP-DATA). Read-only.
class PlantData {
public:
  /// Parse the file. Throws std::runtime_error with the line number on a malformed line or a
  /// repeated key.
  static PlantData load(const std::string& path);
  static PlantData parse(const std::string& text, const std::string& source = "<string>");

  [[nodiscard]] bool has(const std::string& key) const { return entries_.contains(key); }
  [[nodiscard]] const PlantEntry& entry(const std::string& key) const;
  /// The value as a number. Throws std::runtime_error if the key is absent, `not_public` or
  /// not a number.
  [[nodiscard]] real number(const std::string& key) const;
  [[nodiscard]] std::size_t size() const { return entries_.size(); }

private:
  std::map<std::string, PlantEntry> entries_;
};

// ------------------------------------------------------------------------- network

/// Read primary.net and build it with one degree N for every pipe (one degree per network
/// solve, ADR 0066; the file declares 4 everywhere) and every h_max multiplied by
/// `h_max_factor` (1: the mesh of the file; 1/2: the finer mesh of ADR 0071 s3, T8 R12).
[[nodiscard]] net::Network load_m1_network(const std::string& path, int degree, real h_max_factor = 1);

/// Volume of a pipe: multiplicity x the integral of A(s) over its elements, from the Chebyshev
/// coefficients of the area (D15; exact for the stored series).
[[nodiscard]] real pipe_volume(const net::Pipe& p);

// ------------------------------------------------------------------------- class G

/// One geometry check: the model value of a DCD volume and the parts it is made of.
struct GeometryCheck {
  std::string id;     ///< G1 .. G8 (targets.json)
  real model = 0;     ///< m^3
  std::string parts;  ///< pipes and nodes summed
  /// For a per-component quantity (G2, G3, G5, G6): the value of every copy in the model,
  /// so that their agreement can be checked. The model value is that of the first copy.
  std::vector<std::pair<std::string, real>> copies;
};

/// G1-G8 of steady-state.md section 2.7 from the built network and, for the pressurizer (a
/// pressure boundary of the M1 flow model, ADR 0070), its component volume in plant.kv.
/// Throws std::runtime_error if a pipe or node the mapping names is absent.
[[nodiscard]] std::vector<GeometryCheck> geometry_checks(const net::Network& nw, const PlantData& plant);

// ------------------------------------------------------------------------- class C

/// Where a class C parameter of the M1 column acts in the network, and its equation.
struct CalibrationSite {
  std::string id;        ///< registry identifier (targets.json, D28)
  std::string equation;  ///< the target quantity that carries the equation
  std::string where;     ///< pipes, ports or nodes it acts on
  std::string basis;     ///< ADR 0023 / ADR 0071 section
  real initial = 0;      ///< theta_0 of stage 1, a path input (ADR 0071 s6)
  bool sites_exist = false;  ///< every pipe and node it names is in the network
};

/// The seven M1 parameters: K_SG_PRIMARY, K_BYPASS, K_VESSEL_C1..C4, H_SECONDARY.
[[nodiscard]] std::vector<CalibrationSite> calibration_sites(const net::Network& nw);

// ------------------------------------------------------------------------- inventory

/// One model component that the M1 steady state needs.
struct Component {
  std::string name;
  std::string needed_for;   ///< what in the M1 column depends on it
  bool available = false;   ///< determined from the build, not declared by hand
  std::string evidence;     ///< how availability was determined
  std::string supplied_by;  ///< open work package, issue or pull request
};

struct M1Options {
  std::string net_path;    ///< app/apr1400/primary.net
  std::string plant_path;  ///< app/apr1400/plant.kv
  int degree = 4;          ///< N of every pipe, an input of the run (ADR 0066, ADR 0071 s3)
  /// User-supplied INAC 2015 homologous tables (D30, D31; data/pump/README.md); empty: absent.
  std::string pump_table;
  /// Degree M of the homologous fit, the input of the M1 case (ADR 0071 s7, ruling B11); the
  /// input report of ADR 0031 s8 also gives 2M = 256.
  std::size_t pump_fit_order = 128;
  /// Trial EOS of the first solve: a table of format v1 (data/eos/if97_surrogate_B.txt; the gate
  /// EOS, P6 of ADR 0068, is not in this tree). Empty: no solve is attempted. A solve with the
  /// trial EOS never completes the inventory (the gate verdict stays FAIL).
  std::string eos_table;
  /// Steady state of the trial solve (binary, one double per unknown): read if the file exists
  /// (the continuation is then skipped), written after the continuation. Empty: neither.
  std::string state_file;
  /// Operating flow ratio v = Q/Q_R of the pump input report: the DCD state is at 91.7 % of
  /// the rated flow (ADR 0023 E1, ADR 0031 E3).
  real pump_flow_ratio = 0.917;
  /// DCD reference state used by the case (steady-state.md s2.1): A3 pressurizer pressure (Pa),
  /// A4 cold-leg and A5 hot-leg temperatures (K). A3 sets the reservoir of primary.net
  /// (checked in input_checks); A4 to T_sat(A3) is the range of the stagnant-branch
  /// temperatures U34, U35 (ADR 0070 s2).
  real p_A3 = 15.513e6, T_A4 = 563.71, T_A5 = 597.04;
};

/// The components of the M1 model and whether this build has them. The owners are the pieces
/// P1 to P7 of ADR 0068.
[[nodiscard]] std::vector<Component> component_inventory(const net::Network& nw, const M1Options& opt);

/// True if every component is available.
[[nodiscard]] bool inventory_complete(const std::vector<Component>& c);
/// The missing components, one per line ("  - name [supplied by]").
[[nodiscard]] std::string missing_components(const std::vector<Component>& c);

// ------------------------------------------------------------------------- plant data checks

/// A value used twice: in plant.kv and in the network built from primary.net.
struct InputCheck {
  std::string what, key;
  real plant = 0, network = 0;
  /// |network - plant| / |plant|. Reported, not judged (D16): the relative size of the
  /// difference shows whether primary.net uses the plant.kv value, its rounding or another
  /// value.
  real relative = 0;
};

/// plant.kv against primary.net, and the pressurizer reservoir of primary.net against its
/// derivation from A3, IF97 and the level (ADR 0070 s1).
[[nodiscard]] std::vector<InputCheck> input_checks(const net::Network& nw, const PlantData& plant,
                                                   const M1Options& opt);

// ------------------------------------------------------------------------- stagnant branches

/// A declared stagnant branch (ADR 0070 s2): pipes and the dead-end node whose energy rows
/// the network steady residual (P3, #168) replaces by the declared temperature.
struct StagnantBranch {
  std::string assumption;  ///< U34, U35 (steady-state.md s5)
  std::vector<std::string> pipes, nodes;
  real temperature = 0;    ///< K
  real range_lo = 0, range_hi = 0;  ///< sensitivity range: A4 to T_sat(A3)
  std::string basis;
};

/// SURGE at the reservoir temperature (U34) and UHP with UH at A5 (U35).
[[nodiscard]] std::vector<StagnantBranch> stagnant_branches(const net::Network& nw, const M1Options& opt);

// ------------------------------------------------------------------------- resolution

/// Size of the network at one mesh (ADR 0071 s3: h_max and h_max/2).
struct Resolution {
  real h_max_factor = 1;
  std::size_t elements = 0, tube_elements = 0, unknowns = 0;
};

// ------------------------------------------------------------------------- driver

struct M1Run {
  net::Network network;
  std::size_t unknowns = 0;  ///< unknowns of one slab of the network as an EulerNetwork
  std::vector<Resolution> resolutions;  ///< h_max and h_max/2 (ADR 0071 s3)
  std::vector<StagnantBranch> stagnant;
  /// Pump input report of ADR 0031 s8 at M and 2M (empty without a pump table).
  std::string pump_input_report;
  std::vector<GeometryCheck> geometry;
  std::vector<CalibrationSite> calibration;
  std::vector<Component> components;
  std::vector<InputCheck> inputs;
  steady::Evidence evidence;
  bool steady_state_run = false;  ///< step 5 ran
  std::string message;            ///< why step 5 did not run, or its outcome
  std::string trial_report;       ///< report of the trial solve (empty if none was made)
};

/// Steps 1-6 of the file comment. Does not write the results file.
[[nodiscard]] M1Run run_m1(const M1Options& opt);

/// Human-readable report of a run (inventory, geometry, calibration sites, input checks).
[[nodiscard]] std::string report(const M1Run& run);

}  // namespace stdg::apr1400
