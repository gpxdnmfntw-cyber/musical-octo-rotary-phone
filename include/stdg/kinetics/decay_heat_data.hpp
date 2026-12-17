#pragma once
// Decay-heat data sets in the T4 format (docs/theory/T4-point-kinetics.md section 3.2,
// format_version 1). The reader follows tools/decay_heat/t4format.py, the reference reader
// written from that specification, record by record and rule by rule. WP L2b-PK (#57).
//
// Records (one per line, '#' starts a comment, fields separated by white space):
//   format_version 1 | title <text> | source <text> | placeholder yes|no
//   energy_convention total|prompt_only
//   nuclide <name> energy_rec_J <E>
//   group <nuclide> <alpha_W_per_fission> <lambda_per_s> [<alpha_sigma>]
//   actinide capture_per_fission <r_c> U239 <e_J> <lambda> NP239 <e_J> <lambda>
//   capture_correction none | table <t_cool_s> <G> ...
//   checksum sha256 <hex>    SHA-256 over the canonical text of all records before it:
//                            fields joined by one space, each record followed by LF.
//
// Load-time rules (T4 section 3.2): lambda > 0; alpha >= 0 and alpha_sigma >= 0; per nuclide,
// under 'total', eps_k = sum_j (alpha + m_max alpha_sigma)/lambda + r_c (e_U + e_Np) < E_rec,k;
// G > 0 in a capture-correction table; the checksum is verified when present; placeholder
// data are refused unless explicitly allowed. A violation throws DecayHeatFormatError; the
// data are never clipped or repaired.

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "stdg/core.hpp"

namespace stdg::kinetics {

class DecayHeatFormatError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// SHA-256 (FIPS 180-4) of a byte string, as 64 lower-case hex digits.
[[nodiscard]] std::string sha256_hex(std::string_view bytes);

struct DecayHeatGroup {
  real alpha = 0;        ///< W per fission (pulse response coefficient)
  real lambda = 0;       ///< 1/s
  real alpha_sigma = 0;  ///< 1-sigma coefficient (0 if absent)
};

struct DecayHeatNuclide {
  std::string name;
  real energy_rec_J = 0;  ///< recoverable energy per fission in the declared convention
  std::vector<DecayHeatGroup> groups;
};

struct ActinideChain {
  real capture_per_fission = 0;  ///< r_c
  real e_U = 0, lambda_U = 0;    ///< U-239 mean decay energy [J] and decay constant [1/s]
  real e_Np = 0, lambda_Np = 0;  ///< Np-239
};

struct CaptureCorrectionPoint {
  real t_cool = 0;  ///< s
  real G = 1;
};

enum class EnergyConvention { total, prompt_only };

struct DecayHeatData {
  std::string title;
  std::string source;
  bool placeholder = false;
  EnergyConvention energy_convention = EnergyConvention::total;
  std::vector<DecayHeatNuclide> nuclides;  ///< in file order
  std::optional<ActinideChain> actinide;
  std::vector<CaptureCorrectionPoint> capture_correction;  ///< empty: 'none'
  bool checksum_verified = false;  ///< a checksum record was present and matched
  std::vector<std::string> warnings;  ///< e.g. G < 1 in the capture-correction table

  /// The nuclide record with this name; throws DecayHeatFormatError if absent.
  [[nodiscard]] const DecayHeatNuclide& nuclide(std::string_view name) const;

  /// Pulse response f_k(t) = sum_j (alpha + m alpha_sigma) exp(-lambda t) [W per fission].
  [[nodiscard]] real pulse(std::string_view name, real t, real m = 0) const;

  /// eps_k of T4 (1.5): delayed energy subtracted from E_rec under 'total', 0 under
  /// 'prompt_only'; `r_c` overrides the capture rate of the actinide record if given.
  [[nodiscard]] real delayed_energy(std::string_view name, real m,
                                    std::optional<real> r_c = std::nullopt) const;
};

struct DecayHeatLoadOptions {
  real m_max = 0;                  ///< largest uncertainty multiplier of the run (energy check)
  bool allow_placeholder = false;  ///< accept 'placeholder yes' (tests and synthetic data only)
  bool require_checksum = false;   ///< refuse a file without checksum record
};

/// Parse a data set from text; `where` names the source in error messages.
[[nodiscard]] DecayHeatData parse_decay_heat(std::string_view text, const std::string& where,
                                             const DecayHeatLoadOptions& opt = {});

/// Read and parse a file.
[[nodiscard]] DecayHeatData load_decay_heat(const std::filesystem::path& path,
                                            const DecayHeatLoadOptions& opt = {});

}  // namespace stdg::kinetics
