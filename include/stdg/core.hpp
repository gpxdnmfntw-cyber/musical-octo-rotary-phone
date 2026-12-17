#pragma once
// Core definitions shared by all modules. Owner: lead.

#include <cstddef>
#include <source_location>
#include <stdexcept>
#include <string>

namespace stdg {

using real = double;
using index_t = std::ptrdiff_t;

/// Thrown on violated preconditions that indicate a programming error.
class contract_violation : public std::logic_error {
public:
  using std::logic_error::logic_error;
};

/// Precondition check that stays active in release builds (cheap checks only).
inline void expects(bool cond, const char* what,
                    std::source_location loc = std::source_location::current()) {
  if (!cond) {
    throw contract_violation(std::string(loc.file_name()) + ":" + std::to_string(loc.line()) +
                             ": precondition failed: " + what);
  }
}

/// Evaluation status of a state, the one status type of PLAN.md D19 (ADR 0019 §2), shared
/// by every module (stdg::euler, stdg::bn, the SystemLaw concept of stdg::dg), ordered by
/// severity with the integer values of the EOS table format:
///   in_table  admissible;
///   extended  admissible, counted and reported (on a declared extension interval);
///   invalid   inadmissible: a recoverable failure of the residual (CallbackStatus::inadmissible).
/// "Worst of" is the maximum.
enum class eos_status : int { in_table = 0, extended = 1, invalid = 2 };

/// The more severe of two statuses.
[[nodiscard]] constexpr eos_status worst(eos_status a, eos_status b) noexcept {
  return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

}  // namespace stdg
