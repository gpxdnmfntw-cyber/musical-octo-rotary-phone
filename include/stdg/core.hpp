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

}  // namespace stdg
