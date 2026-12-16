#pragma once
// Diagnostics of the network input (WP L1-C, issue #45).

#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace stdg::net {

struct Diagnostic {
  std::string source;
  int line = 0;  ///< 1-based; 0 if not tied to a line
  std::string message;
  [[nodiscard]] std::string str() const {
    return source + (line > 0 ? ":" + std::to_string(line) : std::string()) + ": " + message;
  }
};

/// Thrown by the parser and the builder; what() lists all diagnostics, one per line.
class NetworkError : public std::runtime_error {
public:
  explicit NetworkError(std::vector<Diagnostic> d)
      : std::runtime_error(join(d)), diagnostics_(std::move(d)) {}
  [[nodiscard]] const std::vector<Diagnostic>& diagnostics() const { return diagnostics_; }

private:
  static std::string join(const std::vector<Diagnostic>& d) {
    std::string s;
    for (const auto& x : d) s += (s.empty() ? "" : "\n") + x.str();
    return s;
  }
  std::vector<Diagnostic> diagnostics_;
};

}  // namespace stdg::net
