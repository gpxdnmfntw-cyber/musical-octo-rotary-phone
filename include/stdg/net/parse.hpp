#pragma once
// Text input format "stdg-net 1" (documented in docs/net-format.md) (WP L1-C, issue #45).

#include <string>
#include <string_view>

#include "stdg/net/network.hpp"
#include "stdg/net/spec.hpp"

namespace stdg::net {

inline constexpr int kFormatVersion = 1;

/// Parse the text into a description; syntax errors are collected and thrown together as a
/// NetworkError with line numbers. Cross-references are checked by build_network().
[[nodiscard]] NetworkSpec parse_network(std::string_view text, std::string_view source = "<string>");
[[nodiscard]] NetworkSpec parse_network_file(const std::string& path);

/// parse + build.
[[nodiscard]] Network load_network(std::string_view text, std::string_view source = "<string>");
[[nodiscard]] Network load_network_file(const std::string& path);
[[nodiscard]] Network load_network_file(const std::string& path, const BuildOptions& opt);

}  // namespace stdg::net
