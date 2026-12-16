#pragma once
// Minimal value-or-error type. Owner: WP L2-R.
// std::expected is not usable with Clang 18 + libstdc++ 13 (the CI toolchain): the
// library gates <expected> on __cpp_concepts >= 202002L, which Clang 18 does not
// define. This class provides the subset of the std::expected interface used here;
// it can be replaced by std::expected once the toolchain allows.

#include <optional>
#include <utility>

#include "stdg/core.hpp"

namespace stdg::eos {

template <class E>
struct Unexpected {
  E error;
};

template <class E>
[[nodiscard]] constexpr Unexpected<E> unexpected(E e) {
  return Unexpected<E>{e};
}

template <class T, class E>
class Expected {
public:
  using value_type = T;
  using error_type = E;

  constexpr Expected(T v) : value_(std::move(v)) {}  // NOLINT(google-explicit-constructor)
  constexpr Expected(Unexpected<E> u) : error_(u.error) {}  // NOLINT

  [[nodiscard]] constexpr bool has_value() const { return value_.has_value(); }
  constexpr explicit operator bool() const { return has_value(); }

  [[nodiscard]] constexpr const T& value() const& {
    expects(has_value(), "Expected::value() on an error");
    return *value_;
  }
  [[nodiscard]] constexpr T& value() & {
    expects(has_value(), "Expected::value() on an error");
    return *value_;
  }
  [[nodiscard]] constexpr const T& operator*() const& { return value(); }
  [[nodiscard]] constexpr T& operator*() & { return value(); }
  [[nodiscard]] constexpr const T* operator->() const { return &value(); }
  [[nodiscard]] constexpr T* operator->() { return &value(); }

  /// The error; meaningful only if !has_value().
  [[nodiscard]] constexpr E error() const { return error_; }

  friend constexpr bool operator==(const Expected& a, const T& b) {
    return a.has_value() && *a.value_ == b;
  }

private:
  std::optional<T> value_;
  E error_{};
};

}  // namespace stdg::eos
