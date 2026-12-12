#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <type_traits>
#include <vector>

namespace board_ai::sevenwondersduel::core {

using Player = int;
using Action = std::int64_t;
using ActionsAndProbs = std::vector<std::pair<Action, double>>;

inline constexpr Player kChancePlayerId = -1;
inline constexpr Player kTerminalPlayerId = -4;
inline constexpr Player kInvalidPlayer = -10000;
inline constexpr Action kInvalidAction = -10000;

[[noreturn]] inline void SpielFatalError(const std::string& msg) {
  throw std::runtime_error("sevenwondersduel core error: " + msg);
}

namespace absl {
template <typename T>
class Span {
 public:
  constexpr Span() noexcept : data_(nullptr), size_(0) {}
  constexpr Span(T* data, std::size_t size) noexcept : data_(data), size_(size) {}
  template <std::size_t N>
  constexpr Span(T (&arr)[N]) noexcept : data_(arr), size_(N) {}
  template <std::size_t N>
  constexpr Span(std::array<std::remove_const_t<T>, N>& arr) noexcept : data_(arr.data()), size_(N) {}
  template <std::size_t N>
  constexpr Span(const std::array<std::remove_const_t<T>, N>& arr) noexcept : data_(arr.data()), size_(N) {}
  template <typename Alloc>
  Span(std::vector<std::remove_const_t<T>, Alloc>& v) noexcept : data_(v.data()), size_(v.size()) {}
  template <typename Alloc>
  Span(const std::vector<std::remove_const_t<T>, Alloc>& v) noexcept : data_(v.data()), size_(v.size()) {}
  constexpr T* data() const noexcept { return data_; }
  constexpr std::size_t size() const noexcept { return size_; }
  constexpr bool empty() const noexcept { return size_ == 0; }
  constexpr T& operator[](std::size_t i) const noexcept { return data_[i]; }
  constexpr T* begin() const noexcept { return data_; }
  constexpr T* end() const noexcept { return data_ + size_; }
 private:
  T* data_;
  std::size_t size_;
};
template <typename T>
using optional = std::optional<T>;
}  // namespace absl

using absl::Span;

#define SPIEL_CHECK_TRUE(cond)                                                 \
  do {                                                                         \
    if (!(cond)) {                                                             \
      ::board_ai::sevenwondersduel::core::SpielFatalError(                     \
          std::string("SPIEL_CHECK_TRUE failed: " #cond " at ") + __FILE__ +   \
          ":" + std::to_string(__LINE__));                                     \
    }                                                                          \
  } while (0)

#define SPIEL_CHECK_FALSE(cond) SPIEL_CHECK_TRUE(!(cond))

#define SPIEL_CHECK_OP(op, a, b)                                               \
  do {                                                                         \
    const auto _swd_a = (a);                                                   \
    const auto _swd_b = (b);                                                   \
    if (!(_swd_a op _swd_b)) {                                                 \
      std::ostringstream _swd_oss;                                             \
      _swd_oss << "Check failed: " #a " " #op " " #b " at " << __FILE__ << ":" \
               << __LINE__;                                                    \
      ::board_ai::sevenwondersduel::core::SpielFatalError(_swd_oss.str());     \
    }                                                                          \
  } while (0)

#define SPIEL_CHECK_EQ(a, b) SPIEL_CHECK_OP(==, a, b)
#define SPIEL_CHECK_NE(a, b) SPIEL_CHECK_OP(!=, a, b)
#define SPIEL_CHECK_LT(a, b) SPIEL_CHECK_OP(<, a, b)
#define SPIEL_CHECK_LE(a, b) SPIEL_CHECK_OP(<=, a, b)
#define SPIEL_CHECK_GT(a, b) SPIEL_CHECK_OP(>, a, b)
#define SPIEL_CHECK_GE(a, b) SPIEL_CHECK_OP(>=, a, b)

class Game {
 public:
  virtual ~Game() = default;
};

class State {
 public:
  struct PlayerAction {
    Player player;
    Action action;
  };
  State() = default;
  explicit State(std::shared_ptr<const Game> game) : game_(std::move(game)) {}
  virtual ~State() = default;

  virtual Player CurrentPlayer() const = 0;
  virtual std::vector<Action> LegalActions() const = 0;
  virtual ActionsAndProbs ChanceOutcomes() const = 0;
  virtual std::string ActionToString(Player player, Action action) const = 0;
  virtual std::string ToString() const = 0;
  virtual bool IsTerminal() const = 0;
  virtual std::vector<double> Returns() const = 0;
  virtual std::unique_ptr<State> Clone() const = 0;

  bool IsChanceNode() const { return CurrentPlayer() == kChancePlayerId; }

  void ApplyAction(Action action) {
    const Player p = CurrentPlayer();
    DoApplyAction(action);
    if (record_history_) {
      history_.push_back({p, action});
    }
    ++move_number_;
  }

  int MoveNumber() const { return move_number_; }
  const std::vector<PlayerAction>& FullHistory() const { return history_; }

 protected:
  virtual void DoApplyAction(Action action) = 0;

  std::shared_ptr<const Game> game_;
  std::vector<PlayerAction> history_;
  int move_number_ = 0;
  bool record_history_ = false;
};

}  // namespace board_ai::sevenwondersduel::core
