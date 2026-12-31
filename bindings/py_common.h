#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../engine/core/belief_sequence.h"
#include "../engine/core/game_interfaces.h"
#include "../engine/core/rng_salt.h"
#include "../engine/core/schema_hash.h"
#include "../engine/core/game_registry.h"
#include "../engine/core/heuristic.h"
#include "../engine/core/heuristic_registry.h"
#include "../engine/core/feature_encoder.h"
#include "../engine/core/masked_state.h"
#include "../engine/core/viewer_state.h"
#include "../engine/core/snapshot_io.h"
#include "../engine/infer/batched_belief_evaluator.h"
#include "../engine/infer/batched_policy_value_evaluator.h"
#include "../engine/infer/evaluator_pool.h"
#include "../engine/infer/onnx_belief_evaluator.h"
#include "../engine/infer/onnx_policy_value_evaluator.h"
#include "../engine/infer/split_policy_value_evaluator.h"
#include "../engine/runtime/selfplay_runner.h"
#include "../engine/runtime/arena_runner.h"
#include "../engine/runtime/heuristic_runner.h"
#include "../heuristic/mcts_pv_heuristic.h"
#include "../engine/search/net_mcts.h"
#include "../engine/search/root_noise.h"
#include "../engine/search/temperature_schedule.h"

namespace py = pybind11;

using namespace board_ai;

namespace dinoboard_py {


inline void validate_opponent_mmd_params(float tau, float shrink) {
  if (!(std::isfinite(tau) && tau > 0.0f)) {
    throw std::invalid_argument(
        "opponent_mmd_tau must be a finite value > 0, got " +
        std::to_string(tau));
  }
  if (!(std::isfinite(shrink) && shrink >= 0.0f)) {
    throw std::invalid_argument(
        "opponent_mmd_shrink must be a finite value >= 0, got " +
        std::to_string(shrink));
  }
}

inline float parse_opponent_mmd_float(const std::string& token,
                                      const char* field_name,
                                      const std::string& full_spec) {
  if (token.empty()) {
    throw std::invalid_argument(
        std::string("opponent_selection: empty ") + field_name +
        " in '" + full_spec + "'");
  }
  for (unsigned char ch : token) {
    if (std::isspace(ch)) {
      throw std::invalid_argument(
          std::string("opponent_selection: invalid ") + field_name +
          " '" + token + "' in '" + full_spec + "'");
    }
  }
  size_t pos = 0;
  float val = 0.0f;
  try {
    val = std::stof(token, &pos);
  } catch (const std::exception&) {
    throw std::invalid_argument(
        std::string("opponent_selection: invalid ") + field_name +
        " '" + token + "' in '" + full_spec + "'");
  }
  if (pos != token.size() || !std::isfinite(val)) {
    throw std::invalid_argument(
        std::string("opponent_selection: invalid ") + field_name +
        " '" + token + "' in '" + full_spec + "'");
  }
  return val;
}

// Parse the user-facing string into OpponentSelection (plus optional
// "mmd:<tau>" / "mmd:<tau>:<shrink>" overrides). Unknown or malformed values
// raise — never silently fall back to puct (no_silent_degradation).
inline search::OpponentSelection parse_opponent_selection_spec(
    const std::string& s,
    float* out_tau = nullptr,
    float* out_shrink = nullptr) {
  if (s == "puct") return search::OpponentSelection::kPuct;
  if (s == "prior" || s == "frozen_prior") {
    return search::OpponentSelection::kFrozenPrior;
  }
  if (s == "mmd") return search::OpponentSelection::kMmd;
  if (s.rfind("mmd:", 0) == 0) {
    const std::string rest = s.substr(4);
    const size_t colon = rest.find(':');
    if (colon == std::string::npos) {
      const float tau = parse_opponent_mmd_float(rest, "tau", s);
      if (!(tau > 0.0f)) {
        throw std::invalid_argument(
            "opponent_selection: mmd tau must be > 0 in '" + s + "'");
      }
      if (out_tau) *out_tau = tau;
      return search::OpponentSelection::kMmd;
    }
    const std::string tau_str = rest.substr(0, colon);
    const std::string shrink_str = rest.substr(colon + 1);
    if (shrink_str.find(':') != std::string::npos) {
      throw std::invalid_argument(
          "opponent_selection: too many ':' segments in '" + s + "'");
    }
    const float tau = parse_opponent_mmd_float(tau_str, "tau", s);
    const float shrink = parse_opponent_mmd_float(shrink_str, "shrink", s);
    if (!(tau > 0.0f)) {
      throw std::invalid_argument(
          "opponent_selection: mmd tau must be > 0 in '" + s + "'");
    }
    if (!(shrink >= 0.0f)) {
      throw std::invalid_argument(
          "opponent_selection: mmd shrink must be >= 0 in '" + s + "'");
    }
    if (out_tau) *out_tau = tau;
    if (out_shrink) *out_shrink = shrink;
    return search::OpponentSelection::kMmd;
  }
  throw std::invalid_argument(
      "opponent_selection: unknown value '" + s +
      "' (expected 'puct', 'prior', 'mmd', 'mmd:<tau>', or 'mmd:<tau>:<shrink>')");
}

inline search::OpponentSelection parse_opponent_selection(
    const std::string& s) {
  return parse_opponent_selection_spec(s, nullptr, nullptr);
}

inline const char* opponent_selection_name(search::OpponentSelection sel) {
  switch (sel) {
    case search::OpponentSelection::kPuct:
      return "puct";
    case search::OpponentSelection::kFrozenPrior:
      return "prior";
    case search::OpponentSelection::kMmd:
      return "mmd";
  }
  return "puct";
}

// seat_configs flag that must be a real bool. cast<bool>() would also accept
// 0 / 1 / None and so hide a mistyped config value.
inline bool require_bool(const py::handle& value, const char* key) {
  if (!py::isinstance<py::bool_>(value)) {
    throw std::invalid_argument(
        std::string("seat_configs: '") + key + "' must be a bool");
  }
  return value.cast<bool>();
}

// Tracker adapter helpers: convert the old (state_before, action, state_after)
// trio into the tracker's new event-only input. Games with a registered
// public_event_extractor produce the event stream; games without one pass
// empty vectors (tracker becomes effectively a no-op for those games, which
// matches their pre-migration behavior since they had no hidden info).
inline void tracker_init(IBeliefTracker& bt, const GameBundle& /*bundle*/,
                         IGameState& state, int perspective,
                         const AnyMap& payload = {}) {
  // Two-step init: walker `apply_public_snapshot` (the broadcast
  // public snapshot path) is the responsibility of the caller; here
  // we just hand the
  // perspective-private bootstrap payload to the tracker. The tracker
  // writes any private slots into `state` and seeds its own memory by
  // reading public facts from `state`.
  bt.init(state, perspective, payload);
}

inline void tracker_observe(IBeliefTracker& bt, const GameBundle& bundle,
                            const IGameState& before, ActionId action,
                            const IGameState& after, int perspective) {
  PublicEventTrace trace;
  if (bundle.public_event_extractor) {
    trace = bundle.public_event_extractor(before, action, after, perspective);
  }
  const int actor = before.current_player();
  bt.observe_public_event(actor, bundle.rules->public_action(before, action), trace.events);
}

// One belief tracker per seat for single-truth-state game loops (eval vs
// heuristic). Each is initialized once from its own seat's masked view and
// fed every public event from its own perspective, so no seat's search can
// see another seat's private cards.
class SeatTrackers {
 public:
  SeatTrackers(const GameBundle& bundle, const IGameState& state) {
    if (!bundle.belief_tracker) return;
    for (int p = 0; p < state.num_players(); ++p) {
      auto t = bundle.belief_tracker->clone();
      auto view = make_masked_state(state, state.schema_ref(), p);
      t->init(*view, p, AnyMap{});
      per_seat_.push_back(std::move(t));
    }
  }
  bool active() const { return !per_seat_.empty(); }
  IBeliefTracker* get(int seat) const {
    if (!active()) return nullptr;
    if (seat < 0 || seat >= static_cast<int>(per_seat_.size())) {
      throw std::out_of_range("SeatTrackers::get: seat out of range");
    }
    return per_seat_[static_cast<size_t>(seat)].get();
  }
  void observe(const GameBundle& bundle, const IGameState& before,
               ActionId action, const IGameState& after) {
    for (size_t p = 0; p < per_seat_.size(); ++p) {
      tracker_observe(*per_seat_[p], bundle, before, action, after, static_cast<int>(p));
    }
  }

 private:
  std::vector<std::unique_ptr<IBeliefTracker>> per_seat_;
};

inline std::any py_to_any(const py::handle& obj);

inline AnyMap py_dict_to_any_map(const py::dict& d) {
  AnyMap m;
  for (const auto& [k, v] : d) {
    const std::string key = py::cast<std::string>(k);
    m[key] = py_to_any(v);
  }
  return m;
}

inline std::any py_to_any(const py::handle& obj) {
  if (py::isinstance<py::bool_>(obj)) return py::cast<bool>(obj);
  if (py::isinstance<py::int_>(obj))  return py::cast<int>(obj);
  if (py::isinstance<py::float_>(obj)) return py::cast<double>(obj);
  if (py::isinstance<py::str>(obj))   return py::cast<std::string>(obj);
  if (py::isinstance<py::dict>(obj)) {
    return py_dict_to_any_map(py::reinterpret_borrow<py::dict>(obj));
  }
  if (py::isinstance<py::list>(obj) || py::isinstance<py::tuple>(obj)) {
    // Inspect first element to decide vector<int> vs vector<any>.
    py::sequence seq = py::reinterpret_borrow<py::sequence>(obj);
    bool all_int = !seq.empty() ? py::isinstance<py::int_>(seq[0]) : false;
    if (all_int) {
      for (const auto& item : seq) {
        if (!py::isinstance<py::int_>(item) || py::isinstance<py::bool_>(item)) {
          all_int = false;
          break;
        }
      }
    }
    if (all_int) {
      std::vector<int> out;
      out.reserve(seq.size());
      for (const auto& item : seq) out.push_back(py::cast<int>(item));
      return out;
    }
    std::vector<std::any> out;
    out.reserve(seq.size());
    for (const auto& item : seq) out.push_back(py_to_any(item));
    return out;
  }
  throw std::runtime_error("py_to_any: unsupported Python type");
}

inline py::object any_to_py(const std::any& val) {
  if (val.type() == typeid(int))
    return py::cast(std::any_cast<int>(val));
  if (val.type() == typeid(float))
    return py::cast(std::any_cast<float>(val));
  if (val.type() == typeid(double))
    return py::cast(std::any_cast<double>(val));
  if (val.type() == typeid(bool))
    return py::cast(std::any_cast<bool>(val));
  if (val.type() == typeid(std::string))
    return py::cast(std::any_cast<std::string>(val));
  if (val.type() == typeid(std::vector<int>))
    return py::cast(std::any_cast<std::vector<int>>(val));
  if (val.type() == typeid(std::vector<std::vector<int>>)) {
    py::list lst;
    for (const auto& inner :
         std::any_cast<std::vector<std::vector<int>>>(val)) {
      lst.append(py::cast(inner));
    }
    return lst;
  }
  if (val.type() == typeid(std::vector<std::any>)) {
    py::list lst;
    for (const auto& item : std::any_cast<std::vector<std::any>>(val))
      lst.append(any_to_py(item));
    return lst;
  }
  if (val.type() == typeid(std::vector<AnyMap>)) {
    py::list lst;
    for (const auto& item : std::any_cast<std::vector<AnyMap>>(val)) {
      py::dict d;
      for (const auto& [k, v] : item) d[py::cast(k)] = any_to_py(v);
      lst.append(d);
    }
    return lst;
  }
  if (val.type() == typeid(AnyMap)) {
    py::dict d;
    for (const auto& [k, v] : std::any_cast<AnyMap>(val))
      d[py::cast(k)] = any_to_py(v);
    return d;
  }
  throw std::runtime_error(
      std::string("any_to_py: unsupported type: ") + val.type().name());
}

template <typename T>
py::array_t<T> to_ndarray(const std::vector<T>& v) {
  return py::array_t<T>(static_cast<py::ssize_t>(v.size()), v.data());
}

inline std::uint16_t float32_to_float16_bits(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t exp = (bits >> 23) & 0xFFu;
  const std::uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 0xFFu) {
    if (mant == 0) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
  }

  int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  if (e <= 0) {
    if (e < -10) return sign;
    const std::uint32_t full_mant = mant | 0x800000u;
    const int shift = 14 - e;
    const std::uint32_t half_bit = 1u << (shift - 1);
    const std::uint32_t rem_mask = half_bit - 1u;
    std::uint32_t sub = full_mant >> shift;
    if (((full_mant & half_bit) != 0) &&
        (((full_mant & rem_mask) != 0) || ((sub & 1u) != 0))) {
      ++sub;
    }
    return static_cast<std::uint16_t>(sign | sub);
  }

  std::uint32_t m16 = mant >> 13;
  if (((mant & 0x1000u) != 0) && (((mant & 0x0FFFu) != 0) || ((m16 & 1u) != 0))) {
    ++m16;
    if (m16 == 0x0400u) {
      m16 = 0;
      ++e;
      if (e >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e) << 10) | m16);
}

inline py::array to_fp16_ndarray_from_f32(const std::vector<float>& v) {
  py::array arr(py::dtype("e"),
                py::array::ShapeContainer({static_cast<py::ssize_t>(v.size())}));
  auto* dst = static_cast<std::uint16_t*>(arr.mutable_data());
  for (std::size_t i = 0; i < v.size(); ++i) {
    dst[i] = float32_to_float16_bits(v[i]);
  }
  return arr;
}

// `compact`: features as a float32 (or float16 when `compact_fp16`) ndarray
// and legal_mask as a uint8
// ndarray instead of Python lists (~8x less memory, no per-element
// PyFloat allocation), for the training pipeline's compact replay. Fast
// (playout-cap) samples carry no features / legal_mask in compact mode:
// they never enter the replay buffer, and with long games they dominate
// the per-step payload.
inline py::dict sample_to_py(const runtime::SelfplaySample& s, bool compact = false,
                             bool compact_fp16 = false) {
  py::dict d;
  d["ply"] = s.ply;
  d["player"] = s.player;
  d["action_id"] = s.action_id;
  d["z"] = s.z;
  if (compact) {
    if (s.policy_sampled) {
      d["z_values"] = to_ndarray(s.z_values);
      d["policy_action_ids"] = to_ndarray(s.policy_action_ids);
      d["policy_action_visits"] = to_ndarray(s.policy_action_visits);
      d["policy_action_q_values"] = to_ndarray(s.policy_action_q_values);
    } else {
      d["z_values"] = s.z_values;
      d["policy_action_ids"] = s.policy_action_ids;
      d["policy_action_visits"] = s.policy_action_visits;
      d["policy_action_q_values"] = to_ndarray(s.policy_action_q_values);
    }
    if (s.full_search) {
      if (compact_fp16) {
        d["features"] = to_fp16_ndarray_from_f32(s.features);
      } else {
        d["features"] = to_ndarray(s.features);
      }
      py::array_t<std::uint8_t> mask(static_cast<py::ssize_t>(s.legal_mask.size()));
      auto* m = mask.mutable_data();
      for (std::size_t i = 0; i < s.legal_mask.size(); ++i) m[i] = s.legal_mask[i] != 0.0f ? 1 : 0;
      d["legal_mask"] = mask;
    }
  } else {
    d["z_values"] = s.z_values;
    d["policy_action_ids"] = s.policy_action_ids;
    d["policy_action_visits"] = s.policy_action_visits;
    d["policy_action_q_values"] = s.policy_action_q_values;
    d["features"] = s.features;
    d["legal_mask"] = s.legal_mask;
  }
  d["tail_solved"] = s.tail_solved;
  d["full_search"] = s.full_search;
  d["simulations"] = s.simulations;
  d["heuristic_simulations"] = s.heuristic_simulations;
  d["opening_exploration"] = s.opening_exploration;
  d["midgame_start"] = s.midgame_start;
  // Search-diversity read-out (SelfplaySample::has_policy_stats); the four
  // values are 0 when has_policy_stats is false.
  d["has_policy_stats"] = s.has_policy_stats;
  d["prior_entropy"] = s.prior_entropy;
  d["prior_top1"] = s.prior_top1;
  d["visit_entropy"] = s.visit_entropy;
  d["policy_kl"] = s.policy_kl;
  d["policy_sampled"] = s.policy_sampled;
  d["behavior_logp"] = s.behavior_logp;
  d["behavior_value"] = s.behavior_value;
  return d;
}

// `compact`: every field as an ndarray (features float32, the counts int32,
// hand_counts shaped [N-1, K]) — the belief buffer holds replay_buffer_size
// of these, and as Python lists each one costs ~8x more.
inline py::dict belief_sample_to_py(const runtime::BeliefSample& s, bool compact = false) {
  py::dict d;
  d["ply"] = s.ply;
  d["observer"] = s.observer;
  if (compact) {
    const std::size_t rows = s.hand_counts.size();
    const std::size_t k = rows ? s.hand_counts[0].size() : 0;
    py::array_t<int> hand({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(k)});
    auto* h = hand.mutable_data();
    for (std::size_t r = 0; r < rows; ++r) {
      if (s.hand_counts[r].size() != k) {
        throw std::runtime_error("belief_sample_to_py: ragged hand_counts rows");
      }
      std::copy(s.hand_counts[r].begin(), s.hand_counts[r].end(), h + r * k);
    }
    d["features"] = to_ndarray(s.features);
    d["hand_counts"] = hand;
    d["remaining"] = to_ndarray(s.remaining);
    d["alive_per_opp"] = to_ndarray(s.alive_per_opp);
    return d;
  }
  d["features"] = s.features;
  py::list hand_counts;
  for (const auto& row : s.hand_counts) hand_counts.append(py::cast(row));
  d["hand_counts"] = hand_counts;
  d["remaining"] = s.remaining;
  d["alive_per_opp"] = s.alive_per_opp;
  return d;
}

inline py::dict result_to_py(const runtime::SelfplayEpisodeResult& result,
                      const GameBundle& bundle, bool compact_samples = false,
                      bool compact_fp16 = false) {
  py::list samples;
  for (const auto& s : result.samples)
    samples.append(sample_to_py(s, compact_samples, compact_fp16));

  py::dict out;
  if (bundle.final_score_extractor && result.final_state) {
    out["final_scores"] = bundle.final_score_extractor(*result.final_state);
  }
  if (bundle.final_score_breakdown_extractor && result.final_state) {
    out["final_score_breakdown"] = bundle.final_score_breakdown_extractor(*result.final_state);
  }
  out["winner"] = result.winner;
  out["draw"] = result.draw;
  // Per-seat terminal z, length num_players. Pipeline converts to
  // (z+1)/N shares for the unified per-seat tally (`pX=` log + eval
  // wins). Empty only when num_players==0 (degenerate).
  out["terminal_z_values"] = result.terminal_z_values;
  out["total_plies"] = result.total_plies;
  out["opening_exploration_plies"] = result.opening_exploration_plies;
  out["midgame_start_plies"] = result.midgame_start_plies;
  out["samples"] = samples;
  py::list belief_samples;
  for (const auto& bs : result.belief_samples)
    belief_samples.append(belief_sample_to_py(bs, compact_samples));
  out["belief_samples"] = belief_samples;
  out["belief_label_class_count"] = result.belief_label_class_count;
  out["tail_solve_attempts"] = result.tail_solve_attempts;
  out["tail_solve_completed"] = result.tail_solve_completed;
  out["tail_solve_successes"] = result.tail_solve_successes;
  out["tail_solve_total_ms"] = result.tail_solve_total_ms;

  if (!result.custom_stats.empty()) {
    py::dict stats;
    for (const auto& [k, v] : result.custom_stats) stats[py::cast(k)] = v;
    out["custom_stats"] = stats;
  }

  if (result.trace_enabled) {
    out["trace_perspective"] = result.trace_perspective;
    // initial_observation: game-defined AnyMap
    py::dict init_obs;
    for (const auto& [k, v] : result.initial_observation) init_obs[py::cast(k)] = any_to_py(v);
    out["initial_observation"] = init_obs;
    // initial_belief_snapshot: tracker's serialize() output
    py::dict init_bs;
    for (const auto& [k, v] : result.initial_belief_snapshot) init_bs[py::cast(k)] = any_to_py(v);
    out["initial_belief_snapshot"] = init_bs;
    // observation_trace: list of per-ply records
    py::list trace_list;
    for (const auto& t : result.observation_trace) {
      py::dict entry;
      entry["ply"] = t.ply;
      entry["actor"] = t.actor;
      entry["action"] = static_cast<int>(t.action);
      py::list ev_list;
      for (const auto& [kind, payload] : t.events) {
        py::dict e;
        e["kind"] = kind;
        py::dict p;
        for (const auto& [pk, pv] : payload) p[py::cast(pk)] = any_to_py(pv);
        e["payload"] = p;
        ev_list.append(e);
      }
      entry["events"] = ev_list;
      // Truth-side public snapshot. Empty for games without
      // public_state_applier registered.
      py::dict snap;
      for (const auto& [k, v] : t.public_snapshot) snap[py::cast(k)] = any_to_py(v);
      entry["public_snapshot"] = snap;
      py::dict bs;
      for (const auto& [k, v] : t.belief_snapshot_after) bs[py::cast(k)] = any_to_py(v);
      entry["belief_snapshot_after"] = bs;
      trace_list.append(entry);
    }
    out["observation_trace"] = trace_list;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Shared helpers — deduplicate boilerplate across binding functions.
// ---------------------------------------------------------------------------

struct PerSeatBundles {
  std::vector<std::unique_ptr<GameBundle>> bundles;
  std::vector<IBeliefTracker*> trackers;
  std::vector<IGameState*> states;
};

struct PerSeatClones {
  std::vector<std::unique_ptr<IGameState>> owned_states;
  std::vector<std::unique_ptr<IBeliefTracker>> owned_trackers;
  std::vector<IBeliefTracker*> trackers;
  std::vector<IGameState*> states;
};

// Lightweight alternative to `create_per_seat_bundles`: clones state + belief
// tracker from an already-created episode bundle instead of calling
// `create_game` (which rebuilds encoders, heuristics, rules, etc.) N extra times.
inline PerSeatClones clone_per_seat_from_bundle(
    const GameBundle& src, int num_players) {
  PerSeatClones r;
  r.owned_states.reserve(static_cast<size_t>(num_players));
  r.owned_trackers.reserve(static_cast<size_t>(num_players));
  r.trackers.reserve(static_cast<size_t>(num_players));
  r.states.reserve(static_cast<size_t>(num_players));
  for (int p = 0; p < num_players; ++p) {
    auto st = src.state->clone_state();
    r.states.push_back(st.get());
    r.owned_states.push_back(std::move(st));
    if (src.belief_tracker) {
      auto tr = src.belief_tracker->clone();
      r.trackers.push_back(tr.get());
      r.owned_trackers.push_back(std::move(tr));
    } else {
      r.trackers.push_back(nullptr);
    }
  }
  return r;
}

inline PerSeatBundles create_per_seat_bundles(
    const std::string& game_id, std::uint64_t seed, int num_players) {
  PerSeatBundles r;
  r.bundles.reserve(static_cast<size_t>(num_players));
  r.trackers.reserve(static_cast<size_t>(num_players));
  r.states.reserve(static_cast<size_t>(num_players));
  for (int p = 0; p < num_players; ++p) {
    auto pb = std::make_unique<GameBundle>(
        GameRegistry::instance().create_game(game_id, seed));
    r.trackers.push_back(pb->belief_tracker.get());
    r.states.push_back(pb->state.get());
    r.bundles.push_back(std::move(pb));
  }
  return r;
}

inline runtime::SelfplayConfig build_selfplay_config(
    int simulations, int world_cap, float c_puct, double temperature,
    double dirichlet_alpha, double dirichlet_epsilon,
    int dirichlet_on_first_n_plies, int max_game_plies,
    bool tail_solve_enabled, int tail_solve_depth_limit,
    std::int64_t tail_solve_node_budget, float tail_solve_auxiliary_weight,
    double temperature_initial, double temperature_final,
    double temperature_halflife_plies,
    double heuristic_guidance_ratio, double heuristic_temperature,
    double training_filter_ratio,
    search::OpponentSelection opp_sel,
    bool safe_mode,
    int top_k,
    std::optional<float> fpu_reduction,
    bool uct2_arrival_visits,
    float opponent_mmd_tau = 0.20f,
    float opponent_mmd_shrink = 4.0f) {
  runtime::SelfplayConfig cfg{};
  cfg.simulations = simulations;
  cfg.world_cap = world_cap;
  cfg.c_puct = c_puct;
  cfg.fpu_reduction = fpu_reduction;
  cfg.uct2_arrival_visits = uct2_arrival_visits;
  cfg.temperature = temperature;
  cfg.dirichlet_alpha = dirichlet_alpha;
  cfg.dirichlet_epsilon = dirichlet_epsilon;
  cfg.dirichlet_on_first_n_plies = dirichlet_on_first_n_plies;
  cfg.max_game_plies = max_game_plies;
  cfg.tail_solve_enabled = tail_solve_enabled;
  cfg.tail_solve_config.depth_limit = tail_solve_depth_limit;
  cfg.tail_solve_config.node_budget = tail_solve_node_budget;
  cfg.tail_solve_config.auxiliary_weight = tail_solve_auxiliary_weight;
  cfg.heuristic_guidance_ratio = heuristic_guidance_ratio;
  cfg.heuristic_temperature = heuristic_temperature;
  cfg.training_filter_ratio = training_filter_ratio;
  cfg.opponent_selection = opp_sel;
  cfg.opponent_mmd_tau = opponent_mmd_tau;
  cfg.opponent_mmd_shrink = opponent_mmd_shrink;
  cfg.safe_mode = safe_mode;
  cfg.top_k = top_k;
  if (temperature_initial >= 0.0 || temperature_final >= 0.0) {
    cfg.temperature_schedule.enabled = true;
    if (temperature_initial >= 0.0) {
      cfg.temperature_schedule.has_initial = true;
      cfg.temperature_schedule.initial = temperature_initial;
    }
    if (temperature_final >= 0.0) {
      cfg.temperature_schedule.has_final = true;
      cfg.temperature_schedule.final_ = temperature_final;
    }
    cfg.temperature_schedule.halflife_plies = temperature_halflife_plies;
  }
  return cfg;
}

// Selfplay exploration options, passed by the three selfplay bindings as one
// `exploration` dict so a new knob does not grow three argument lists.
// Every key is optional (absent = off); unknown keys are rejected:
//   dirichlet_total_alpha                    float  SelfplayConfig::dirichlet_total_alpha
//   dirichlet_shaped                         bool   SelfplayConfig::dirichlet_shaped
//   root_policy_temperature_initial          float  }
//   root_policy_temperature_final            float  } SelfplayConfig::root_policy_temperature_*
//   root_policy_temperature_halflife_plies   float  }
//   opening_exploration                      dict with episode_ratio, min_plies,
//                                            max_plies, temperature, uniform_mix
//   midgame_start                            dict with episode_ratio, min_plies,
//                                            max_plies, temperature,
//                                            fork_min_choices, fork_max_choices
// Value ranges are checked by run_selfplay_episode. Must be parsed with the
// GIL held, i.e. before the binding releases it.
struct SelfplayExplorationArgs {
  double dirichlet_total_alpha = 0.0;
  bool dirichlet_shaped = false;
  double root_policy_temperature_initial = 1.0;
  double root_policy_temperature_final = 1.0;
  double root_policy_temperature_halflife_plies = 0.0;
  runtime::OpeningExploration opening{};
  runtime::MidgameStart midgame{};
};

inline SelfplayExplorationArgs parse_selfplay_exploration(const py::dict& d) {
  static const std::unordered_set<std::string> kKeys = {
      "dirichlet_total_alpha", "dirichlet_shaped",
      "root_policy_temperature_initial", "root_policy_temperature_final",
      "root_policy_temperature_halflife_plies",
      "opening_exploration", "midgame_start"};
  static const std::unordered_set<std::string> kOpeningKeys = {
      "episode_ratio", "min_plies", "max_plies", "temperature", "uniform_mix"};
  static const std::unordered_set<std::string> kMidgameKeys = {
      "episode_ratio", "min_plies", "max_plies", "temperature",
      "fork_min_choices", "fork_max_choices"};
  for (const auto& item : d) {
    const std::string key = py::str(item.first);
    if (!kKeys.count(key)) {
      throw std::invalid_argument("selfplay exploration: unknown key '" + key + "'");
    }
  }
  SelfplayExplorationArgs a;
  if (d.contains("dirichlet_total_alpha")) {
    a.dirichlet_total_alpha = d["dirichlet_total_alpha"].cast<double>();
  }
  if (d.contains("dirichlet_shaped")) {
    if (!py::isinstance<py::bool_>(d["dirichlet_shaped"])) {
      throw std::invalid_argument("selfplay exploration: dirichlet_shaped must be a bool");
    }
    a.dirichlet_shaped = d["dirichlet_shaped"].cast<bool>();
  }
  if (d.contains("root_policy_temperature_initial")) {
    a.root_policy_temperature_initial = d["root_policy_temperature_initial"].cast<double>();
  }
  if (d.contains("root_policy_temperature_final")) {
    a.root_policy_temperature_final = d["root_policy_temperature_final"].cast<double>();
  }
  if (d.contains("root_policy_temperature_halflife_plies")) {
    a.root_policy_temperature_halflife_plies =
        d["root_policy_temperature_halflife_plies"].cast<double>();
  }
  if (d.contains("opening_exploration")) {
    const py::dict o = d["opening_exploration"].cast<py::dict>();
    for (const auto& item : o) {
      const std::string key = py::str(item.first);
      if (!kOpeningKeys.count(key)) {
        throw std::invalid_argument(
            "selfplay exploration: unknown opening_exploration key '" + key + "'");
      }
    }
    for (const auto& key : kOpeningKeys) {
      if (!o.contains(key.c_str())) {
        throw std::invalid_argument(
            "selfplay exploration: opening_exploration is missing '" + key + "'");
      }
    }
    a.opening.episode_ratio = o["episode_ratio"].cast<double>();
    a.opening.min_plies = o["min_plies"].cast<int>();
    a.opening.max_plies = o["max_plies"].cast<int>();
    a.opening.temperature = o["temperature"].cast<double>();
    a.opening.uniform_mix = o["uniform_mix"].cast<double>();
  }
  if (d.contains("midgame_start")) {
    const py::dict m = d["midgame_start"].cast<py::dict>();
    for (const auto& item : m) {
      const std::string key = py::str(item.first);
      if (!kMidgameKeys.count(key)) {
        throw std::invalid_argument(
            "selfplay exploration: unknown midgame_start key '" + key + "'");
      }
    }
    for (const auto& key : kMidgameKeys) {
      if (!m.contains(key.c_str())) {
        throw std::invalid_argument(
            "selfplay exploration: midgame_start is missing '" + key + "'");
      }
    }
    a.midgame.episode_ratio = m["episode_ratio"].cast<double>();
    a.midgame.min_plies = m["min_plies"].cast<int>();
    a.midgame.max_plies = m["max_plies"].cast<int>();
    a.midgame.temperature = m["temperature"].cast<double>();
    a.midgame.fork_min_choices = m["fork_min_choices"].cast<int>();
    a.midgame.fork_max_choices = m["fork_max_choices"].cast<int>();
  }
  return a;
}

inline void apply_selfplay_exploration(runtime::SelfplayConfig& cfg,
                                const SelfplayExplorationArgs& a) {
  cfg.dirichlet_total_alpha = a.dirichlet_total_alpha;
  cfg.dirichlet_shaped = a.dirichlet_shaped;
  cfg.root_policy_temperature_initial = a.root_policy_temperature_initial;
  cfg.root_policy_temperature_final = a.root_policy_temperature_final;
  cfg.root_policy_temperature_halflife_plies = a.root_policy_temperature_halflife_plies;
  cfg.opening_exploration = a.opening;
  cfg.midgame_start = a.midgame;
}

// Unified opaque search algorithm arguments shared by selfplay's `search`
// dict, arena seat configs, eval_vs_heuristic, and GameSession.get_ai_action.
// Algorithm-specific parameters are packed opaquely into `spec.params` (and/or
// `spec.params_json`) and validated directly by the registered ISearchAlgorithm.
struct SearchAlgorithmArgs {
  search::SearchAlgorithmSpec spec{};
  double time_limit_ms = 0.0;
  bool policy_sampling = false;
  double policy_sampling_temperature = 1.0;
};

inline search::SearchParamValue pack_search_param_value(
    const std::string& key, const py::handle& val) {
  // Check bool BEFORE int because Python bool inherits from int.
  if (py::isinstance<py::bool_>(val)) {
    return val.cast<bool>();
  }
  if (py::isinstance<py::int_>(val)) {
    return val.cast<int>();
  }
  if (py::isinstance<py::float_>(val)) {
    return val.cast<double>();
  }
  if (py::isinstance<py::str>(val)) {
    return val.cast<std::string>();
  }
  throw std::invalid_argument(
      "search parameter '" + key + "' must be bool, int, float, or str");
}

// Seat-level keys consumed by run_arena_match / run_concurrent_arena_batch
// that should not be forwarded into SearchAlgorithmSpec.params.
inline const std::unordered_set<std::string>& arena_seat_reserved_keys() {
  static const std::unordered_set<std::string> k = {
      "model_path", "simulations", "world_cap", "c_puct", "fpu_reduction",
      "uct2_arrival_visits", "temperature", "opponent_selection",
      "opponent_mmd_tau", "opponent_mmd_shrink",
      "tail_solve_enabled", "tail_solve_depth_limit", "tail_solve_node_budget",
      "tail_solve_auxiliary_weight", "safe_mode", "top_k", "leaf_batch_size",
      "belief_model_path", "encoder_variant", "variant",
  };
  return k;
}

// Parses `algorithm`, `time_limit_ms`, `params_json`, optional nested `params`
// dict, and any flat algorithm-specific keys (excluding `ignore_keys`) into an
// opaque SearchAlgorithmSpec, then validates immediately against the registered
// ISearchAlgorithm.
inline SearchAlgorithmArgs parse_search_algorithm_args(
    const py::dict& d,
    const std::unordered_set<std::string>& ignore_keys = {}) {
  SearchAlgorithmArgs a;
  for (const auto& item : d) {
    const std::string key = py::str(item.first);
    if (ignore_keys.count(key)) continue;
    if (key == "value_target_td_lambda") {
      throw std::invalid_argument(
          "value_target_td_lambda has been removed: episodic board games in "
          "DinoBoard must always train on pure terminal outcomes z (TD(lambda) "
          "causes bootstrap value collapse).");
    }
    if (key == "algorithm") {
      a.spec.algorithm = item.second.cast<std::string>();
    } else if (key == "time_limit_ms") {
      a.time_limit_ms = item.second.cast<double>();
    } else if (key == "params_json") {
      a.spec.params_json = item.second.cast<std::string>();
    } else if (key == "params") {
      if (!py::isinstance<py::dict>(item.second)) {
        throw std::invalid_argument("search 'params' must be a dict");
      }
      for (const auto& pi : item.second.cast<py::dict>()) {
        const std::string pkey = py::str(pi.first);
        a.spec.params[pkey] = pack_search_param_value(pkey, pi.second);
      }
    } else {
      a.spec.params[key] = pack_search_param_value(key, item.second);
    }
  }
  const auto& algo = search::get_search_algorithm(a.spec.algorithm);
  algo.validate(search::NetMctsConfig{}, a.spec);
  return a;
}

// Selfplay `search` dict: any registered training-capable ISearchAlgorithm
// plus `policy_sampling` / `policy_sampling_temperature` for PPO.
inline SearchAlgorithmArgs parse_selfplay_search(const py::dict& d) {
  if (d.contains("time_limit_ms")) {
    throw std::invalid_argument(
        "selfplay search: unknown key 'time_limit_ms' (wall-clock limits are test-time only)");
  }
  static const std::unordered_set<std::string> kSelfplayOnlyKeys = {
      "policy_sampling", "policy_sampling_temperature",
  };
  SearchAlgorithmArgs a = parse_search_algorithm_args(d, kSelfplayOnlyKeys);
  if (d.contains("policy_sampling")) {
    a.policy_sampling = require_bool(d["policy_sampling"], "policy_sampling");
  }
  if (d.contains("policy_sampling_temperature")) {
    a.policy_sampling_temperature = d["policy_sampling_temperature"].cast<double>();
  }
  if (!a.policy_sampling) {
    const auto& algo = search::get_search_algorithm(a.spec.algorithm);
    if (!algo.supports_selfplay()) {
      throw std::invalid_argument(
          "selfplay search: algorithm='" + a.spec.algorithm +
          "' is test-time only and does not support selfplay");
    }
  }
  return a;
}

inline void apply_selfplay_search(runtime::SelfplayConfig& cfg, const SearchAlgorithmArgs& a) {
  cfg.search_spec = a.spec;
  cfg.policy_sampling = a.policy_sampling;
  cfg.policy_sampling_temperature = a.policy_sampling_temperature;
}

struct BeliefEvalResult {
  std::unique_ptr<infer::OnnxBeliefEvaluator> evaluator;
  const IBeliefEvaluator* ptr = nullptr;
};

inline BeliefEvalResult create_belief_evaluator(
    const GameBundle& bundle, const std::string& caller_name) {
  BeliefEvalResult r;
  if (bundle.belief_feature_extractor && !bundle.belief_model_path.empty()) {
    r.evaluator = std::make_unique<infer::OnnxBeliefEvaluator>(
        bundle.belief_model_path);
    if (!r.evaluator->is_ready()) {
      throw std::runtime_error(
          caller_name + ": failed to load belief model '" +
          bundle.belief_model_path + "': " + r.evaluator->last_error());
    }
    r.ptr = r.evaluator.get();
  }
  return r;
}


void register_selfplay_bindings(py::module_& m);
void register_arena_eval_bindings(py::module_& m);
void register_session_bindings(py::module_& m);

}  // namespace dinoboard_py
