#include "py_common.h"
#include "../games/carcassonne/carcassonne_endgame_solver.h"

namespace dinoboard_py {
namespace {

// One batched evaluator per (game, model, providers) for every GameSession
// created with execution providers: built on first use and kept for the life
// of the process, so a session per request loads no model and a GPU session
// is initialized once. The evaluator borrows the encoder of the bundle kept
// beside it. Never destroyed: tearing down CUDA sessions during static
// destruction races the driver's own shutdown.
constexpr int kMaxSessionLeafBatch = 2048;

float read_terminal_margin_weight() {
  const char* raw = std::getenv("DINO_TERMINAL_MARGIN_WEIGHT");
  if (!raw || raw[0] == '\0') return 0.0f;
  char* end = nullptr;
  const float w = std::strtof(raw, &end);
  if (end == raw || !std::isfinite(w) || w <= 0.0f) return 0.0f;
  return std::min(w, 0.10f);
}

class TerminalMarginTiebreakValueModel final : public IStateValueModel {
 public:
  TerminalMarginTiebreakValueModel(const IStateValueModel* inner,
                                   FinalScoreExtractor score_extractor,
                                   float weight)
      : inner_(inner),
        score_extractor_(std::move(score_extractor)),
        weight_(weight) {}

  // Keep raw +-1.0f for tail_solver (`v >= 1.0f` proven-win threshold).
  float terminal_value_for_player(const IGameState& state,
                                  int player) const override {
    return inner_->terminal_value_for_player(state, player);
  }

  std::vector<float> terminal_values(const IGameState& state) const override {
    std::vector<float> v = inner_->terminal_values(state);
    const std::size_t n = v.size();
    if (weight_ <= 0.0f || !score_extractor_ || n < 2 || !state.is_terminal()) {
      return v;
    }
    const std::vector<float> scores = score_extractor_(state);
    if (scores.size() != n) return v;

    double mean_s = 0.0;
    double max_abs_s = 0.0;
    for (float s : scores) {
      if (!std::isfinite(s)) return v;
      mean_s += static_cast<double>(s);
      max_abs_s = std::max(max_abs_s, std::abs(static_cast<double>(s)));
    }
    mean_s /= static_cast<double>(n);

    const double scale = std::max(15.0, 0.25 * max_abs_s);
    const double pair_factor =
        static_cast<double>(n) / static_cast<double>(n - 1);

    std::vector<double> bonus(n, 0.0);
    double mean_bonus = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      const double diff =
          (static_cast<double>(scores[p]) - mean_s) * pair_factor;
      bonus[p] = std::tanh(diff / scale);
      mean_bonus += bonus[p];
    }
    mean_bonus /= static_cast<double>(n);

    const double w = static_cast<double>(weight_);
    for (std::size_t p = 0; p < n; ++p) {
      const double centered = bonus[p] - mean_bonus;
      const double blended =
          (1.0 - w) * static_cast<double>(v[p]) + w * centered;
      v[p] = static_cast<float>(std::clamp(blended, -1.0, 1.0));
    }
    return v;
  }

 private:
  const IStateValueModel* inner_;
  FinalScoreExtractor score_extractor_;
  float weight_ = 0.0f;
};

struct SharedSessionEvaluator {
  std::unique_ptr<GameBundle> bundle;
  std::unique_ptr<infer::BatchedPolicyValueEvaluator> evaluator;
};

const search::IPolicyValueEvaluator* shared_session_evaluator(
    const std::string& game_id, const std::string& model_path,
    const std::vector<std::string>& providers) {
  static std::mutex mu;
  static auto* cache =
      new std::unordered_map<std::string, std::unique_ptr<SharedSessionEvaluator>>();
  std::string key = game_id + "\n" + model_path;
  for (const auto& provider : providers) key += "\n" + provider;
  std::lock_guard<std::mutex> lock(mu);
  if (auto it = cache->find(key); it != cache->end()) return it->second->evaluator.get();
  auto entry = std::make_unique<SharedSessionEvaluator>();
  entry->bundle = std::make_unique<GameBundle>(
      GameRegistry::instance().create_game(game_id, 0));
  if (!entry->bundle->encoder) {
    throw std::runtime_error("GameSession: game '" + game_id + "' has no feature encoder");
  }
  infer::BatchedEvaluatorConfig cfg{};
  cfg.providers = providers;
  cfg.batch_size = kMaxSessionLeafBatch;
  cfg.batch_timeout_us = 10;
  cfg.max_queue_size = 4 * kMaxSessionLeafBatch;
  if (const char* env = std::getenv("DINO_SESSION_INTRA_THREADS")) {
    const int n = std::atoi(env);
    if (n >= 1 && n <= 64) cfg.intra_op_num_threads = n;
  }
  if (const char* env = std::getenv("DINO_SESSION_INFERENCE_THREADS")) {
    const int n = std::atoi(env);
    if (n >= 1 && n <= 16) cfg.num_inference_threads = n;
  }
  entry->evaluator = std::make_unique<infer::BatchedPolicyValueEvaluator>(
      model_path, entry->bundle->encoder.get(), cfg);
  if (!entry->evaluator->is_ready()) {
    throw std::runtime_error("GameSession: failed to load model with providers: " +
                             entry->evaluator->last_error());
  }
  const auto* evaluator = entry->evaluator.get();
  cache->emplace(std::move(key), std::move(entry));
  return evaluator;
}

class GameSessionWrapper {
 public:
  GameSessionWrapper(const std::string& game_id, std::uint64_t seed,
                     const std::string& model_path, bool use_filter,
                     const std::string& belief_model_path = "",
                     const std::vector<std::string>& providers = {})
      : game_id_(game_id), seed_(seed), model_path_(model_path) {
    py::gil_scoped_release release;
    bundle_ = std::make_unique<GameBundle>(
        GameRegistry::instance().create_game(game_id, seed));
    const float margin_w = read_terminal_margin_weight();
    if (margin_w > 0.0f && bundle_->value_model &&
        bundle_->final_score_extractor &&
        game_id.rfind("6nimmit", 0) != 0) {
      margin_value_model_ = std::make_unique<TerminalMarginTiebreakValueModel>(
          bundle_->value_model.get(), bundle_->final_score_extractor, margin_w);
    }
    if (!belief_model_path.empty()) {
      bundle_->belief_model_path = belief_model_path;
    }
    if (!model_path.empty() && !providers.empty()) {
      shared_evaluator_ = shared_session_evaluator(game_id, model_path, providers);
    } else if (!model_path.empty()) {
      evaluator_ = std::make_unique<infer::OnnxPolicyValueEvaluator>(
          model_path, bundle_->encoder.get());
      if (!evaluator_->is_ready()) {
        throw std::runtime_error("GameSession: failed to load model: " + evaluator_->last_error());
      }
    }
    if (bundle_->belief_feature_extractor &&
        !bundle_->belief_model_path.empty()) {
      belief_evaluator_ = std::make_unique<infer::OnnxBeliefEvaluator>(
          bundle_->belief_model_path);
      if (!belief_evaluator_->is_ready()) {
        throw std::runtime_error(
            "GameSession: failed to load belief model '" +
            bundle_->belief_model_path + "': " +
            belief_evaluator_->last_error());
      }
    }
    if (use_filter && bundle_->training_action_filter) {
      filtered_rules_ = std::make_unique<runtime::FilteredRulesWrapper>(
          *bundle_->rules, bundle_->training_action_filter);
    }
    bt_ = bundle_->belief_tracker.get();
    // Per-perspective AI views: MCTS searches on these, never on the truth
    // state (bundle_->state). Skipped when external_obs_mode_ is set
    // (AI API path) — in that mode bundle_->state IS the AI view.
    init_ai_views_();
  }

  void init_ai_views_() {
    if (external_obs_mode_) return;
    const int n = bundle_->state->num_players();
    ai_views_.resize(static_cast<size_t>(n));
    ai_trackers_.resize(static_cast<size_t>(n));
    ai_encoders_.resize(static_cast<size_t>(n));
    ai_evaluators_.resize(static_cast<size_t>(n));
    for (int p = 0; p < n; ++p) {
      auto extra = GameRegistry::instance().create_game(game_id_, seed_);
      ai_trackers_[p] = std::move(extra.belief_tracker);
      ai_encoders_[p] = std::move(extra.encoder);

      // Bootstrap each AI view from the truth state via the walker:
      // viz=1 slots flow through; viz=0 slots are placeholder. This is
      // the cleanest "nature action 0" snapshot — game-agnostic.
      ai_views_[p] = make_masked_state(*bundle_->state,
                                       bundle_->state->schema_ref(), p);
      if (ai_trackers_[p]) {
        tracker_init(*ai_trackers_[p], *bundle_, *ai_views_[p], p);
      }
      if (!model_path_.empty() && ai_encoders_[p] && !shared_evaluator_) {
        ai_evaluators_[p] = std::make_unique<infer::OnnxPolicyValueEvaluator>(
            model_path_, ai_encoders_[p].get());
        if (!ai_evaluators_[p]->is_ready()) {
          throw std::runtime_error(
              "GameSession: failed to load model (ai_view[" + std::to_string(p) +
              "]): " + ai_evaluators_[p]->last_error());
        }
      }
    }
  }

  // Advance ai_view for a single perspective. Hidden-info games: snapshot
  // overwrites the public part and the tracker observes the events. Fully-
  // public games (no extractor registered) just run do_action_fast on the
  // seat — there is no snapshot to apply. The session's viz=0 slots are
  // intentionally NOT freshened: nothing on the decision side reads them
  // (MCTS sims sample at sim entry, hash uses kHiddenHashSentinel for viz=0,
  // encoder reads masked-state placeholders).
  void advance_ai_view_(int perspective, const IGameState& truth_before,
                        ActionId action) {
    if (perspective < 0 || perspective >= static_cast<int>(ai_views_.size())) return;
    if (!ai_views_[perspective]) return;
    const int actor = truth_before.current_player();
    const ActionId observed = bundle_->rules->public_action(truth_before, action);
    if (!bundle_->public_event_extractor) {
      const std::uint64_t view_step_seed = board_ai::rng::derive_subseed(
          seed_, "session.view_step",
          static_cast<std::uint64_t>(ply_count_) * 17ULL +
              static_cast<std::uint64_t>(perspective));
      std::mt19937_64 view_step_rng(view_step_seed);
      bundle_->rules->do_action_fast(*ai_views_[perspective], action, view_step_rng);
      if (ai_trackers_[perspective]) {
        ai_trackers_[perspective]->observe_public_event(actor, observed, {});
      }
      return;
    }
    if (!ai_trackers_[perspective] || bundle_->events_only_extractor) {
      if (ai_trackers_[perspective]) {
        if (viz::is_no_events_extractor(bundle_->events_only_extractor)) {
          ai_trackers_[perspective]->observe_public_event(actor, observed, {});
        } else {
          std::vector<PublicEvent> events = bundle_->events_only_extractor(
              truth_before, action, *bundle_->state, perspective);
          ai_trackers_[perspective]->observe_public_event(
              actor, observed, events);
        }
      }
      if (bundle_->public_state_applier) {
        viz::sync_seat_from_truth(
            *ai_views_[perspective], *bundle_->state,
            bundle_->state->schema_ref(), perspective);
      } else {
        ai_views_[perspective]->begin_step_for_session_observe();
      }
      return;
    }
    PublicEventTrace trace = bundle_->public_event_extractor(
        truth_before, action, *bundle_->state, perspective);
    ai_views_[perspective]->begin_step_for_session_observe();
    if (bundle_->public_state_applier && !trace.public_snapshot.empty()) {
      bundle_->public_state_applier(
          *ai_views_[perspective], trace.public_snapshot, perspective);
    }
    if (ai_trackers_[perspective]) {
      ai_trackers_[perspective]->observe_public_event(
          actor, observed, trace.events);
    }
  }

  bool is_terminal() const { return bundle_->state->is_terminal(); }
  bool is_turn_start() const { return bundle_->state->is_turn_start(); }
  int current_player() const { return bundle_->state->current_player(); }
  int winner() const { return bundle_->state->winner(); }
  std::vector<int> winners() const { return bundle_->state->winners(); }
  std::vector<int> losers() const { return bundle_->state->losers(); }
  int num_players() const { return bundle_->state->num_players(); }
  std::string game_id() const { return game_id_; }

  // Expose perspective hash so tests can directly assert hash-scope
  // invariants (e.g. "internal RNG state must NOT affect public hash" —
  // the BUG-028 anti-pattern). Returns the truth state's hash; for
  // information-set hashing through ai_views_, callers can use
  // state_hash_for_perspective_ai_view.
  std::uint64_t state_hash_for_perspective(int player) const {
    return bundle_->state->state_hash_for_perspective(player);
  }

  // Expose step_count so tests can assert framework wrappers around
  // do_action_fast / do_action_deterministic / undo_action keep the
  // counter strictly monotonic across rules-path transitions.
  std::uint32_t step_count() const { return bundle_->state->step_count(); }

  py::dict get_state_dict() {
    if (!bundle_->state_serializer) {
      throw std::runtime_error("get_state_dict: game '" + game_id_ + "' has no state_serializer registered");
    }
    py::gil_scoped_release release;
    auto m = bundle_->state_serializer(*bundle_->state);
    py::gil_scoped_acquire acquire;
    py::dict out;
    for (const auto& [k, v] : m) out[py::cast(k)] = any_to_py(v);
    return out;
  }

  // Keeps a leaf only where the two probe serializations agree (see
  // engine/core/viewer_state.h); anything else becomes None. Containers
  // of different shape are dropped as a whole.
  static py::object keep_agreeing_leaves(py::handle a, py::handle b) {
    if (py::isinstance<py::dict>(a) && py::isinstance<py::dict>(b)) {
      py::dict da = py::reinterpret_borrow<py::dict>(a);
      py::dict db = py::reinterpret_borrow<py::dict>(b);
      py::dict out;
      for (auto item : da) {
        out[item.first] = db.contains(item.first)
            ? keep_agreeing_leaves(item.second, db[item.first])
            : py::object(py::none());
      }
      for (auto item : db) {
        if (!da.contains(item.first)) out[item.first] = py::none();
      }
      return out;
    }
    if (py::isinstance<py::list>(a) && py::isinstance<py::list>(b)) {
      py::list la = py::reinterpret_borrow<py::list>(a);
      py::list lb = py::reinterpret_borrow<py::list>(b);
      if (py::len(la) != py::len(lb)) return py::none();
      py::list out;
      for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(py::len(la)); ++i) {
        out.append(keep_agreeing_leaves(la[i], lb[i]));
      }
      return out;
    }
    if (a.get_type().is(b.get_type()) && a.equal(b)) {
      return py::reinterpret_borrow<py::object>(a);
    }
    return py::none();
  }

  // What seat `viewer` may be shown of the state: the game serializer's
  // output with every leaf that depends on a slot hidden from `viewer`
  // replaced by None. Built from two probe states that contain no hidden
  // truth value at all (engine/core/viewer_state.h), so it is a function of
  // the viewer-visible slots only. `get_state_dict()` stays the truth dump
  // for tests and tools; anything sent to a player must use this one.
  //
  // Top-level keys starting with '_' are test-only by convention and are
  // omitted. `current_player` / `is_terminal` / `winner` are public by the
  // IGameState contract and are taken from the real state (a serializer
  // evaluating them on a probe can be thrown off by the sentinels).
  py::dict get_public_state_dict(int viewer) {
    if (!bundle_->state_serializer) {
      throw std::runtime_error("get_public_state_dict: game '" + game_id_ + "' has no state_serializer registered");
    }
    AnyMap ma;
    AnyMap mb;
    {
      py::gil_scoped_release release;
      viz::ViewerProbes probes = viz::make_viewer_probes(*bundle_->state, viewer);
      ma = bundle_->state_serializer(*probes.a);
      mb = bundle_->state_serializer(*probes.b);
    }
    py::dict out;
    for (const auto& [k, v] : ma) {
      if (!k.empty() && k[0] == '_') continue;
      auto it = mb.find(k);
      if (it == mb.end()) {
        out[py::cast(k)] = py::none();
      } else {
        out[py::cast(k)] = keep_agreeing_leaves(any_to_py(v), any_to_py(it->second));
      }
    }
    for (const auto& [k, v] : mb) {
      if (!k.empty() && k[0] == '_') continue;
      if (ma.find(k) == ma.end()) out[py::cast(k)] = py::none();
    }
    if (out.contains("current_player")) out["current_player"] = bundle_->state->current_player();
    if (out.contains("is_terminal")) out["is_terminal"] = bundle_->state->is_terminal();
    if (out.contains("winner")) out["winner"] = bundle_->state->winner();
    return out;
  }

  // True iff `seat` currently sees a slot that `viewer` does not, i.e.
  // `seat`'s legal actions / search statistics may depend on information
  // hidden from `viewer`.
  bool seat_sees_more_than(int seat, int viewer) const {
    return viz::seat_sees_more_than(*bundle_->state, seat, viewer);
  }

  // Test support: (field name, idx) of every slot hidden from `viewer`.
  py::list _hidden_slots(int viewer) {
    py::list out;
    const auto& schema = bundle_->state->schema_ref();
    viz::for_each_hidden_slot(
        *bundle_->state, schema, viewer,
        [&](viz::FieldId fid, const std::vector<int>& idx, const viz::VizTensor&) {
          out.append(py::make_tuple(
              schema.fields[static_cast<size_t>(fid)].name, idx));
        });
    return out;
  }

  // Test support: the encoder's features and legal mask of the session state
  // from `perspective`, through the same masked path search uses (without a
  // belief tracker by default, or with `ai_views_[perspective]` +
  // `ai_trackers_[perspective]` when `use_tracker=true`, falling back to
  // `bundle_->state` + `bt_` in external_obs_mode_).
  py::dict _encode(int perspective, bool use_tracker = false) {
    if (perspective < 0 || perspective >= bundle_->state->num_players()) {
      throw std::runtime_error("_encode: perspective out of range");
    }
    std::vector<float> features, legal_mask;
    {
      py::gil_scoped_release release;
      const IGameState* state = bundle_->state.get();
      const IBeliefTracker* tracker = nullptr;
      if (use_tracker) {
        if (!external_obs_mode_ &&
            perspective < static_cast<int>(ai_trackers_.size()) &&
            ai_trackers_[perspective] &&
            perspective < static_cast<int>(ai_views_.size()) &&
            ai_views_[perspective]) {
          state = ai_views_[perspective].get();
          tracker = ai_trackers_[perspective].get();
        } else {
          tracker = bt_;
        }
      }
      const auto legal = bundle_->rules->legal_actions(*state);
      if (!bundle_->encoder->encode(*state, perspective, tracker, legal, &features, &legal_mask)) {
        throw std::runtime_error("_encode: encoder produced an invalid feature length");
      }
    }
    py::dict out;
    out["features"] = features;
    out["legal_mask"] = legal_mask;
    return out;
  }

  // Test support: dual of _force_write_field.
  py::object _read_field(const std::string& name, const std::vector<int>& idx) {
    const viz::FieldId fid =
        viz::schema_lookup(bundle_->state->schema_ref(), name);
    if (fid == viz::kInvalidFieldId) {
      throw std::runtime_error("_read_field: unknown field '" + name + "'");
    }
    return any_to_py(bundle_->state->read_field_slot(fid, idx));
  }

  // Test hook: directly invoke the game's public_state_applier on a given
  // snapshot. Used by test_public_snapshot_round_trip to verify the applier
  // is a correct inverse of the extractor without going through
  // apply_observation.
  void apply_public_snapshot(py::dict snapshot, int receiver_seat) {
    if (!bundle_->public_state_applier) {
      throw std::runtime_error(
          "apply_public_snapshot: game '" + game_id_ +
          "' has no public_state_applier registered");
    }
    AnyMap snap = py_dict_to_any_map(snapshot);
    py::gil_scoped_release release;
    bundle_->public_state_applier(*bundle_->state, snap, receiver_seat);
  }

  py::dict get_action_info(ActionId action) {
    if (!bundle_->action_descriptor) {
      throw std::runtime_error("get_action_info: game '" + game_id_ + "' has no action_descriptor registered");
    }
    auto m = bundle_->action_descriptor(action);
    py::dict out;
    for (const auto& [k, v] : m) out[py::cast(k)] = any_to_py(v);
    return out;
  }

  std::vector<ActionId> get_legal_actions() {
    py::gil_scoped_release release;
    const IGameRules& rules = filtered_rules_ ? *filtered_rules_ : *bundle_->rules;
    return rules.legal_actions(*bundle_->state);
  }

  std::vector<ActionId> get_all_legal_actions() {
    py::gil_scoped_release release;
    return bundle_->rules->legal_actions(*bundle_->state);
  }

  void apply_action(ActionId action) {
    py::gil_scoped_release release;
    const int actor = bundle_->state->current_player();
    std::unique_ptr<IGameState> state_before = bundle_->state->clone_state();
    bundle_->rules->do_action_fast(*bundle_->state, action, step_rng_);
    if (bt_) {
      tracker_observe(*bt_, *bundle_, *state_before, action, *bundle_->state,
                      actor);
    }

    // Advance each perspective's AI view via the public-event protocol.
    if (!external_obs_mode_) {
      const int n = static_cast<int>(ai_views_.size());
      for (int p = 0; p < n; ++p) {
        advance_ai_view_(p, *state_before, action);
      }
    }
    ++ply_count_;
  }

  // Combined action + events step for the AI API. Sequence:
  //   1. begin_step_for_session_observe() bumps step_count for DAG
  //      acyclicity (do_action_fast is intentionally skipped — the AI
  //      session never runs rules).
  //   2. public_state_applier(snapshot) overwrites session state_'s public
  //      fields from the truth snapshot.
  //   3. belief_tracker.observe_public_event(actor, action, events) — the
  //      events list is fed only to the tracker; it does not mutate state.
  //
  // After apply_observation returns:
  //   - session state_'s public fields equal the truth snapshot exactly
  //     (test_public_snapshot_round_trip);
  //   - session state_'s viz=0 slots retain whatever was last written there;
  //     nothing on the decision side reads them. MCTS sims sample at sim
  //     entry on a cloned sim_tracker; the hash mixes kHiddenHashSentinel
  //     for viz=0; the encoder reads masked-state placeholders.
  //   - `state_hash_for_perspective(own)` on the session is byte-equal to
  //     running the same observation stream on any other seed
  //     (test_public_hash_excludes_internal_rng / test_api_belief_matches_selfplay).
  //
  // `events` is a list of {"kind": str, "payload": dict} entries describing
  // public observations from this transition. `public_snapshot` is the
  // truth-side dump of all public fields; when non-empty + game has
  // public_state_applier, it overwrites session state_'s public fields.
  // Fully-public games (tictactoe, quoridor) register no applier.
  void apply_observation(ActionId action,
                         py::list events,
                         py::dict public_snapshot) {
    if (!bundle_->public_state_applier) {
      throw std::runtime_error(
          "apply_observation: game '" + game_id_ +
          "' has no public_state_applier registered");
    }
    std::vector<std::pair<std::string, AnyMap>> event_list;
    for (py::handle item : events) {
      py::dict d = py::cast<py::dict>(item);
      std::string kind = py::cast<std::string>(d["kind"]);
      AnyMap payload = py_dict_to_any_map(py::cast<py::dict>(d["payload"]));
      event_list.emplace_back(std::move(kind), std::move(payload));
    }

    AnyMap snap_map;
    bool have_snapshot = false;
    if (public_snapshot && py::len(public_snapshot) > 0) {
      snap_map = py_dict_to_any_map(public_snapshot);
      have_snapshot = true;
    }

    py::gil_scoped_release release;
    external_obs_mode_ = true;
    const int actor = bundle_->state->current_player();
    bundle_->state->begin_step_for_session_observe();
    if (have_snapshot) {
      bundle_->public_state_applier(*bundle_->state, snap_map, api_perspective_);
    }

    if (bt_) {
      std::vector<PublicEvent> events_v(event_list.begin(), event_list.end());
      bt_->observe_public_event(actor, action, events_v);
    }
    ++ply_count_;
  }

  // Test/integration helper: apply an action on the truth state and ALSO
  // return the public-event trace (events + public_snapshot) for a given
  // perspective. This is what selfplay's trace machinery records per-ply,
  // exposed in a step-driven form so tests can drive a ground-truth session
  // and forward the resulting trace to a separate API/AI session.
  //
  // The trace dict shape matches `observation_trace[i]` from
  // run_selfplay_episode: {"events": [...], "public_snapshot": {...}},
  // plus "action": the public projection of `action` that observers (and
  // apply_observation) receive. For deterministic games (no extractor)
  // returns empty list / dict.
  py::dict apply_action_with_trace(ActionId action, int perspective) {
    std::vector<std::pair<std::string, AnyMap>> event_list;
    AnyMap snap_map;
    bool have_extractor = false;
    ActionId observed = action;
    {
      py::gil_scoped_release release;
      const int actor = bundle_->state->current_player();
      std::unique_ptr<IGameState> state_before = bundle_->state->clone_state();
      observed = bundle_->rules->public_action(*state_before, action);
      bundle_->rules->do_action_fast(*bundle_->state, action, step_rng_);
      if (bundle_->public_event_extractor) {
        have_extractor = true;
        PublicEventTrace trace = bundle_->public_event_extractor(
            *state_before, action, *bundle_->state, perspective);
        for (auto& ev : trace.events)
          event_list.emplace_back(std::move(ev.first), std::move(ev.second));
        snap_map = std::move(trace.public_snapshot);
      }
      if (bt_) {
        tracker_observe(*bt_, *bundle_, *state_before, action, *bundle_->state,
                        actor);
      }
      if (!external_obs_mode_) {
        const int n = static_cast<int>(ai_views_.size());
        for (int p = 0; p < n; ++p) {
          advance_ai_view_(p, *state_before, action);
        }
      }
      ++ply_count_;
    }
    py::dict out;
    py::list ev_list;
    for (const auto& [kind, payload] : event_list) {
      py::dict e;
      e["kind"] = kind;
      py::dict p;
      for (const auto& [pk, pv] : payload) p[py::cast(pk)] = any_to_py(pv);
      e["payload"] = p;
      ev_list.append(e);
    }
    out["events"] = ev_list;
    py::dict snap;
    if (have_extractor) {
      for (const auto& [k, v] : snap_map) snap[py::cast(k)] = any_to_py(v);
    }
    out["public_snapshot"] = snap;
    out["action"] = observed;
    return out;
  }

  // Test/integration helper: extract the initial observation for a given
  // perspective from the truth state, the way the partner-side server would
  // before sending it to the AI. Two-section wire shape, structurally
  // identical to per-ply snapshot:
  //   {"public_snapshot": <walker viz::serialize_public_snapshot(state, perspective)>,
  //    "tracker_init":    <tracker.pack_init_payload(state, perspective)>}
  // The public_snapshot half carries every (idx, value) pair where
  // viz[idx, perspective]=1 plus the full perspective viz slice;
  // perspective-internal tracker bootstrap rides tracker_init.
  py::dict extract_initial_observation(int perspective) {
    AnyMap pub;
    AnyMap tk_init;
    {
      py::gil_scoped_release release;
      viz::serialize_public_snapshot(
          *bundle_->state, bundle_->state->schema_ref(), perspective, pub);
      if (bt_) {
        tk_init = bt_->pack_init_payload(*bundle_->state, perspective);
      }
    }
    py::dict pub_d;
    for (const auto& [k, v] : pub) pub_d[py::cast(k)] = any_to_py(v);
    py::dict tk_d;
    for (const auto& [k, v] : tk_init) tk_d[py::cast(k)] = any_to_py(v);
    py::dict out;
    out["public_snapshot"] = pub_d;
    out["tracker_init"] = tk_d;
    return out;
  }

  // External-engine interop (GameBundle::external_state_loader): replace the
  // truth state, mid-game, with one exported by another engine of the same
  // game. Each AI view is rebuilt from it the way a peer session bootstraps
  // from extract_initial_observation; loaded models are kept.
  void load_external_state(const std::string& json) {
    if (!bundle_->external_state_loader) {
      throw std::runtime_error("load_external_state: game '" + game_id_ +
                               "' registers no external_state_loader");
    }
    if (external_obs_mode_) {
      throw std::runtime_error(
          "load_external_state: this session holds an AI view "
          "(apply_initial_observation); load into a truth session");
    }
    py::gil_scoped_release release;
    bundle_->external_state_loader(*bundle_->state, json);
    for (int p = 0; p < static_cast<int>(ai_views_.size()); ++p) {
      ai_views_[p] = make_masked_state(*bundle_->state,
                                       bundle_->state->schema_ref(), p);
      if (ai_trackers_[p]) {
        const AnyMap payload =
            bt_ ? bt_->pack_init_payload(*bundle_->state, p) : AnyMap{};
        tracker_init(*ai_trackers_[p], *bundle_, *ai_views_[p], p, payload);
      }
    }
  }

  // The pending decision as (other engine's option key, atom sequence)
  // pairs, restricted to the atoms already applied. See
  // GameBundle::external_option_lister.
  std::vector<std::pair<std::string, std::vector<int>>> external_options() const {
    if (!bundle_->external_option_lister) {
      throw std::runtime_error("external_options: game '" + game_id_ +
                               "' registers no external_option_lister");
    }
    std::vector<std::pair<std::string, std::vector<int>>> out;
    {
      py::gil_scoped_release release;
      for (auto& [key, atoms] : bundle_->external_option_lister(*bundle_->state)) {
        out.emplace_back(std::move(key), std::vector<int>(atoms.begin(), atoms.end()));
      }
    }
    return out;
  }

  // Partner-provided initial observation. Two-section wire shape mirrors
  // per-ply snapshot: `public_snapshot` is wholesale-applied via
  // `viz::apply_public_snapshot` (same primitive per-ply uses);
  // `tracker_init` is handed to `tracker.init` so it can write any
  // perspective-internal tracker memory. The session's viz=0 slots are
  // never touched here — sim-entry `randomize_unseen` on a clone is the
  // only path that reads them.
  void apply_initial_observation(int perspective_player, py::dict initial_obs) {
    AnyMap obs_map = py_dict_to_any_map(initial_obs);
    auto pub_it = obs_map.find("public_snapshot");
    auto tk_it = obs_map.find("tracker_init");
    if (pub_it == obs_map.end()) {
      throw std::runtime_error(
          "apply_initial_observation: missing 'public_snapshot' field");
    }
    if (pub_it->second.type() != typeid(AnyMap)) {
      throw std::runtime_error(
          "apply_initial_observation: 'public_snapshot' must be an AnyMap");
    }
    const AnyMap& pub = std::any_cast<const AnyMap&>(pub_it->second);
    AnyMap tk_payload;
    if (tk_it != obs_map.end()) {
      if (tk_it->second.type() != typeid(AnyMap)) {
        throw std::runtime_error(
            "apply_initial_observation: 'tracker_init' must be an AnyMap");
      }
      tk_payload = std::any_cast<const AnyMap&>(tk_it->second);
    }
    py::gil_scoped_release release;
    external_obs_mode_ = true;
    api_perspective_ = perspective_player;
    viz::apply_public_snapshot(
        *bundle_->state, bundle_->state->schema_ref(),
        perspective_player, pub);
    if (bt_) {
      bt_->init(*bundle_->state, perspective_player, tk_payload);
    }
  }

  // Test-only escape hatch: write a single schema slot directly (e.g. to
  // scramble the hidden slots of a state and check the AI never reads them).
  // Bypasses do_action_fast / viz on purpose — caller is responsible for
  // ensuring the writes match a state that the corresponding rules could
  // legally have produced (i.e. don't write something that would later
  // confuse legal_actions).
  //
  // Underscore prefix marks this as not part of the AI Pipeline contract
  // — production code (selfplay, web, training) must not call it.
  void _force_write_field(const std::string& name,
                          const std::vector<int>& idx,
                          py::object value) {
    std::any v;
    if (py::isinstance<py::int_>(value)) {
      v = std::any(value.cast<int>());
    } else if (py::isinstance<py::bool_>(value)) {
      v = std::any(value.cast<bool>());
    } else {
      throw std::runtime_error(
          "_force_write_field: value must be int or bool (got " +
          std::string(py::str(value.get_type().attr("__name__"))) + ")");
    }
    py::gil_scoped_release release;
    const viz::FieldId fid =
        viz::schema_lookup(bundle_->state->schema_ref(), name);
    if (fid == viz::kInvalidFieldId) {
      throw std::runtime_error("_force_write_field: unknown field '" + name + "'");
    }
    bundle_->state->write_field_slot(fid, idx, v);
  }

  // Test hook for the tail-solver contract "do_action_deterministic +
  // undo_action restores the state exactly". For every legal action `a` of
  // the truth state, on a fresh clone: do a; (if not terminal) do + undo up
  // to `nested` legal replies; undo a. Returns what an untouched clone
  // ("baseline") and each round-tripped clone look like — state dict, legacy
  // full hash, every perspective hash, step_count — so the test can compare.
  // The session itself is not modified.
  py::dict _debug_do_undo_roundtrip(int nested) {
    struct Row {
      ActionId action = -1;
      AnyMap state;
      std::uint64_t full_hash = 0;
      std::vector<std::uint64_t> perspective_hashes;
      std::uint32_t step_count = 0;
    };
    auto capture = [&](ActionId action, const IGameState& s) {
      Row r;
      r.action = action;
      if (bundle_->state_serializer) r.state = bundle_->state_serializer(s);
      r.full_hash = s.state_hash();
      for (int p = 0; p < s.num_players(); ++p) {
        r.perspective_hashes.push_back(s.state_hash_for_perspective(p));
      }
      r.step_count = s.step_count();
      return r;
    };
    Row baseline;
    std::vector<Row> rows;
    {
      py::gil_scoped_release release;
      const IGameRules& rules = *bundle_->rules;
      baseline = capture(-1, *bundle_->state->clone_state());
      for (ActionId a : rules.legal_actions(*bundle_->state)) {
        auto clone = bundle_->state->clone_state();
        const UndoToken tok = rules.do_action_deterministic(*clone, a);
        if (!clone->is_terminal()) {
          int done = 0;
          for (ActionId b : rules.legal_actions(*clone)) {
            if (done++ >= nested) break;
            const UndoToken tok_b = rules.do_action_deterministic(*clone, b);
            rules.undo_action(*clone, tok_b);
          }
        }
        rules.undo_action(*clone, tok);
        rows.push_back(capture(a, *clone));
      }
    }
    auto to_py = [](const Row& r) {
      py::dict d;
      d["action"] = static_cast<int>(r.action);
      py::dict st;
      for (const auto& [k, v] : r.state) st[py::cast(k)] = any_to_py(v);
      d["state"] = st;
      d["state_hash"] = r.full_hash;
      d["perspective_hashes"] = r.perspective_hashes;
      d["step_count"] = r.step_count;
      return d;
    };
    py::dict out;
    out["baseline"] = to_py(baseline);
    py::list rt;
    for (const auto& r : rows) rt.append(to_py(r));
    out["roundtrips"] = rt;
    return out;
  }

  // Return the belief tracker's serialized state as a dict. Canonical form:
  // two trackers with semantically identical beliefs return equal dicts.
  // Empty dict if no tracker or tracker holds no explicit state.
  py::dict get_belief_snapshot() {
    py::dict out;
    if (!bt_) return out;
    AnyMap m = bt_->serialize();
    for (const auto& [k, v] : m) out[py::cast(k)] = any_to_py(v);
    return out;
  }

  // The belief features `perspective`'s search would read at this position:
  // from the state and tracker that seat searches with (the session's own
  // when it is fed observations, else that seat's AI view).
  std::vector<float> belief_features(int perspective) {
    if (!bundle_->belief_feature_extractor) {
      throw std::runtime_error("GameSession.belief_features: this game has no belief feature extractor");
    }
    const IGameState* state = nullptr;
    const IBeliefTracker* tracker = nullptr;
    if (external_obs_mode_) {
      state = bundle_->state.get();
      tracker = bt_;
    } else {
      if (perspective < 0 || perspective >= static_cast<int>(ai_views_.size()) || !ai_views_[perspective]) {
        throw std::runtime_error("GameSession.belief_features: no AI view for this perspective");
      }
      state = ai_views_[perspective].get();
      tracker = ai_trackers_[perspective].get();
    }
    std::vector<float> out;
    if (!bundle_->belief_feature_extractor->extract_from_state(*state, perspective, tracker, &out)) {
      throw std::runtime_error("GameSession.belief_features: the extractor returned the wrong size");
    }
    return out;
  }

  void configure_tail_solve(bool enabled, int depth_limit, std::int64_t node_budget,
                            float auxiliary_weight) {
    ts_enabled_ = enabled;
    ts_depth_limit_ = depth_limit;
    ts_node_budget_ = node_budget;
    ts_auxiliary_weight_ = auxiliary_weight;
  }

  py::dict get_ai_action(int simulations, double temperature,
                         float c_puct = 1.4f,
                         bool cover_root_edges = false,
                         std::string opponent_selection = "puct",
                         double temperature_initial = -1.0,
                         double temperature_final = -1.0,
                         double temperature_halflife_plies = 0.0,
                         int world_cap = 0,
                         double dirichlet_alpha = 0.0,
                         double dirichlet_epsilon = 0.0,
                         int dirichlet_on_first_n_plies = 0,
                         int top_k = 0,
                         std::optional<float> fpu_reduction = std::nullopt,
                         bool uct2_arrival_visits = true,
                         double time_limit_ms = 0.0,
                         int leaf_batch_size = 1,
                         py::dict search = py::dict(),
                         float opponent_mmd_tau = 0.20f,
                         float opponent_mmd_shrink = 4.0f) {
    if (!(time_limit_ms >= 0.0)) {
      throw std::invalid_argument("get_ai_action: time_limit_ms must be >= 0");
    }
    if (!(std::isfinite(temperature_halflife_plies) &&
          temperature_halflife_plies >= 0.0)) {
      throw std::invalid_argument(
          "get_ai_action: temperature_halflife_plies must be a finite value >= 0");
    }
    if (leaf_batch_size < 1 || leaf_batch_size > kMaxSessionLeafBatch) {
      throw std::invalid_argument("get_ai_action: leaf_batch_size must be in [1, " +
                                  std::to_string(kMaxSessionLeafBatch) + "]");
    }
    const SearchAlgorithmArgs search_args = parse_search_algorithm_args(search);
    float mmd_tau = opponent_mmd_tau;
    float mmd_shrink = opponent_mmd_shrink;
    const auto opp_sel = parse_opponent_selection_spec(
        opponent_selection, &mmd_tau, &mmd_shrink);
    validate_opponent_mmd_params(mmd_tau, mmd_shrink);
    py::gil_scoped_release release;

    // Resolve effective temperature from schedule + current ply. When
    // initial/final < 0 the schedule is disabled and `temperature` is
    // used as-is (back-compat with callers that don't pass schedule).
    search::TemperatureSchedule t_sched{};
    if (temperature_initial >= 0.0 || temperature_final >= 0.0) {
      t_sched.enabled = true;
      if (temperature_initial >= 0.0) {
        t_sched.has_initial = true;
        t_sched.initial = temperature_initial;
      }
      if (temperature_final >= 0.0) {
        t_sched.has_final = true;
        t_sched.final_ = temperature_final;
      }
      t_sched.halflife_plies = temperature_halflife_plies;
    }
    const double effective_temperature = search::resolve_exponential_temperature(
        t_sched, temperature, static_cast<int>(ply_count_));

    const IGameRules& rules = filtered_rules_ ? *filtered_rules_ : *bundle_->rules;
    const int cp = bundle_->state->current_player();

    // Select the search state / evaluator / tracker.
    // External-obs mode (AI API): bundle_->state IS the AI view.
    // GameSession mode: route through perspective-specific ai_views_[cp].
    const IGameState* search_state = nullptr;
    const search::IPolicyValueEvaluator* eval_ptr = nullptr;
    IBeliefTracker* search_bt = nullptr;
    if (external_obs_mode_) {
      search_state = bundle_->state.get();
      eval_ptr = session_evaluator_();
      search_bt = bt_;
    } else {
      if (cp < 0 || cp >= static_cast<int>(ai_views_.size()) || !ai_views_[cp]) {
        throw std::runtime_error(
            "GameSession.get_ai_action: ai_view for current player not initialized");
      }
      search_state = ai_views_[cp].get();
      eval_ptr = view_evaluator_(cp);
      search_bt = ai_trackers_[cp].get();
    }

    const auto legal = rules.legal_actions(*search_state);
    if (legal.empty()) {
      py::gil_scoped_acquire acquire;
      return py::dict();
    }

    if (!eval_ptr) {
      throw std::runtime_error(
          "GameSession.get_ai_action: no model loaded — create session with model_path");
    }

    // ISMCTS: root-sampling hidden info + DAG per-acting-player keying.
    search::NetMctsConfig mcts_cfg{};
    mcts_cfg.simulations = simulations;
    mcts_cfg.time_limit_ms = time_limit_ms > 0.0 ? time_limit_ms : search_args.time_limit_ms;
    mcts_cfg.leaf_batch_size = leaf_batch_size;
    mcts_cfg.search_spec = search_args.spec;
    mcts_cfg.world_cap = world_cap;
    mcts_cfg.c_puct = c_puct;
    mcts_cfg.fpu_reduction = fpu_reduction;
    mcts_cfg.uct2_arrival_visits = uct2_arrival_visits;
    {
      const auto noise = search::resolve_root_dirichlet_noise(
          static_cast<float>(dirichlet_alpha),
          static_cast<float>(dirichlet_epsilon),
          dirichlet_on_first_n_plies, static_cast<int>(ply_count_));
      mcts_cfg.root_dirichlet_alpha = noise.alpha;
      mcts_cfg.root_dirichlet_epsilon = noise.epsilon;
    }
    mcts_cfg.cover_root_edges = cover_root_edges;
    mcts_cfg.opponent_selection = opp_sel;
    mcts_cfg.opponent_mmd_tau = mmd_tau;
    mcts_cfg.opponent_mmd_shrink = mmd_shrink;
    if (search_bt) {
      mcts_cfg.root_belief_tracker = search_bt;
    }
    if (bundle_->belief_feature_extractor && belief_evaluator_) {
      mcts_cfg.belief_extractor = bundle_->belief_feature_extractor.get();
      mcts_cfg.belief_evaluator = belief_evaluator_.get();
    }
    // Sim-tracker descent maintenance — events-only flavor.
    if (bundle_->events_only_extractor) {
      mcts_cfg.events_only_extractor = bundle_->events_only_extractor;
    }

    if (ts_enabled_ && bundle_->tail_solver) {
      int ply = static_cast<int>(ply_count_);
      bool try_ts = false;
      if (bundle_->tail_solve_trigger) {
        try_ts = bundle_->tail_solve_trigger(*search_state, ply);
      } else {
        try_ts = true;
      }
      if (try_ts) {
        mcts_cfg.tail_solve_enabled = true;
        mcts_cfg.tail_solve_config.depth_limit = ts_depth_limit_;
        mcts_cfg.tail_solve_config.node_budget = ts_node_budget_;
        mcts_cfg.tail_solve_config.auxiliary_weight = ts_auxiliary_weight_;
        mcts_cfg.tail_solver = bundle_->tail_solver.get();
      }
    }

    search::NetMcts mcts(mcts_cfg);
    search::NetMctsStats stats{};
    const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(
        seed_, "session.mcts", static_cast<std::uint64_t>(ply_count_));
    mcts.search_root(*search_state, rules, search_value_model_(),
                      *eval_ptr, &stats, mcts_seed);

    // Deterministic action_seed: any non-deterministic component (e.g.
    // wall-clock) here would make argmax tie-breaks flaky across runs
    // even at temperature=0. Derive from (seed_, ply_count_) instead so
    // the session's action sequence is fully reproducible from its seed.
    std::uint64_t action_seed = mcts_seed ^ 0xBF58476D1CE4E5B9ULL;
    ActionId chosen = search::choose_root_action(
        stats, effective_temperature, action_seed, top_k, legal[0]);

    py::gil_scoped_acquire acquire;
    py::dict out;
    out["action"] = chosen;
    out["action_info"] = get_action_info(chosen);
    py::dict st;
    st["simulations"] = stats.simulations_done;
    st["best_value"] = stats.best_action_value;
    py::list rv;
    for (double v : stats.root_values) rv.append(v);
    st["root_values"] = rv;
    py::dict wm;
    for (size_t ei = 0; ei < stats.root_actions.size(); ++ei) {
      if (ei < stats.root_edge_values.size()) {
        py::list vals;
        for (double v : stats.root_edge_values[ei]) vals.append(v);
        wm[py::cast(static_cast<int>(stats.root_actions[ei]))] = vals;
      }
    }
    st["action_values"] = wm;
    // Expose root visit distribution so tests can compare the full
    // MCTS policy across paths (selfplay vs API), not just argmax.
    // This is the signal that would catch a subtle info leak biasing
    // one path's priors without flipping the top pick.
    py::list root_actions_py;
    py::list root_visits_py;
    for (size_t ei = 0; ei < stats.root_actions.size(); ++ei) {
      root_actions_py.append(static_cast<int>(stats.root_actions[ei]));
      int v = ei < stats.root_action_visits.size() ? stats.root_action_visits[ei] : 0;
      root_visits_py.append(v);
    }
    st["root_actions"] = root_actions_py;
    st["root_action_visits"] = root_visits_py;
    st["best_child_to_play"] = stats.best_child_to_play;
    st["best_child_action"] = static_cast<int>(stats.best_child_action);
    st["best_child_visits"] = stats.best_child_visits;
    py::list bc_actions_py;
    py::list bc_visits_py;
    for (size_t ei = 0; ei < stats.best_child_actions.size(); ++ei) {
      bc_actions_py.append(static_cast<int>(stats.best_child_actions[ei]));
      int v = ei < stats.best_child_action_visits.size() ? stats.best_child_action_visits[ei] : 0;
      bc_visits_py.append(v);
    }
    st["best_child_actions"] = bc_actions_py;
    st["best_child_action_visits"] = bc_visits_py;
    st["tail_solved"] = stats.tail_solved;
    st["tail_solve_value"] = stats.tail_solve_value;
    st["tail_solve_attempted"] = stats.tail_solve_attempted;
    st["tail_solve_completed"] = stats.tail_solve_completed;
    st["tail_solve_elapsed_ms"] = stats.tail_solve_elapsed_ms;
    // Outcome encoded so the web layer can render "0% 残局已求解 / 100% / 平局"
    // without re-running the solver. Mirrors TailSolveOutcome enum integer.
    st["tail_solve_outcome"] = static_cast<int>(stats.tail_solve_outcome);
    st["dag_reuse_hits"] = stats.dag_reuse_hits;
    st["expanded_nodes"] = stats.expanded_nodes;
    st["max_depth_reached"] = stats.max_depth_reached;
    st["simulations"] = stats.simulations_done;
    out["stats"] = st;
    return out;
  }

  py::dict get_heuristic_action(const std::string& selector,
                                double temperature) {
    if (selector.empty() || !bundle_->heuristics.has(selector)) {
      throw std::runtime_error(
          "get_heuristic_action: heuristic '" + selector +
          "' not registered for game '" + game_id_ + "'");
    }
    const board_ai::IHeuristic& heuristic = bundle_->heuristics.get(selector);

    ActionId chosen;
    std::vector<ActionId> actions;
    std::vector<double> scores;
    {
      py::gil_scoped_release release;
      // GameSession's heuristic call routes through the acting player's
      // truth-free ai_view (same view MCTS reads from). Mask once more
      // before dispatch so viz=0 reads land on placeholder.
      // External-obs mode (AI API): bundle_->state IS the AI view, as in
      // get_ai_action; ai_views_ stopped advancing when observations began.
      const int cp = bundle_->state->current_player();
      IGameState* base = bundle_->state.get();
      if (!external_obs_mode_ && bundle_->public_event_extractor &&
          cp >= 0 && cp < static_cast<int>(ai_views_.size()) && ai_views_[cp]) {
        base = ai_views_[cp].get();
      }
      auto masked = make_masked_state(*base, base->schema_ref(), cp);
      // Use the perspective's ai_tracker (kept in sync via observe_public_event
      // on every advance), not bundle_->belief_tracker which is never init'd
      // in GameSession non-external mode and would feed a blank belief into
      // any tracker-aware heuristic.
      const IBeliefTracker* hr_tracker = nullptr;
      if (external_obs_mode_) {
        hr_tracker = bt_;
      } else if (cp >= 0 && cp < static_cast<int>(ai_trackers_.size())) {
        hr_tracker = ai_trackers_[cp].get();
      }
      auto hr = heuristic.pick(
          *masked, hr_tracker, *bundle_->rules, seed_ ^ 0xDEAD);
      if (hr.actions.empty()) {
        py::gil_scoped_acquire acquire;
        return py::dict();
      }

      const std::uint64_t sample_seed = board_ai::rng::derive_subseed(
          seed_, "session.heuristic_sample",
          static_cast<std::uint64_t>(ply_count_));
      double u01 = static_cast<double>(sample_seed & 0xFFFFFFFF) / 4294967296.0;
      const size_t idx = runtime::sample_heuristic_index(
          hr.scores, temperature, u01);
      chosen = hr.actions[idx];
      actions = std::move(hr.actions);
      scores = std::move(hr.scores);
    }

    py::dict out;
    out["action"] = chosen;
    out["action_info"] = get_action_info(chosen);
    out["actions"] = actions;
    out["scores"] = scores;
    return out;
  }

  py::dict apply_ai_action(int simulations, double temperature) {
    auto result = get_ai_action(simulations, temperature);
    if (result.contains("action")) {
      apply_action(py::cast<ActionId>(result["action"]));
    }
    return result;
  }

  // Test-only: run MCTS with the on_sim_step callback enabled, capturing
  // the cloned sim_tracker's serialize() at every descent step of every
  // sim. Returns the root tracker snapshot taken at sim entry (before any
  // descent step) plus a list of (sim, depth, sim_tracker_snapshot) tuples.
  // Used by test_sim_tracker_descent_maintained to assert the sim_tracker
  // actually evolves during descent (not frozen at root).
  //
  // This routes through the same `get_ai_action` MCTS config plumbing —
  // no path divergence — but with `on_sim_step` set to a recorder. The
  // returned action is discarded; callers care only about the traces.
  py::dict _debug_run_mcts_with_sim_traces(int simulations) {
    const IGameRules& rules = filtered_rules_ ? *filtered_rules_ : *bundle_->rules;
    const int cp = bundle_->state->current_player();

    const IGameState* search_state = nullptr;
    const search::IPolicyValueEvaluator* eval_ptr = nullptr;
    IBeliefTracker* search_bt = nullptr;
    if (external_obs_mode_) {
      search_state = bundle_->state.get();
      eval_ptr = session_evaluator_();
      search_bt = bt_;
    } else {
      if (cp < 0 || cp >= static_cast<int>(ai_views_.size()) || !ai_views_[cp]) {
        throw std::runtime_error(
            "_debug_run_mcts_with_sim_traces: ai_view for current player not initialized");
      }
      search_state = ai_views_[cp].get();
      eval_ptr = view_evaluator_(cp);
      search_bt = ai_trackers_[cp].get();
    }

    if (!eval_ptr) {
      throw std::runtime_error(
          "_debug_run_mcts_with_sim_traces: no model loaded");
    }
    if (!search_bt) {
      throw std::runtime_error(
          "_debug_run_mcts_with_sim_traces: game has no belief tracker registered");
    }

    // Capture root tracker snapshot BEFORE the search call — this is
    // what every sim's clone starts from after randomize_unseen seeds it.
    AnyMap root_snapshot = search_bt->serialize();

    // Recorder: appends (sim_index, step_index, serialize()) tuples.
    struct Record { int sim; int step; AnyMap snap; };
    std::vector<Record> records;

    search::NetMctsConfig mcts_cfg{};
    mcts_cfg.simulations = simulations;
    mcts_cfg.c_puct = 1.4f;
    mcts_cfg.root_belief_tracker = search_bt;
    if (bundle_->events_only_extractor) {
      mcts_cfg.events_only_extractor = bundle_->events_only_extractor;
    }
    mcts_cfg.on_sim_step = [&records](int sim, int step,
                                       const IGameState&,
                                       const IBeliefTracker* tr) {
      if (!tr) return;
      records.push_back(Record{sim, step, tr->serialize()});
    };

    {
      py::gil_scoped_release release;
      search::NetMcts mcts(mcts_cfg);
      search::NetMctsStats stats{};
      const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(
          seed_, "session.mcts.debug", static_cast<std::uint64_t>(ply_count_));
      mcts.search_root(*search_state, rules, search_value_model_(),
                        *eval_ptr, &stats, mcts_seed);
    }

    py::dict out;
    py::dict root_dict;
    for (const auto& [k, v] : root_snapshot) root_dict[py::cast(k)] = any_to_py(v);
    out["root_tracker"] = root_dict;

    py::list traces;
    for (const auto& r : records) {
      py::dict entry;
      entry["sim"] = r.sim;
      entry["step"] = r.step;
      py::dict snap;
      for (const auto& [k, v] : r.snap) snap[py::cast(k)] = any_to_py(v);
      entry["tracker"] = snap;
      traces.append(entry);
    }
    out["sim_traces"] = traces;
    return out;
  }

  // Test-only: run MCTS with the on_descent_edge callback enabled and
  // return every descent step as (sim, step, parent_node, edge_index,
  // child_node, uct2_parent_visits), in execution order. Node ids are
  // per-search DAG indices (0 = root). test_uct2_arrival_visits recounts
  // the parent visits from these paths.
  py::dict _debug_run_mcts_with_edge_traces(int simulations,
                                            bool uct2_arrival_visits,
                                            int leaf_batch_size) {
    const IGameRules& rules = filtered_rules_ ? *filtered_rules_ : *bundle_->rules;
    const int cp = bundle_->state->current_player();

    const IGameState* search_state = nullptr;
    const search::IPolicyValueEvaluator* eval_ptr = nullptr;
    IBeliefTracker* search_bt = nullptr;
    if (external_obs_mode_) {
      search_state = bundle_->state.get();
      eval_ptr = session_evaluator_();
      search_bt = bt_;
    } else {
      if (cp < 0 || cp >= static_cast<int>(ai_views_.size()) || !ai_views_[cp]) {
        throw std::runtime_error(
            "_debug_run_mcts_with_edge_traces: ai_view for current player not initialized");
      }
      search_state = ai_views_[cp].get();
      eval_ptr = view_evaluator_(cp);
      search_bt = ai_trackers_[cp].get();
    }
    if (!eval_ptr) {
      throw std::runtime_error(
          "_debug_run_mcts_with_edge_traces: no model loaded");
    }

    struct Record { int sim; int step; int parent; int edge; int child; int visits; };
    std::vector<Record> records;

    search::NetMctsConfig mcts_cfg{};
    mcts_cfg.simulations = simulations;
    mcts_cfg.c_puct = 1.4f;
    mcts_cfg.uct2_arrival_visits = uct2_arrival_visits;
    mcts_cfg.leaf_batch_size = leaf_batch_size;
    if (search_bt) {
      mcts_cfg.root_belief_tracker = search_bt;
    }
    if (bundle_->events_only_extractor) {
      mcts_cfg.events_only_extractor = bundle_->events_only_extractor;
    }
    mcts_cfg.on_descent_edge = [&records](int sim, int step, int parent,
                                          int edge, int child, int visits) {
      records.push_back(Record{sim, step, parent, edge, child, visits});
    };

    search::NetMctsStats stats{};
    {
      py::gil_scoped_release release;
      search::NetMcts mcts(mcts_cfg);
      // Same seed as get_ai_action: with its default arguments (and no
      // belief model) the two run the identical search, so tests can tie
      // get_ai_action's switch to the counts recorded here.
      const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(
          seed_, "session.mcts", static_cast<std::uint64_t>(ply_count_));
      mcts.search_root(*search_state, rules, search_value_model_(),
                        *eval_ptr, &stats, mcts_seed);
    }

    py::list edges;
    for (const auto& r : records) {
      edges.append(py::make_tuple(r.sim, r.step, r.parent, r.edge, r.child, r.visits));
    }
    py::dict out;
    out["edges"] = edges;
    out["simulations"] = stats.simulations_done;
    out["root_action_visits"] = stats.root_action_visits;
    return out;
  }

  py::dict solve_endgame(int max_bag_tiles = 4, double time_limit_ms = 3000.0,
                         std::int64_t node_budget = 0, int num_threads = 0,
                         bool tie_as_draw = false, bool compute_margin = true) {
    const auto* carc_state =
        dynamic_cast<const board_ai::carcassonne::CarcassonneState*>(
            bundle_->state.get());
    if (carc_state == nullptr) {
      throw std::runtime_error(
          "solve_endgame: only supported for carcassonne games (got '" +
          game_id_ + "')");
    }
    board_ai::carcassonne::CarcassonneEndgameConfig cfg{};
    cfg.max_bag_tiles = max_bag_tiles;
    cfg.time_limit_ms = time_limit_ms;
    cfg.node_budget = node_budget;
    cfg.num_threads = num_threads;
    cfg.tie_as_draw = tie_as_draw;
    cfg.compute_margin = compute_margin;

    board_ai::carcassonne::CarcassonneEndgameResult res;
    {
      py::gil_scoped_release release;
      res = board_ai::carcassonne::solve_carcassonne_endgame(*carc_state, cfg);
    }

    py::dict action_win_rates;
    py::dict action_values;
    py::list actions_list;
    for (const auto& ev : res.actions) {
      const py::int_ py_act(ev.action);
      action_win_rates[py_act] = ev.win_rate;
      action_values[py_act] = ev.value;
      py::dict d;
      d["action"] = ev.action;
      d["win_rate"] = ev.win_rate;
      d["value"] = ev.value;
      d["score_margin"] = ev.score_margin;
      d["has_margin"] = ev.has_margin;
      d["exact"] = ev.exact;
      d["best_meeple_action"] = ev.best_meeple_action;
      actions_list.append(std::move(d));
    }

    py::dict out;
    out["eligible"] = res.eligible;
    out["completed"] = res.completed;
    out["timed_out"] = res.timed_out;
    out["perspective_player"] = res.perspective_player;
    out["stage"] = res.stage;
    out["deck_count"] = res.deck_count;
    out["total_tiles_left"] = res.total_tiles_left;
    out["best_action"] = res.best_action;
    out["best_win_rate"] = res.best_win_rate;
    out["best_value"] = res.best_value;
    out["nodes_searched"] = res.nodes_searched;
    out["leaves_evaluated"] = res.leaves_evaluated;
    out["elapsed_ms"] = res.elapsed_ms;
    out["action_win_rates"] = std::move(action_win_rates);
    out["action_values"] = std::move(action_values);
    out["actions"] = std::move(actions_list);
    return out;
  }

 private:
  const search::IPolicyValueEvaluator* session_evaluator_() const {
    return shared_evaluator_ ? shared_evaluator_ : evaluator_.get();
  }
  const search::IPolicyValueEvaluator* view_evaluator_(int perspective) const {
    return shared_evaluator_ ? shared_evaluator_
                             : ai_evaluators_[static_cast<size_t>(perspective)].get();
  }

  std::string game_id_;
  std::uint64_t seed_;
  std::string model_path_;
  std::unique_ptr<GameBundle> bundle_;
  std::unique_ptr<infer::OnnxPolicyValueEvaluator> evaluator_;
  // Set instead of evaluator_ / ai_evaluators_ when the session was created
  // with execution providers; owned by shared_session_evaluator's cache.
  const search::IPolicyValueEvaluator* shared_evaluator_ = nullptr;
  std::unique_ptr<infer::OnnxBeliefEvaluator> belief_evaluator_;
  std::unique_ptr<runtime::FilteredRulesWrapper> filtered_rules_;
  IBeliefTracker* bt_ = nullptr;
  // Perspective seat that bt_ (the session-level tracker on bundle_->state)
  // is bound to. Set by apply_initial_observation; defaults to 0 when the
  // session was constructed without an external observation. Used as the
  // observer argument to randomize_unseen on bundle_->state in
  // external_obs_mode.
  int api_perspective_ = 0;
  std::size_t ply_count_ = 0;
  // GT step rng. Seeded directly from seed_ (no subseed derivation) so
  // selfplay's gt_step rng with the same episode_seed produces identical
  // truth draws — `test_public_snapshot_round_trip` replays selfplay
  // traces through GameSession.apply_action and depends on this match.
  std::mt19937_64 step_rng_{seed_};
  bool ts_enabled_ = false;
  int ts_depth_limit_ = 10;
  std::int64_t ts_node_budget_ = 200000;
  float ts_auxiliary_weight_ = 0.0f;

  // Per-perspective AI views. Populated by the constructor via the
  // initial-observation protocol (unless external_obs_mode_ flips on
  // first — see comments at init_ai_views_). get_ai_action routes MCTS
  // through these so searches never read hidden fields from bundle_->state.
  const IStateValueModel& search_value_model_() const {
    return margin_value_model_ ? *margin_value_model_ : *bundle_->value_model;
  }

  std::unique_ptr<IStateValueModel> margin_value_model_;
  std::vector<std::unique_ptr<IGameState>> ai_views_;
  std::vector<std::unique_ptr<IBeliefTracker>> ai_trackers_;
  std::vector<std::unique_ptr<IFeatureEncoder>> ai_encoders_;
  std::vector<std::unique_ptr<infer::OnnxPolicyValueEvaluator>> ai_evaluators_;
  bool external_obs_mode_ = false;
};


}  // namespace

void register_session_bindings(py::module_& m) {
  py::class_<GameSessionWrapper>(m, "GameSession")
      .def(py::init<const std::string&, std::uint64_t, const std::string&, bool,
                    const std::string&, const std::vector<std::string>&>(),
           py::arg("game_id"),
           py::arg("seed") = 0xC0FFEE,
           py::arg("model_path") = "",
           py::arg("use_filter") = false,
           py::arg("belief_model_path") = std::string(""),
           py::arg("providers") = std::vector<std::string>{})
      .def_property_readonly("is_terminal", &GameSessionWrapper::is_terminal)
      .def_property_readonly("is_turn_start", &GameSessionWrapper::is_turn_start)
      .def_property_readonly("current_player", &GameSessionWrapper::current_player)
      .def_property_readonly("winner", &GameSessionWrapper::winner)
      .def_property_readonly("winners", &GameSessionWrapper::winners)
      .def_property_readonly("losers", &GameSessionWrapper::losers)
      .def_property_readonly("num_players", &GameSessionWrapper::num_players)
      .def_property_readonly("game_id", &GameSessionWrapper::game_id)
      .def("state_hash_for_perspective",
           &GameSessionWrapper::state_hash_for_perspective,
           py::arg("player"))
      .def_property_readonly("step_count", &GameSessionWrapper::step_count)
      .def("get_state_dict", &GameSessionWrapper::get_state_dict)
      .def("get_public_state_dict", &GameSessionWrapper::get_public_state_dict,
           py::arg("viewer"),
           "State dict as seat `viewer` may see it: leaves that depend on "
           "slots hidden from the viewer are None.")
      .def("seat_sees_more_than", &GameSessionWrapper::seat_sees_more_than,
           py::arg("seat"), py::arg("viewer"))
      .def("_hidden_slots", &GameSessionWrapper::_hidden_slots, py::arg("viewer"))
      .def("_read_field", &GameSessionWrapper::_read_field,
           py::arg("name"), py::arg("idx"))
      .def("get_action_info", &GameSessionWrapper::get_action_info)
      .def("apply_public_snapshot", &GameSessionWrapper::apply_public_snapshot,
           py::arg("snapshot"), py::arg("receiver_seat"))
      .def("get_legal_actions", &GameSessionWrapper::get_legal_actions)
      .def("get_all_legal_actions", &GameSessionWrapper::get_all_legal_actions)
      .def("apply_action", &GameSessionWrapper::apply_action)
      .def("apply_action_with_trace", &GameSessionWrapper::apply_action_with_trace,
           py::arg("action"), py::arg("perspective"))
      .def("extract_initial_observation",
           &GameSessionWrapper::extract_initial_observation,
           py::arg("perspective"))
      .def("load_external_state", &GameSessionWrapper::load_external_state,
           py::arg("json"))
      .def("external_options", &GameSessionWrapper::external_options)
      .def("apply_observation", &GameSessionWrapper::apply_observation,
           py::arg("action"),
           py::arg("events") = py::list(),
           py::arg("public_snapshot") = py::dict())
      .def("apply_initial_observation", &GameSessionWrapper::apply_initial_observation,
           py::arg("perspective_player"), py::arg("initial_observation"))
      .def("_encode", &GameSessionWrapper::_encode, py::arg("perspective"),
           py::arg("use_tracker") = false,
           "Test hook: encoder features + legal mask of the session state.")
      .def("_force_write_field", &GameSessionWrapper::_force_write_field,
           py::arg("name"), py::arg("idx"), py::arg("value"),
           "Test-only escape hatch: write a single schema slot directly. "
           "Not for production AI pipeline code.")
      .def("_debug_do_undo_roundtrip",
           &GameSessionWrapper::_debug_do_undo_roundtrip,
           py::arg("nested") = 2)
      .def("get_belief_snapshot", &GameSessionWrapper::get_belief_snapshot)
      .def("belief_features", &GameSessionWrapper::belief_features, py::arg("perspective"))
      .def("get_ai_action", &GameSessionWrapper::get_ai_action,
           py::arg("simulations") = 200,
           py::arg("temperature") = 0.0,
           py::arg("c_puct") = 1.4f,
           py::arg("cover_root_edges") = false,
           py::arg("opponent_selection") = std::string("puct"),
           py::arg("temperature_initial") = -1.0,
           py::arg("temperature_final") = -1.0,
           py::arg("temperature_halflife_plies") = 0.0,
           py::arg("world_cap") = 0,
           py::arg("dirichlet_alpha") = 0.0,
           py::arg("dirichlet_epsilon") = 0.0,
           py::arg("dirichlet_on_first_n_plies") = 0,
           py::arg("top_k") = 0,
           py::arg("fpu_reduction") = py::none(),
           py::arg("uct2_arrival_visits").noconvert() = true,
           py::arg("time_limit_ms") = 0.0,
           py::arg("leaf_batch_size") = 1,
           py::arg("search") = py::dict(),
           py::arg("opponent_mmd_tau") = 0.20f,
           py::arg("opponent_mmd_shrink") = 4.0f)
      .def("get_heuristic_action", &GameSessionWrapper::get_heuristic_action,
           py::arg("selector"),
           py::arg("temperature") = 0.0)
      .def("configure_tail_solve", &GameSessionWrapper::configure_tail_solve,
           py::arg("enabled"),
           py::arg("depth_limit") = 10,
           py::arg("node_budget") = 200000LL,
           py::arg("auxiliary_weight") = 0.0f)
      .def("apply_ai_action", &GameSessionWrapper::apply_ai_action,
           py::arg("simulations") = 200,
           py::arg("temperature") = 0.0)
      .def("_debug_run_mcts_with_sim_traces",
           &GameSessionWrapper::_debug_run_mcts_with_sim_traces,
           py::arg("simulations") = 16)
      .def("_debug_run_mcts_with_edge_traces",
           &GameSessionWrapper::_debug_run_mcts_with_edge_traces,
           py::arg("simulations") = 16,
           py::arg("uct2_arrival_visits") = true,
           py::arg("leaf_batch_size") = 1)
      .def("solve_endgame", &GameSessionWrapper::solve_endgame,
           py::arg("max_bag_tiles") = 4,
           py::arg("time_limit_ms") = 3000.0,
           py::arg("node_budget") = 0LL,
           py::arg("num_threads") = 0,
           py::arg("tie_as_draw") = false,
           py::arg("compute_margin") = true);
}

}  // namespace dinoboard_py
