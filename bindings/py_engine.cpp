#include "py_common.h"

namespace dinoboard_py {
namespace {

py::dict encode_state_for_perspective_py(
    const std::string& game_id,
    std::uint64_t seed,
    int encode_player,
    int tracker_perspective,
    py::list event_actions) {
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  if (encode_player < 0 || encode_player >= bundle.state->num_players()) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error("encode_state_for_perspective: encode_player out of range");
  }

  // Drive both bundle.state (truth) and bundle.belief_tracker (perspective
  // observer) forward by replaying actions. This populates tracker's
  // known_hand from real public events (e.g. Priest reveals) without us
  // synthesizing event payloads by hand.
  bool tracker_init_done = false;
  if (bundle.belief_tracker && tracker_perspective >= 0) {
    tracker_init(*bundle.belief_tracker, bundle, *bundle.state, tracker_perspective);
    tracker_init_done = true;
  }

  py::gil_scoped_acquire acquire_for_list;
  std::vector<std::pair<int, ActionId>> pairs;
  pairs.reserve(py::len(event_actions));
  for (auto h : event_actions) {
    auto t = h.cast<py::tuple>();
    pairs.emplace_back(t[0].cast<int>(), t[1].cast<ActionId>());
  }
  py::gil_scoped_release release2;

  std::mt19937_64 step_rng(
      board_ai::rng::derive_subseed(seed, "py_engine.encode_replay_step"));
  for (const auto& [actor, action] : pairs) {
    auto before = bundle.state->clone_state();
    bundle.rules->do_action_fast(*bundle.state, action, step_rng);
    if (tracker_init_done && bundle.public_event_extractor) {
      auto ev = bundle.public_event_extractor(*before, action, *bundle.state, tracker_perspective);
      bundle.belief_tracker->observe_public_event(
          actor, bundle.rules->public_action(*before, action), ev.events);
    }
  }

  std::vector<float> features;
  auto masked = make_masked_state(*bundle.state,
                                  bundle.state->schema_ref(), encode_player);
  bundle.encoder->encode_features(*masked, encode_player,
                                  bundle.belief_tracker.get(), &features);

  py::gil_scoped_acquire acquire;
  py::dict out;
  out["features"] = features;
  out["tracker_perspective"] =
      bundle.belief_tracker ? tracker_perspective : -1;
  return out;
}

py::dict encode_state_py(
    const std::string& game_id,
    std::uint64_t seed) {
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  const int player = bundle.state->current_player();
  const auto legal = bundle.rules->legal_actions(*bundle.state);

  std::vector<float> features;
  std::vector<float> legal_mask;
  bundle.encoder->encode(*bundle.state, player, bundle.belief_tracker.get(), legal, &features, &legal_mask);

  const bool is_terminal = bundle.state->is_terminal();
  const int action_space = bundle.encoder->action_space();
  const int feature_dim = bundle.encoder->feature_dim();

  py::gil_scoped_acquire acquire;
  py::dict out;
  out["features"] = features;
  out["legal_mask"] = legal_mask;
  out["legal_actions"] = legal;
  out["current_player"] = player;
  out["is_terminal"] = is_terminal;
  out["action_space"] = action_space;
  out["feature_dim"] = feature_dim;
  return out;
}

py::dict tail_solve_py(
    const std::string& game_id,
    std::uint64_t seed,
    int perspective_player,
    int depth_limit,
    std::int64_t node_budget) {
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  if (!bundle.tail_solver) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error("tail_solve: game '" + game_id + "' has no tail_solver registered");
  }

  search::TailSolveConfig cfg{};
  cfg.depth_limit = depth_limit;
  cfg.node_budget = node_budget;
  // The standalone tail_solve binding is a test-only correctness probe; it
  // intentionally leaves speed/margin tiebreaks at zero so tests assert raw
  // win/loss/draw values, not bonuses. Production paths (selfplay/arena/eval)
  // pass their own weights via run_*_match.

  auto ts = bundle.tail_solver->solve(
      *bundle.state, *bundle.rules, *bundle.value_model,
      perspective_player, cfg);

  py::gil_scoped_acquire acquire;
  py::dict out;
  out["value"] = ts.value;
  out["best_action"] = ts.best_action;
  out["nodes_searched"] = ts.nodes_searched;
  out["elapsed_ms"] = ts.elapsed_ms;
  out["budget_exceeded"] = ts.budget_exceeded;
  return out;
}



py::dict test_belief_tracker_py(
    const std::string& game_id,
    std::uint64_t seed,
    int plies,
    int randomize_trials) {
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  if (!bundle.belief_tracker) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error("test_belief_tracker: game must have belief_tracker");
  }

  auto state = bundle.state->clone_state();
  IBeliefTracker* bt = bundle.belief_tracker.get();
  tracker_init(*bt, bundle, *state, 0);

  std::mt19937_64 action_rng(seed);
  std::mt19937_64 step_rng(
      board_ai::rng::derive_subseed(seed, "test_belief_tracker.gt_step"));
  int actual_plies = 0;
  for (int i = 0; i < plies && !state->is_terminal(); ++i) {
    auto legal = bundle.rules->legal_actions(*state);
    if (legal.empty()) break;
    const size_t idx = action_rng() % legal.size();
    ActionId chosen = legal[idx];
    auto state_before = state->clone_state();
    bundle.rules->do_action_fast(*state, chosen, step_rng);
    tracker_observe(*bt, bundle, *state_before, chosen, *state, 0);
    actual_plies += 1;
  }

  auto extract_deck_ids = [&](const IGameState& gs) -> std::vector<int> {
    if (!bundle.state_serializer) return {};
    auto m = bundle.state_serializer(gs);
    std::vector<int> result;
    auto it = m.find("_test_all_deck_ids");
    if (it != m.end()) {
      result = std::any_cast<std::vector<int>>(it->second);
    }
    return result;
  };

  auto extract_tableau_ids = [&](const IGameState& gs) -> std::vector<int> {
    if (!bundle.state_serializer) return {};
    auto m = bundle.state_serializer(gs);
    std::vector<int> result;
    auto it = m.find("_test_tableau_ids");
    if (it != m.end()) {
      result = std::any_cast<std::vector<int>>(it->second);
    }
    return result;
  };

  std::vector<int> original_deck = extract_deck_ids(*state);
  std::vector<int> tableau_ids = extract_tableau_ids(*state);

  AnyMap belief_snapshot = bt->serialize();
  AnyMap original_state_map;
  if (bundle.state_serializer) {
    original_state_map = bundle.state_serializer(*state);
  }

  // Observer-perspective hash before / after each randomize_unseen: lets
  // tests assert that sampling leaves every observer-visible slot untouched.
  const std::uint64_t original_hash = state->state_hash_for_perspective(0);
  std::vector<std::uint64_t> trial_hashes;
  std::vector<std::vector<int>> trial_decks;
  std::vector<AnyMap> trial_state_maps;
  trial_decks.reserve(static_cast<size_t>(randomize_trials));
  trial_state_maps.reserve(static_cast<size_t>(randomize_trials));
  for (int t = 0; t < randomize_trials; ++t) {
    auto clone = state->clone_state();
    std::mt19937_64 trial_rng(board_ai::rng::derive_subseed(
        seed, "test_belief_tracker.trial", static_cast<std::uint64_t>(t + 1)));
    bt->randomize_unseen(*clone, /*observer=*/0, trial_rng);
    trial_hashes.push_back(clone->state_hash_for_perspective(0));
    trial_decks.push_back(extract_deck_ids(*clone));
    if (bundle.state_serializer) {
      trial_state_maps.push_back(bundle.state_serializer(*clone));
    } else {
      trial_state_maps.push_back({});
    }
  }

  py::gil_scoped_acquire acquire;
  py::dict out;
  out["plies"] = actual_plies;
  out["original_deck"] = original_deck;
  out["tableau_cards"] = tableau_ids;
  py::list trials;
  for (const auto& d : trial_decks) {
    trials.append(py::cast(d));
  }
  out["trial_decks"] = trials;
  out["original_hash"] = original_hash;
  out["trial_hashes"] = trial_hashes;

  py::dict bs;
  for (const auto& [k, v] : belief_snapshot) bs[py::cast(k)] = any_to_py(v);
  out["belief_snapshot"] = bs;

  py::dict orig_state;
  for (const auto& [k, v] : original_state_map) orig_state[py::cast(k)] = any_to_py(v);
  out["original_state"] = orig_state;

  py::list trial_states;
  for (const auto& m : trial_state_maps) {
    py::dict d;
    for (const auto& [k, v] : m) d[py::cast(k)] = any_to_py(v);
    trial_states.append(d);
  }
  out["trial_states"] = trial_states;
  return out;
}


}  // namespace
}  // namespace dinoboard_py

PYBIND11_MODULE(dinoboard_engine, m) {
  m.doc() = "DinoBoard C++ engine bindings";
  using namespace dinoboard_py;

  register_selfplay_bindings(m);
  register_arena_eval_bindings(m);

  m.def("encode_state", &encode_state_py,
      py::arg("game_id"),
      py::arg("seed") = 0xC0FFEE);

  m.def("encode_state_for_perspective", &encode_state_for_perspective_py,
      py::arg("game_id"),
      py::arg("seed") = 0xC0FFEE,
      py::arg("encode_player") = 0,
      py::arg("tracker_perspective") = -1,
      py::arg("event_actions") = py::list());

  m.def("tail_solve", &tail_solve_py,
      py::arg("game_id"),
      py::arg("seed"),
      py::arg("perspective_player") = 0,
      py::arg("depth_limit") = 10,
      py::arg("node_budget") = 200000LL);

  m.def("test_belief_tracker", &test_belief_tracker_py,
      py::arg("game_id"),
      py::arg("seed"),
      py::arg("plies") = 20,
      py::arg("randomize_trials") = 10);

  m.def("game_metadata", [](const std::string& game_id) -> py::dict {
    py::gil_scoped_release release;
    auto bundle = GameRegistry::instance().create_game(game_id, 0);
    const int num_players = bundle.state->num_players();
    const int action_space = bundle.encoder->action_space();
    const int feature_dim = bundle.encoder->feature_dim();
    const bool has_public_state_applier = static_cast<bool>(bundle.public_state_applier);
    const bool has_tail_solver = static_cast<bool>(bundle.tail_solver);
    const bool has_tail_solve_trigger = static_cast<bool>(bundle.tail_solve_trigger);
    const bool has_final_score_extractor = static_cast<bool>(bundle.final_score_extractor);
    const int score_breakdown_categories =
        bundle.final_score_breakdown_extractor ? bundle.score_breakdown_categories : 0;
    const bool has_belief_extractor =
        static_cast<bool>(bundle.belief_feature_extractor);
    const int belief_feature_dim =
        has_belief_extractor ? bundle.belief_feature_extractor->feature_dim() : 0;
    const int belief_logit_count =
        has_belief_extractor ? bundle.belief_feature_extractor->output_logit_count()
                             : 0;
    py::gil_scoped_acquire acquire;
    py::dict out;
    out["num_players"] = num_players;
    out["action_space"] = action_space;
    out["feature_dim"] = feature_dim;
    // Capability flag: snapshot-path games register a public_state_applier;
    // fully-public games (tictactoe, quoridor) don't. An external caller uses
    // this to choose between the action_id-only path and the full
    // apply_observation path. extract_initial_observation /
    // apply_initial_observation are walker-driven and available for every
    // game, so no separate has_initial_observation_applier flag is needed.
    out["has_public_state_applier"] = has_public_state_applier;
    out["has_tail_solver"] = has_tail_solver;
    out["has_tail_solve_trigger"] = has_tail_solve_trigger;
    out["has_final_score_extractor"] = has_final_score_extractor;
    out["score_breakdown_categories"] = score_breakdown_categories;
    out["has_belief_extractor"] = has_belief_extractor;
    out["belief_feature_dim"] = belief_feature_dim;
    out["belief_logit_count"] = belief_logit_count;
    if (has_belief_extractor) {
      const BeliefEntityLayout bl = bundle.belief_feature_extractor->entity_layout();
      if (bl.entities > 0) {
        if (bl.global_dim + bl.entities * bl.entity_dim != belief_feature_dim || bl.entities != belief_logit_count) {
          throw std::logic_error("game_metadata: belief entity layout disagrees with feature_dim / logit count");
        }
        py::dict layout;
        layout["global_dim"] = bl.global_dim;
        layout["entities"] = bl.entities;
        layout["entity_dim"] = bl.entity_dim;
        out["belief_entity_layout"] = layout;
      }
      const BeliefSequenceLayout sl = bundle.belief_feature_extractor->sequence_layout();
      if (sl.classes > 0) {
        if (sl.classes != belief_logit_count || sl.segments <= 0) {
          throw std::logic_error("game_metadata: belief sequence layout disagrees with the logit count");
        }
        if (!sl.class_groups.empty() && static_cast<int>(sl.class_groups.size()) != sl.classes) {
          throw std::logic_error("game_metadata: belief sequence class_groups disagrees with classes");
        }
        py::dict layout;
        layout["classes"] = sl.classes;
        layout["segments"] = sl.segments;
        layout["prefix_dim"] = belief_sequence::prefix_dim(sl);
        if (!sl.class_groups.empty()) {
          layout["class_groups"] = sl.class_groups;
        }
        out["belief_sequence_layout"] = layout;
      }
    }
    if (const TokenLayout* tl = bundle.encoder->token_layout()) {
      py::dict layout;
      layout["num_tokens"] = tl->num_tokens;
      layout["token_dim"] = tl->token_dim;
      layout["num_token_types"] = tl->num_token_types;
      layout["num_entity_ids"] = tl->num_entity_ids;
      layout["num_pointer_heads"] = tl->num_pointer_heads;
      layout["token_types"] = tl->token_types;
      layout["action_token"] = tl->action_token;
      layout["action_head"] = tl->action_head;
      layout["num_anchor_ids"] = tl->num_anchor_ids;
      layout["anchor_action"] = tl->anchor_action;
      layout["variable_tokens"] = tl->variable_tokens;
      layout["token_positions"] = tl->token_positions;
      layout["relation_key_column"] = tl->relation_key_column;
      layout["relation_link_column"] = tl->relation_link_column;
      layout["relation_link_count"] = tl->relation_link_count;
      layout["relation_max_id"] = tl->relation_max_id;
      layout["graph_sparse_mask"] = tl->graph_sparse_mask;
      layout["global_token_types"] = tl->global_token_types;
      layout["graph_sparse_hex_radius"] = tl->graph_sparse_hex_radius;
      out["token_layout"] = layout;
    } else {
      out["token_layout"] = py::none();
    }
    return out;
  }, py::arg("game_id"));

  // The encoder's board symmetries (IFeatureEncoder::symmetries, see
  // EncoderSymmetry) for training-time augmentation; [] if it has none.
  m.def("encoder_symmetries", [](const std::string& game_id) -> py::list {
    std::vector<EncoderSymmetry> syms;
    {
      py::gil_scoped_release release;
      syms = GameRegistry::instance().create_game(game_id, 0).encoder->symmetries();
    }
    py::list out;
    for (const auto& s : syms) {
      py::dict d;
      d["feature_map"] = s.feature_map;
      d["anchor_map"] = s.anchor_map;
      d["position_affine"] = std::vector<int>(s.position_affine.begin(), s.position_affine.end());
      d["column_map"] = s.column_map;
      d["action_map"] = s.action_map;
      out.append(d);
    }
    return out;
  }, py::arg("game_id"));

  // Number of sample-dependent board symmetries of the encoder
  // (IFeatureEncoder::sample_symmetry_count); 0 if it has none.
  m.def("encoder_sample_symmetry_count", [](const std::string& game_id) -> int {
    py::gil_scoped_release release;
    return GameRegistry::instance().create_game(game_id, 0).encoder->sample_symmetry_count();
  }, py::arg("game_id"));

  // IFeatureEncoder::apply_sample_symmetry over a batch: symmetry sym[i] is
  // applied to row i of `features` ([B, W] float32; variable token rows
  // padded with all-zero tokens) and to row i of every array in
  // `action_rows` ([B, action_space] float32). Returns new arrays
  // (features, [action rows]); the inputs are not modified.
  m.def("apply_sample_symmetries", [](const std::string& game_id,
                                      py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> sym,
                                      py::array_t<float, py::array::c_style | py::array::forcecast> features,
                                      std::vector<py::array_t<float, py::array::c_style | py::array::forcecast>>
                                          action_rows) -> py::tuple {
    if (sym.ndim() != 1 || features.ndim() != 2 || features.shape(0) != sym.shape(0)) {
      throw std::invalid_argument("apply_sample_symmetries: sym must be [B] and features [B, W]");
    }
    const auto batch = static_cast<std::size_t>(sym.shape(0));
    const auto width = static_cast<std::size_t>(features.shape(1));
    py::array_t<float> out_features({features.shape(0), features.shape(1)});
    std::copy(features.data(), features.data() + batch * width, out_features.mutable_data());
    std::vector<py::array_t<float>> out_rows;
    std::vector<float*> row_data;
    std::size_t action_space = 0;
    for (const auto& rows : action_rows) {
      if (rows.ndim() != 2 || rows.shape(0) != sym.shape(0) ||
          (!out_rows.empty() && static_cast<std::size_t>(rows.shape(1)) != action_space)) {
        throw std::invalid_argument("apply_sample_symmetries: every action array must be [B, action_space]");
      }
      action_space = static_cast<std::size_t>(rows.shape(1));
      out_rows.emplace_back(std::vector<py::ssize_t>{rows.shape(0), rows.shape(1)});
      std::copy(rows.data(), rows.data() + batch * action_space, out_rows.back().mutable_data());
      row_data.push_back(out_rows.back().mutable_data());
    }
    const std::int64_t* g = sym.data();
    float* feature_data = out_features.mutable_data();
    {
      py::gil_scoped_release release;
      const GameBundle bundle = GameRegistry::instance().create_game(game_id, 0);
      const IFeatureEncoder& encoder = *bundle.encoder;
      const int count = encoder.sample_symmetry_count();
      if (count < 2) {
        throw std::invalid_argument("apply_sample_symmetries: the encoder of '" + game_id +
                                    "' has no sample-dependent symmetries");
      }
      if (!row_data.empty() && action_space != static_cast<std::size_t>(encoder.action_space())) {
        throw std::invalid_argument("apply_sample_symmetries: action arrays must have action_space columns");
      }
      std::vector<float*> rows(row_data.size());
      for (std::size_t i = 0; i < batch; ++i) {
        if (g[i] < 0 || g[i] >= count) throw std::invalid_argument("apply_sample_symmetries: symmetry out of range");
        // Variable token rows end in all-zero padding tokens the encoder
        // skips; the row is passed whole.
        for (std::size_t k = 0; k < row_data.size(); ++k) rows[k] = row_data[k] + i * action_space;
        encoder.apply_sample_symmetry(static_cast<int>(g[i]), feature_data + i * width, width, rows.data(),
                                      static_cast<int>(rows.size()));
      }
    }
    return py::make_tuple(out_features, out_rows);
  }, py::arg("game_id"), py::arg("sym"), py::arg("features"), py::arg("action_rows"));

  // Resolved settings of a registered heuristic, read from the object the
  // engine actually instantiates (not from heuristic.json), so benchmark
  // logs can state what the heuristic opponent searches with. "mcts_pv"
  // entries report the NetMctsConfig their pick() uses; anything else is an
  // opaque C++ rule and reports only its type.
  m.def("heuristic_settings", [](const std::string& game_id,
                                 const std::string& name) -> py::dict {
    std::unique_ptr<GameBundle> bundle;
    {
      py::gil_scoped_release release;
      bundle = std::make_unique<GameBundle>(
          GameRegistry::instance().create_game(game_id, 0));
    }
    if (name.empty() || !bundle->heuristics.has(name)) {
      throw std::runtime_error(
          "heuristic_settings: heuristic '" + name +
          "' not registered for game '" + game_id + "'");
    }
    const board_ai::IHeuristic& h = bundle->heuristics.get(name);
    py::dict out;
    out["name"] = name;
    const auto* pvh =
        dynamic_cast<const board_ai::heuristic::MctsPVHeuristic*>(&h);
    if (!pvh) {
      out["type"] = "rule";
      return out;
    }
    const search::NetMctsConfig cfg = pvh->search_config();
    // float -> double would print 1.6f as 1.600000023841858.
    auto as_config_number = [](float x) {
      return std::round(static_cast<double>(x) * 1e6) / 1e6;
    };
    out["type"] = "mcts_pv";
    out["model_path"] = pvh->model_path_hint();
    out["simulations"] = cfg.simulations;
    out["world_cap"] = cfg.world_cap;
    out["c_puct"] = as_config_number(cfg.c_puct);
    if (cfg.fpu_reduction) {
      out["fpu_reduction"] = as_config_number(*cfg.fpu_reduction);
    } else {
      out["fpu_reduction"] = py::none();
    }
    out["uct2_arrival_visits"] = cfg.uct2_arrival_visits;
    out["tail_solve_enabled"] = cfg.tail_solve_enabled;
    out["opponent_selection"] = opponent_selection_name(cfg.opponent_selection);
    out["opponent_mmd_tau"] = as_config_number(cfg.opponent_mmd_tau);
    out["opponent_mmd_shrink"] = as_config_number(cfg.opponent_mmd_shrink);
    out["leaf_batch_size"] = cfg.leaf_batch_size;
    return out;
  }, py::arg("game_id"), py::arg("name"));

  m.def("gumbel_considered_visit_sequence", &search::gumbel_considered_visit_sequence,
        py::arg("num_considered"), py::arg("num_simulations"));

  m.def("list_search_algorithms", []() -> std::vector<std::string> {
    return search::list_search_algorithms();
  });

  m.def("available_games", []() -> std::vector<std::string> {
    py::gil_scoped_release release;
    return GameRegistry::instance().game_ids();
  });

  // GameBundle::external_rules_switch: follow the game's other engine where
  // it departs from the rulebook, for every session in this process.
  m.def("set_external_rules", [](const std::string& game_id, bool enabled) {
    py::gil_scoped_release release;
    GameBundle bundle = GameRegistry::instance().create_game(game_id, 0);
    if (!bundle.external_rules_switch) {
      throw std::runtime_error("set_external_rules: game '" + game_id +
                               "' registers no external_rules_switch");
    }
    bundle.external_rules_switch(enabled);
  }, py::arg("game_id"), py::arg("enabled"));

  // GameBundle::forced_hold_switch: stop at single-option decisions, in the calling thread.
  m.def("set_forced_hold", [](const std::string& game_id, bool enabled) {
    GameBundle bundle = GameRegistry::instance().create_game(game_id, 0);
    if (!bundle.forced_hold_switch) {
      throw std::runtime_error("set_forced_hold: game '" + game_id + "' registers no forced_hold_switch");
    }
    bundle.forced_hold_switch(enabled);
  }, py::arg("game_id"), py::arg("enabled"));

  // Autoregressive belief (engine/core/belief_sequence.h): the training rows
  // of a batch of positions. pool [B, classes] and hands [B, segments,
  // classes] are the label extractor's `remaining` and `hand_counts`. Every
  // step of every true hand becomes a row: "prefix" [R, prefix_dim] (the
  // net's second input, next to the position features), "log_prior" [R, classes] (the
  // next element's log-probability under a uniform deal, -inf where it
  // cannot come next; the net's logits are added to it), "target" [R] and
  // "position" [R] (the row's index in the batch).
  m.def("belief_sequence_training_rows",
        [](int classes, int segments, py::array_t<int, py::array::c_style | py::array::forcecast> pool,
           py::array_t<int, py::array::c_style | py::array::forcecast> hands,
           const std::vector<int>& class_groups) {
    if (pool.ndim() != 2 || hands.ndim() != 3 || pool.shape(0) != hands.shape(0) || pool.shape(1) != classes ||
        hands.shape(1) != segments || hands.shape(2) != classes) {
      throw std::invalid_argument("belief_sequence_training_rows: expected pool [B, classes] and hands [B, segments, classes]");
    }
    if (!class_groups.empty() && static_cast<int>(class_groups.size()) != classes) {
      throw std::invalid_argument("belief_sequence_training_rows: expected empty class_groups or length == classes");
    }
    const BeliefSequenceLayout layout{classes, segments, class_groups};
    const py::ssize_t batch = pool.shape(0);
    const int* pool_data = pool.data();
    const int* hand_data = hands.data();
    belief_sequence::TrainingRows rows;
    std::vector<std::int64_t> position;
    {
      py::gil_scoped_release release;
      std::vector<int> p(static_cast<std::size_t>(classes));
      std::vector<std::vector<int>> h(static_cast<std::size_t>(segments), std::vector<int>(static_cast<std::size_t>(classes)));
      for (py::ssize_t b = 0; b < batch; ++b) {
        p.assign(pool_data + b * classes, pool_data + (b + 1) * classes);
        for (int s = 0; s < segments; ++s) {
          const int* first = hand_data + (b * segments + s) * classes;
          h[static_cast<std::size_t>(s)].assign(first, first + classes);
        }
        const std::size_t before = rows.target.size();
        belief_sequence::append_training_rows(layout, p, h, &rows, class_groups);
        position.insert(position.end(), rows.target.size() - before, static_cast<std::int64_t>(b));
      }
    }
    const py::ssize_t n = static_cast<py::ssize_t>(rows.target.size());
    const py::ssize_t pd = belief_sequence::prefix_dim(layout);
    py::array_t<float> prefix({n, pd});
    std::copy(rows.prefix.begin(), rows.prefix.end(), prefix.mutable_data());
    py::array_t<float> log_prior({n, static_cast<py::ssize_t>(classes)});
    std::copy(rows.log_prior.begin(), rows.log_prior.end(), log_prior.mutable_data());
    py::array_t<std::int64_t> target(n);
    std::copy(rows.target.begin(), rows.target.end(), target.mutable_data());
    py::dict out;
    out["prefix"] = prefix;
    out["log_prior"] = log_prior;
    out["target"] = target;
    out["position"] = to_ndarray(position);
    return out;
  }, py::arg("classes"), py::arg("segments"), py::arg("pool"), py::arg("hands"),
     py::arg("class_groups") = std::vector<int>{});

  // Samples hands the way a tracker does (belief_sequence::sample), for
  // tests: from the belief model at `model_path` given the position
  // `features`, or with an empty path from fixed `logits` (the same for
  // every step). Returns [n][segments][classes ascending].
  m.def("belief_sequence_sample",
        [](int classes, int segments, const std::vector<int>& pool, const std::vector<int>& sizes, int n,
           std::uint64_t seed, const std::vector<float>& logits, const std::string& model_path,
           const std::vector<float>& features) {
    py::gil_scoped_release release;
    const BeliefSequenceLayout layout{classes, segments};
    std::mt19937_64 rng(seed);
    if (!model_path.empty()) {
      const infer::OnnxBeliefEvaluator evaluator(model_path);
      return belief_sequence::sample(layout, {pool, sizes}, features, evaluator, n, rng);
    }
    class Fixed final : public IBeliefEvaluator {
     public:
      explicit Fixed(std::vector<float> logits) : logits_(std::move(logits)) {}
      bool evaluate(const std::vector<float>&, std::vector<float>*) const override {
        throw std::logic_error("belief_sequence_sample: the sampler runs evaluate_steps");
      }
      void evaluate_steps(const std::vector<float>&, const std::vector<float>&, int rows,
                          std::vector<float>* out) const override {
        out->clear();
        for (int r = 0; r < rows; ++r) out->insert(out->end(), logits_.begin(), logits_.end());
      }

     private:
      std::vector<float> logits_;
    };
    return belief_sequence::sample(layout, {pool, sizes}, features, Fixed(logits), n, rng);
  }, py::arg("classes"), py::arg("segments"), py::arg("pool"), py::arg("sizes"), py::arg("n"), py::arg("seed"),
     py::arg("logits") = std::vector<float>{}, py::arg("model_path") = std::string(""),
     py::arg("features") = std::vector<float>{});

  // GameBundle::external_rules_query: a rule question about a state in the other engine's layout.
  m.def("external_rules_query", [](const std::string& game_id, const std::string& state_json,
                                   const std::string& question) {
    static std::mutex mu;
    static std::map<std::string, ExternalRulesQuery> queries;  // building a bundle per question is slow
    ExternalRulesQuery query;
    {
      std::lock_guard<std::mutex> lock(mu);
      auto it = queries.find(game_id);
      if (it == queries.end()) {
        GameBundle bundle = GameRegistry::instance().create_game(game_id, 0);
        if (!bundle.external_rules_query) {
          throw std::runtime_error("external_rules_query: game '" + game_id + "' registers no external_rules_query");
        }
        it = queries.emplace(game_id, bundle.external_rules_query).first;
      }
      query = it->second;
    }
    return query(state_json, question);
  }, py::arg("game_id"), py::arg("state_json"), py::arg("question"));

  // GameBundle::external_host_factory: the game refereed here on its other engine's board.
  py::class_<IExternalHost>(m, "ExternalHost")
      .def(py::init([](const std::string& game_id, std::uint64_t seed, const std::string& setup) {
             GameBundle bundle = GameRegistry::instance().create_game(game_id, 0);
             if (!bundle.external_host_factory) {
               throw std::runtime_error("ExternalHost: game '" + game_id + "' registers no external_host_factory");
             }
             return bundle.external_host_factory(seed, setup);
           }),
           py::arg("game_id"), py::arg("seed"), py::arg("setup"))
      .def("clone", &IExternalHost::clone)
      .def_property_readonly("is_terminal", &IExternalHost::is_terminal)
      .def_property_readonly("to_move", &IExternalHost::to_move)
      .def_property_readonly("winners", &IExternalHost::winners)
      .def("options", &IExternalHost::options,
           "The pending decision as (option key JSON, option text) pairs, in the other engine's format.")
      .def("step", &IExternalHost::step, py::arg("key"))
      .def("state_json", &IExternalHost::state_json);

  register_session_bindings(m);
}
