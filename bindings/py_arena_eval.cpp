#include "py_common.h"

namespace dinoboard_py {
namespace {

inline std::string parse_seat_encoder_variant(
    const py::dict& d,
    const std::string& game_id,
    const std::string& where) {
  std::string enc_var;
  if (d.contains("encoder_variant") && !d["encoder_variant"].is_none()) {
    enc_var = d["encoder_variant"].cast<std::string>();
  }
  if (d.contains("variant") && !d["variant"].is_none()) {
    const std::string v = d["variant"].cast<std::string>();
    if (!enc_var.empty() && !v.empty() && enc_var != v) {
      throw std::invalid_argument(
          where + ": conflicting 'encoder_variant' ('" + enc_var +
          "') and 'variant' ('" + v + "')");
    }
    if (enc_var.empty()) enc_var = v;
  }
  if (enc_var == game_id) enc_var.clear();
  return enc_var;
}

inline const IFeatureEncoder* resolve_seat_encoder(
    const std::string& enc_var,
    const std::string& game_id,
    std::uint64_t seed,
    const GameBundle& master,
    std::unordered_map<std::string, board_ai::GameBundle>& extra_encoder_bundles,
    const char* fn_name) {
  if (enc_var.empty() || enc_var == game_id) {
    return master.encoder.get();
  }
  auto it = extra_encoder_bundles.find(enc_var);
  if (it == extra_encoder_bundles.end()) {
    auto eb = GameRegistry::instance().create_game(enc_var, seed);
    if (!eb.encoder) {
      throw std::invalid_argument(
          std::string(fn_name) + ": encoder_variant '" + enc_var +
          "' has no feature encoder");
    }
    if (!master.encoder ||
        eb.encoder->action_space() != master.encoder->action_space()) {
      const int master_as = master.encoder ? master.encoder->action_space() : -1;
      throw std::invalid_argument(
          std::string(fn_name) + ": encoder_variant '" + enc_var +
          "' action_space (" + std::to_string(eb.encoder->action_space()) +
          ") != game '" + game_id + "' action_space (" +
          std::to_string(master_as) + ")");
    }
    it = extra_encoder_bundles.emplace(enc_var, std::move(eb)).first;
  }
  return it->second.encoder.get();
}

py::dict run_arena_match_py(
    const std::string& game_id,
    std::uint64_t seed,
    const std::vector<std::string>& model_paths,
    const std::vector<int>& simulations_list,
    const std::vector<int>& world_cap_list,
    double temperature,
    int max_game_plies,
    bool tail_solve,
    int tail_solve_depth_limit,
    std::int64_t tail_solve_node_budget,
    float tail_solve_auxiliary_weight,
    const std::vector<std::string>& opponent_selection_list,
    const std::string& belief_model_path,
    const std::vector<py::dict>& seat_configs,
    bool safe_mode,
    int top_k) {
  // seat_configs is the per-seat "AI configuration" form. When non-empty
  // it is the authoritative source for every per-seat MCTS knob (model_path,
  // simulations, world_cap, temperature, opponent_selection, tail_solve_*).
  // When empty, fall back to the flat-parameter form for backward compat.
  const bool use_seat_configs = !seat_configs.empty();

  // Resolve effective per-seat knobs into stable C++ vectors before
  // releasing the GIL (we cannot touch py::dict without the GIL).
  const size_t n_seats = use_seat_configs ? seat_configs.size() : model_paths.size();
  if (n_seats == 0) {
    throw std::invalid_argument(
        "run_arena_match: seat_configs and model_paths both empty");
  }

  std::vector<std::string> sc_model_paths(n_seats);
  std::vector<int> sc_simulations(n_seats, 200);
  std::vector<int> sc_world_cap(n_seats, 0);
  std::vector<double> sc_temperature(n_seats, temperature);
  std::vector<std::string> sc_opponent_selection(n_seats, "puct");
  std::vector<float> sc_opp_mmd_tau(n_seats, 0.20f);
  std::vector<float> sc_opp_mmd_shrink(n_seats, 4.0f);
  std::vector<int> sc_tail_solve(n_seats, 0);
  std::vector<int> sc_ts_depth(n_seats, tail_solve_depth_limit);
  std::vector<std::int64_t> sc_ts_budget(n_seats, tail_solve_node_budget);
  std::vector<float> sc_ts_aux(n_seats, tail_solve_auxiliary_weight);
  std::vector<float> sc_c_puct(n_seats, 1.4f);
  std::vector<std::optional<float>> sc_fpu_reduction(n_seats);
  std::vector<bool> sc_uct2_arrival_visits(n_seats, true);
  std::vector<bool> sc_safe_mode(n_seats, safe_mode);
  std::vector<int> sc_top_k(n_seats, top_k);
  // Per-seat belief model paths: extracted from seat_configs before GIL
  // release. Falls back to the top-level belief_model_path.
  std::vector<std::string> sc_belief_paths(n_seats, belief_model_path);
  std::vector<std::string> sc_encoder_variants(n_seats);
  std::vector<SearchAlgorithmArgs> sc_search(n_seats);

  if (use_seat_configs) {
    for (size_t i = 0; i < n_seats; ++i) {
      const py::dict& d = seat_configs[i];
      if (!d.contains("model_path")) {
        throw std::invalid_argument(
            "run_arena_match: seat_configs[" + std::to_string(i) +
            "] missing required 'model_path'");
      }
      sc_model_paths[i] = d["model_path"].cast<std::string>();
      if (d.contains("simulations")) sc_simulations[i] = d["simulations"].cast<int>();
      if (d.contains("world_cap")) sc_world_cap[i] = d["world_cap"].cast<int>();
      if (d.contains("c_puct")) sc_c_puct[i] = d["c_puct"].cast<float>();
      if (d.contains("fpu_reduction")) sc_fpu_reduction[i] = d["fpu_reduction"].cast<std::optional<float>>();
      if (d.contains("uct2_arrival_visits")) sc_uct2_arrival_visits[i] = require_bool(d["uct2_arrival_visits"], "uct2_arrival_visits");
      if (d.contains("temperature")) sc_temperature[i] = d["temperature"].cast<double>();
      if (d.contains("opponent_selection")) sc_opponent_selection[i] = d["opponent_selection"].cast<std::string>();
      if (d.contains("opponent_mmd_tau") && !d["opponent_mmd_tau"].is_none()) {
        sc_opp_mmd_tau[i] = d["opponent_mmd_tau"].cast<float>();
      }
      if (d.contains("opponent_mmd_shrink") && !d["opponent_mmd_shrink"].is_none()) {
        sc_opp_mmd_shrink[i] = d["opponent_mmd_shrink"].cast<float>();
      }
      if (d.contains("tail_solve_enabled")) sc_tail_solve[i] = d["tail_solve_enabled"].cast<bool>() ? 1 : 0;
      if (d.contains("tail_solve_depth_limit")) sc_ts_depth[i] = d["tail_solve_depth_limit"].cast<int>();
      if (d.contains("tail_solve_node_budget")) sc_ts_budget[i] = d["tail_solve_node_budget"].cast<std::int64_t>();
      if (d.contains("tail_solve_auxiliary_weight")) sc_ts_aux[i] = d["tail_solve_auxiliary_weight"].cast<float>();
      if (d.contains("safe_mode")) sc_safe_mode[i] = d["safe_mode"].cast<bool>();
      if (d.contains("top_k")) sc_top_k[i] = d["top_k"].cast<int>();
      if (d.contains("belief_model_path")) sc_belief_paths[i] = d["belief_model_path"].cast<std::string>();
      sc_encoder_variants[i] = parse_seat_encoder_variant(
          d, game_id, "run_arena_match: seat_configs[" + std::to_string(i) + "]");
      sc_search[i] = parse_search_algorithm_args(d, arena_seat_reserved_keys());
    }
  } else {
    if (!opponent_selection_list.empty() &&
        opponent_selection_list.size() != model_paths.size()) {
      throw std::invalid_argument(
          "run_arena_match: opponent_selection_list size " +
          std::to_string(opponent_selection_list.size()) +
          " != model_paths size " + std::to_string(model_paths.size()));
    }
    for (size_t i = 0; i < n_seats; ++i) {
      sc_model_paths[i] = model_paths[i];
      if (i < simulations_list.size()) sc_simulations[i] = simulations_list[i];
      if (i < world_cap_list.size()) sc_world_cap[i] = world_cap_list[i];
      if (i < opponent_selection_list.size()) sc_opponent_selection[i] = opponent_selection_list[i];
      sc_tail_solve[i] = tail_solve ? 1 : 0;
      sc_safe_mode[i] = safe_mode;
    }
  }
  std::vector<search::OpponentSelection> opp_sel_per_player;
  opp_sel_per_player.reserve(n_seats);
  for (size_t i = 0; i < n_seats; ++i) {
    opp_sel_per_player.push_back(parse_opponent_selection_spec(
        sc_opponent_selection[i], &sc_opp_mmd_tau[i], &sc_opp_mmd_shrink[i]));
    validate_opponent_mmd_params(sc_opp_mmd_tau[i], sc_opp_mmd_shrink[i]);
  }
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  if (!belief_model_path.empty()) bundle.belief_model_path = belief_model_path;

  for (size_t i = 0; i < n_seats; ++i) {
    if (sc_model_paths[i].empty()) {
      py::gil_scoped_acquire acquire;
      throw std::invalid_argument(
          "run_arena_match: seat " + std::to_string(i) + " model_path must not be empty");
    }
  }

  std::unordered_map<std::string, board_ai::GameBundle> extra_encoder_bundles;
  std::vector<std::unique_ptr<infer::OnnxPolicyValueEvaluator>> evaluators;
  std::vector<const search::IPolicyValueEvaluator*> eval_ptrs;
  for (size_t i = 0; i < n_seats; ++i) {
    const IFeatureEncoder* enc_ptr = nullptr;
    try {
      enc_ptr = resolve_seat_encoder(
          sc_encoder_variants[i], game_id, seed, bundle,
          extra_encoder_bundles, "run_arena_match");
    } catch (...) {
      py::gil_scoped_acquire acquire;
      throw;
    }
    auto ev = std::make_unique<infer::OnnxPolicyValueEvaluator>(
        sc_model_paths[i], enc_ptr);
    if (!ev->is_ready()) {
      py::gil_scoped_acquire acquire;
      throw std::runtime_error(
          "run_arena_match: failed to load model_" + std::to_string(i) + ": " + ev->last_error());
    }
    eval_ptrs.push_back(ev.get());
    evaluators.push_back(std::move(ev));
  }

  std::vector<runtime::ArenaPlayerConfig> player_configs;
  for (size_t i = 0; i < n_seats; ++i) {
    runtime::ArenaPlayerConfig cfg{};
    cfg.simulations = sc_simulations[i];
    cfg.world_cap = sc_world_cap[i];
    cfg.c_puct = sc_c_puct[i];
    cfg.fpu_reduction = sc_fpu_reduction[i];
    cfg.uct2_arrival_visits = sc_uct2_arrival_visits[i];
    cfg.temperature = sc_temperature[i];
    cfg.opponent_selection = opp_sel_per_player[i];
    cfg.opponent_mmd_tau = sc_opp_mmd_tau[i];
    cfg.opponent_mmd_shrink = sc_opp_mmd_shrink[i];
    cfg.safe_mode = sc_safe_mode[i];
    cfg.top_k = sc_top_k[i];
    cfg.time_limit_ms = sc_search[i].time_limit_ms;
    cfg.search_spec = sc_search[i].spec;
    if (sc_tail_solve[i]) {
      if (!bundle.tail_solver) {
        py::gil_scoped_acquire acquire;
        throw std::invalid_argument(
            "run_arena_match: tail_solve_enabled=true but game " + game_id +
            " has no tail_solver registered.");
      }
      if (!bundle.tail_solve_trigger) {
        py::gil_scoped_acquire acquire;
        throw std::invalid_argument(
            "run_arena_match: tail_solve_enabled=true but game " + game_id +
            " has no tail_solve_trigger registered.");
      }
      cfg.tail_solve_enabled = true;
      cfg.tail_solve_config.depth_limit = sc_ts_depth[i];
      cfg.tail_solve_config.node_budget = sc_ts_budget[i];
      cfg.tail_solve_config.auxiliary_weight = sc_ts_aux[i];
      cfg.tail_solver = bundle.tail_solver.get();
      cfg.tail_solve_trigger = bundle.tail_solve_trigger;
    }
    player_configs.push_back(cfg);
  }

  IBeliefTracker* arena_bt = bundle.belief_tracker.get();
  const size_t n_eval = eval_ptrs.size();

  // Per-seat belief evaluators & feature extractors: dedup sessions by path,
  // and route each seat's belief extractor via its encoder_variant bundle so
  // mixed V1/V2 benchmarks feed each seat's belief ONNX its matching dim.
  std::unordered_map<std::string, std::unique_ptr<infer::OnnxBeliefEvaluator>>
      belief_eval_by_path;
  std::vector<const IBeliefEvaluator*> per_seat_belief_evals(n_seats, nullptr);
  std::vector<const IBeliefFeatureExtractor*> per_seat_belief_extractors(
      n_seats, nullptr);
  const IBeliefFeatureExtractor* belief_extractor_ptr = nullptr;
  for (size_t i = 0; i < n_seats; ++i) {
    const std::string& evar = sc_encoder_variants[i];
    const IBeliefFeatureExtractor* seat_ext =
        (evar.empty() || evar == game_id)
            ? bundle.belief_feature_extractor.get()
            : extra_encoder_bundles.at(evar).belief_feature_extractor.get();
    per_seat_belief_extractors[i] = seat_ext;
    if (!seat_ext) continue;
    const auto& bp = sc_belief_paths[i];
    if (bp.empty()) continue;
    auto it = belief_eval_by_path.find(bp);
    if (it != belief_eval_by_path.end()) {
      per_seat_belief_evals[i] = it->second.get();
    } else {
      auto ev = std::make_unique<infer::OnnxBeliefEvaluator>(bp);
      if (!ev->is_ready()) {
        py::gil_scoped_acquire acquire;
        throw std::runtime_error(
            "run_arena_match: failed to load belief model '" + bp +
            "' for seat " + std::to_string(i) + ": " + ev->last_error());
      }
      per_seat_belief_evals[i] = ev.get();
      belief_eval_by_path.emplace(bp, std::move(ev));
    }
    if (!belief_extractor_ptr) belief_extractor_ptr = seat_ext;
  }

  auto pp = create_per_seat_bundles(game_id, seed, bundle.state->num_players());

  auto result = runtime::run_arena_match(
      *bundle.state, *bundle.rules, *bundle.value_model,
      [&eval_ptrs, n_eval](int player) -> const search::IPolicyValueEvaluator& {
        return *eval_ptrs[static_cast<size_t>(player) % n_eval];
      },
      player_configs, max_game_plies, seed,
      arena_bt, bundle.adjudicator,
      bundle.public_event_extractor,
      pp.trackers,
      pp.states,
      bundle.public_state_applier,
      bundle.events_only_extractor,
      belief_extractor_ptr,
      per_seat_belief_evals,
      per_seat_belief_extractors);

  py::gil_scoped_acquire acquire;
  py::dict out;
  out["winner"] = result.winner;
  out["draw"] = result.draw;
  out["terminal_z_values"] = result.terminal_z_values;
  out["total_plies"] = result.total_plies;
  py::list actions;
  for (auto a : result.action_history) actions.append(static_cast<int>(a));
  out["action_history"] = actions;
  py::list ply_stats;
  for (const auto& ps : result.ply_stats) {
    py::dict d;
    d["simulations_done"] = ps.simulations_done;
    d["network_evaluations"] = ps.network_evaluations;
    d["search_ms"] = ps.search_ms;
    d["tail_solved"] = ps.tail_solved;
    d["tail_solve_value"] = ps.tail_solve_value;
    ply_stats.append(d);
  }
  out["ply_stats"] = ply_stats;
  return out;
}

// run_concurrent_arena_batch — Phase 2 batched/threaded version of
// run_arena_match for tools/eval_model.py. Spawns num_threads OS threads,
// each pulling tasks from a shared atomic counter. Tasks share a single
// EvaluatorPool so all distinct model_paths across all tasks dedup to one
// BatchedPolicyValueEvaluator each. providers (cpu / coreml / cuda) lets
// the entire batch hit GPU.
//
// Each task is a py::dict with the same shape run_arena_match accepts
// (seat_configs + seed + max_game_plies + belief_model_path), but the
// evaluator construction is hoisted into the shared pool here.
//
// Returns: { "results": [{winner, draw, total_plies, action_history, ...},
// ...], "stats": {...} } — same per-game shape as run_arena_match.
py::dict run_concurrent_arena_batch_py(
    const std::string& game_id,
    const std::vector<py::dict>& tasks,
    int num_threads,
    int max_game_plies,
    std::size_t batch_size,
    std::size_t batch_timeout_us,
    std::size_t max_queue_size,
    int intra_op_num_threads,
    int num_inference_threads,
    const std::vector<std::string>& providers,
    const std::vector<int>& devices,
    bool safe_mode) {
  if (tasks.empty()) {
    throw std::invalid_argument(
        "run_concurrent_arena_batch: tasks must not be empty");
  }
  if (num_threads <= 0) {
    throw std::invalid_argument(
        "run_concurrent_arena_batch: num_threads must be > 0");
  }

  // Pre-extract task data (need GIL for py::dict access). Each task carries
  // its own seed + per-seat configs. We dedup model paths across all tasks
  // into a single set up front so the EvaluatorPool warm-up can fail-fast
  // before threads spin up.
  struct TaskData {
    std::uint64_t seed = 0;
    std::vector<std::string> seat_model_paths;
    std::vector<int> seat_simulations;
    std::vector<int> seat_world_cap;
    std::vector<float> seat_c_puct;
    std::vector<std::optional<float>> seat_fpu_reduction;
    std::vector<bool> seat_uct2_arrival_visits;
    std::vector<double> seat_temperature;
    std::vector<std::string> seat_opp_selection;
    std::vector<search::OpponentSelection> seat_opp_selection_parsed;
    std::vector<float> seat_opp_mmd_tau;
    std::vector<float> seat_opp_mmd_shrink;
    std::vector<int> seat_tail_solve;
    std::vector<int> seat_ts_depth;
    std::vector<std::int64_t> seat_ts_budget;
    std::vector<float> seat_ts_aux;
    std::vector<bool> seat_safe_mode;
    std::vector<int> seat_top_k;
    std::vector<int> seat_leaf_batch;
    std::vector<SearchAlgorithmArgs> seat_search;
    std::string belief_model_path;
    // Per-seat belief model paths. Falls back to task-level belief_model_path.
    std::vector<std::string> seat_belief_paths;
    // Optional per-seat encoder variant ("" -> master.encoder.get()).
    std::vector<std::string> seat_encoder_variants;
  };
  std::vector<TaskData> task_data;
  task_data.reserve(tasks.size());
  std::vector<std::pair<std::string, std::string>> all_model_specs;
  std::unordered_set<std::string> seen_model_keys;
  std::unordered_set<std::string> all_belief_paths;
  for (size_t ti = 0; ti < tasks.size(); ++ti) {
    const py::dict& t = tasks[ti];
    TaskData td;
    if (!t.contains("seed")) {
      throw std::invalid_argument(
          "run_concurrent_arena_batch: tasks[" + std::to_string(ti) +
          "] missing 'seed'");
    }
    td.seed = t["seed"].cast<std::uint64_t>();
    if (t.contains("belief_model_path")) {
      td.belief_model_path = t["belief_model_path"].cast<std::string>();
    }
    if (!t.contains("seat_configs")) {
      throw std::invalid_argument(
          "run_concurrent_arena_batch: tasks[" + std::to_string(ti) +
          "] missing 'seat_configs'");
    }
    auto seats = t["seat_configs"].cast<std::vector<py::dict>>();
    const size_t n_seats = seats.size();
    if (n_seats == 0) {
      throw std::invalid_argument(
          "run_concurrent_arena_batch: tasks[" + std::to_string(ti) +
          "] seat_configs is empty");
    }
    td.seat_model_paths.resize(n_seats);
    td.seat_simulations.resize(n_seats, 200);
    td.seat_world_cap.resize(n_seats, 0);
    td.seat_c_puct.resize(n_seats, 1.4f);
    td.seat_fpu_reduction.resize(n_seats);
    td.seat_uct2_arrival_visits.resize(n_seats, true);
    td.seat_temperature.resize(n_seats, 0.0);
    td.seat_opp_selection.resize(n_seats, "puct");
    td.seat_opp_selection_parsed.resize(n_seats, search::OpponentSelection::kPuct);
    td.seat_opp_mmd_tau.resize(n_seats, 0.20f);
    td.seat_opp_mmd_shrink.resize(n_seats, 4.0f);
    td.seat_tail_solve.resize(n_seats, 0);
    td.seat_ts_depth.resize(n_seats, 5);
    td.seat_ts_budget.resize(n_seats, 10000000LL);
    td.seat_ts_aux.resize(n_seats, 0.0f);
    td.seat_safe_mode.resize(n_seats, safe_mode);
    td.seat_top_k.resize(n_seats, 0);
    td.seat_leaf_batch.resize(n_seats, 1);
    td.seat_search.resize(n_seats);
    // Default per-seat belief paths to task-level belief_model_path.
    td.seat_belief_paths.resize(n_seats, td.belief_model_path);
    td.seat_encoder_variants.resize(n_seats);
    for (size_t i = 0; i < n_seats; ++i) {
      const py::dict& d = seats[i];
      if (!d.contains("model_path")) {
        throw std::invalid_argument(
            "run_concurrent_arena_batch: tasks[" + std::to_string(ti) +
            "].seat_configs[" + std::to_string(i) + "] missing 'model_path'");
      }
      td.seat_model_paths[i] = d["model_path"].cast<std::string>();
      if (td.seat_model_paths[i].empty()) {
        throw std::invalid_argument(
            "run_concurrent_arena_batch: empty model_path in task " +
            std::to_string(ti) + " seat " + std::to_string(i));
      }
      td.seat_encoder_variants[i] = parse_seat_encoder_variant(
          d, game_id,
          "run_concurrent_arena_batch: tasks[" + std::to_string(ti) +
              "].seat_configs[" + std::to_string(i) + "]");
      const std::string& resolved_var =
          td.seat_encoder_variants[i].empty() ? game_id : td.seat_encoder_variants[i];
      const std::string eval_key = td.seat_model_paths[i] + '\x1f' + resolved_var;
      if (seen_model_keys.insert(eval_key).second) {
        all_model_specs.emplace_back(td.seat_model_paths[i], td.seat_encoder_variants[i]);
      }
      if (d.contains("simulations")) td.seat_simulations[i] = d["simulations"].cast<int>();
      if (d.contains("world_cap")) td.seat_world_cap[i] = d["world_cap"].cast<int>();
      if (d.contains("c_puct")) td.seat_c_puct[i] = d["c_puct"].cast<float>();
      if (d.contains("fpu_reduction")) {
        td.seat_fpu_reduction[i] = d["fpu_reduction"].cast<std::optional<float>>();
      }
      if (d.contains("uct2_arrival_visits")) {
        td.seat_uct2_arrival_visits[i] =
            require_bool(d["uct2_arrival_visits"], "uct2_arrival_visits");
      }
      if (d.contains("temperature")) td.seat_temperature[i] = d["temperature"].cast<double>();
      if (d.contains("opponent_selection")) td.seat_opp_selection[i] = d["opponent_selection"].cast<std::string>();
      if (d.contains("opponent_mmd_tau") && !d["opponent_mmd_tau"].is_none()) {
        td.seat_opp_mmd_tau[i] = d["opponent_mmd_tau"].cast<float>();
      }
      if (d.contains("opponent_mmd_shrink") && !d["opponent_mmd_shrink"].is_none()) {
        td.seat_opp_mmd_shrink[i] = d["opponent_mmd_shrink"].cast<float>();
      }
      td.seat_opp_selection_parsed[i] = parse_opponent_selection_spec(
          td.seat_opp_selection[i],
          &td.seat_opp_mmd_tau[i],
          &td.seat_opp_mmd_shrink[i]);
      validate_opponent_mmd_params(
          td.seat_opp_mmd_tau[i], td.seat_opp_mmd_shrink[i]);
      if (d.contains("tail_solve_enabled")) td.seat_tail_solve[i] = d["tail_solve_enabled"].cast<bool>() ? 1 : 0;
      if (d.contains("tail_solve_depth_limit")) td.seat_ts_depth[i] = d["tail_solve_depth_limit"].cast<int>();
      if (d.contains("tail_solve_node_budget")) td.seat_ts_budget[i] = d["tail_solve_node_budget"].cast<std::int64_t>();
      if (d.contains("tail_solve_auxiliary_weight")) td.seat_ts_aux[i] = d["tail_solve_auxiliary_weight"].cast<float>();
      if (d.contains("safe_mode")) td.seat_safe_mode[i] = d["safe_mode"].cast<bool>();
      if (d.contains("top_k")) td.seat_top_k[i] = d["top_k"].cast<int>();
      if (d.contains("leaf_batch_size")) td.seat_leaf_batch[i] = d["leaf_batch_size"].cast<int>();
      if (td.seat_leaf_batch[i] < 1) {
        throw std::invalid_argument(
            "run_concurrent_arena_batch: leaf_batch_size must be >= 1 in task " +
            std::to_string(ti) + " seat " + std::to_string(i));
      }
      if (d.contains("belief_model_path")) td.seat_belief_paths[i] = d["belief_model_path"].cast<std::string>();
      td.seat_search[i] = parse_search_algorithm_args(d, arena_seat_reserved_keys());
    }
    // Collect all distinct belief paths for pool warm-up.
    for (const auto& bp : td.seat_belief_paths) {
      if (!bp.empty()) all_belief_paths.insert(bp);
    }
    task_data.push_back(std::move(td));
  }

  int max_leaf_batch = 1;
  for (const auto& td : task_data) {
    for (int lb : td.seat_leaf_batch) max_leaf_batch = std::max(max_leaf_batch, lb);
  }
  if (max_queue_size < static_cast<std::size_t>(num_threads) *
                           static_cast<std::size_t>(max_leaf_batch)) {
    throw std::invalid_argument(
        "run_concurrent_arena_batch: max_queue_size (" + std::to_string(max_queue_size) +
        ") < num_threads (" + std::to_string(num_threads) + ") * leaf_batch_size (" +
        std::to_string(max_leaf_batch) + "); the evaluator queue would overflow");
  }

  // Master bundle holds the primary encoder; any extra per-seat encoder_variant
  // bundles are kept alongside `master` so all encoders strictly outlive `eval_pool`.
  auto master = GameRegistry::instance().create_game(game_id, task_data[0].seed);
  std::unordered_map<std::string, board_ai::GameBundle> extra_encoder_bundles;
  for (const auto& [path, enc_var] : all_model_specs) {
    (void)path;
    if (!enc_var.empty()) {
      resolve_seat_encoder(enc_var, game_id, task_data[0].seed, master,
                           extra_encoder_bundles, "run_concurrent_arena_batch");
    }
  }

  py::gil_scoped_release release;

  // EvaluatorPool: one BatchedPolicyValueEvaluator per distinct
  // (model_path, resolved_encoder_variant).
  infer::EvaluatorPool eval_pool;
  infer::BatchedEvaluatorConfig batched_cfg{};
  batched_cfg.batch_size = batch_size;
  batched_cfg.batch_timeout_us = batch_timeout_us;
  batched_cfg.max_queue_size = max_queue_size;
  batched_cfg.intra_op_num_threads = intra_op_num_threads;
  batched_cfg.num_inference_threads = num_inference_threads;
  batched_cfg.inter_op_num_threads = 1;
  batched_cfg.providers = providers;
  batched_cfg.devices = devices;
  std::unordered_map<std::string, search::IPolicyValueEvaluator*> eval_by_path;
  try {
    for (const auto& [path, enc_var] : all_model_specs) {
      const IFeatureEncoder* enc_ptr =
          enc_var.empty() ? master.encoder.get()
                          : extra_encoder_bundles.at(enc_var).encoder.get();
      const std::string& resolved_var = enc_var.empty() ? game_id : enc_var;
      eval_by_path[path + '\x1f' + resolved_var] = eval_pool.get_or_create(
          path, enc_ptr, batched_cfg);
    }
  } catch (const std::exception& e) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error(
        std::string("run_concurrent_arena_batch: evaluator creation failed: ") + e.what());
  }

  // Belief evaluators: dedup belief_model_path across tasks too.
  std::unordered_map<std::string, std::unique_ptr<infer::BatchedBeliefEvaluator>> belief_evals;
  bool any_belief_extractor = static_cast<bool>(master.belief_feature_extractor);
  for (const auto& kv : extra_encoder_bundles) {
    if (kv.second.belief_feature_extractor) any_belief_extractor = true;
  }
  if (any_belief_extractor) {
    try {
      for (const auto& bp : all_belief_paths) {
        if (bp.empty()) continue;
        belief_evals[bp] = std::make_unique<infer::BatchedBeliefEvaluator>(
            bp, batched_cfg);
      }
    } catch (const std::exception& e) {
      py::gil_scoped_acquire acquire;
      throw std::runtime_error(
          std::string("run_concurrent_arena_batch: belief evaluator creation failed: ") + e.what());
    }
  }

  const std::size_t total_tasks = task_data.size();
  std::vector<runtime::ArenaMatchResult> results(total_tasks);
  std::vector<std::exception_ptr> errors(total_tasks);
  std::atomic<std::size_t> next_idx{0};

  auto worker_fn = [&]() {
    while (true) {
      const std::size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= total_tasks) break;
      try {
        const TaskData& td = task_data[idx];
        const size_t n_seats = td.seat_model_paths.size();

        auto bundle = GameRegistry::instance().create_game(game_id, td.seed);
        if (!td.belief_model_path.empty()) {
          bundle.belief_model_path = td.belief_model_path;
        }

        auto pp = create_per_seat_bundles(game_id, td.seed,
                                          bundle.state->num_players());

        // Per-seat evaluators routed via the shared pool.
        std::vector<const search::IPolicyValueEvaluator*> seat_eval_ptrs(n_seats, nullptr);
        for (size_t i = 0; i < n_seats; ++i) {
          const std::string& resolved_var =
              td.seat_encoder_variants[i].empty() ? game_id
                                                  : td.seat_encoder_variants[i];
          seat_eval_ptrs[i] =
              eval_by_path.at(td.seat_model_paths[i] + '\x1f' + resolved_var);
        }

        // Per-seat ArenaPlayerConfig.
        std::vector<runtime::ArenaPlayerConfig> player_configs;
        player_configs.reserve(n_seats);
        for (size_t i = 0; i < n_seats; ++i) {
          runtime::ArenaPlayerConfig cfg{};
          cfg.simulations = td.seat_simulations[i];
          cfg.world_cap = td.seat_world_cap[i];
          cfg.c_puct = td.seat_c_puct[i];
          cfg.fpu_reduction = td.seat_fpu_reduction[i];
          cfg.uct2_arrival_visits = td.seat_uct2_arrival_visits[i];
          cfg.temperature = td.seat_temperature[i];
          cfg.opponent_selection = td.seat_opp_selection_parsed[i];
          cfg.opponent_mmd_tau = td.seat_opp_mmd_tau[i];
          cfg.opponent_mmd_shrink = td.seat_opp_mmd_shrink[i];
          cfg.safe_mode = td.seat_safe_mode[i];
          cfg.top_k = td.seat_top_k[i];
          cfg.leaf_batch_size = td.seat_leaf_batch[i];
          cfg.time_limit_ms = td.seat_search[i].time_limit_ms;
          cfg.search_spec = td.seat_search[i].spec;
          if (td.seat_tail_solve[i]) {
            cfg.tail_solve_enabled = true;
            cfg.tail_solve_config.depth_limit = td.seat_ts_depth[i];
            cfg.tail_solve_config.node_budget = td.seat_ts_budget[i];
            cfg.tail_solve_config.auxiliary_weight = td.seat_ts_aux[i];
            cfg.tail_solver = bundle.tail_solver.get();
            cfg.tail_solve_trigger = bundle.tail_solve_trigger;
          }
          player_configs.push_back(cfg);
        }

        // Per-seat belief evaluators & feature extractors routed via the shared
        // belief pool and per-seat encoder_variant bundles.
        std::vector<const IBeliefEvaluator*> per_seat_belief_evals(n_seats, nullptr);
        std::vector<const IBeliefFeatureExtractor*> per_seat_belief_extractors(
            n_seats, nullptr);
        const IBeliefFeatureExtractor* belief_extractor_ptr = nullptr;
        for (size_t i = 0; i < n_seats; ++i) {
          const std::string& evar = td.seat_encoder_variants[i];
          const IBeliefFeatureExtractor* seat_ext =
              (evar.empty() || evar == game_id)
                  ? bundle.belief_feature_extractor.get()
                  : extra_encoder_bundles.at(evar).belief_feature_extractor.get();
          per_seat_belief_extractors[i] = seat_ext;
          if (!seat_ext) continue;
          const auto& bp = td.seat_belief_paths[i];
          if (bp.empty()) continue;
          auto it = belief_evals.find(bp);
          if (it != belief_evals.end()) {
            per_seat_belief_evals[i] = it->second.get();
            if (!belief_extractor_ptr) belief_extractor_ptr = seat_ext;
          }
        }

        results[idx] = runtime::run_arena_match(
            *bundle.state, *bundle.rules, *bundle.value_model,
            [&seat_eval_ptrs](int player) -> const search::IPolicyValueEvaluator& {
              return *seat_eval_ptrs[static_cast<size_t>(player) %
                                     seat_eval_ptrs.size()];
            },
            player_configs, max_game_plies, td.seed,
            bundle.belief_tracker.get(), bundle.adjudicator,
            bundle.public_event_extractor,
            pp.trackers, pp.states,
            bundle.public_state_applier,
            bundle.events_only_extractor,
            belief_extractor_ptr,
            per_seat_belief_evals,
            per_seat_belief_extractors);
      } catch (...) {
        errors[idx] = std::current_exception();
      }
    }
  };

  std::vector<std::thread> threads;
  const int actual_threads = std::min(num_threads, static_cast<int>(total_tasks));
  threads.reserve(static_cast<size_t>(actual_threads));
  for (int t = 0; t < actual_threads; ++t) {
    threads.emplace_back(worker_fn);
  }
  for (auto& th : threads) th.join();

  for (std::size_t i = 0; i < total_tasks; ++i) {
    if (errors[i]) {
      py::gil_scoped_acquire acquire;
      std::rethrow_exception(errors[i]);
    }
  }

  py::gil_scoped_acquire acquire;
  py::list out_results;
  for (auto& r : results) {
    py::dict d;
    d["winner"] = r.winner;
    d["draw"] = r.draw;
    d["terminal_z_values"] = r.terminal_z_values;
    d["total_plies"] = r.total_plies;
    py::list actions;
    for (auto a : r.action_history) actions.append(static_cast<int>(a));
    d["action_history"] = actions;
    py::list ply_stats;
    for (const auto& ps : r.ply_stats) {
      py::dict pd;
      pd["simulations_done"] = ps.simulations_done;
      pd["network_evaluations"] = ps.network_evaluations;
      pd["search_ms"] = ps.search_ms;
      pd["tail_solved"] = ps.tail_solved;
      pd["tail_solve_value"] = ps.tail_solve_value;
      ply_stats.append(pd);
    }
    d["ply_stats"] = ply_stats;
    out_results.append(d);
  }
  py::dict out;
  out["results"] = out_results;
  return out;
}

// `draw` label of a finished eval-vs-heuristic game. winner() < 0 only says
// there is no single winner: in a 3-4 player game several seats can share
// first place (or last), which is a win for some and a loss for the others,
// not a draw. A draw is "no single winner AND every seat got the same
// terminal value". Same answer as before for every 2-player result.
bool terminal_draw(int winner, const std::vector<float>& terminal_values) {
  if (winner >= 0) return false;
  for (const float v : terminal_values) {
    if (std::abs(v - terminal_values.front()) > 1e-6f) return false;
  }
  return true;
}

py::dict run_constrained_eval_vs_heuristic_py(
    const std::string& game_id,
    std::uint64_t seed,
    const std::string& model_path,
    int simulations,
    int world_cap,
    float c_puct,
    double temperature,
    int model_is_player,
    bool constrained,
    double heuristic_temperature,
    const std::string& opponent_selection,
    bool tail_solve_enabled,
    int tail_solve_depth_limit,
    std::int64_t tail_solve_node_budget,
    float tail_solve_auxiliary_weight,
    const std::string& belief_model_path,
    const std::string& heuristic_selector,
    bool safe_mode,
    int top_k,
    int max_game_plies,
    std::optional<float> fpu_reduction,
    bool uct2_arrival_visits,
    float opponent_mmd_tau = 0.20f,
    float opponent_mmd_shrink = 4.0f) {
  float mmd_tau = opponent_mmd_tau;
  float mmd_shrink = opponent_mmd_shrink;
  const auto opp_sel = parse_opponent_selection_spec(
      opponent_selection, &mmd_tau, &mmd_shrink);
  validate_opponent_mmd_params(mmd_tau, mmd_shrink);
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  if (!belief_model_path.empty()) bundle.belief_model_path = belief_model_path;
  if (heuristic_selector.empty() || !bundle.heuristics.has(heuristic_selector)) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error(
        "run_constrained_eval_vs_heuristic: heuristic '" +
        heuristic_selector + "' not registered for game '" + game_id + "'");
  }
  const board_ai::IHeuristic& eval_heuristic = bundle.heuristics.get(heuristic_selector);

  if (model_path.empty()) {
    throw std::invalid_argument("run_constrained_eval_vs_heuristic: model_path must not be empty");
  }
  auto model_eval = std::make_unique<infer::OnnxPolicyValueEvaluator>(
      model_path, bundle.encoder.get());
  if (!model_eval->is_ready()) {
    throw std::runtime_error("run_constrained_eval_vs_heuristic: failed to load model: " + model_eval->last_error());
  }
  const search::IPolicyValueEvaluator* eval_ptr = model_eval.get();

  auto belief_eval = create_belief_evaluator(
      bundle, "run_constrained_eval_vs_heuristic");
  const IBeliefEvaluator* belief_evaluator_ptr = belief_eval.ptr;

  std::unique_ptr<runtime::FilteredRulesWrapper> filtered_rules;
  if (constrained && bundle.training_action_filter) {
    filtered_rules = std::make_unique<runtime::FilteredRulesWrapper>(
        *bundle.rules, bundle.training_action_filter);
  }

  auto state = bundle.state->clone_state();
  int ply = 0;
  std::vector<ActionId> action_history;
  std::vector<runtime::ArenaPlyStats> ply_stats_vec;

  std::mt19937_64 rng(seed ^ 0xBEEF);
  SeatTrackers trackers(bundle, *state);

  while (!state->is_terminal() && ply < max_game_plies) {
    const int cp = state->current_player();

    if (cp == model_is_player) {
      const IGameRules& rules_for_model =
          filtered_rules ? *filtered_rules : *bundle.rules;
      const auto legal = rules_for_model.legal_actions(*state);
      if (legal.empty()) break;

      search::NetMctsConfig mcts_cfg{};
      mcts_cfg.simulations = simulations;
      mcts_cfg.world_cap = world_cap;
      mcts_cfg.c_puct = c_puct;
      mcts_cfg.fpu_reduction = fpu_reduction;
      mcts_cfg.uct2_arrival_visits = uct2_arrival_visits;
      mcts_cfg.opponent_selection = opp_sel;
      mcts_cfg.opponent_mmd_tau = mmd_tau;
      mcts_cfg.opponent_mmd_shrink = mmd_shrink;
      mcts_cfg.safe_mode = safe_mode;
      mcts_cfg.top_k = top_k;
      if (trackers.active()) mcts_cfg.root_belief_tracker = trackers.get(cp);
      if (bundle.belief_feature_extractor && belief_evaluator_ptr) {
        mcts_cfg.belief_extractor = bundle.belief_feature_extractor.get();
        mcts_cfg.belief_evaluator = belief_evaluator_ptr;
      }
      // Sim-tracker descent maintenance — events-only flavor.
      if (bundle.events_only_extractor) {
        mcts_cfg.events_only_extractor = bundle.events_only_extractor;
      }

      if (tail_solve_enabled && bundle.tail_solver) {
        bool try_ts = false;
        if (bundle.tail_solve_trigger) {
          try_ts = bundle.tail_solve_trigger(*state, ply);
        } else {
          try_ts = true;
        }
        if (try_ts) {
          mcts_cfg.tail_solve_enabled = true;
          mcts_cfg.tail_solve_config.depth_limit = tail_solve_depth_limit;
          mcts_cfg.tail_solve_config.node_budget = tail_solve_node_budget;
          mcts_cfg.tail_solve_config.auxiliary_weight = tail_solve_auxiliary_weight;
          mcts_cfg.tail_solve_config.margin_scorer = bundle.auxiliary_scorer;
          mcts_cfg.tail_solver = bundle.tail_solver.get();
        }
      }

      search::NetMcts mcts(mcts_cfg);
      search::NetMctsStats stats{};
      const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(
          seed, "py_engine.replay_mcts", static_cast<std::uint64_t>(ply));
      mcts.search_root(*state, rules_for_model, *bundle.value_model,
                        *eval_ptr, &stats, mcts_seed);

      ActionId chosen = search::select_action_from_visits(
          stats.root_actions, stats.root_action_visits, temperature,
          seed ^ static_cast<std::uint64_t>(ply), top_k, legal[0]);

      action_history.push_back(chosen);
      ply_stats_vec.push_back({stats.tail_solved, stats.tail_solve_value});
      std::unique_ptr<IGameState> state_before;
      if (trackers.active()) state_before = state->clone_state();
      bundle.rules->do_action_fast(*state, chosen, rng);
      if (trackers.active()) trackers.observe(bundle, *state_before, chosen, *state);
    } else {
      auto masked = make_masked_state(*state, state->schema_ref(), cp);
      const IBeliefTracker* hr_tracker = cp >= 0 ? trackers.get(cp) : nullptr;
      auto hr = eval_heuristic.pick(*masked, hr_tracker, *bundle.rules, rng());
      if (hr.actions.empty()) break;

      double u01 = static_cast<double>(rng() & 0xFFFFFFFF) / 4294967296.0;
      std::size_t idx = runtime::sample_heuristic_index(
          hr.scores, heuristic_temperature, u01);
      ActionId chosen = hr.actions[idx];
      action_history.push_back(chosen);
      ply_stats_vec.push_back({false, 0.0f});
      std::unique_ptr<IGameState> state_before;
      if (trackers.active()) state_before = state->clone_state();
      bundle.rules->do_action_fast(*state, chosen, rng);
      if (trackers.active()) trackers.observe(bundle, *state_before, chosen, *state);
    }
    ++ply;
  }

  int winner = -1;
  bool draw = true;
  std::vector<float> terminal_z_values;
  if (state->is_terminal()) {
    winner = state->winner();
    terminal_z_values = bundle.value_model->terminal_values(*state);
    draw = terminal_draw(winner, terminal_z_values);
  } else if (bundle.adjudicator) {
    winner = bundle.adjudicator(*state);
    draw = (winner < 0);
    // Non-terminal adjudication is a timeout/anti-stalling fallback. Until a
    // game supplies richer custom adjudication values, penalize every seat.
    const int n = state->num_players();
    terminal_z_values.assign(static_cast<size_t>(n), -1.0f);
  }

  py::gil_scoped_acquire acquire;
  py::dict out;
  out["winner"] = winner;
  out["draw"] = draw;
  out["terminal_z_values"] = terminal_z_values;
  out["total_plies"] = ply;
  py::list actions;
  for (auto a : action_history) actions.append(static_cast<int>(a));
  out["action_history"] = actions;
  py::list pstats;
  for (const auto& ps : ply_stats_vec) {
    py::dict d;
    d["tail_solved"] = ps.tail_solved;
    d["tail_solve_value"] = ps.tail_solve_value;
    pstats.append(d);
  }
  out["ply_stats"] = pstats;
  return out;
}

// run_concurrent_eval_vs_heuristic_batch — Phase 2 batched/threaded version
// of run_constrained_eval_vs_heuristic. Spawns num_threads OS threads each
// running one m_vs_h game from a shared atomic counter, sharing one
// BatchedPolicyValueEvaluator pool for the model side. Heuristic side runs
// synchronously inside each worker thread (no extra coordination — fast
// rule heuristics are <1ms, MCTS-PV heuristics like quoridor's rule_mcts_v1
// run a hand-written PV that's CPU-only and uses thread-local state, so
// they don't compete for the BatchedEvaluator).
py::dict run_concurrent_eval_vs_heuristic_batch_py(
    const std::string& game_id,
    const std::string& model_path,
    const std::string& heuristic_selector,
    const std::vector<py::dict>& tasks,   // list of {seed, model_is_player}
    int num_threads,
    int simulations,
    int world_cap,
    float c_puct,
    double temperature,
    double heuristic_temperature,
    int max_game_plies,
    bool tail_solve_enabled,
    int tail_solve_depth_limit,
    std::int64_t tail_solve_node_budget,
    float tail_solve_auxiliary_weight,
    const std::string& opponent_selection,
    const std::string& belief_model_path,
    std::size_t batch_size,
    std::size_t batch_timeout_us,
    std::size_t max_queue_size,
    int intra_op_num_threads,
    int num_inference_threads,
    const std::vector<std::string>& providers,
    const std::vector<int>& devices,
    bool constrained,
    bool safe_mode,
    int top_k,
    int leaf_batch_size,
    std::optional<float> fpu_reduction,
    bool uct2_arrival_visits,
    const py::dict& search_options,
    float opponent_mmd_tau = 0.20f,
    float opponent_mmd_shrink = 4.0f) {
  if (tasks.empty()) {
    throw std::invalid_argument(
        "run_concurrent_eval_vs_heuristic_batch: tasks must not be empty");
  }
  const SearchAlgorithmArgs search_args = parse_search_algorithm_args(search_options);
  if (num_threads <= 0) {
    throw std::invalid_argument(
        "run_concurrent_eval_vs_heuristic_batch: num_threads must be > 0");
  }
  if (leaf_batch_size < 1) {
    throw std::invalid_argument(
        "run_concurrent_eval_vs_heuristic_batch: leaf_batch_size must be >= 1");
  }
  if (max_queue_size < static_cast<std::size_t>(num_threads) *
                           static_cast<std::size_t>(leaf_batch_size)) {
    throw std::invalid_argument(
        "run_concurrent_eval_vs_heuristic_batch: max_queue_size (" +
        std::to_string(max_queue_size) + ") < num_threads (" +
        std::to_string(num_threads) + ") * leaf_batch_size (" +
        std::to_string(leaf_batch_size) + "); the evaluator queue would overflow");
  }
  if (model_path.empty()) {
    throw std::invalid_argument(
        "run_concurrent_eval_vs_heuristic_batch: model_path must not be empty");
  }

  float mmd_tau = opponent_mmd_tau;
  float mmd_shrink = opponent_mmd_shrink;
  const auto opp_sel = parse_opponent_selection_spec(
      opponent_selection, &mmd_tau, &mmd_shrink);
  validate_opponent_mmd_params(mmd_tau, mmd_shrink);

  // Pre-extract per-task (seed, model_is_player) under the GIL.
  struct TaskData {
    std::uint64_t seed = 0;
    int model_is_player = 0;
  };
  std::vector<TaskData> task_data;
  task_data.reserve(tasks.size());
  for (size_t ti = 0; ti < tasks.size(); ++ti) {
    const py::dict& t = tasks[ti];
    TaskData td;
    if (!t.contains("seed") || !t.contains("model_is_player")) {
      throw std::invalid_argument(
          "run_concurrent_eval_vs_heuristic_batch: tasks[" +
          std::to_string(ti) + "] missing 'seed' or 'model_is_player'");
    }
    td.seed = t["seed"].cast<std::uint64_t>();
    td.model_is_player = t["model_is_player"].cast<int>();
    task_data.push_back(td);
  }

  // Master bundle holds the encoder.
  auto master = GameRegistry::instance().create_game(game_id, task_data[0].seed);
  if (!belief_model_path.empty()) master.belief_model_path = belief_model_path;

  if (heuristic_selector.empty() || !master.heuristics.has(heuristic_selector)) {
    throw std::runtime_error(
        "run_concurrent_eval_vs_heuristic_batch: heuristic '" +
        heuristic_selector + "' not registered for game '" + game_id + "'");
  }

  py::gil_scoped_release release;

  // Shared BatchedEvaluator pool. Single model_path = single evaluator,
  // shared across all worker threads.
  infer::EvaluatorPool eval_pool;
  infer::BatchedEvaluatorConfig batched_cfg{};
  batched_cfg.batch_size = batch_size;
  batched_cfg.batch_timeout_us = batch_timeout_us;
  batched_cfg.max_queue_size = max_queue_size;
  batched_cfg.intra_op_num_threads = intra_op_num_threads;
  batched_cfg.num_inference_threads = num_inference_threads;
  batched_cfg.inter_op_num_threads = 1;
  batched_cfg.providers = providers;
  batched_cfg.devices = devices;
  search::IPolicyValueEvaluator* shared_eval = nullptr;
  try {
    shared_eval = eval_pool.get_or_create(
        model_path, master.encoder.get(), batched_cfg);
  } catch (const std::exception& e) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error(
        std::string("run_concurrent_eval_vs_heuristic_batch: evaluator failed: ") + e.what());
  }

  // Belief evaluator (single, shared).
  std::unique_ptr<infer::BatchedBeliefEvaluator> belief_evaluator;
  const IBeliefEvaluator* belief_evaluator_ptr = nullptr;
  if (master.belief_feature_extractor && !master.belief_model_path.empty()) {
    try {
      belief_evaluator = std::make_unique<infer::BatchedBeliefEvaluator>(
          master.belief_model_path, batched_cfg);
    } catch (const std::exception& e) {
      py::gil_scoped_acquire acquire;
      throw std::runtime_error(
          std::string("run_concurrent_eval_vs_heuristic_batch: belief failed: ") + e.what());
    }
    belief_evaluator_ptr = belief_evaluator.get();
  }

  // Heuristic-side mcts_pv evaluator: when the selected heuristic is a
  // mcts_pv with model_path (splendor's pv_512x4, azul's pv_512x4 etc.),
  // load the shared BatchedEvaluator into the pool here so all workers'
  // heuristic.pick() leaf evals batch together. Hot-swap onto each
  // worker's bundle.heuristics happens in run_one_episode below.
  // No-op for rule heuristics or hand-written PV (no model_path).
  search::IPolicyValueEvaluator* heuristic_eval = nullptr;
  std::string heuristic_model_path;
  {
    auto* h = const_cast<board_ai::IHeuristic*>(
        &master.heuristics.get(heuristic_selector));
    if (auto* pvh = dynamic_cast<board_ai::heuristic::MctsPVHeuristic*>(h)) {
      const std::string& mp = pvh->model_path_hint();
      if (!mp.empty()) {
        if (max_queue_size < static_cast<std::size_t>(num_threads) *
                                 static_cast<std::size_t>(pvh->leaf_batch_size())) {
          py::gil_scoped_acquire acquire;
          throw std::invalid_argument(
              "run_concurrent_eval_vs_heuristic_batch: max_queue_size (" +
              std::to_string(max_queue_size) + ") < num_threads (" +
              std::to_string(num_threads) + ") * heuristic '" +
              heuristic_selector + "' leaf_batch_size (" +
              std::to_string(pvh->leaf_batch_size()) +
              "); the evaluator queue would overflow");
        }
        try {
          heuristic_eval = eval_pool.get_or_create(
              mp, pvh->encoder_hint(), batched_cfg);
          heuristic_model_path = mp;
        } catch (const std::exception& e) {
          py::gil_scoped_acquire acquire;
          throw std::runtime_error(
              std::string("run_concurrent_eval_vs_heuristic_batch: heuristic mcts_pv "
                          "evaluator failed for '") + mp + "': " + e.what());
        }
      }
    }
  }

  struct WorkerResult {
    int winner = -1;
    bool draw = false;
    int total_plies = 0;
    std::vector<ActionId> action_history;
    std::vector<float> terminal_z_values;
  };
  const std::size_t total_tasks = task_data.size();
  std::vector<WorkerResult> results(total_tasks);
  std::vector<std::exception_ptr> errors(total_tasks);
  std::atomic<std::size_t> next_idx{0};

  auto worker_fn = [&]() {
    while (true) {
      const std::size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= total_tasks) break;
      try {
        const TaskData& td = task_data[idx];
        auto bundle = GameRegistry::instance().create_game(game_id, td.seed);
        if (!belief_model_path.empty()) bundle.belief_model_path = belief_model_path;
        // Hot-swap heuristic mcts_pv evaluator onto the shared one (if
        // applicable).
        auto* eval_h_mut = const_cast<board_ai::IHeuristic*>(
            &bundle.heuristics.get(heuristic_selector));
        if (heuristic_eval) {
          if (auto* pvh = dynamic_cast<board_ai::heuristic::MctsPVHeuristic*>(
                  eval_h_mut)) {
            pvh->replace_evaluator(heuristic_eval);
          }
        }
        const board_ai::IHeuristic& eval_heuristic = *eval_h_mut;
        // Constrained: legal_actions for the model side go through
        // training_action_filter (matches old run_constrained_eval_vs_heuristic
        // when constrained=true). Heuristic side always uses unfiltered rules
        // so the heuristic itself sees the full action set.
        std::unique_ptr<runtime::FilteredRulesWrapper> filtered_rules;
        if (constrained && bundle.training_action_filter) {
          filtered_rules = std::make_unique<runtime::FilteredRulesWrapper>(
              *bundle.rules, bundle.training_action_filter);
        }
        const IGameRules& rules_for_model =
            filtered_rules ? static_cast<const IGameRules&>(*filtered_rules)
                           : static_cast<const IGameRules&>(*bundle.rules);

        auto state = bundle.state->clone_state();
        int ply = 0;
        std::vector<ActionId> action_history;
        std::mt19937_64 rng(td.seed ^ 0xBEEF);
        SeatTrackers trackers(bundle, *state);

        while (!state->is_terminal() && ply < max_game_plies) {
          const int cp = state->current_player();

          if (cp == td.model_is_player) {
            // Model side: shared BatchedEvaluator MCTS. When constrained=true,
            // legal_actions goes through training_action_filter (rules_for_model
            // = filtered wrapper) so the model's MCTS sees a narrowed action set.
            const auto legal = rules_for_model.legal_actions(*state);
            if (legal.empty()) break;

            search::NetMctsConfig mcts_cfg{};
            mcts_cfg.simulations = simulations;
            mcts_cfg.world_cap = world_cap;
            mcts_cfg.c_puct = c_puct;
            mcts_cfg.fpu_reduction = fpu_reduction;
            mcts_cfg.uct2_arrival_visits = uct2_arrival_visits;
            mcts_cfg.opponent_selection = opp_sel;
            mcts_cfg.opponent_mmd_tau = mmd_tau;
            mcts_cfg.opponent_mmd_shrink = mmd_shrink;
            mcts_cfg.safe_mode = safe_mode;
            mcts_cfg.top_k = top_k;
            mcts_cfg.leaf_batch_size = leaf_batch_size;
            mcts_cfg.time_limit_ms = search_args.time_limit_ms;
            mcts_cfg.search_spec = search_args.spec;
            if (trackers.active()) mcts_cfg.root_belief_tracker = trackers.get(cp);
            if (bundle.belief_feature_extractor && belief_evaluator_ptr) {
              mcts_cfg.belief_extractor = bundle.belief_feature_extractor.get();
              mcts_cfg.belief_evaluator = belief_evaluator_ptr;
            }
            if (bundle.events_only_extractor) {
              mcts_cfg.events_only_extractor = bundle.events_only_extractor;
            }
            if (tail_solve_enabled && bundle.tail_solver) {
              bool try_ts = bundle.tail_solve_trigger
                  ? bundle.tail_solve_trigger(*state, ply) : true;
              if (try_ts) {
                mcts_cfg.tail_solve_enabled = true;
                mcts_cfg.tail_solve_config.depth_limit = tail_solve_depth_limit;
                mcts_cfg.tail_solve_config.node_budget = tail_solve_node_budget;
                mcts_cfg.tail_solve_config.auxiliary_weight = tail_solve_auxiliary_weight;
                mcts_cfg.tail_solve_config.margin_scorer = bundle.auxiliary_scorer;
                mcts_cfg.tail_solver = bundle.tail_solver.get();
              }
            }

            search::NetMcts mcts(mcts_cfg);
            search::NetMctsStats stats{};
            const std::uint64_t mcts_seed = board_ai::rng::derive_subseed(
                td.seed, "py_engine.concurrent_eval_mcts",
                static_cast<std::uint64_t>(ply));
            mcts.search_root(*state, rules_for_model, *bundle.value_model,
                             *shared_eval, &stats, mcts_seed);
            ActionId chosen = search::choose_root_action(
                stats, temperature, td.seed ^ static_cast<std::uint64_t>(ply), top_k, legal[0]);
            action_history.push_back(chosen);
            std::unique_ptr<IGameState> state_before;
            if (trackers.active()) state_before = state->clone_state();
            bundle.rules->do_action_fast(*state, chosen, rng);
            if (trackers.active()) trackers.observe(bundle, *state_before, chosen, *state);
          } else {
            // Heuristic side: synchronous in this worker thread.
            auto masked = make_masked_state(*state, state->schema_ref(), cp);
            const IBeliefTracker* hr_tracker = cp >= 0 ? trackers.get(cp) : nullptr;
            auto hr = eval_heuristic.pick(*masked, hr_tracker, *bundle.rules, rng());
            if (hr.actions.empty()) break;
            double u01 = static_cast<double>(rng() & 0xFFFFFFFF) / 4294967296.0;
            std::size_t hi = runtime::sample_heuristic_index(
                hr.scores, heuristic_temperature, u01);
            ActionId chosen = hr.actions[hi];
            action_history.push_back(chosen);
            std::unique_ptr<IGameState> state_before;
            if (trackers.active()) state_before = state->clone_state();
            bundle.rules->do_action_fast(*state, chosen, rng);
            if (trackers.active()) trackers.observe(bundle, *state_before, chosen, *state);
          }
          ++ply;
        }

        WorkerResult& wr = results[idx];
        wr.total_plies = ply;
        wr.action_history = std::move(action_history);
        if (state->is_terminal()) {
          wr.winner = state->winner();
          wr.terminal_z_values = bundle.value_model->terminal_values(*state);
          wr.draw = terminal_draw(wr.winner, wr.terminal_z_values);
        } else if (bundle.adjudicator) {
          wr.winner = bundle.adjudicator(*state);
          wr.draw = (wr.winner < 0);
          // Non-terminal adjudication is a timeout/anti-stalling fallback.
          // Until a game supplies richer custom adjudication values, penalize
          // every seat.
          const int n = state->num_players();
          wr.terminal_z_values.assign(static_cast<size_t>(n), -1.0f);
        } else {
          wr.draw = true;
          wr.terminal_z_values.assign(
              static_cast<size_t>(state->num_players()), 0.0f);
        }
      } catch (...) {
        errors[idx] = std::current_exception();
      }
    }
  };

  std::vector<std::thread> threads;
  const int actual_threads = std::min(num_threads, static_cast<int>(total_tasks));
  threads.reserve(static_cast<size_t>(actual_threads));
  for (int t = 0; t < actual_threads; ++t) {
    threads.emplace_back(worker_fn);
  }
  for (auto& th : threads) th.join();

  for (std::size_t i = 0; i < total_tasks; ++i) {
    if (errors[i]) {
      py::gil_scoped_acquire acquire;
      std::rethrow_exception(errors[i]);
    }
  }

  py::gil_scoped_acquire acquire;
  py::list out_results;
  for (auto& r : results) {
    py::dict d;
    d["winner"] = r.winner;
    d["draw"] = r.draw;
    d["terminal_z_values"] = r.terminal_z_values;
    d["total_plies"] = r.total_plies;
    py::list actions;
    for (auto a : r.action_history) actions.append(static_cast<int>(a));
    d["action_history"] = actions;
    out_results.append(d);
  }
  py::dict out;
  out["results"] = out_results;
  return out;
}

py::dict run_heuristic_episode_py(
    const std::string& game_id,
    std::uint64_t seed,
    double temperature,
    int max_game_plies,
    const std::string& heuristic_selector) {
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  if (heuristic_selector.empty() || !bundle.heuristics.has(heuristic_selector)) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error(
        "run_heuristic_episode: heuristic '" + heuristic_selector +
        "' not registered for game '" + game_id + "'");
  }
  const board_ai::IHeuristic& heuristic = bundle.heuristics.get(heuristic_selector);

  auto pp = create_per_seat_bundles(game_id, seed, bundle.state->num_players());

  auto result = runtime::run_heuristic_episode(
      *bundle.state, *bundle.rules, *bundle.value_model,
      bundle.encoder.get(),
      heuristic,
      temperature, max_game_plies, seed,
      bundle.auxiliary_scorer, bundle.adjudicator,
      pp.trackers,
      pp.states,
      bundle.public_state_applier,
      bundle.public_event_extractor);

  py::gil_scoped_acquire acquire;
  return result_to_py(result, bundle);
}

// Per-seat heuristic match: each seat plays its own named heuristic with
// its own temperature. Used by platform/tools/eval_model.py to run
// heuristic-vs-heuristic benchmarks (e.g. lkf_v1 vs rule_v1).
py::dict run_heuristic_vs_heuristic_py(
    const std::string& game_id,
    std::uint64_t seed,
    int max_game_plies,
    const std::vector<std::string>& heuristic_names,
    const std::vector<double>& temperatures) {
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  const int n = bundle.state->num_players();
  if (static_cast<int>(heuristic_names.size()) != n) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error(
        "run_heuristic_vs_heuristic: heuristic_names size " +
        std::to_string(heuristic_names.size()) +
        " != num_players " + std::to_string(n) +
        " for game '" + game_id + "'");
  }
  if (static_cast<int>(temperatures.size()) != n) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error(
        "run_heuristic_vs_heuristic: temperatures size " +
        std::to_string(temperatures.size()) +
        " != num_players " + std::to_string(n) +
        " for game '" + game_id + "'");
  }

  std::vector<const board_ai::IHeuristic*> per_seat_heuristics(
      static_cast<size_t>(n), nullptr);
  for (int p = 0; p < n; ++p) {
    const std::string& name = heuristic_names[static_cast<size_t>(p)];
    if (name.empty() || !bundle.heuristics.has(name)) {
      py::gil_scoped_acquire acquire;
      throw std::runtime_error(
          "run_heuristic_vs_heuristic: heuristic '" + name +
          "' not registered for game '" + game_id + "' (seat " +
          std::to_string(p) + ")");
    }
    per_seat_heuristics[static_cast<size_t>(p)] = &bundle.heuristics.get(name);
  }

  auto pp = create_per_seat_bundles(game_id, seed, n);

  auto result = runtime::run_heuristic_episode_per_seat(
      *bundle.state, *bundle.rules, *bundle.value_model,
      bundle.encoder.get(),
      per_seat_heuristics, temperatures,
      max_game_plies, seed,
      bundle.auxiliary_scorer, bundle.adjudicator,
      pp.trackers,
      pp.states,
      bundle.public_state_applier,
      bundle.public_event_extractor);

  py::gil_scoped_acquire acquire;
  py::dict out = result_to_py(result, bundle);
  py::list actions;
  for (const auto& s : result.samples) actions.append(static_cast<int>(s.action_id));
  out["action_history"] = actions;
  return out;
}

// Encode the bundle's initial state from a specific perspective seat,
// optionally after init'ing the bundle's belief tracker for a possibly
// DIFFERENT perspective and applying a sequence of (actor, action) public
// events on that tracker. Used by OB-002 regression test: a tracker bound
// to seat A who learned an opponent's hand via Priest must not leak that
// knowledge into the encoder output for seat B.

}  // namespace

void register_arena_eval_bindings(py::module_& m) {
  m.def("run_arena_match", &run_arena_match_py,
      py::arg("game_id"),
      py::arg("seed"),
      py::arg("model_paths") = std::vector<std::string>{},
      py::arg("simulations_list") = std::vector<int>{},
      py::arg("world_cap_list") = std::vector<int>{},
      py::arg("temperature") = 0.0,
      py::arg("max_game_plies") = 500,
      py::arg("tail_solve") = false,
      py::arg("tail_solve_depth_limit") = 10,
      py::arg("tail_solve_node_budget") = std::int64_t{200000},
      py::arg("tail_solve_auxiliary_weight") = 0.0f,
      py::arg("opponent_selection_list") = std::vector<std::string>{},
      py::arg("belief_model_path") = std::string(""),
      py::arg("seat_configs") = std::vector<py::dict>{},
      py::arg("safe_mode") = false,
      py::arg("top_k") = 0);

  m.def("run_concurrent_arena_batch", &run_concurrent_arena_batch_py,
      py::arg("game_id"),
      py::arg("tasks"),
      py::arg("num_threads"),
      py::arg("max_game_plies") = 500,
      py::arg("batch_size") = std::size_t{32},
      py::arg("batch_timeout_us") = std::size_t{50},
      py::arg("max_queue_size") = std::size_t{256},
      py::arg("intra_op_num_threads") = 2,
      py::arg("num_inference_threads") = 1,
      py::arg("providers") = std::vector<std::string>{},
      py::arg("devices") = std::vector<int>{},
      py::arg("safe_mode") = false);

  m.def("run_concurrent_eval_vs_heuristic_batch",
      &run_concurrent_eval_vs_heuristic_batch_py,
      py::arg("game_id"),
      py::arg("model_path"),
      py::arg("heuristic_selector"),
      py::arg("tasks"),
      py::arg("num_threads"),
      py::arg("simulations") = 200,
      py::arg("world_cap") = 0,
      py::arg("c_puct") = 1.4f,
      py::arg("temperature") = 0.0,
      py::arg("heuristic_temperature") = 0.0,
      py::arg("max_game_plies") = 500,
      py::arg("tail_solve_enabled") = false,
      py::arg("tail_solve_depth_limit") = 5,
      py::arg("tail_solve_node_budget") = std::int64_t{10000000},
      py::arg("tail_solve_auxiliary_weight") = 0.0f,
      py::arg("opponent_selection") = std::string("puct"),
      py::arg("belief_model_path") = std::string(""),
      py::arg("batch_size") = std::size_t{32},
      py::arg("batch_timeout_us") = std::size_t{50},
      py::arg("max_queue_size") = std::size_t{256},
      py::arg("intra_op_num_threads") = 2,
      py::arg("num_inference_threads") = 1,
      py::arg("providers") = std::vector<std::string>{},
      py::arg("devices") = std::vector<int>{},
      py::arg("constrained") = false,
      py::arg("safe_mode") = false,
      py::arg("top_k") = 0,
      py::arg("leaf_batch_size") = 1,
      py::arg("fpu_reduction") = py::none(),
      py::arg("uct2_arrival_visits").noconvert() = true,
      py::arg("search") = py::dict(),
      py::arg("opponent_mmd_tau") = 0.20f,
      py::arg("opponent_mmd_shrink") = 4.0f);

  m.def("run_constrained_eval_vs_heuristic", &run_constrained_eval_vs_heuristic_py,
      py::arg("game_id"),
      py::arg("seed"),
      py::arg("model_path"),
      py::arg("simulations") = 200,
      py::arg("world_cap") = 0,
      py::arg("c_puct") = 1.4f,
      py::arg("temperature") = 0.0,
      py::arg("model_is_player") = 0,
      py::arg("constrained") = true,
      py::arg("heuristic_temperature") = 0.0,
      py::arg("opponent_selection") = std::string("puct"),
      py::arg("tail_solve_enabled") = false,
      py::arg("tail_solve_depth_limit") = 10,
      py::arg("tail_solve_node_budget") = 200000LL,
      py::arg("tail_solve_auxiliary_weight") = 0.0f,
      py::arg("belief_model_path") = std::string(""),
      py::arg("heuristic_selector") = std::string(""),
      py::arg("safe_mode") = false,
      py::arg("top_k") = 0,
      py::arg("max_game_plies") = 500,
      py::arg("fpu_reduction") = py::none(),
      py::arg("uct2_arrival_visits").noconvert() = true,
      py::arg("opponent_mmd_tau") = 0.20f,
      py::arg("opponent_mmd_shrink") = 4.0f);

  m.def("run_heuristic_episode", &run_heuristic_episode_py,
      py::arg("game_id"),
      py::arg("seed"),
      py::arg("temperature") = 0.0,
      py::arg("max_game_plies") = 200,
      py::arg("heuristic_selector") = std::string(""));

  m.def("run_heuristic_vs_heuristic", &run_heuristic_vs_heuristic_py,
      py::arg("game_id"),
      py::arg("seed"),
      py::arg("max_game_plies") = 200,
      py::arg("heuristic_names") = std::vector<std::string>{},
      py::arg("temperatures") = std::vector<double>{});

}

}  // namespace dinoboard_py
