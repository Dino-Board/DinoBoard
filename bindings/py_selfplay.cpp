#include "py_common.h"

namespace dinoboard_py {
namespace {

py::dict run_selfplay_episode_py(
    const std::string& game_id,
    std::uint64_t seed,
    const std::string& model_path,
    int simulations,
    int world_cap,
    float c_puct,
    double temperature,
    double dirichlet_alpha,
    double dirichlet_epsilon,
    int dirichlet_on_first_n_plies,
    int max_game_plies,
    bool tail_solve_enabled,
    int tail_solve_depth_limit,
    std::int64_t tail_solve_node_budget,
    float tail_solve_auxiliary_weight,
    double temperature_initial,
    double temperature_final,
    double temperature_halflife_plies,
    double heuristic_guidance_ratio,
    double heuristic_temperature,
    double training_filter_ratio,
    int trace_perspective,
    const std::string& opponent_selection,
    const std::string& belief_model_path,
    const std::string& heuristic_selector,
    bool safe_mode,
    int top_k,
    std::optional<float> fpu_reduction,
    bool uct2_arrival_visits,
    const py::dict& exploration,
    float opponent_mmd_tau = 0.20f,
    float opponent_mmd_shrink = 4.0f) {
  // Validate before releasing the GIL — exception propagation is cleaner.
  float mmd_tau = opponent_mmd_tau;
  float mmd_shrink = opponent_mmd_shrink;
  const auto opp_sel = parse_opponent_selection_spec(
      opponent_selection, &mmd_tau, &mmd_shrink);
  validate_opponent_mmd_params(mmd_tau, mmd_shrink);
  const auto exploration_args = parse_selfplay_exploration(exploration);
  py::gil_scoped_release release;

  auto bundle = GameRegistry::instance().create_game(game_id, seed);
  if (!belief_model_path.empty()) bundle.belief_model_path = belief_model_path;
  const board_ai::IHeuristic* heuristic_ptr = nullptr;
  if (!heuristic_selector.empty() && bundle.heuristics.has(heuristic_selector)) {
    heuristic_ptr = &bundle.heuristics.get(heuristic_selector);
  }
  // Public-event extractor feeds two consumers:
  //   - per-perspective trackers (pp_trackers below) — observe events
  //     each ply for every seat.
  //   - trace_belief_tracker — records a specific perspective's
  //     snapshot for regression tests.
  // Must be populated whenever the game registers it, regardless of
  // trace_perspective. The tracker bootstrap snapshot is now produced
  // by the framework walker (make_masked_state) — no per-game extractor.
  runtime::PublicEventExtractor trace_extractor = bundle.public_event_extractor;
  // For tracing we need a SECOND bundle (and its belief_tracker) dedicated
  // to the traced perspective, separate from both the main tracker and the
  // pp_trackers.
  // Tracing only requires public_event_extractor — that's the source
  // of the per-ply event stream + public_snapshot. trace_belief_tracker
  // is optional: tracker-bearing games (Splendor / LL) get one for
  // belief_snapshot_after; snapshot-only games (Azul) trace without a
  // tracker (belief_snapshot_after stays empty).
  std::unique_ptr<GameBundle> trace_bundle;
  IBeliefTracker* trace_bt = nullptr;
  if (trace_perspective >= 0) {
    if (!trace_extractor) {
      py::gil_scoped_acquire acquire;
      throw std::runtime_error(
          "run_selfplay_episode: trace_perspective >= 0 but game '" + game_id +
          "' did not register a public_event_extractor");
    }
    trace_bundle = std::make_unique<GameBundle>(
        GameRegistry::instance().create_game(game_id, seed));
    trace_bt = trace_bundle->belief_tracker.get();  // may be nullptr
  }

  if (model_path.empty()) {
    throw std::invalid_argument("run_selfplay_episode: model_path must not be empty");
  }
  auto evaluator = std::make_unique<infer::OnnxPolicyValueEvaluator>(
      model_path, bundle.encoder.get());
  if (!evaluator->is_ready()) {
    throw std::runtime_error("run_selfplay_episode: failed to load model: " + evaluator->last_error());
  }
  const search::IPolicyValueEvaluator* eval_ptr = evaluator.get();
  // Single-model selfplay: factory returns the same evaluator for every seat.
  runtime::PolicyEvaluatorFactory eval_factory =
      [eval_ptr](int /*player*/) -> const search::IPolicyValueEvaluator& {
    return *eval_ptr;
  };

  // Belief plumbing: the extractor is always exposed when registered (so
  // emit can produce BeliefSamples even before a belief.onnx is trained).
  // The evaluator is only constructed when a model path is set; without
  // it, the tracker's prepare_for_root is a no-op and randomize_unseen
  // falls back to uniform sampling.
  const IBeliefFeatureExtractor* belief_extractor_ptr =
      bundle.belief_feature_extractor.get();
  auto belief_eval = create_belief_evaluator(bundle, "run_selfplay_episode");
  const int num_players_sp = bundle.state->num_players();
  // Single-episode selfplay: all seats share the same belief evaluator.
  std::vector<const IBeliefEvaluator*> per_seat_belief_evals_sp;
  if (belief_eval.ptr) {
    per_seat_belief_evals_sp.assign(
        static_cast<size_t>(num_players_sp), belief_eval.ptr);
  }

  auto cfg = build_selfplay_config(
      simulations, world_cap, c_puct, temperature,
      dirichlet_alpha, dirichlet_epsilon, dirichlet_on_first_n_plies,
      max_game_plies, tail_solve_enabled, tail_solve_depth_limit,
      tail_solve_node_budget, tail_solve_auxiliary_weight,
      temperature_initial, temperature_final, temperature_halflife_plies,
      heuristic_guidance_ratio, heuristic_temperature,
      training_filter_ratio, opp_sel, safe_mode, top_k, fpu_reduction,
      uct2_arrival_visits, mmd_tau, mmd_shrink);
  apply_selfplay_exploration(cfg, exploration_args);

  auto pp = create_per_seat_bundles(game_id, seed, num_players_sp);

  auto result = runtime::run_selfplay_episode(
      *bundle.state, *bundle.rules, *bundle.value_model, eval_factory, cfg, seed,
      pp.trackers,
      pp.states,
      bundle.public_state_applier,
      bundle.encoder.get(),
      bundle.tail_solver.get(),
      bundle.adjudicator,
      bundle.auxiliary_scorer,
      heuristic_ptr,
      bundle.training_action_filter,
      bundle.tail_solve_trigger,
      bundle.episode_stats_extractor,
      trace_perspective,
      trace_bt,
      trace_extractor,
      bundle.events_only_extractor,
      belief_extractor_ptr,
      per_seat_belief_evals_sp,
      bundle.belief_label_extractor.get());

  py::gil_scoped_acquire acquire;
  return result_to_py(result, bundle);
}

// Multi-episode batch binding. Loads evaluators (and optional belief
// evaluator) once, then runs one episode per seed in `seeds` and returns
// the resulting dicts under the `episodes` key.
//
// `model_paths` is a per-seat list of length num_players. Same-path
// entries are deduplicated so mirror selfplay (all seats == latest) only
// loads one evaluator.
//
// `latest_seat` (default -1 = mirror) names the seat carrying the latest
// network in pool selfplay. When >= 0 and the latest seat's path differs
// from the pool path, the binding wraps the latest seat's evaluator in a
// SplitPolicyValueEvaluator so that during the latest seat's MCTS:
//   - perspective_player == latest_seat: policy + value from latest
//   - perspective_player != latest_seat: policy from opponent network,
//                                        value from latest network
// Mirror tasks pass -1 and skip the wrapper entirely.
//
// Sample filtering by latest_seat is caller-side; this binding just
// returns one episode dict per seed in the same order.
py::dict run_selfplay_episodes_batch_py(
    const std::string& game_id,
    const std::vector<std::uint64_t>& seeds,
    const std::vector<std::string>& model_paths,
    int simulations,
    int world_cap,
    float c_puct,
    double temperature,
    double dirichlet_alpha,
    double dirichlet_epsilon,
    int dirichlet_on_first_n_plies,
    int max_game_plies,
    bool tail_solve_enabled,
    int tail_solve_depth_limit,
    std::int64_t tail_solve_node_budget,
    float tail_solve_auxiliary_weight,
    double temperature_initial,
    double temperature_final,
    double temperature_halflife_plies,
    double heuristic_guidance_ratio,
    double heuristic_temperature,
    double training_filter_ratio,
    const std::string& opponent_selection,
    const std::string& belief_model_path,
    const std::string& heuristic_selector,
    int latest_seat,
    bool safe_mode,
    int top_k,
    const std::vector<std::string>& belief_model_paths,
    std::optional<float> fpu_reduction,
    bool uct2_arrival_visits,
    const py::dict& exploration,
    float opponent_mmd_tau = 0.20f,
    float opponent_mmd_shrink = 4.0f) {
  float mmd_tau = opponent_mmd_tau;
  float mmd_shrink = opponent_mmd_shrink;
  const auto opp_sel = parse_opponent_selection_spec(
      opponent_selection, &mmd_tau, &mmd_shrink);
  validate_opponent_mmd_params(mmd_tau, mmd_shrink);
  const auto exploration_args = parse_selfplay_exploration(exploration);
  py::gil_scoped_release release;

  if (seeds.empty()) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_selfplay_episodes_batch: seeds must not be empty");
  }

  // Master bundle owns the encoder for the whole batch. Per-episode
  // bundles below carry their own state + rules but share the encoder
  // pointer through the evaluator.
  auto master = GameRegistry::instance().create_game(game_id, seeds[0]);
  if (!belief_model_path.empty()) master.belief_model_path = belief_model_path;
  const board_ai::IHeuristic* heuristic_ptr = nullptr;
  if (!heuristic_selector.empty() && master.heuristics.has(heuristic_selector)) {
    heuristic_ptr = &master.heuristics.get(heuristic_selector);
  }
  const int num_players = master.state->num_players();

  if (static_cast<int>(model_paths.size()) != num_players) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_selfplay_episodes_batch: model_paths size " +
        std::to_string(model_paths.size()) + " != num_players " +
        std::to_string(num_players));
  }
  for (size_t i = 0; i < model_paths.size(); ++i) {
    if (model_paths[i].empty()) {
      py::gil_scoped_acquire acquire;
      throw std::invalid_argument(
          "run_selfplay_episodes_batch: model_paths[" + std::to_string(i) +
          "] must not be empty");
    }
  }

  // Dedup evaluators by model_path: mirror selfplay collapses N seats to
  // one ORT session.
  std::unordered_map<std::string, infer::OnnxPolicyValueEvaluator*> eval_by_path;
  std::vector<std::unique_ptr<infer::OnnxPolicyValueEvaluator>> evaluators;
  std::vector<const search::IPolicyValueEvaluator*> seat_eval_ptrs(num_players);
  for (int p = 0; p < num_players; ++p) {
    const auto& path = model_paths[p];
    auto it = eval_by_path.find(path);
    if (it == eval_by_path.end()) {
      auto ev = std::make_unique<infer::OnnxPolicyValueEvaluator>(
          path, master.encoder.get());
      if (!ev->is_ready()) {
        py::gil_scoped_acquire acquire;
        throw std::runtime_error(
            "run_selfplay_episodes_batch: failed to load model '" + path +
            "': " + ev->last_error());
      }
      eval_by_path.emplace(path, ev.get());
      seat_eval_ptrs[p] = ev.get();
      evaluators.push_back(std::move(ev));
    } else {
      seat_eval_ptrs[p] = it->second;
    }
  }
  // Pool selfplay split evaluator: when `latest_seat >= 0`, the latest
  // seat's MCTS uses opponent network for the policy at non-latest
  // perspective_player nodes but the latest network for value
  // everywhere. Mirror tasks (latest_seat < 0) skip this entirely and
  // use the dedup'd OnnxPolicyValueEvaluator directly.
  std::unique_ptr<infer::SplitPolicyValueEvaluator> split_eval;
  if (latest_seat >= 0) {
    if (latest_seat >= num_players) {
      py::gil_scoped_acquire acquire;
      throw std::invalid_argument(
          "run_selfplay_episodes_batch: latest_seat " +
          std::to_string(latest_seat) + " >= num_players " +
          std::to_string(num_players));
    }
    // Pick any non-latest seat as the opponent network; pool selfplay
    // ships one frozen pool path on every non-latest seat, so they all
    // dedup to the same evaluator.
    int opp_seat = -1;
    for (int p = 0; p < num_players; ++p) {
      if (p != latest_seat) { opp_seat = p; break; }
    }
    if (opp_seat >= 0 &&
        seat_eval_ptrs[opp_seat] != seat_eval_ptrs[latest_seat]) {
      split_eval = std::make_unique<infer::SplitPolicyValueEvaluator>(
          seat_eval_ptrs[latest_seat],
          seat_eval_ptrs[opp_seat],
          latest_seat);
      seat_eval_ptrs[latest_seat] = split_eval.get();
    }
  }
  runtime::PolicyEvaluatorFactory eval_factory =
      [&seat_eval_ptrs](int player) -> const search::IPolicyValueEvaluator& {
    return *seat_eval_ptrs[static_cast<size_t>(player)];
  };

  // Per-seat belief evaluators. Two modes:
  //   1. belief_model_paths empty (or all-empty): fall back to the master
  //      bundle's single belief_model_path — every seat shares one
  //      evaluator. This is the legacy mirror behavior.
  //   2. belief_model_paths non-empty: must be size num_players. Each
  //      non-empty entry loads its own OnnxBeliefEvaluator (dedup'd by
  //      path so seats sharing a path share a session). Empty entries
  //      → that seat falls back to uniform sampling.
  // The `belief_model_path` (singular) parameter remains as the master-
  // level override used to populate `bundle.belief_model_path` for
  // per-episode bundles below; seat routing is handled separately via
  // the per_seat_belief_evals_batch vector.
  std::vector<std::unique_ptr<infer::OnnxBeliefEvaluator>> belief_evals_owned;
  std::unordered_map<std::string, IBeliefEvaluator*> belief_eval_by_path;
  std::vector<const IBeliefEvaluator*> per_seat_belief_evals_batch;
  if (master.belief_feature_extractor) {
    bool any_per_seat = false;
    if (!belief_model_paths.empty()) {
      if (static_cast<int>(belief_model_paths.size()) != num_players) {
        py::gil_scoped_acquire acquire;
        throw std::invalid_argument(
            "run_selfplay_episodes_batch: belief_model_paths size " +
            std::to_string(belief_model_paths.size()) + " != num_players " +
            std::to_string(num_players));
      }
      for (const auto& bp : belief_model_paths) {
        if (!bp.empty()) { any_per_seat = true; break; }
      }
    }
    if (any_per_seat) {
      per_seat_belief_evals_batch.assign(
          static_cast<size_t>(num_players), nullptr);
      for (int p = 0; p < num_players; ++p) {
        const auto& bp = belief_model_paths[p];
        if (bp.empty()) continue;
        auto it = belief_eval_by_path.find(bp);
        if (it != belief_eval_by_path.end()) {
          per_seat_belief_evals_batch[p] = it->second;
          continue;
        }
        auto ev = std::make_unique<infer::OnnxBeliefEvaluator>(bp);
        if (!ev->is_ready()) {
          py::gil_scoped_acquire acquire;
          throw std::runtime_error(
              "run_selfplay_episodes_batch: failed to load belief model '" +
              bp + "' for seat " + std::to_string(p) + ": " +
              ev->last_error());
        }
        per_seat_belief_evals_batch[p] = ev.get();
        belief_eval_by_path.emplace(bp, ev.get());
        belief_evals_owned.push_back(std::move(ev));
      }
    } else {
      // Legacy path: single belief evaluator from master bundle, shared
      // across all seats.
      auto belief_eval = create_belief_evaluator(
          master, "run_selfplay_episodes_batch");
      if (belief_eval.ptr) {
        per_seat_belief_evals_batch.assign(
            static_cast<size_t>(num_players), belief_eval.ptr);
        belief_evals_owned.push_back(std::move(belief_eval.evaluator));
      }
    }
  }

  auto cfg = build_selfplay_config(
      simulations, world_cap, c_puct, temperature,
      dirichlet_alpha, dirichlet_epsilon, dirichlet_on_first_n_plies,
      max_game_plies, tail_solve_enabled, tail_solve_depth_limit,
      tail_solve_node_budget, tail_solve_auxiliary_weight,
      temperature_initial, temperature_final, temperature_halflife_plies,
      heuristic_guidance_ratio, heuristic_temperature,
      training_filter_ratio, opp_sel, safe_mode, top_k, fpu_reduction,
      uct2_arrival_visits, mmd_tau, mmd_shrink);
  apply_selfplay_exploration(cfg, exploration_args);
  std::vector<runtime::SelfplayEpisodeResult> results;
  results.reserve(seeds.size());
  for (std::uint64_t seed : seeds) {
    auto bundle = GameRegistry::instance().create_game(game_id, seed);
    if (!belief_model_path.empty()) bundle.belief_model_path = belief_model_path;

    auto pp = clone_per_seat_from_bundle(bundle, num_players);

    auto result = runtime::run_selfplay_episode(
        *bundle.state, *bundle.rules, *bundle.value_model, eval_factory, cfg, seed,
        pp.trackers,
        pp.states,
        bundle.public_state_applier,
        bundle.encoder.get(),
        bundle.tail_solver.get(),
        bundle.adjudicator,
        bundle.auxiliary_scorer,
        heuristic_ptr,
        bundle.training_action_filter,
        bundle.tail_solve_trigger,
        bundle.episode_stats_extractor,
        /*trace_perspective=*/-1,
        /*trace_belief_tracker=*/nullptr,
        bundle.public_event_extractor,
        bundle.events_only_extractor,
        bundle.belief_feature_extractor.get(),
        per_seat_belief_evals_batch,
        bundle.belief_label_extractor.get());
    results.push_back(std::move(result));
  }

  py::gil_scoped_acquire acquire;
  py::list episodes;
  for (auto& r : results) {
    episodes.append(result_to_py(r, master));
  }
  py::dict out;
  out["episodes"] = episodes;
  return out;
}

// run_concurrent_selfplay_step — Phase 1 of PARALLEL_MCTS_VLOSS_PLAN.
//
// Spawns (num_self_threads + num_pool_threads) OS sampling threads sharing
// a BatchedEvaluator pool. Each thread has a fixed mode (self / pool); all
// threads pull seeds from a single shared counter (work-stealing). When a
// thread grabs a seed, it runs one episode in its own mode:
//   - self thread: every seat uses `latest_model_path` (mirror selfplay)
//   - pool thread: pick a random latest_seat + a random opp from
//     `pool_paths` (deduped to opponent_pool_max_distinct entries),
//     then run with mixed per-seat models
//
// Both modes feed leaf evals into the shared EvaluatorPool — `latest`
// evaluator (one instance) plus up to `opponent_pool_max_distinct` opp
// evaluators created on demand. Pool thread's split-evaluator setup
// (latest seat sees opponent policy at non-latest perspective_player) is
// applied via SplitPolicyValueEvaluator like run_selfplay_episodes_batch
// does.
//
// `num_self_threads + num_pool_threads`: total sampling threads. Caller
// computes from `cli --workers` and `opponent_pool_self_ratio`.
//
// Returns: { "episodes": [episode_dict, ...] } where each ep dict carries
// `latest_seat: -1` for mirror runs and `latest_seat >= 0` for pool runs
// (matching run_selfplay_episodes_batch's labeling for downstream sample
// filtering), and `pool_opponent`: the opponent's model path, "" for mirror.
class HeadSlicePolicyValueEvaluator final : public search::IPolicyValueEvaluator {
 public:
  HeadSlicePolicyValueEvaluator(
      const infer::BatchedPolicyValueEvaluator* base,
      int head_idx)
      : base_(base), head_idx_(head_idx) {}

  bool evaluate(
      const IGameState& masked_state,
      int perspective_player,
      const IBeliefTracker* tracker,
      const std::vector<ActionId>& legal_actions,
      std::vector<float>* priors,
      std::vector<float>* values) const override {
    return base_->evaluate_for_head(
        head_idx_, masked_state, perspective_player, tracker,
        legal_actions, priors, values);
  }

  bool supports_evaluate_with_features() const override {
    return base_->supports_evaluate_with_features();
  }

  bool evaluate_with_features(
      const std::vector<float>& features,
      int num_players,
      int perspective_player,
      const std::vector<ActionId>& legal_actions,
      const std::vector<float>& legal_mask,
      std::vector<float>* priors,
      std::vector<float>* values) const override {
    return base_->evaluate_with_features_for_head(
        head_idx_, features, num_players, perspective_player,
        legal_actions, legal_mask, priors, values);
  }

  void evaluate_batch(const std::vector<BatchItem>& items) const override {
    base_->evaluate_batch_for_head(head_idx_, items);
  }

  std::unique_ptr<AsyncBatchToken> start_evaluate_batch(
      std::vector<BatchItem> items) const override {
    return base_->start_evaluate_batch_for_head(head_idx_, std::move(items));
  }

 private:
  const infer::BatchedPolicyValueEvaluator* base_;
  int head_idx_;
};

py::dict run_concurrent_selfplay_step_py(
    const std::string& game_id,
    const std::vector<std::uint64_t>& seeds,
    const std::string& latest_model_path,
    const std::vector<std::string>& pool_paths,
    int num_self_threads,
    int num_pool_threads,
    int opponent_pool_max_distinct,
    int simulations,
    int world_cap,
    float c_puct,
    double temperature,
    double dirichlet_alpha,
    double dirichlet_epsilon,
    int dirichlet_on_first_n_plies,
    int max_game_plies,
    bool tail_solve_enabled,
    int tail_solve_depth_limit,
    std::int64_t tail_solve_node_budget,
    float tail_solve_auxiliary_weight,
    double temperature_initial,
    double temperature_final,
    double temperature_halflife_plies,
    double heuristic_guidance_ratio,
    double heuristic_temperature,
    const std::string& heuristic_selector,
    double training_filter_ratio,
    const std::string& opponent_selection,
    const std::string& belief_model_path,
    std::size_t batch_size,
    std::size_t batch_timeout_us,
    std::size_t max_queue_size,
    int intra_op_num_threads,
    int num_inference_threads,
    const std::vector<std::string>& providers,
    const std::vector<int>& devices,
    bool safe_mode,
    int top_k,
    const std::vector<std::string>& pool_belief_paths,
    int leaf_batch_size,
    int fast_simulations,
    double full_search_prob,
    std::optional<float> fpu_reduction,
    bool compact_samples,
    bool uct2_arrival_visits,
    const py::dict& exploration,
    const py::dict& search_options,
    bool disable_cuda_graph,
    bool compact_fp16 = false,
    int fused_num_heads = 1,
    const std::vector<int>& episode_cpo_agent_ids = {},
    const std::vector<int>& episode_cpo_opp_modes = {},
    float opponent_mmd_tau = 0.20f,
    float opponent_mmd_shrink = 4.0f) {
  float mmd_tau = opponent_mmd_tau;
  float mmd_shrink = opponent_mmd_shrink;
  const auto opp_sel = parse_opponent_selection_spec(
      opponent_selection, &mmd_tau, &mmd_shrink);
  validate_opponent_mmd_params(mmd_tau, mmd_shrink);
  const auto exploration_args = parse_selfplay_exploration(exploration);
  const auto search_args = parse_selfplay_search(search_options);
  py::gil_scoped_release release;

  if (seeds.empty()) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: seeds must not be empty");
  }
  if (leaf_batch_size < 1) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: leaf_batch_size must be >= 1");
  }
  const std::size_t total_threads_for_queue =
      static_cast<std::size_t>(num_self_threads + num_pool_threads);
  if (max_queue_size < total_threads_for_queue * static_cast<std::size_t>(leaf_batch_size)) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: max_queue_size (" + std::to_string(max_queue_size) +
        ") < threads (" + std::to_string(total_threads_for_queue) + ") * leaf_batch_size (" +
        std::to_string(leaf_batch_size) + "); the evaluator queue would overflow");
  }
  if (num_self_threads < 0 || num_pool_threads < 0 ||
      num_self_threads + num_pool_threads <= 0) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: num_self_threads + num_pool_threads must be > 0");
  }
  if (latest_model_path.empty()) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: latest_model_path must not be empty");
  }
  if (fused_num_heads < 1) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: fused_num_heads must be >= 1");
  }
  if (fused_num_heads > 1) {
    if (episode_cpo_agent_ids.size() != seeds.size() ||
        episode_cpo_opp_modes.size() != seeds.size()) {
      py::gil_scoped_acquire acquire;
      throw std::invalid_argument(
          "run_concurrent_selfplay_step: episode_cpo_agent_ids and "
          "episode_cpo_opp_modes must match seeds.size() when fused_num_heads > 1");
    }
    for (std::size_t i = 0; i < seeds.size(); ++i) {
      const int aid = episode_cpo_agent_ids[i];
      if (aid < -1 || aid > fused_num_heads - 2) {
        py::gil_scoped_acquire acquire;
        throw std::invalid_argument(
            "run_concurrent_selfplay_step: episode_cpo_agent_ids[" +
            std::to_string(i) + "] = " + std::to_string(aid) +
            " out of range [-1, " + std::to_string(fused_num_heads - 2) + "]");
      }
      const int om = episode_cpo_opp_modes[i];
      if (om < 0 || om > 2) {
        py::gil_scoped_acquire acquire;
        throw std::invalid_argument(
            "run_concurrent_selfplay_step: episode_cpo_opp_modes[" +
            std::to_string(i) + "] = " + std::to_string(om) +
            " out of range [0, 2]");
      }
    }
  } else if (!episode_cpo_agent_ids.empty() || !episode_cpo_opp_modes.empty()) {
    if (episode_cpo_agent_ids.size() != seeds.size() ||
        episode_cpo_opp_modes.size() != seeds.size()) {
      py::gil_scoped_acquire acquire;
      throw std::invalid_argument(
          "run_concurrent_selfplay_step: non-empty episode_cpo_agent_ids and "
          "episode_cpo_opp_modes must match seeds.size()");
    }
  }
  if (fused_num_heads <= 1 && num_pool_threads > 0 && pool_paths.empty()) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: num_pool_threads > 0 but pool_paths empty");
  }
  if (opponent_pool_max_distinct < 1) {
    py::gil_scoped_acquire acquire;
    throw std::invalid_argument(
        "run_concurrent_selfplay_step: opponent_pool_max_distinct must be >= 1");
  }

  // Master bundle owns the encoder + bundle metadata for the whole step.
  auto master = GameRegistry::instance().create_game(game_id, seeds[0]);
  if (!belief_model_path.empty()) master.belief_model_path = belief_model_path;
  const int num_players = master.state->num_players();

  // Pick the actual opponent set used this step: dedup pool_paths, then
  // draw opponent_pool_max_distinct of them uniformly without replacement
  // (seeded by seeds[0], so different steps cycle through the whole pool,
  // matching the legacy path's uniform rng.choice over pool_paths).
  // active_opp_belief_paths[i] is the belief model path paired with
  // active_opp_paths[i]. Empty string means "no belief model for that
  // opponent" (falls back to uniform sampling).
  std::vector<std::string> active_opp_paths;
  std::vector<std::string> active_opp_belief_paths;
  {
    std::vector<size_t> candidates;
    std::unordered_set<std::string> seen;
    for (size_t pi = 0; pi < pool_paths.size(); ++pi) {
      const auto& p = pool_paths[pi];
      if (p.empty() || p == latest_model_path) continue;
      if (seen.insert(p).second) candidates.push_back(pi);
    }
    std::mt19937_64 pick_rng(board_ai::rng::derive_subseed(
        seeds[0], "concurrent_selfplay.opponent_pool"));
    const size_t take = std::min(
        candidates.size(), static_cast<size_t>(opponent_pool_max_distinct));
    for (size_t k = 0; k < take; ++k) {
      std::uniform_int_distribution<size_t> pick(k, candidates.size() - 1);
      std::swap(candidates[k], candidates[pick(pick_rng)]);
    }
    candidates.resize(take);
    std::sort(candidates.begin(), candidates.end());
    for (const size_t pi : candidates) {
      active_opp_paths.push_back(pool_paths[pi]);
      // Pair with belief path if pool_belief_paths is long enough.
      active_opp_belief_paths.push_back(
          pi < pool_belief_paths.size() ? pool_belief_paths[pi] : std::string());
    }
  }

  // Acquire shared cached evaluators (cross-step / cross-CPO-block LRU cache
  // validated by file inode/size/mtime). Unchanged opponent pool, CPO leader,
  // and belief models reuse their ORT CUDA sessions, pinned buffers, and
  // captured CUDA Graphs instead of recreating them every step.
  infer::EvaluatorPool guidance_eval_pool;
  infer::BatchedEvaluatorConfig batched_cfg{};
  batched_cfg.batch_size = batch_size;
  batched_cfg.batch_timeout_us = batch_timeout_us;
  batched_cfg.max_queue_size = max_queue_size;
  batched_cfg.intra_op_num_threads = intra_op_num_threads;
  batched_cfg.num_inference_threads = num_inference_threads;
  batched_cfg.inter_op_num_threads = 1;
  batched_cfg.providers = providers;
  batched_cfg.devices = devices;
  batched_cfg.disable_cuda_graph = disable_cuda_graph;
  auto& eval_cache = infer::SharedEvaluatorCache::instance();
  auto encoder_factory = [&game_id, seed0 = seeds[0]]() -> std::shared_ptr<IFeatureEncoder> {
    auto b = GameRegistry::instance().create_game(game_id, seed0);
    return std::shared_ptr<IFeatureEncoder>(std::move(b.encoder));
  };
  std::shared_ptr<infer::BatchedPolicyValueEvaluator> latest_eval_guard;
  std::vector<std::shared_ptr<infer::BatchedPolicyValueEvaluator>> opp_eval_guards;
  search::IPolicyValueEvaluator* latest_eval = nullptr;
  std::vector<search::IPolicyValueEvaluator*> opp_evals;
  try {
    latest_eval_guard = eval_cache.get_or_create_pv(
        game_id, latest_model_path, encoder_factory, batched_cfg);
    latest_eval = latest_eval_guard.get();
    opp_eval_guards.reserve(active_opp_paths.size());
    opp_evals.reserve(active_opp_paths.size());
    for (const auto& p : active_opp_paths) {
      auto g = eval_cache.get_or_create_pv(game_id, p, encoder_factory, batched_cfg);
      opp_evals.push_back(g.get());
      opp_eval_guards.push_back(std::move(g));
    }
  } catch (const std::exception& e) {
    py::gil_scoped_acquire acquire;
    throw std::runtime_error(
        std::string("run_concurrent_selfplay_step: evaluator creation failed: ") + e.what());
  }

  std::vector<std::unique_ptr<HeadSlicePolicyValueEvaluator>> head_eval_guards;
  std::vector<const search::IPolicyValueEvaluator*> head_evals;
  if (fused_num_heads > 1) {
    if (latest_eval_guard->num_heads() > 1 &&
        latest_eval_guard->num_heads() != fused_num_heads) {
      py::gil_scoped_acquire acquire;
      throw std::invalid_argument(
          "run_concurrent_selfplay_step: latest model has num_heads=" +
          std::to_string(latest_eval_guard->num_heads()) +
          " != fused_num_heads=" + std::to_string(fused_num_heads));
    }
    head_eval_guards.reserve(static_cast<std::size_t>(fused_num_heads));
    head_evals.reserve(static_cast<std::size_t>(fused_num_heads));
    for (int h = 0; h < fused_num_heads; ++h) {
      auto hs = std::make_unique<HeadSlicePolicyValueEvaluator>(
          latest_eval_guard.get(), h);
      head_evals.push_back(hs.get());
      head_eval_guards.push_back(std::move(hs));
    }
  }

  // mcts_pv guidance heuristic evaluator (Phase 2 follow-up): when the
  // selected guidance heuristic is a mcts_pv with model_path, the
  // per-bundle OnnxPolicyValueEvaluator is replaced inside each worker
  // thread's bundle.heuristics with this shared BatchedEvaluator so all
  // sampling threads' guidance MCTS calls batch together. heuristic types
  // without model_path (rule, hand-written PV) are left untouched.
  search::IPolicyValueEvaluator* guidance_eval = nullptr;
  std::string guidance_model_path;
  if (heuristic_guidance_ratio > 0.0 && !heuristic_selector.empty()
      && master.heuristics.has(heuristic_selector)) {
    auto* h = const_cast<board_ai::IHeuristic*>(
        &master.heuristics.get(heuristic_selector));
    if (auto* pvh = dynamic_cast<board_ai::heuristic::MctsPVHeuristic*>(h)) {
      const std::string& mp = pvh->model_path_hint();
      if (!mp.empty()) {
        if (max_queue_size < total_threads_for_queue *
                                 static_cast<std::size_t>(pvh->leaf_batch_size())) {
          py::gil_scoped_acquire acquire;
          throw std::invalid_argument(
              "run_concurrent_selfplay_step: max_queue_size (" +
              std::to_string(max_queue_size) + ") < threads (" +
              std::to_string(total_threads_for_queue) + ") * guidance heuristic '" +
              heuristic_selector + "' leaf_batch_size (" +
              std::to_string(pvh->leaf_batch_size()) +
              "); the evaluator queue would overflow");
        }
        try {
          guidance_eval = guidance_eval_pool.get_or_create(
              mp, pvh->encoder_hint(), batched_cfg);
          guidance_model_path = mp;
        } catch (const std::exception& e) {
          py::gil_scoped_acquire acquire;
          throw std::runtime_error(
              std::string("run_concurrent_selfplay_step: guidance evaluator "
                          "creation failed for '") + mp + "': " + e.what());
        }
      }
    }
  }

  // Per-pool-opp split evaluator: when a pool seat (non-latest) uses opp_X,
  // the latest seat's MCTS still wants `latest` for value but `opp_X`'s
  // policy at non-latest perspective_player nodes (matches
  // run_selfplay_episodes_batch's split semantics). Pre-build one split
  // evaluator per opp.
  std::vector<std::unique_ptr<infer::SplitPolicyValueEvaluator>> split_evals;
  // split_eval_for_opp[i] = split(latest, opp_evals[i], latest_seat=*)
  // We don't bind a specific latest_seat here because each pool episode
  // chooses its own; SplitPolicyValueEvaluator's latest_seat parameter is
  // baked into the constructor though, so we'll build one *per (opp, seat)*
  // lazily inside the worker. For now just keep opp evaluators ready.

  // Belief evaluator: shared cached BatchedBeliefEvaluator so all sampling
  // threads share one queue + EP path and unchanged belief models stay warm.
  std::shared_ptr<infer::BatchedBeliefEvaluator> belief_evaluator;
  const IBeliefEvaluator* belief_evaluator_ptr = nullptr;
  if (master.belief_feature_extractor && !master.belief_model_path.empty()) {
    try {
      belief_evaluator = eval_cache.get_or_create_belief(
          master.belief_model_path, batched_cfg);
    } catch (const std::exception& e) {
      py::gil_scoped_acquire acquire;
      throw std::runtime_error(
          "run_concurrent_selfplay_step: failed to load belief model '" +
          master.belief_model_path + "': " + e.what());
    }
    belief_evaluator_ptr = belief_evaluator.get();
  }

  // Pool-opponent belief evaluators: one cached BatchedBeliefEvaluator per
  // distinct belief_model_path across pool opponents.
  std::unordered_map<std::string, std::shared_ptr<infer::BatchedBeliefEvaluator>>
      pool_belief_evaluators;
  // opp_belief_eval_ptrs[i] = evaluator for active_opp_belief_paths[i],
  // nullptr if that opponent has no belief model.
  std::vector<const IBeliefEvaluator*> opp_belief_eval_ptrs(
      active_opp_belief_paths.size(), nullptr);
  if (master.belief_feature_extractor) {
    for (size_t i = 0; i < active_opp_belief_paths.size(); ++i) {
      const auto& bp = active_opp_belief_paths[i];
      if (bp.empty()) continue;
      // If it's the same as the latest belief, reuse that evaluator.
      if (belief_evaluator && bp == master.belief_model_path) {
        opp_belief_eval_ptrs[i] = belief_evaluator_ptr;
        continue;
      }
      auto it = pool_belief_evaluators.find(bp);
      if (it != pool_belief_evaluators.end()) {
        opp_belief_eval_ptrs[i] = it->second.get();
      } else {
        try {
          auto be = eval_cache.get_or_create_belief(bp, batched_cfg);
          opp_belief_eval_ptrs[i] = be.get();
          pool_belief_evaluators.emplace(bp, std::move(be));
        } catch (const std::exception& e) {
          py::gil_scoped_acquire acquire;
          throw std::runtime_error(
              "run_concurrent_selfplay_step: failed to load pool belief model '" +
              bp + "': " + e.what());
        }
      }
    }
  }

  auto cfg = build_selfplay_config(
      simulations, world_cap, c_puct, temperature,
      dirichlet_alpha, dirichlet_epsilon, dirichlet_on_first_n_plies,
      max_game_plies, tail_solve_enabled, tail_solve_depth_limit,
      tail_solve_node_budget, tail_solve_auxiliary_weight,
      temperature_initial, temperature_final, temperature_halflife_plies,
      heuristic_guidance_ratio, heuristic_temperature,
      training_filter_ratio, opp_sel, safe_mode, top_k, fpu_reduction,
      uct2_arrival_visits, mmd_tau, mmd_shrink);
  cfg.leaf_batch_size = leaf_batch_size;
  cfg.fast_simulations = fast_simulations;
  cfg.full_search_prob = full_search_prob;
  cfg.encode_fast_samples = !compact_samples;
  apply_selfplay_exploration(cfg, exploration_args);
  apply_selfplay_search(cfg, search_args);

  // ------------------------------------------------------------
  // Thread pool: shared seed counter (work-stealing). Each thread fixed in
  // self/pool mode; whoever grabs a seed runs that mode. Self/pool ratio
  // emerges naturally from thread speed × thread count (faster mode runs
  // more episodes — matches plan v0.7 §1.5.2).
  // ------------------------------------------------------------
  const std::size_t total_episodes = seeds.size();
  std::vector<runtime::SelfplayEpisodeResult> results(total_episodes);
  std::vector<int> result_latest_seat(total_episodes, -1);   // -1 = self/mirror
  std::vector<std::string> result_opponent(total_episodes);  // "" = self/mirror
  std::vector<std::exception_ptr> errors(total_episodes);
  std::atomic<std::size_t> next_idx{0};

  // Per-thread (deterministic) RNGs for pool-mode opp/seat selection.
  // Seeded from seeds[0] + thread_id so reruns of the same step replay
  // identical pool draws.
  auto run_one_episode =
      [&](std::size_t idx, int thread_id, bool is_pool) {
    const std::uint64_t seed = seeds[idx];
    auto bundle = GameRegistry::instance().create_game(game_id, seed);
    if (!belief_model_path.empty()) bundle.belief_model_path = belief_model_path;

    // mcts_pv guidance heuristic hot-swap: replace per-bundle ONNX session
    // with the shared BatchedEvaluator from the pool, so all sampling
    // threads' guidance MCTS calls feed one batched queue. No-op when
    // guidance heuristic isn't a mcts_pv with model_path, or when the
    // ratio is 0 (selfplay didn't load it).
    board_ai::IHeuristic* heuristic_ptr = nullptr;
    if (heuristic_guidance_ratio > 0.0 && !heuristic_selector.empty()
        && bundle.heuristics.has(heuristic_selector)) {
      heuristic_ptr = const_cast<board_ai::IHeuristic*>(
          &bundle.heuristics.get(heuristic_selector));
      if (guidance_eval) {
        if (auto* pvh = dynamic_cast<board_ai::heuristic::MctsPVHeuristic*>(
                heuristic_ptr)) {
          pvh->replace_evaluator(guidance_eval);
        }
      }
    }

    auto pp = clone_per_seat_from_bundle(bundle, num_players);

    // Decide per-seat evaluator routing.
    // Mirror: every seat uses latest_eval.
    // Pool: pick latest_seat + opp from active_opp_paths via thread-local
    //       RNG seeded by (seeds[0], thread_id, idx). Wrap latest seat's
    //       evaluator in SplitPolicyValueEvaluator so its MCTS uses opp
    //       policy at non-latest perspective.
    int chosen_latest_seat = -1;
    std::string chosen_opponent;
    std::vector<const search::IPolicyValueEvaluator*> seat_eval_ptrs(
        static_cast<size_t>(num_players), latest_eval);

    // Per-seat belief evaluator vector. Mirror: all seats use latest.
    // Pool: latest seat uses latest, opponent seats use paired belief.
    std::vector<const IBeliefEvaluator*> per_seat_belief_evals;
    if (belief_evaluator_ptr) {
      per_seat_belief_evals.assign(
          static_cast<size_t>(num_players), belief_evaluator_ptr);
    }

    if (fused_num_heads > 1) {
      const int aid = episode_cpo_agent_ids[idx];
      const auto* learner_eval = head_evals[static_cast<std::size_t>(aid + 1)];
      const int opp_mode = episode_cpo_opp_modes[idx];
      seat_eval_ptrs.assign(static_cast<size_t>(num_players), learner_eval);

      if (opp_mode == 1 && !opp_evals.empty()) {
        std::mt19937_64 thread_rng(
            board_ai::rng::derive_subseed(
                seeds[0], "concurrent_selfplay.pool_dispatch",
                static_cast<std::uint64_t>(thread_id) * 1009ULL + idx));
        std::uniform_int_distribution<int> seat_dist(0, num_players - 1);
        std::uniform_int_distribution<size_t> opp_dist(0, opp_evals.size() - 1);
        chosen_latest_seat = seat_dist(thread_rng);
        const size_t chosen_opp_idx = opp_dist(thread_rng);
        chosen_opponent = active_opp_paths[chosen_opp_idx];
        auto* opp_eval = opp_evals[chosen_opp_idx];
        for (int p = 0; p < num_players; ++p) {
          seat_eval_ptrs[static_cast<size_t>(p)] =
              (p == chosen_latest_seat) ? learner_eval : opp_eval;
        }
        const IBeliefEvaluator* opp_belief =
            (chosen_opp_idx < opp_belief_eval_ptrs.size())
                ? opp_belief_eval_ptrs[chosen_opp_idx]
                : nullptr;
        if (belief_evaluator_ptr || opp_belief) {
          if (per_seat_belief_evals.empty()) {
            per_seat_belief_evals.assign(
                static_cast<size_t>(num_players), nullptr);
          }
          for (int p = 0; p < num_players; ++p) {
            per_seat_belief_evals[static_cast<size_t>(p)] =
                (p == chosen_latest_seat) ? belief_evaluator_ptr : opp_belief;
          }
        }
      } else if (opp_mode == 2) {
        std::mt19937_64 thread_rng(
            board_ai::rng::derive_subseed(
                seeds[0], "concurrent_selfplay.pool_dispatch",
                static_cast<std::uint64_t>(thread_id) * 1009ULL + idx));
        std::uniform_int_distribution<int> seat_dist(0, num_players - 1);
        chosen_latest_seat = seat_dist(thread_rng);
        chosen_opponent = latest_model_path;
        const auto* leader_eval = head_evals[0];
        for (int p = 0; p < num_players; ++p) {
          seat_eval_ptrs[static_cast<size_t>(p)] =
              (p == chosen_latest_seat) ? learner_eval : leader_eval;
        }
      }
    } else if (is_pool && !opp_evals.empty()) {
      std::mt19937_64 thread_rng(
          board_ai::rng::derive_subseed(
              seeds[0], "concurrent_selfplay.pool_dispatch",
              static_cast<std::uint64_t>(thread_id) * 1009ULL + idx));
      std::uniform_int_distribution<int> seat_dist(0, num_players - 1);
      std::uniform_int_distribution<size_t> opp_dist(0, opp_evals.size() - 1);
      chosen_latest_seat = seat_dist(thread_rng);
      const size_t chosen_opp_idx = opp_dist(thread_rng);
      chosen_opponent = active_opp_paths[chosen_opp_idx];
      auto* opp_eval = opp_evals[chosen_opp_idx];
      // No split evaluator: latest seat uses latest, opp seats use opp.
      // SplitPolicyValueEvaluator's "opp policy + latest value" hybrid is
      // a Phase 1.x optimization; we keep it off by default because it
      // doubles eval calls per leaf — a serious cost under shared-queue
      // batched inference. Re-enable later if measurements warrant it.
      for (int p = 0; p < num_players; ++p) {
        seat_eval_ptrs[static_cast<size_t>(p)] =
            (p == chosen_latest_seat) ? latest_eval : opp_eval;
      }

      // Per-seat belief: latest seat keeps latest belief, opponent seats
      // use the belief model paired with this opponent's checkpoint.
      const IBeliefEvaluator* opp_belief =
          (chosen_opp_idx < opp_belief_eval_ptrs.size())
              ? opp_belief_eval_ptrs[chosen_opp_idx]
              : nullptr;
      if (belief_evaluator_ptr || opp_belief) {
        if (per_seat_belief_evals.empty()) {
          per_seat_belief_evals.assign(
              static_cast<size_t>(num_players), nullptr);
        }
        for (int p = 0; p < num_players; ++p) {
          per_seat_belief_evals[static_cast<size_t>(p)] =
              (p == chosen_latest_seat) ? belief_evaluator_ptr : opp_belief;
        }
      }
    }

    runtime::PolicyEvaluatorFactory eval_factory =
        [&seat_eval_ptrs](int player) -> const search::IPolicyValueEvaluator& {
      return *seat_eval_ptrs[static_cast<size_t>(player)];
    };

    results[idx] = runtime::run_selfplay_episode(
        *bundle.state, *bundle.rules, *bundle.value_model, eval_factory,
        cfg, seed,
        pp.trackers,
        pp.states,
        bundle.public_state_applier,
        bundle.encoder.get(),
        bundle.tail_solver.get(),
        bundle.adjudicator,
        bundle.auxiliary_scorer,
        heuristic_ptr,
        bundle.training_action_filter,
        bundle.tail_solve_trigger,
        bundle.episode_stats_extractor,
        /*trace_perspective=*/-1,
        /*trace_belief_tracker=*/nullptr,
        bundle.public_event_extractor,
        bundle.events_only_extractor,
        bundle.belief_feature_extractor.get(),
        per_seat_belief_evals,
        bundle.belief_label_extractor.get());
    result_latest_seat[idx] = chosen_latest_seat;
    result_opponent[idx] = chosen_opponent;
  };

  auto worker_fn = [&](int thread_id, bool is_pool) {
    while (true) {
      const std::size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
      if (idx >= total_episodes) break;
      try {
        run_one_episode(idx, thread_id, is_pool);
      } catch (...) {
        errors[idx] = std::current_exception();
      }
    }
  };

  std::vector<std::thread> threads;
  const int total_threads = num_self_threads + num_pool_threads;
  threads.reserve(static_cast<size_t>(total_threads));
  // Pool threads with empty pool_paths fall back to mirror (treat as self).
  const bool effective_pool = num_pool_threads > 0 && !opp_evals.empty();
  for (int t = 0; t < num_self_threads; ++t) {
    threads.emplace_back(worker_fn, t, /*is_pool=*/false);
  }
  for (int t = 0; t < num_pool_threads; ++t) {
    threads.emplace_back(worker_fn, num_self_threads + t,
                         /*is_pool=*/effective_pool);
  }
  for (auto& th : threads) th.join();

  for (std::size_t i = 0; i < total_episodes; ++i) {
    if (errors[i]) {
      py::gil_scoped_acquire acquire;
      std::rethrow_exception(errors[i]);
    }
  }

  py::gil_scoped_acquire acquire;
  py::list episodes;
  for (std::size_t i = 0; i < results.size(); ++i) {
    py::dict ep = result_to_py(results[i], master, compact_samples, compact_fp16);
    results[i] = {};
    ep["latest_seat"] = result_latest_seat[i];
    ep["pool_opponent"] = result_opponent[i];
    if (!episode_cpo_agent_ids.empty()) {
      ep["cpo_agent_id"] = episode_cpo_agent_ids[i];
      ep["cpo_opp_is_leader"] = (episode_cpo_opp_modes[i] == 2);
    }
    episodes.append(ep);
  }
  py::dict out;
  out["episodes"] = episodes;
  py::dict stats;
  stats["num_self_threads"] = num_self_threads;
  stats["num_pool_threads"] = num_pool_threads;
  stats["active_opp_paths"] = active_opp_paths;
  stats["total_episodes"] = static_cast<int>(total_episodes);
  out["stats"] = stats;
  return out;
}


}  // namespace

void register_selfplay_bindings(py::module_& m) {
  m.def("run_selfplay_episode", &run_selfplay_episode_py,
      py::arg("game_id"),
      py::arg("seed"),
      py::arg("model_path") = "",
      py::arg("simulations") = 200,
      py::arg("world_cap") = 0,
      py::arg("c_puct") = 1.4f,
      py::arg("temperature") = 1.0,
      py::arg("dirichlet_alpha") = 0.3,
      py::arg("dirichlet_epsilon") = 0.25,
      py::arg("dirichlet_on_first_n_plies") = 30,
      py::arg("max_game_plies") = 500,
      py::arg("tail_solve_enabled") = false,
      py::arg("tail_solve_depth_limit") = 5,
      py::arg("tail_solve_node_budget") = 10000000LL,
      py::arg("tail_solve_auxiliary_weight") = 0.0f,
      py::arg("temperature_initial") = -1.0,
      py::arg("temperature_final") = -1.0,
      py::arg("temperature_halflife_plies") = 0.0,
      py::arg("heuristic_guidance_ratio") = 0.0,
      py::arg("heuristic_temperature") = 0.0,
      py::arg("training_filter_ratio") = 1.0,
      py::arg("trace_perspective") = -1,
      py::arg("opponent_selection") = std::string("puct"),
      py::arg("belief_model_path") = std::string(""),
      py::arg("heuristic_selector") = std::string(""),
      py::arg("safe_mode") = false,
      py::arg("top_k") = 0,
      py::arg("fpu_reduction") = py::none(),
      py::arg("uct2_arrival_visits").noconvert() = true,
      py::arg("exploration") = py::dict(),
      py::arg("opponent_mmd_tau") = 0.20f,
      py::arg("opponent_mmd_shrink") = 4.0f);

  m.def("run_selfplay_episodes_batch", &run_selfplay_episodes_batch_py,
      py::arg("game_id"),
      py::arg("seeds"),
      py::arg("model_paths"),
      py::arg("simulations") = 200,
      py::arg("world_cap") = 0,
      py::arg("c_puct") = 1.4f,
      py::arg("temperature") = 1.0,
      py::arg("dirichlet_alpha") = 0.3,
      py::arg("dirichlet_epsilon") = 0.25,
      py::arg("dirichlet_on_first_n_plies") = 30,
      py::arg("max_game_plies") = 500,
      py::arg("tail_solve_enabled") = false,
      py::arg("tail_solve_depth_limit") = 5,
      py::arg("tail_solve_node_budget") = 10000000LL,
      py::arg("tail_solve_auxiliary_weight") = 0.0f,
      py::arg("temperature_initial") = -1.0,
      py::arg("temperature_final") = -1.0,
      py::arg("temperature_halflife_plies") = 0.0,
      py::arg("heuristic_guidance_ratio") = 0.0,
      py::arg("heuristic_temperature") = 0.0,
      py::arg("training_filter_ratio") = 1.0,
      py::arg("opponent_selection") = std::string("puct"),
      py::arg("belief_model_path") = std::string(""),
      py::arg("heuristic_selector") = std::string(""),
      py::arg("latest_seat") = -1,
      py::arg("safe_mode") = false,
      py::arg("top_k") = 0,
      py::arg("belief_model_paths") = std::vector<std::string>{},
      py::arg("fpu_reduction") = py::none(),
      py::arg("uct2_arrival_visits").noconvert() = true,
      py::arg("exploration") = py::dict(),
      py::arg("opponent_mmd_tau") = 0.20f,
      py::arg("opponent_mmd_shrink") = 4.0f);

  m.def("run_concurrent_selfplay_step", &run_concurrent_selfplay_step_py,
      py::arg("game_id"),
      py::arg("seeds"),
      py::arg("latest_model_path"),
      py::arg("pool_paths") = std::vector<std::string>{},
      py::arg("num_self_threads"),
      py::arg("num_pool_threads") = 0,
      py::arg("opponent_pool_max_distinct") = 3,
      py::arg("simulations") = 200,
      py::arg("world_cap") = 0,
      py::arg("c_puct") = 1.4f,
      py::arg("temperature") = 1.0,
      py::arg("dirichlet_alpha") = 0.3,
      py::arg("dirichlet_epsilon") = 0.25,
      py::arg("dirichlet_on_first_n_plies") = 30,
      py::arg("max_game_plies") = 500,
      py::arg("tail_solve_enabled") = false,
      py::arg("tail_solve_depth_limit") = 5,
      py::arg("tail_solve_node_budget") = 10000000LL,
      py::arg("tail_solve_auxiliary_weight") = 0.0f,
      py::arg("temperature_initial") = -1.0,
      py::arg("temperature_final") = -1.0,
      py::arg("temperature_halflife_plies") = 0.0,
      py::arg("heuristic_guidance_ratio") = 0.0,
      py::arg("heuristic_temperature") = 0.0,
      py::arg("heuristic_selector") = std::string(""),
      py::arg("training_filter_ratio") = 1.0,
      py::arg("opponent_selection") = std::string("puct"),
      py::arg("belief_model_path") = std::string(""),
      py::arg("batch_size") = std::size_t{32},
      py::arg("batch_timeout_us") = std::size_t{50},
      py::arg("max_queue_size") = std::size_t{256},
      py::arg("intra_op_num_threads") = 2,
      py::arg("num_inference_threads") = 1,
      py::arg("providers") = std::vector<std::string>{},
      py::arg("devices") = std::vector<int>{},
      py::arg("safe_mode") = false,
      py::arg("top_k") = 0,
      py::arg("pool_belief_paths") = std::vector<std::string>{},
      py::arg("leaf_batch_size") = 1,
      py::arg("fast_simulations") = 0,
      py::arg("full_search_prob") = 1.0,
      py::arg("fpu_reduction") = py::none(),
      py::arg("compact_samples") = false,
      py::arg("uct2_arrival_visits").noconvert() = true,
      py::arg("exploration") = py::dict(),
      py::arg("search") = py::dict(),
      py::arg("disable_cuda_graph") = false,
      py::arg("compact_fp16") = false,
      py::arg("fused_num_heads") = 1,
      py::arg("episode_cpo_agent_ids") = std::vector<int>{},
      py::arg("episode_cpo_opp_modes") = std::vector<int>{},
      py::arg("opponent_mmd_tau") = 0.20f,
      py::arg("opponent_mmd_shrink") = 4.0f);

  m.def("clear_evaluator_cache", []() {
    py::gil_scoped_release release;
    infer::SharedEvaluatorCache::instance().clear();
  });
}

}  // namespace dinoboard_py
