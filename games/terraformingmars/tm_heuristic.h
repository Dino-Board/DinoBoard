#pragma once

#include <cstdint>
#include <string>

#include "../../engine/core/heuristic.h"

namespace board_ai::terraformingmars {

struct TMState;

// Static position evaluation from `me`'s perspective in M€-equivalents
// (BGA Arena Standard: 4 standard maps, Prelude, 215 project cards, 18 corps,
// kNumActions = 1360). Combines real-time 9-item VP breakdown difference,
// horizon-scaled 6-resource production NPV, 6-resource + Psychrophiles microbe
// M€ value, playable hand card NPV, dynamic 20-milestone/20-award race
// progress, plant exposure risk, and corp/card engine bonuses.
double evaluate_position(const TMState& st, int me) noexcept;

struct TMLookaheadConfig {
  int depth = 3;          // Whole own turns searched (each 1-2 main actions + op_stack)
  int width = 8;          // Beam width kept at each depth
  int max_per_root = 3;   // Per-root diversity cap in beam
  int max_roots = 14;     // Max main-phase root actions expanded (shortlist by rule_v1)
  int max_hex_roots = 8;  // Max hex candidates expanded when root is kPhaseSelectHex
  int follow_first = 8;   // Max first actions expanded at depth >= 1
  int follow_second = 5;  // Max second actions (incl. skip_second) per whole turn
};

struct TMMonteCarloConfig {
  TMLookaheadConfig beam{};
  int candidates = 6;       // Top-K beam candidates refined by MC rollouts
  int rollouts = 24;        // Cross-world rollouts per candidate
  int replies = 2;          // Full round cycles (~8-12 plies) simulated with rule_v1
  double prior_weight = 0.25;
  double seconds = 0.0;     // >0: wall-clock deadline in seconds (after >=1 rollout)
};

// Compact quantitative strategy heuristic (`rule_v1`) for Terraforming Mars.
class TMHeuristic final : public IHeuristic {
 public:
  explicit TMHeuristic(std::string instance_name = "rule_v1")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
};

// Whole-turn beam lookahead heuristic (`beam_3x8`).
class TMBeamHeuristic final : public IHeuristic {
 public:
  TMBeamHeuristic(std::string instance_name = "beam_3x8",
                  TMLookaheadConfig cfg = {})
      : name_(std::move(instance_name)), cfg_(cfg) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
  TMLookaheadConfig cfg_;
};

// Beam + multi-world Monte Carlo rollout heuristic (`mc_beam` / `mc_beam_5s`).
class TMMCHeuristic final : public IHeuristic {
 public:
  TMMCHeuristic(std::string instance_name = "mc_beam",
                TMMonteCarloConfig cfg = {})
      : name_(std::move(instance_name)), cfg_(cfg) {}

  std::string name() const override { return name_; }

  HeuristicResult pick(IGameState& masked_state,
                       const IBeliefTracker* tracker,
                       const IGameRules& rules,
                       std::uint64_t rng_seed) const override;

 private:
  std::string name_;
  TMMonteCarloConfig cfg_;
};

}  // namespace board_ai::terraformingmars
