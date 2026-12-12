#pragma once

// EvaluatorPool — owns one BatchedPolicyValueEvaluator per distinct
// `model_path` referenced during a selfplay/arena/eval step. Sampling workers
// route leaf eval requests by model_path; the pool ensures each independent
// network has its own queue + inference thread, and that switching steps
// (selfplay → arena → eval) reloads only the evaluators that actually changed.
//
// Lifecycle: caller (ConcurrentSelfplayRunner / arena_runner / eval_runner)
// constructs a pool at step entry, calls `get_or_create(...)` for each model
// it'll need, and destroys the pool at step exit. Destruction joins all
// inference threads (BatchedPolicyValueEvaluator's destructor handles this).
//
// Thread-safety: `get_or_create` is mutex-protected. Once an evaluator is
// returned, callers may use it concurrently (BatchedPolicyValueEvaluator
// itself is thread-safe — multiple sampling workers calling evaluate() in
// parallel is the intended use).

#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "batched_belief_evaluator.h"
#include "batched_policy_value_evaluator.h"

namespace board_ai::infer {

class EvaluatorPool {
 public:
  EvaluatorPool() = default;
  ~EvaluatorPool() = default;

  EvaluatorPool(const EvaluatorPool&) = delete;
  EvaluatorPool& operator=(const EvaluatorPool&) = delete;

  // Returns a pointer to the BatchedPolicyValueEvaluator for `model_path`,
  // creating one on first access. The pool retains ownership; pointer is
  // valid until pool destruction.
  //
  // `encoder` and `cfg` are used only on first creation; subsequent calls
  // with the same model_path return the existing evaluator (encoder/cfg
  // ignored — this matches OnnxPolicyValueEvaluator's session-cache
  // semantics where a model is loaded once per process).
  //
  // Throws if model_path is empty or if BatchedPolicyValueEvaluator
  // construction fails.
  search::IPolicyValueEvaluator* get_or_create(
      const std::string& model_path,
      const IFeatureEncoder* encoder,
      const BatchedEvaluatorConfig& cfg);

  // For diagnostics / profile_metrics.
  std::size_t size() const;

 private:
  mutable std::mutex mu_;
  std::unordered_map<std::string, std::unique_ptr<BatchedPolicyValueEvaluator>> by_path_;
};

// Process-wide LRU cache of BatchedPolicyValueEvaluator and
// BatchedBeliefEvaluator instances keyed by (game_id, resolved_path,
// BatchedEvaluatorConfig) and validated against the model file's
// (dev, inode, size, mtime). Avoids destroying and recreating ORT CUDA
// sessions + pinned buffers + CUDA Graphs across training steps and across
// CPO agent blocks for unchanged models (opponent pool, leader, belief).
//
// Each entry retains a shared_ptr<IFeatureEncoder> declared before the
// evaluator so the encoder is guaranteed to outlive the evaluator.
// Controlled by env `DINO_EVAL_CACHE_MAX` (default 8; 0 disables caching).
class SharedEvaluatorCache {
 public:
  static SharedEvaluatorCache& instance();

  std::shared_ptr<BatchedPolicyValueEvaluator> get_or_create_pv(
      const std::string& game_id,
      const std::string& model_path,
      const std::function<std::shared_ptr<IFeatureEncoder>()>& encoder_factory,
      const BatchedEvaluatorConfig& cfg);

  std::shared_ptr<BatchedBeliefEvaluator> get_or_create_belief(
      const std::string& model_path,
      const BatchedEvaluatorConfig& cfg);

  void clear();

 private:
  SharedEvaluatorCache();

  struct FileStamp {
    bool valid = false;
    std::uint64_t dev = 0;
    std::uint64_t ino = 0;
    std::int64_t size = 0;
    std::int64_t mtime_sec = 0;
    std::int64_t mtime_nsec = 0;

    bool operator==(const FileStamp& o) const noexcept {
      return valid && o.valid && dev == o.dev && ino == o.ino &&
             size == o.size && mtime_sec == o.mtime_sec &&
             mtime_nsec == o.mtime_nsec;
    }
  };

  struct PvEntry {
    std::string key;
    FileStamp stamp;
    // Declaration order matters: encoder outlives evaluator on destruction.
    std::shared_ptr<IFeatureEncoder> encoder;
    std::shared_ptr<BatchedPolicyValueEvaluator> evaluator;
  };

  struct BeliefEntry {
    std::string key;
    FileStamp stamp;
    std::shared_ptr<BatchedBeliefEvaluator> evaluator;
  };

  static FileStamp stat_file(const std::string& path);
  static std::string make_pv_key(const std::string& game_id,
                                 const std::string& resolved_path,
                                 const BatchedEvaluatorConfig& cfg);
  static std::string make_belief_key(const std::string& model_path,
                                     const BatchedEvaluatorConfig& cfg);

  std::size_t max_pv_entries_ = 8;
  std::size_t max_belief_entries_ = 4;
  std::mutex mu_;
  std::list<PvEntry> pv_lru_;
  std::unordered_map<std::string, std::list<PvEntry>::iterator> pv_index_;
  std::list<BeliefEntry> belief_lru_;
  std::unordered_map<std::string, std::list<BeliefEntry>::iterator> belief_index_;
};

}  // namespace board_ai::infer
