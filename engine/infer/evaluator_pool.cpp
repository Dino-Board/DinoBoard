#include "evaluator_pool.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#include <sys/stat.h>
#else
#include <sys/stat.h>
#endif

namespace board_ai::infer {

search::IPolicyValueEvaluator* EvaluatorPool::get_or_create(
    const std::string& model_path,
    const IFeatureEncoder* encoder,
    const BatchedEvaluatorConfig& cfg) {
  if (model_path.empty()) {
    throw std::runtime_error(
        "EvaluatorPool::get_or_create: model_path must not be empty");
  }
  const std::string cache_key =
      model_path + '\x1f' +
      std::to_string(reinterpret_cast<std::uintptr_t>(encoder));
  std::lock_guard<std::mutex> lk(mu_);
  auto it = by_path_.find(cache_key);
  if (it != by_path_.end()) {
    return it->second.get();
  }
  auto ev = std::make_unique<BatchedPolicyValueEvaluator>(
      model_path, encoder, cfg);
  auto* raw = ev.get();
  by_path_.emplace(cache_key, std::move(ev));
  return raw;
}

std::size_t EvaluatorPool::size() const {
  std::lock_guard<std::mutex> lk(mu_);
  return by_path_.size();
}

SharedEvaluatorCache& SharedEvaluatorCache::instance() {
  // Intentionally leaked heap singleton so process teardown never races
  // CUDA/ORT driver shutdown; training loops call `clear()` in `finally`.
  static auto* cache = new SharedEvaluatorCache();
  return *cache;
}

SharedEvaluatorCache::SharedEvaluatorCache() {
  if (const char* env = std::getenv("DINO_EVAL_CACHE_MAX")) {
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end && end != env && v >= 0) {
      max_pv_entries_ = static_cast<std::size_t>(v);
      max_belief_entries_ = std::min<std::size_t>(max_pv_entries_, 4);
    }
  }
}

SharedEvaluatorCache::FileStamp SharedEvaluatorCache::stat_file(
    const std::string& path) {
  FileStamp s{};
#if defined(_WIN32)
  struct _stat64 st {};
  if (_stat64(path.c_str(), &st) == 0) {
    s.valid = true;
    s.dev = static_cast<std::uint64_t>(st.st_dev);
    s.ino = static_cast<std::uint64_t>(st.st_ino);
    s.size = static_cast<std::int64_t>(st.st_size);
    s.mtime_sec = static_cast<std::int64_t>(st.st_mtime);
    s.mtime_nsec = 0;
  }
#else
  struct stat st {};
  if (::stat(path.c_str(), &st) == 0) {
    s.valid = true;
    s.dev = static_cast<std::uint64_t>(st.st_dev);
    s.ino = static_cast<std::uint64_t>(st.st_ino);
    s.size = static_cast<std::int64_t>(st.st_size);
#if defined(__APPLE__)
    s.mtime_sec = static_cast<std::int64_t>(st.st_mtimespec.tv_sec);
    s.mtime_nsec = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
    s.mtime_sec = static_cast<std::int64_t>(st.st_mtim.tv_sec);
    s.mtime_nsec = static_cast<std::int64_t>(st.st_mtim.tv_nsec);
#endif
  }
#endif
  return s;
}

namespace {

void append_cfg_key(std::ostringstream& oss, const BatchedEvaluatorConfig& cfg) {
  oss << "|bs=" << cfg.batch_size
      << "|bt=" << cfg.batch_timeout_us
      << "|mq=" << cfg.max_queue_size
      << "|intra=" << cfg.intra_op_num_threads
      << "|inter=" << cfg.inter_op_num_threads
      << "|ninf=" << cfg.num_inference_threads
      << "|prov=";
  for (std::size_t i = 0; i < cfg.providers.size(); ++i) {
    if (i) oss << ',';
    oss << cfg.providers[i];
  }
  oss << "|dev=";
  for (std::size_t i = 0; i < cfg.devices.size(); ++i) {
    if (i) oss << ',';
    oss << cfg.devices[i];
  }
  oss << "|nocg=" << (cfg.disable_cuda_graph ? 1 : 0);
}

}  // namespace

std::string SharedEvaluatorCache::make_pv_key(
    const std::string& game_id,
    const std::string& resolved_path,
    const BatchedEvaluatorConfig& cfg) {
  std::ostringstream oss;
  oss << game_id << '|' << resolved_path;
  append_cfg_key(oss, cfg);
  return oss.str();
}

std::string SharedEvaluatorCache::make_belief_key(
    const std::string& model_path,
    const BatchedEvaluatorConfig& cfg) {
  std::ostringstream oss;
  oss << model_path;
  append_cfg_key(oss, cfg);
  return oss.str();
}

std::shared_ptr<BatchedPolicyValueEvaluator> SharedEvaluatorCache::get_or_create_pv(
    const std::string& game_id,
    const std::string& model_path,
    const std::function<std::shared_ptr<IFeatureEncoder>()>& encoder_factory,
    const BatchedEvaluatorConfig& cfg) {
  if (model_path.empty()) {
    throw std::runtime_error(
        "SharedEvaluatorCache::get_or_create_pv: model_path must not be empty");
  }
  const std::string resolved = resolve_preferred_model_path(model_path, cfg.providers);
  const FileStamp stamp = stat_file(resolved);

  if (max_pv_entries_ == 0 || !stamp.valid) {
    auto enc = encoder_factory();
    // Alias shared_ptr keeping `enc` alive for the lifetime of the evaluator.
    struct Holder {
      std::shared_ptr<IFeatureEncoder> encoder;
      BatchedPolicyValueEvaluator evaluator;
      Holder(std::shared_ptr<IFeatureEncoder> e,
             std::string mp,
             const BatchedEvaluatorConfig& c)
          : encoder(std::move(e)), evaluator(std::move(mp), encoder.get(), c) {}
    };
    auto h = std::make_shared<Holder>(std::move(enc), resolved, cfg);
    return std::shared_ptr<BatchedPolicyValueEvaluator>(h, &h->evaluator);
  }

  const std::string key = make_pv_key(game_id, resolved, cfg);
  std::vector<PvEntry> stale;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pv_index_.find(key);
    if (it != pv_index_.end()) {
      if (it->second->stamp == stamp) {
        pv_lru_.splice(pv_lru_.begin(), pv_lru_, it->second);
        return it->second->evaluator;
      }
      // File changed on disk: release stale CUDA session before allocating new one.
      stale.push_back(std::move(*it->second));
      pv_lru_.erase(it->second);
      pv_index_.erase(it);
    }
  }
  stale.clear();

  auto enc = encoder_factory();
  struct Holder {
    std::shared_ptr<IFeatureEncoder> encoder;
    BatchedPolicyValueEvaluator evaluator;
    Holder(std::shared_ptr<IFeatureEncoder> e,
           std::string mp,
           const BatchedEvaluatorConfig& c)
        : encoder(std::move(e)), evaluator(std::move(mp), encoder.get(), c) {}
  };
  auto holder = std::make_shared<Holder>(enc, resolved, cfg);
  std::shared_ptr<BatchedPolicyValueEvaluator> created(holder, &holder->evaluator);
  holder.reset();

  std::shared_ptr<BatchedPolicyValueEvaluator> result;
  std::vector<PvEntry> evicted;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = pv_index_.find(key);
    if (it != pv_index_.end()) {
      if (it->second->stamp == stamp) {
        pv_lru_.splice(pv_lru_.begin(), pv_lru_, it->second);
        result = it->second->evaluator;
      } else {
        evicted.push_back(std::move(*it->second));
        pv_lru_.erase(it->second);
        pv_index_.erase(it);
      }
    }
    if (!result) {
      pv_lru_.push_front(PvEntry{key, stamp, std::move(enc), created});
      pv_index_[key] = pv_lru_.begin();
      while (pv_lru_.size() > max_pv_entries_) {
        auto last = std::prev(pv_lru_.end());
        pv_index_.erase(last->key);
        evicted.push_back(std::move(*last));
        pv_lru_.erase(last);
      }
      result = std::move(created);
    }
  }
  // Destroy evicted or raced duplicate evaluators outside `mu_`.
  created.reset();
  evicted.clear();
  return result;
}

std::shared_ptr<BatchedBeliefEvaluator> SharedEvaluatorCache::get_or_create_belief(
    const std::string& model_path,
    const BatchedEvaluatorConfig& cfg) {
  if (model_path.empty()) {
    throw std::runtime_error(
        "SharedEvaluatorCache::get_or_create_belief: model_path must not be empty");
  }
  const FileStamp stamp = stat_file(model_path);
  if (max_belief_entries_ == 0 || !stamp.valid) {
    return std::make_shared<BatchedBeliefEvaluator>(model_path, cfg);
  }

  const std::string key = make_belief_key(model_path, cfg);
  std::vector<BeliefEntry> stale;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = belief_index_.find(key);
    if (it != belief_index_.end()) {
      if (it->second->stamp == stamp) {
        belief_lru_.splice(belief_lru_.begin(), belief_lru_, it->second);
        return it->second->evaluator;
      }
      stale.push_back(std::move(*it->second));
      belief_lru_.erase(it->second);
      belief_index_.erase(it);
    }
  }
  stale.clear();

  auto created = std::make_shared<BatchedBeliefEvaluator>(model_path, cfg);
  std::shared_ptr<BatchedBeliefEvaluator> result;
  std::vector<BeliefEntry> evicted;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = belief_index_.find(key);
    if (it != belief_index_.end()) {
      if (it->second->stamp == stamp) {
        belief_lru_.splice(belief_lru_.begin(), belief_lru_, it->second);
        result = it->second->evaluator;
      } else {
        evicted.push_back(std::move(*it->second));
        belief_lru_.erase(it->second);
        belief_index_.erase(it);
      }
    }
    if (!result) {
      belief_lru_.push_front(BeliefEntry{key, stamp, created});
      belief_index_[key] = belief_lru_.begin();
      while (belief_lru_.size() > max_belief_entries_) {
        auto last = std::prev(belief_lru_.end());
        belief_index_.erase(last->key);
        evicted.push_back(std::move(*last));
        belief_lru_.erase(last);
      }
      result = std::move(created);
    }
  }
  created.reset();
  evicted.clear();
  return result;
}

void SharedEvaluatorCache::clear() {
  std::list<PvEntry> pv_drop;
  std::list<BeliefEntry> belief_drop;
  {
    std::lock_guard<std::mutex> lk(mu_);
    pv_drop.swap(pv_lru_);
    pv_index_.clear();
    belief_drop.swap(belief_lru_);
    belief_index_.clear();
  }
  // Destroy outside the lock.
  pv_drop.clear();
  belief_drop.clear();
}

}  // namespace board_ai::infer
