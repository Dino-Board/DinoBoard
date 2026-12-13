#include "batched_policy_value_evaluator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#if !defined(_WIN32)
#include <sys/stat.h>
#endif
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(BOARD_AI_WITH_ONNX) && BOARD_AI_WITH_ONNX
#include <onnxruntime_c_api.h>
#if defined(__APPLE__)
#include <coreml_provider_factory.h>
#endif
#include <dlfcn.h>
#endif

namespace board_ai::infer {

// Optional transparent FP16 sidecar lookup: when DINO_PREFER_FP16=1 and using
// CUDA EP (not CPU-only or TensorRT), prefer `<dir>/fp16/<name>` if it exists
// and is at least as new as the source FP32 model. Keeps original FP32 paths
// and external SHA256/layout checks completely untouched.
std::string resolve_preferred_model_path(const std::string& model_path,
                                         const std::vector<std::string>& providers) {
#if !defined(_WIN32)
  const char* env = std::getenv("DINO_PREFER_FP16");
  if (!env || env[0] == '\0' || std::strcmp(env, "0") == 0) {
    return model_path;
  }
  bool has_cuda = false;
  for (const auto& prov : providers) {
    if (prov == "tensorrt") return model_path;
    if (prov == "cuda") has_cuda = true;
  }
  if (!has_cuda) return model_path;

  const auto slash = model_path.find_last_of('/');
  const std::string dir = (slash == std::string::npos) ? std::string(".") : model_path.substr(0, slash);
  const std::string base = (slash == std::string::npos) ? model_path : model_path.substr(slash + 1);
  if (dir.size() >= 5 && dir.compare(dir.size() - 5, 5, "/fp16") == 0) {
    return model_path;
  }
  const std::string fp16_path = dir + "/fp16/" + base;
  struct stat st_fp16 {}, st_src {};
  if (::stat(fp16_path.c_str(), &st_fp16) == 0 && S_ISREG(st_fp16.st_mode)) {
    if (::stat(model_path.c_str(), &st_src) != 0 || st_fp16.st_mtime >= st_src.st_mtime) {
      return fp16_path;
    }
  }
#else
  (void)providers;
#endif
  return model_path;
}

namespace {

#if defined(BOARD_AI_WITH_ONNX) && BOARD_AI_WITH_ONNX
const OrtApi& ort_api_v2() {
  static const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  return *api;
}

void throw_on_ort_error_v2(OrtStatus* status) {
  if (!status) return;
  std::string msg = ort_api_v2().GetErrorMessage(status);
  ort_api_v2().ReleaseStatus(status);
  throw std::runtime_error(std::string("ONNX runtime error: ") + msg);
}

struct OrtEnvDeleter2 {
  void operator()(OrtEnv* p) const noexcept { if (p) ort_api_v2().ReleaseEnv(p); }
};
struct OrtSessionOptionsDeleter2 {
  void operator()(OrtSessionOptions* p) const noexcept { if (p) ort_api_v2().ReleaseSessionOptions(p); }
};
struct OrtSessionDeleter2 {
  void operator()(OrtSession* p) const noexcept { if (p) ort_api_v2().ReleaseSession(p); }
};
struct OrtMemoryInfoDeleter2 {
  void operator()(OrtMemoryInfo* p) const noexcept { if (p) ort_api_v2().ReleaseMemoryInfo(p); }
};
struct OrtValueDeleter2 {
  void operator()(OrtValue* p) const noexcept { if (p) ort_api_v2().ReleaseValue(p); }
};
struct OrtTensorShapeDeleter2 {
  void operator()(OrtTensorTypeAndShapeInfo* p) const noexcept { if (p) ort_api_v2().ReleaseTensorTypeAndShapeInfo(p); }
};
struct OrtAllocatorDeleter2 {
  void operator()(OrtAllocator* p) const noexcept { if (p) ort_api_v2().ReleaseAllocator(p); }
};
struct OrtIoBindingDeleter2 {
  void operator()(OrtIoBinding* p) const noexcept { if (p) ort_api_v2().ReleaseIoBinding(p); }
};
struct OrtRunOptionsDeleter2 {
  void operator()(OrtRunOptions* p) const noexcept { if (p) ort_api_v2().ReleaseRunOptions(p); }
};

using OrtEnvPtr2 = std::unique_ptr<OrtEnv, OrtEnvDeleter2>;
using OrtSessionOptionsPtr2 = std::unique_ptr<OrtSessionOptions, OrtSessionOptionsDeleter2>;
using OrtSessionPtr2 = std::unique_ptr<OrtSession, OrtSessionDeleter2>;
using OrtMemoryInfoPtr2 = std::unique_ptr<OrtMemoryInfo, OrtMemoryInfoDeleter2>;
using OrtValuePtr2 = std::unique_ptr<OrtValue, OrtValueDeleter2>;
using OrtTensorShapePtr2 = std::unique_ptr<OrtTensorTypeAndShapeInfo, OrtTensorShapeDeleter2>;
using OrtAllocatorPtr2 = std::unique_ptr<OrtAllocator, OrtAllocatorDeleter2>;
using OrtIoBindingPtr2 = std::unique_ptr<OrtIoBinding, OrtIoBindingDeleter2>;
using OrtRunOptionsPtr2 = std::unique_ptr<OrtRunOptions, OrtRunOptionsDeleter2>;

// Dynamically resolved CUDA runtime symbols so CPU-only / macOS builds link
// cleanly with zero compile-time CUDA dependency.
struct CudaRuntimeApi {
  using SetDeviceFn = int (*)(int);
  using MemcpyAsyncFn = int (*)(void*, const void*, size_t, int, void*);
  using HostAllocFn = int (*)(void**, size_t, unsigned int);
  using FreeHostFn = int (*)(void*);
  using StreamCreateWithFlagsFn = int (*)(void**, unsigned int);
  using StreamDestroyFn = int (*)(void*);
  using StreamSynchronizeFn = int (*)(void*);

  static constexpr int kMemcpyHostToDevice = 1;
  static constexpr int kMemcpyDeviceToHost = 2;
  static constexpr unsigned int kStreamNonBlocking = 1;

  SetDeviceFn set_device = nullptr;
  MemcpyAsyncFn memcpy_async = nullptr;
  HostAllocFn host_alloc = nullptr;
  FreeHostFn free_host = nullptr;
  StreamCreateWithFlagsFn stream_create = nullptr;
  StreamDestroyFn stream_destroy = nullptr;
  StreamSynchronizeFn stream_sync = nullptr;
  bool graph_disabled_by_env = false;
  bool graph_forced_by_env = false;
  bool iobinding_disabled_by_env = false;

  bool symbols_available() const noexcept {
    return set_device && memcpy_async && host_alloc && free_host &&
           stream_create && stream_destroy && stream_sync;
  }

  bool iobinding_available() const noexcept {
    return !iobinding_disabled_by_env && symbols_available();
  }

  bool graph_available() const noexcept {
    return !graph_disabled_by_env && iobinding_available();
  }

  static const CudaRuntimeApi& get() {
    static const CudaRuntimeApi api = []() {
      CudaRuntimeApi r;
      if (const char* env = std::getenv("DINO_DISABLE_CUDA_GRAPH")) {
        if (env[0] != '\0' && std::strcmp(env, "0") != 0) {
          r.graph_disabled_by_env = true;
        }
      }
      if (const char* env = std::getenv("DINO_ENABLE_CUDA_GRAPH")) {
        if (env[0] != '\0' && std::strcmp(env, "0") != 0) {
          r.graph_forced_by_env = true;
        }
      }
      if (const char* env = std::getenv("DINO_DISABLE_CUDA_IOBINDING")) {
        if (env[0] != '\0' && std::strcmp(env, "0") != 0) {
          r.iobinding_disabled_by_env = true;
          r.graph_disabled_by_env = true;
          return r;
        }
      }
#if !defined(_WIN32)
      auto resolve = [&](void* handle) {
        if (!r.set_device) r.set_device = reinterpret_cast<SetDeviceFn>(dlsym(handle, "cudaSetDevice"));
        if (!r.memcpy_async) r.memcpy_async = reinterpret_cast<MemcpyAsyncFn>(dlsym(handle, "cudaMemcpyAsync"));
        if (!r.host_alloc) r.host_alloc = reinterpret_cast<HostAllocFn>(dlsym(handle, "cudaHostAlloc"));
        if (!r.free_host) r.free_host = reinterpret_cast<FreeHostFn>(dlsym(handle, "cudaFreeHost"));
        if (!r.stream_create) r.stream_create = reinterpret_cast<StreamCreateWithFlagsFn>(dlsym(handle, "cudaStreamCreateWithFlags"));
        if (!r.stream_destroy) r.stream_destroy = reinterpret_cast<StreamDestroyFn>(dlsym(handle, "cudaStreamDestroy"));
        if (!r.stream_sync) r.stream_sync = reinterpret_cast<StreamSynchronizeFn>(dlsym(handle, "cudaStreamSynchronize"));
      };
      resolve(RTLD_DEFAULT);
      if (!r.symbols_available()) {
        for (const char* soname : {"libcudart.so.13", "libcudart.so.12", "libcudart.so.11", "libcudart.so"}) {
          void* h = dlopen(soname, RTLD_LAZY | RTLD_GLOBAL);
          if (h) {
            resolve(h);
            if (r.symbols_available()) break;
          }
        }
      }
#endif
      return r;
    }();
    return api;
  }
};

// Process-wide reader-writer lock protecting CUDA graph capture.
// ORT uses cudaStreamCaptureModeGlobal by default, which forbids concurrent
// CUDA/cuBLAS API calls on *any* thread/device in the process while a stream
// is actively capturing (violating this raises CUBLAS_STATUS_INTERNAL_ERROR).
// Steady-state replays and plain runs take a shared_lock so all GPUs and
// per-session non-blocking streams run 100% concurrently without stalling.
std::shared_mutex& cuda_graph_rw_mutex() {
  static std::shared_mutex mu;
  return mu;
}

// Fixed GPU IoBinding + pinned host staging + per-session non-blocking CUDA
// stream. Safe and beneficial on BOTH single-GPU and multi-GPU servers (no
// global stream-capture lock), so enable whenever CUDA EP + libcudart exist.
bool wants_cuda_iobinding(const BatchedEvaluatorConfig& cfg) {
  bool has_cuda = false;
  for (const auto& p : cfg.providers) {
    if (p == "tensorrt") return false;
    if (p == "cuda") has_cuda = true;
  }
  return has_cuda && CudaRuntimeApi::get().iobinding_available();
}

bool wants_cuda_graph(const BatchedEvaluatorConfig& cfg,
                      const IFeatureEncoder* encoder) {
  if (cfg.disable_cuda_graph) return false;
  if (!wants_cuda_iobinding(cfg)) return false;
  const auto& cuda = CudaRuntimeApi::get();
  if (!cuda.graph_available()) return false;
  // Variable-token models change sequence length T on almost every batch, so
  // ORT CUDA Graph capture constantly misses/re-captures and triggers
  // cudaGraphExecDestroy churn (plus CPU shape-massaging warnings).
  if (encoder) {
    const auto* layout = encoder->token_layout();
    if (layout && layout->variable_tokens) return false;
  }
  // Multi-GPU setups run many concurrent sessions across devices; ORT's global
  // capture mode serializes capture process-wide, which regresses throughput on
  // 2-4x GPU servers compared to pinned-async IoBinding + ORT_ENABLE_ALL.
  // Default CUDA Graph ON for single-GPU fixed-shape models (1.9-4.4x faster)
  // and OFF for multi-GPU unless forced via DINO_ENABLE_CUDA_GRAPH=1.
  if (cfg.devices.size() > 1 && !cuda.graph_forced_by_env) return false;
  return true;
}

// Round batch_n up to the nearest power-of-two bucket in [1, max_batch]
// so zero-padding never exceeds 2x while also covering small Gumbel /
// interactive serving batches (1, 2, 4, 8) without falling back to plain Run.
std::size_t cuda_graph_batch_bucket(std::size_t batch_n, std::size_t max_batch) {
  if (max_batch <= 4) return max_batch;
  std::size_t b = 4;
  while (b < batch_n && b < max_batch) b *= 2;
  return std::min(b, max_batch);
}

int64_t query_static_output_dim1(OrtSession* session, size_t output_index) {
  OrtTypeInfo* type_info = nullptr;
  if (OrtStatus* st = ort_api_v2().SessionGetOutputTypeInfo(session, output_index, &type_info)) {
    ort_api_v2().ReleaseStatus(st);
    return -1;
  }
  int64_t dim1 = -1;
  const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
  if (OrtStatus* st = ort_api_v2().CastTypeInfoToTensorInfo(type_info, &tensor_info)) {
    ort_api_v2().ReleaseStatus(st);
  } else {
    size_t ndim = 0;
    if (OrtStatus* st2 = ort_api_v2().GetDimensionsCount(tensor_info, &ndim)) {
      ort_api_v2().ReleaseStatus(st2);
    } else if (ndim == 2) {
      int64_t dims[2] = {-1, -1};
      if (OrtStatus* st3 = ort_api_v2().GetDimensions(tensor_info, dims, 2)) {
        ort_api_v2().ReleaseStatus(st3);
      } else {
        dim1 = dims[1];
      }
    }
  }
  ort_api_v2().ReleaseTypeInfo(type_info);
  return dim1;
}

std::string get_io_name(OrtSession* session, size_t index, OrtAllocator* allocator, bool input) {
  char* raw = nullptr;
  if (input) {
    throw_on_ort_error_v2(ort_api_v2().SessionGetInputName(session, index, allocator, &raw));
  } else {
    throw_on_ort_error_v2(ort_api_v2().SessionGetOutputName(session, index, allocator, &raw));
  }
  std::string s = raw ? raw : "";
  if (raw) throw_on_ort_error_v2(ort_api_v2().AllocatorFree(allocator, raw));
  return s;
}

OrtSession* create_session(OrtEnv* env, const std::string& model_path,
                           const OrtSessionOptions* opts) {
  OrtSession* raw = nullptr;
#if defined(_WIN32)
  std::wstring w(model_path.begin(), model_path.end());
  throw_on_ort_error_v2(ort_api_v2().CreateSession(env, w.c_str(), opts, &raw));
#else
  throw_on_ort_error_v2(ort_api_v2().CreateSession(env, model_path.c_str(), opts, &raw));
#endif
  return raw;
}

// TensorRT builds one engine per shape profile, and rebuilds (tens of
// seconds) whenever a batch falls outside it, so the profile must span every
// batch the queue can produce: 1..max_batch. Engines and kernel timings are
// cached next to the model so the per-thread sessions share one build.
bool ort_verbose_enabled() {
  const char* v = std::getenv("DINO_ORT_VERBOSE");
  return v != nullptr && std::strcmp(v, "1") == 0;
}

void append_tensorrt(OrtEnv* env, OrtSessionOptions* opts,
                     const std::string& model_path, std::size_t max_batch, int device) {
  OrtSessionOptions* raw_probe_opts = nullptr;
  throw_on_ort_error_v2(ort_api_v2().CreateSessionOptions(&raw_probe_opts));
  OrtSessionOptionsPtr2 probe_opts(raw_probe_opts);
  if (!ort_verbose_enabled()) {
    throw_on_ort_error_v2(ort_api_v2().SetSessionLogSeverityLevel(probe_opts.get(), 3));
  }
  OrtSessionPtr2 probe(create_session(env, model_path, probe_opts.get()));
  OrtAllocator* allocator = nullptr;
  throw_on_ort_error_v2(ort_api_v2().GetAllocatorWithDefaultOptions(&allocator));
  const std::string input = get_io_name(probe.get(), 0, allocator, true);
  OrtTypeInfo* type_info = nullptr;
  throw_on_ort_error_v2(ort_api_v2().SessionGetInputTypeInfo(probe.get(), 0, &type_info));
  const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
  std::vector<int64_t> dims;
  try {
    throw_on_ort_error_v2(ort_api_v2().CastTypeInfoToTensorInfo(type_info, &tensor_info));
    size_t ndim = 0;
    throw_on_ort_error_v2(ort_api_v2().GetDimensionsCount(tensor_info, &ndim));
    dims.resize(ndim);
    throw_on_ort_error_v2(ort_api_v2().GetDimensions(tensor_info, dims.data(), ndim));
  } catch (...) {
    ort_api_v2().ReleaseTypeInfo(type_info);
    throw;
  }
  ort_api_v2().ReleaseTypeInfo(type_info);
  if (dims.size() != 2 || dims[1] <= 0) {
    throw std::runtime_error(
        "tensorrt provider: expected input '" + input + "' of shape [batch, features] with a static "
        "feature count (variable-length token models are not supported)");
  }
  const std::string feat = std::to_string(dims[1]);
  const std::size_t opt_batch = std::min<std::size_t>(max_batch, 32);
  const std::string min_shape = input + ":1x" + feat;
  const std::string opt_shape = input + ":" + std::to_string(opt_batch) + "x" + feat;
  const std::string max_shape = input + ":" + std::to_string(max_batch) + "x" + feat;
  const char* fp16_env = std::getenv("DINO_TRT_FP16");
  const bool trt_fp16 = !(fp16_env && std::strcmp(fp16_env, "0") == 0);
  const auto slash = model_path.find_last_of('/');
  const std::string cache_dir =
      (slash == std::string::npos ? std::string(".") : model_path.substr(0, slash)) +
      (trt_fp16 ? "/trt_cache_fp16" : "/trt_cache");

  const std::array<const char*, 10> keys = {
      "device_id", "trt_engine_cache_enable", "trt_engine_cache_path",
      "trt_timing_cache_enable", "trt_timing_cache_path",
      "trt_profile_min_shapes", "trt_profile_opt_shapes", "trt_profile_max_shapes",
      "trt_fp16_enable", "trt_builder_optimization_level"};
  const std::string device_id = std::to_string(device);
  const std::array<const char*, 10> values = {
      device_id.c_str(), "1", cache_dir.c_str(), "1", cache_dir.c_str(),
      min_shape.c_str(), opt_shape.c_str(), max_shape.c_str(),
      trt_fp16 ? "1" : "0", "3"};
  OrtTensorRTProviderOptionsV2* trt = nullptr;
  throw_on_ort_error_v2(ort_api_v2().CreateTensorRTProviderOptions(&trt));
  try {
    throw_on_ort_error_v2(ort_api_v2().UpdateTensorRTProviderOptions(
        trt, keys.data(), values.data(), keys.size()));
    throw_on_ort_error_v2(ort_api_v2().SessionOptionsAppendExecutionProvider_TensorRT_V2(opts, trt));
  } catch (...) {
    ort_api_v2().ReleaseTensorRTProviderOptions(trt);
    throw;
  }
  ort_api_v2().ReleaseTensorRTProviderOptions(trt);
}

// Session options for one device: thread counts, graph optimization and the
// execution providers in declared order. CPU EP is always available as a
// fallback (whether or not we explicitly ask for it), so a non-cpu provider
// that fails registration just means later EPs (or CPU) take its nodes.
// Unknown provider names hard-error so users catch typos instead of
// silently falling back.
OrtSessionOptionsPtr2 make_session_options(OrtEnv* env, const BatchedEvaluatorConfig& cfg,
                                           const std::string& model_path, int device,
                                           bool enable_cg,
                                           void* user_stream = nullptr) {
  OrtSessionOptions* raw_opts = nullptr;
  throw_on_ort_error_v2(ort_api_v2().CreateSessionOptions(&raw_opts));
  OrtSessionOptionsPtr2 opts(raw_opts);
  if (!ort_verbose_enabled()) {
    throw_on_ort_error_v2(ort_api_v2().SetSessionLogSeverityLevel(opts.get(), 3));
  }
  throw_on_ort_error_v2(ort_api_v2().SetIntraOpNumThreads(
      opts.get(), std::max(1, cfg.intra_op_num_threads)));
  throw_on_ort_error_v2(ort_api_v2().SetInterOpNumThreads(
      opts.get(), std::max(1, cfg.inter_op_num_threads)));
  throw_on_ort_error_v2(ort_api_v2().SetSessionGraphOptimizationLevel(
      opts.get(), GraphOptimizationLevel::ORT_ENABLE_ALL));
  for (const auto& provider : cfg.providers) {
    if (provider == "cpu") {
      // ORT's default CPU provider is always registered last; explicit
      // request is a no-op (intentional — keeps the API uniform).
      continue;
    }
#if defined(__APPLE__)
    if (provider == "coreml") {
      // Default flags: let CoreML pick CPU+ANE+GPU; no static-shape
      // requirement (our nets aren't always static after batched
      // inputs of different sizes).
      const uint32_t coreml_flags = COREML_FLAG_USE_NONE;
      throw_on_ort_error_v2(
          OrtSessionOptionsAppendExecutionProvider_CoreML(opts.get(), coreml_flags));
      continue;
    }
#endif
    if (provider == "cuda") {
      // Use CUDA EP V2 via OrtApi function table (works on CPU-only/macOS
      // builds at link time and fails cleanly at runtime if CUDA EP isn't
      // present). Enables CUDA Graphs + default-stream copies when libcudart
      // is available.
      OrtCUDAProviderOptionsV2* cuda_opts = nullptr;
      throw_on_ort_error_v2(ort_api_v2().CreateCUDAProviderOptions(&cuda_opts));
      try {
        const std::string dev_str = std::to_string(device);
        const std::array<const char*, 3> keys = {
            "device_id", "enable_cuda_graph", "do_copy_in_default_stream"};
        const std::array<const char*, 3> vals = {
            dev_str.c_str(), enable_cg ? "1" : "0", "1"};
        throw_on_ort_error_v2(ort_api_v2().UpdateCUDAProviderOptions(
            cuda_opts, keys.data(), vals.data(), keys.size()));
        if (user_stream) {
          throw_on_ort_error_v2(ort_api_v2().UpdateCUDAProviderOptionsWithValue(
              cuda_opts, "user_compute_stream", user_stream));
        }
        throw_on_ort_error_v2(ort_api_v2().SessionOptionsAppendExecutionProvider_CUDA_V2(
            opts.get(), cuda_opts));
      } catch (...) {
        ort_api_v2().ReleaseCUDAProviderOptions(cuda_opts);
        throw;
      }
      ort_api_v2().ReleaseCUDAProviderOptions(cuda_opts);
      continue;
    }
    if (provider == "tensorrt") {
      append_tensorrt(env, opts.get(), model_path, cfg.batch_size, device);
      continue;
    }
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator: unknown execution provider '" +
        provider + "' (recognized: 'cpu', 'cuda', 'tensorrt'"
#if defined(__APPLE__)
        ", 'coreml'"
#endif
        ")");
  }
  return opts;
}
#endif

// Same softmax-with-mask as OnnxPolicyValueEvaluator. Inlined here to avoid
// pulling that whole TU as a dependency. Kept bit-equivalent.
void masked_softmax(
    const float* logits,
    std::size_t num_logits,
    const std::vector<float>& mask,
    const std::vector<ActionId>& legal_actions,
    std::vector<float>* out) {
  out->assign(legal_actions.size(), 0.0f);
  if (legal_actions.empty()) {
    throw std::runtime_error("BatchedEvaluator masked_softmax: legal_actions empty");
  }
  if (num_logits == 0) {
    throw std::runtime_error("BatchedEvaluator masked_softmax: logits empty");
  }
  if (mask.empty()) {
    throw std::runtime_error("BatchedEvaluator masked_softmax: legal mask empty");
  }
  float max_logit = -std::numeric_limits<float>::infinity();
  for (ActionId a : legal_actions) {
    const int idx = static_cast<int>(a);
    if (idx < 0 || idx >= static_cast<int>(num_logits)) {
      throw std::runtime_error(
          "BatchedEvaluator masked_softmax: action " + std::to_string(a) +
          " outside policy logits length " + std::to_string(num_logits));
    }
    if (idx >= static_cast<int>(mask.size())) {
      throw std::runtime_error(
          "BatchedEvaluator masked_softmax: action " + std::to_string(a) +
          " outside legal mask length " + std::to_string(mask.size()));
    }
    if (mask[idx] <= 0.0f) {
      throw std::runtime_error(
          "BatchedEvaluator masked_softmax: action " + std::to_string(a) +
          " is masked out by encoder");
    }
    if (logits[idx] > max_logit) max_logit = logits[idx];
  }
  float denom = 0.0f;
  for (size_t i = 0; i < legal_actions.size(); ++i) {
    const int idx = static_cast<int>(legal_actions[i]);
    const float e = std::exp(logits[idx] - max_logit);
    (*out)[i] = e;
    denom += e;
  }
  if (denom <= 0.0f) {
    throw std::runtime_error("BatchedEvaluator masked_softmax: zero denominator");
  }
  for (auto& p : *out) p /= denom;
}

// Caller-side post-processing of one leaf's raw outputs: rotate the
// perspective-relative values back to absolute seats (clipped to [-1, 1])
// and softmax the logits over the legal actions.
void finalize_leaf(
    const float* logits, std::size_t num_logits,
    const float* raw_values, int num_players, int perspective_player,
    const std::vector<float>& legal_mask,
    const std::vector<ActionId>& legal_actions,
    std::vector<float>* priors, std::vector<float>* values) {
  values->assign(static_cast<std::size_t>(num_players), 0.0f);
  for (int k = 0; k < num_players; ++k) {
    if (!std::isfinite(raw_values[k])) {
      throw std::runtime_error(
          "BatchedPolicyValueEvaluator: non-finite value at idx " + std::to_string(k));
    }
    const int abs_player = (perspective_player + k) % num_players;
    (*values)[static_cast<std::size_t>(abs_player)] =
        std::max(-1.0f, std::min(1.0f, raw_values[k]));
  }
  masked_softmax(logits, num_logits, legal_mask, legal_actions, priors);
}

}  // namespace

#if defined(BOARD_AI_WITH_ONNX) && BOARD_AI_WITH_ONNX
struct GraphSlot {
  OrtValuePtr2 in_val{};
  OrtValuePtr2 p_val{};
  OrtValuePtr2 v_val{};
  OrtIoBindingPtr2 binding{};
  OrtRunOptionsPtr2 run_opts{};
  bool captured = false;
};

struct SessionState {
  static constexpr std::size_t kMaxGraphsPerSession = 64;
  static constexpr std::uint32_t kCaptureAfterHits = 4;

  OrtSessionOptionsPtr2 session_opts{};
  OrtSessionPtr2 session{};
  int device_id = 0;
  void* stream = nullptr;
  bool cuda_iobinding_enabled = false;
  bool cuda_graph_enabled = false;
  bool cuda_bufs_ready = false;

  // Fallback pageable buffer (always available for non-CUDA / rare-shape fallback).
  std::vector<float> input_buf;
  OrtRunOptionsPtr2 fallback_run_opts{};
  // Reusable IoBinding for non-graph pinned-async GPU runs (multi-GPU default
  // and cold variable-token shapes).
  OrtIoBindingPtr2 plain_binding{};

  // Fixed GPU + pinned host staging buffers for CUDA Graph IoBinding.
  // Never reallocated once created, so captured graph pointers stay valid forever.
  OrtMemoryInfoPtr2 cuda_meminfo{};
  OrtAllocatorPtr2 cuda_allocator{};
  void* d_in = nullptr;
  void* d_policy = nullptr;
  void* d_value = nullptr;
  float* h_in = nullptr;
  float* h_policy = nullptr;
  float* h_value = nullptr;
  std::size_t cap_in_floats = 0;
  std::size_t cap_policy_floats = 0;
  std::size_t cap_value_floats = 0;
  std::size_t action_space = 0;
  std::size_t value_len = 0;

  std::unordered_map<std::uint64_t, GraphSlot> graphs;
  std::unordered_map<std::uint64_t, std::uint32_t> shape_hits;
  int next_graph_id = 1;  // reserve "0" and "-1"

  SessionState() = default;
  SessionState(const SessionState&) = delete;
  SessionState& operator=(const SessionState&) = delete;
  SessionState(SessionState&&) = delete;
  SessionState& operator=(SessionState&&) = delete;

  void release_cuda_resources() noexcept {
    graphs.clear();
    plain_binding.reset();
    const auto& cuda = CudaRuntimeApi::get();
    if (cuda.free_host) {
      if (cuda.set_device) cuda.set_device(device_id);
      if (h_in) { cuda.free_host(h_in); h_in = nullptr; }
      if (h_policy) { cuda.free_host(h_policy); h_policy = nullptr; }
      if (h_value) { cuda.free_host(h_value); h_value = nullptr; }
    }
    if (cuda_allocator) {
      if (d_in) {
        if (OrtStatus* st = ort_api_v2().AllocatorFree(cuda_allocator.get(), d_in)) ort_api_v2().ReleaseStatus(st);
        d_in = nullptr;
      }
      if (d_policy) {
        if (OrtStatus* st = ort_api_v2().AllocatorFree(cuda_allocator.get(), d_policy)) ort_api_v2().ReleaseStatus(st);
        d_policy = nullptr;
      }
      if (d_value) {
        if (OrtStatus* st = ort_api_v2().AllocatorFree(cuda_allocator.get(), d_value)) ort_api_v2().ReleaseStatus(st);
        d_value = nullptr;
      }
    }
    cuda_allocator.reset();
    cuda_meminfo.reset();
    cuda_bufs_ready = false;
  }

  ~SessionState() {
    release_cuda_resources();
    fallback_run_opts.reset();
    session.reset();
    session_opts.reset();
    if (stream) {
      const auto& cuda = CudaRuntimeApi::get();
      if (cuda.set_device) cuda.set_device(device_id);
      if (cuda.stream_destroy) cuda.stream_destroy(stream);
      stream = nullptr;
    }
  }
};

struct BatchedPolicyValueEvaluator::Impl {
  OrtEnvPtr2 env{};
  // One per device; session i uses opts[i % opts.size()].
  std::vector<OrtSessionOptionsPtr2> opts;
  // One per inference thread: concurrent Run() on a shared CUDA-EP session
  // returns corrupted outputs for some graphs (seen with the token
  // transformer), so sessions are never shared across threads.
  std::vector<std::unique_ptr<SessionState>> sessions;
  OrtMemoryInfoPtr2 cpu_meminfo{};
  std::string input_name;
  std::string policy_output_name;
  std::string value_output_name;
  std::size_t static_policy_len = 0;
  std::size_t static_value_len = 0;

  ~Impl() {
    // Destroy sessions (and their CUDA allocators/graphs) before OrtEnv.
    sessions.clear();
    opts.clear();
    cpu_meminfo.reset();
    env.reset();
  }
};
#endif

BatchedPolicyValueEvaluator::BatchedPolicyValueEvaluator(
    std::string model_path,
    const IFeatureEncoder* encoder,
    BatchedEvaluatorConfig cfg)
    : model_path_(resolve_preferred_model_path(model_path, cfg.providers)), encoder_(encoder), cfg_(std::move(cfg)), ready_(false) {
  if (!encoder_) {
    last_error_ = "encoder is null";
    throw std::runtime_error("BatchedPolicyValueEvaluator: encoder is null");
  }
  if (cfg_.batch_size == 0) {
    throw std::runtime_error("BatchedPolicyValueEvaluator: batch_size must be > 0");
  }
  if (cfg_.max_queue_size < cfg_.batch_size) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator: max_queue_size < batch_size");
  }
  if (cfg_.num_inference_threads < 1) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator: num_inference_threads must be >= 1");
  }

  const std::vector<int> devices = cfg_.devices.empty() ? std::vector<int>{0} : cfg_.devices;
  for (std::size_t i = 0; i < devices.size(); ++i) {
    if (devices[i] < 0) {
      throw std::runtime_error("BatchedPolicyValueEvaluator: device ids must be >= 0");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (devices[j] == devices[i]) {
        throw std::runtime_error("BatchedPolicyValueEvaluator: duplicate device id " +
                                 std::to_string(devices[i]));
      }
    }
  }
  if (cfg_.num_inference_threads % static_cast<int>(devices.size()) != 0) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator: num_inference_threads (" +
        std::to_string(cfg_.num_inference_threads) + ") must be a multiple of the " +
        std::to_string(devices.size()) + " devices");
  }
  if (!cfg_.devices.empty()) {
    bool gpu = false;
    for (const auto& p : cfg_.providers) gpu = gpu || p == "cuda" || p == "tensorrt";
    if (!gpu) {
      throw std::runtime_error(
          "BatchedPolicyValueEvaluator: devices needs a 'cuda' or 'tensorrt' provider");
    }
  }

#if defined(BOARD_AI_WITH_ONNX) && BOARD_AI_WITH_ONNX
  try {
    auto impl = std::make_unique<Impl>();
    OrtEnv* raw_env = nullptr;
    throw_on_ort_error_v2(ort_api_v2().CreateEnv(
        ort_verbose_enabled() ? ORT_LOGGING_LEVEL_WARNING : ORT_LOGGING_LEVEL_ERROR,
        "dino_batched_eval", &raw_env));
    impl->env.reset(raw_env);

    const int n_inf = cfg_.num_inference_threads;
    const bool enable_iobinding = wants_cuda_iobinding(cfg_);
    const bool enable_cg = wants_cuda_graph(cfg_, encoder_);
    if (!enable_iobinding) {
      for (const int device : devices) {
        impl->opts.push_back(
            make_session_options(impl->env.get(), cfg_, model_path_, device, enable_cg));
      }
    }
    const auto& cuda = CudaRuntimeApi::get();
    for (int i = 0; i < n_inf; ++i) {
      auto st = std::make_unique<SessionState>();
      const std::size_t dev_idx = static_cast<std::size_t>(i) % devices.size();
      st->device_id = devices[dev_idx];
      st->cuda_iobinding_enabled = enable_iobinding;
      st->cuda_graph_enabled = enable_cg;
      if (enable_iobinding) {
        std::unique_lock<std::shared_mutex> dev_lk(cuda_graph_rw_mutex());
        if (cuda.set_device(st->device_id) != 0 ||
            cuda.stream_create(&st->stream, CudaRuntimeApi::kStreamNonBlocking) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaStreamCreateWithFlags failed");
        }
        st->session_opts = make_session_options(
            impl->env.get(), cfg_, model_path_, st->device_id, enable_cg, st->stream);
        st->session.reset(create_session(impl->env.get(), model_path_, st->session_opts.get()));
        if (enable_cg) {
          OrtRunOptions* raw_ro = nullptr;
          throw_on_ort_error_v2(ort_api_v2().CreateRunOptions(&raw_ro));
          st->fallback_run_opts.reset(raw_ro);
          throw_on_ort_error_v2(ort_api_v2().AddRunConfigEntry(
              st->fallback_run_opts.get(), "gpu_graph_id", "-1"));
        }
      } else {
        st->session.reset(create_session(impl->env.get(), model_path_, impl->opts[dev_idx].get()));
      }
      impl->sessions.push_back(std::move(st));
    }

    OrtAllocator* allocator = nullptr;
    throw_on_ort_error_v2(ort_api_v2().GetAllocatorWithDefaultOptions(&allocator));
    OrtSession* first = impl->sessions.front()->session.get();
    impl->input_name = get_io_name(first, 0, allocator, true);
    impl->policy_output_name = get_io_name(first, 0, allocator, false);
    impl->value_output_name = get_io_name(first, 1, allocator, false);
    const int64_t probed_p = query_static_output_dim1(first, 0);
    if (probed_p > 0) {
      const std::size_t enc_as = static_cast<std::size_t>(encoder_->action_space());
      if (enc_as == 0 || static_cast<std::size_t>(probed_p) % enc_as != 0) {
        throw std::runtime_error(
            "BatchedPolicyValueEvaluator: policy output dim " +
            std::to_string(probed_p) + " is not a multiple of action_space " +
            std::to_string(enc_as));
      }
      impl->static_policy_len = static_cast<std::size_t>(probed_p);
    }
    const int64_t probed_v = query_static_output_dim1(first, 1);
    if (probed_v > 0) {
      impl->static_value_len = static_cast<std::size_t>(probed_v);
    }
    OrtMemoryInfo* raw_meminfo = nullptr;
    throw_on_ort_error_v2(ort_api_v2().CreateCpuMemoryInfo(
        OrtArenaAllocator, OrtMemTypeDefault, &raw_meminfo));
    impl->cpu_meminfo.reset(raw_meminfo);

    shards_.reserve(devices.size());
    for (std::size_t d = 0; d < devices.size(); ++d) {
      shards_.push_back(std::make_unique<QueueShard>());
    }
    impl_ = impl.release();
    ready_ = true;
    for (int i = 0; i < n_inf; ++i) {
      inference_threads_.emplace_back(&BatchedPolicyValueEvaluator::inference_loop, this, i);
    }
  } catch (const std::exception& e) {
    last_error_ = e.what();
    ready_ = false;
    throw std::runtime_error(
        std::string("BatchedPolicyValueEvaluator: failed to load model '") +
        model_path_ + "': " + e.what());
  }
#else
  ready_ = false;
  last_error_ = "onnx runtime not enabled at build time";
  throw std::runtime_error(
      "BatchedPolicyValueEvaluator: ONNX runtime not enabled at build time");
#endif
}

BatchedPolicyValueEvaluator::~BatchedPolicyValueEvaluator() {
  shutdown_.store(true, std::memory_order_release);
  for (auto& shard : shards_) {
    shard->cv.notify_all();
  }
  for (auto& th : inference_threads_) {
    if (th.joinable()) th.join();
  }
  // Drain any remaining requests with errors, in case shutdown raced.
  for (auto& shard : shards_) {
    std::unique_lock<std::mutex> lk(shard->mu);
    if (!shard->queue.empty()) {
      const std::vector<Request> rest(shard->queue.begin(), shard->queue.end());
      shard->queue.clear();
      pending_total_.fetch_sub(rest.size(), std::memory_order_acq_rel);
      finish(rest, std::make_exception_ptr(std::runtime_error(
          "BatchedPolicyValueEvaluator: shutdown before request served")));
    }
  }
#if defined(BOARD_AI_WITH_ONNX) && BOARD_AI_WITH_ONNX
  {
    // Serialize OrtSession destruction against any concurrent CUDA Graph capture
    // in another evaluator (ReleaseSession invokes cudaGraphExecDestroy, which
    // raises cudaErrorStreamCaptureUnsupported under global stream capture).
    std::unique_lock<std::shared_mutex> lk(cuda_graph_rw_mutex());
    delete impl_;
    impl_ = nullptr;
  }
#endif
}

std::size_t BatchedPolicyValueEvaluator::policy_len() const {
  const std::size_t enc_as = static_cast<std::size_t>(encoder_->action_space());
#if defined(BOARD_AI_WITH_ONNX) && BOARD_AI_WITH_ONNX
  if (impl_ && impl_->static_policy_len > 0) return impl_->static_policy_len;
#endif
  return enc_as;
}

int BatchedPolicyValueEvaluator::num_heads() const {
  const std::size_t enc_as = static_cast<std::size_t>(encoder_->action_space());
  return enc_as > 0 ? static_cast<int>(policy_len() / enc_as) : 1;
}

bool BatchedPolicyValueEvaluator::evaluate(
    const IGameState& masked_state,
    int perspective_player,
    const IBeliefTracker* tracker,
    const std::vector<ActionId>& legal_actions,
    std::vector<float>* priors,
    std::vector<float>* values) const {
  return evaluate_for_head(
      0, masked_state, perspective_player, tracker, legal_actions, priors, values);
}

bool BatchedPolicyValueEvaluator::evaluate_for_head(
    int head_idx,
    const IGameState& masked_state,
    int perspective_player,
    const IBeliefTracker* tracker,
    const std::vector<ActionId>& legal_actions,
    std::vector<float>* priors,
    std::vector<float>* values) const {
  if (!priors || !values) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator::evaluate: priors or values pointer is null");
  }
  if (!encoder_) {
    throw std::runtime_error("BatchedPolicyValueEvaluator::evaluate: encoder is null");
  }
  const int num_players = masked_state.num_players();

  std::vector<float> features;
  std::vector<float> legal_mask;
  if (!encoder_->encode_with_masked(
          masked_state, perspective_player, tracker,
          legal_actions, &features, &legal_mask)) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator::evaluate: encoder.encode_with_masked() failed");
  }

  return evaluate_with_features_for_head(
      head_idx, features, num_players, perspective_player,
      legal_actions, legal_mask, priors, values);
}

bool BatchedPolicyValueEvaluator::evaluate_with_features(
    const std::vector<float>& features,
    int num_players,
    int perspective_player,
    const std::vector<ActionId>& legal_actions,
    const std::vector<float>& legal_mask,
    std::vector<float>* priors,
    std::vector<float>* values) const {
  return evaluate_with_features_for_head(
      0, features, num_players, perspective_player,
      legal_actions, legal_mask, priors, values);
}

bool BatchedPolicyValueEvaluator::evaluate_with_features_for_head(
    int head_idx,
    const std::vector<float>& features,
    int num_players,
    int perspective_player,
    const std::vector<ActionId>& legal_actions,
    const std::vector<float>& legal_mask,
    std::vector<float>* priors,
    std::vector<float>* values) const {
  if (!priors || !values) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator::evaluate_with_features: out ptr null");
  }
  if (head_idx < 0 || head_idx >= num_heads()) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator::evaluate_with_features: head_idx out of range");
  }
  if (!encoder_->valid_feature_length(features.size())) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator::evaluate_with_features: feature length " +
        std::to_string(features.size()) + " is not a whole encoding (feature_dim " +
        std::to_string(encoder_->feature_dim()) + ")");
  }
  const std::size_t action_space = static_cast<std::size_t>(encoder_->action_space());
  const std::size_t plen = policy_len();
  thread_local std::vector<float> logits;
  thread_local std::vector<float> raw_values;
  thread_local std::vector<Request> reqs;
  logits.resize(plen);
  raw_values.resize(static_cast<std::size_t>(num_players));
  reqs.clear();
  Request r{};
  r.features = features.data();
  r.num_features = features.size();
  r.logits_out = logits.data();
  r.values_out = raw_values.data();
  r.num_values = num_players;
  Group group;
  r.group = &group;
  reqs.push_back(r);
  group.remaining.store(1, std::memory_order_relaxed);
  submit_and_wait(reqs, group);
  finalize_leaf(logits.data() + static_cast<std::size_t>(head_idx) * action_space,
                action_space, raw_values.data(), num_players,
                perspective_player, legal_mask, legal_actions, priors, values);
  return true;
}

namespace {

// Lightweight 3-helper persistent thread pool (caller + 3 helpers = 4 threads)
// used to parallelize feature encoding when a single table flushes a large
// leaf batch (n >= 32 and active_encode_callers_ == 1). Allocated immortally
// so process exit never races static destruction.
class ParallelEncodePool {
 public:
  static ParallelEncodePool& instance() {
    static auto* pool = new ParallelEncodePool();
    return *pool;
  }

  void run(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn) {
    if (n < 32 || num_helpers_ == 0) {
      fn(0, n);
      return;
    }
    // Single-flight mutex so concurrent callers fall back to serial encoding
    // instead of queuing behind the helper pool.
    std::unique_lock<std::mutex> call_lk(call_mu_, std::try_to_lock);
    if (!call_lk.owns_lock()) {
      fn(0, n);
      return;
    }
    const std::size_t total_workers = static_cast<std::size_t>(num_helpers_) + 1;
    const std::size_t chunk = (n + total_workers - 1) / total_workers;
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_fn_ = &fn;
      job_n_ = n;
      job_chunk_ = chunk;
      job_err_ = nullptr;
      remaining_.store(num_helpers_, std::memory_order_relaxed);
      ++gen_;
    }
    cv_.notify_all();
    // Caller processes slice 0 directly.
    std::exception_ptr caller_err;
    try {
      const std::size_t end0 = std::min(chunk, n);
      if (end0 > 0) fn(0, end0);
    } catch (...) {
      caller_err = std::current_exception();
    }
    // Wait for helper slices 1..num_helpers_.
    {
      std::unique_lock<std::mutex> lk(done_mu_);
      done_cv_.wait(lk, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
    }
    std::exception_ptr err = caller_err ? caller_err : job_err_;
    job_fn_ = nullptr;
    if (err) std::rethrow_exception(err);
  }

 private:
  ParallelEncodePool() {
    const unsigned hw = std::thread::hardware_concurrency();
    num_helpers_ = (hw >= 4) ? 3 : (hw >= 2 ? static_cast<int>(hw) - 1 : 0);
    workers_.reserve(static_cast<std::size_t>(num_helpers_));
    for (int id = 1; id <= num_helpers_; ++id) {
      workers_.emplace_back([this, id] { worker_loop(id); });
    }
  }

  void worker_loop(int slice_id) {
    std::uint64_t seen_gen = 0;
    while (true) {
      const std::function<void(std::size_t, std::size_t)>* fn = nullptr;
      std::size_t n = 0;
      std::size_t chunk = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this, seen_gen] { return gen_ != seen_gen; });
        seen_gen = gen_;
        fn = job_fn_;
        n = job_n_;
        chunk = job_chunk_;
      }
      const std::size_t begin = static_cast<std::size_t>(slice_id) * chunk;
      const std::size_t end = std::min(begin + chunk, n);
      if (fn && begin < end) {
        try {
          (*fn)(begin, end);
        } catch (...) {
          std::lock_guard<std::mutex> elk(err_mu_);
          if (!job_err_) job_err_ = std::current_exception();
        }
      }
      if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> dlk(done_mu_);
        done_cv_.notify_one();
      }
    }
  }

  int num_helpers_ = 0;
  std::vector<std::thread> workers_;
  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::uint64_t gen_ = 0;
  const std::function<void(std::size_t, std::size_t)>* job_fn_ = nullptr;
  std::size_t job_n_ = 0;
  std::size_t job_chunk_ = 0;
  std::mutex err_mu_;
  std::exception_ptr job_err_;
  std::atomic<int> remaining_{0};
  std::mutex done_mu_;
  std::condition_variable done_cv_;
};

struct ActiveCallerGuard {
  std::atomic<int>& counter;
  int count_at_entry;
  explicit ActiveCallerGuard(std::atomic<int>& c)
      : counter(c), count_at_entry(c.fetch_add(1, std::memory_order_acq_rel) + 1) {}
  ~ActiveCallerGuard() { counter.fetch_sub(1, std::memory_order_acq_rel); }
};

}  // namespace

void BatchedPolicyValueEvaluator::evaluate_batch(
    const std::vector<BatchItem>& items) const {
  evaluate_batch_for_head(0, items);
}

void BatchedPolicyValueEvaluator::evaluate_batch_for_head(
    int head_idx, const std::vector<BatchItem>& items) const {
  if (items.empty()) return;
  if (!encoder_) {
    throw std::runtime_error("BatchedPolicyValueEvaluator::evaluate_batch: encoder is null");
  }
  if (head_idx < 0 || head_idx >= num_heads()) {
    throw std::runtime_error("BatchedPolicyValueEvaluator::evaluate_batch: head_idx out of range");
  }
  const std::size_t n = items.size();
  const std::size_t action_space = static_cast<std::size_t>(encoder_->action_space());
  const std::size_t plen = policy_len();
  // Reused across calls on this thread so a search allocates nothing per leaf.
  thread_local std::vector<std::vector<float>> features;
  thread_local std::vector<std::vector<float>> masks;
  thread_local std::vector<float> logits;
  thread_local std::vector<float> raw_values;
  thread_local std::vector<std::size_t> value_offsets;
  thread_local std::vector<Request> reqs;
  if (features.size() < n) {
    features.resize(n);
    masks.resize(n);
  }
  value_offsets.resize(n);
  std::size_t total_values = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& it = items[i];
    if (!it.masked_state || !it.legal_actions || !it.priors || !it.values) {
      throw std::runtime_error(
          "BatchedPolicyValueEvaluator::evaluate_batch: null pointer in batch item");
    }
    value_offsets[i] = total_values;
    total_values += static_cast<std::size_t>(it.masked_state->num_players());
  }
  {
    ActiveCallerGuard guard(active_encode_callers_);
    // Capture explicit pointers to this thread's thread_local buffers so
    // ParallelEncodePool worker threads write into the caller's vectors rather
    // than resolving their own empty thread_local instances.
    auto* feat_buf = &features;
    auto* mask_buf = &masks;
    auto encode_range = [this, &items, feat_buf, mask_buf](std::size_t begin, std::size_t end) {
      for (std::size_t i = begin; i < end; ++i) {
        const auto& it = items[i];
        if (!encoder_->encode_with_masked(
                *it.masked_state, it.perspective_player, it.tracker,
                *it.legal_actions, &(*feat_buf)[i], &(*mask_buf)[i])) {
          throw std::runtime_error(
              "BatchedPolicyValueEvaluator::evaluate_batch: encoder.encode_with_masked() failed");
        }
      }
    };
    if (guard.count_at_entry == 1 && n >= 32) {
      ParallelEncodePool::instance().run(n, encode_range);
    } else {
      encode_range(0, n);
    }
  }
  logits.resize(n * plen);
  raw_values.resize(total_values);
  Group group;
  reqs.clear();
  for (std::size_t i = 0; i < n; ++i) {
    Request r{};
    r.features = features[i].data();
    r.num_features = features[i].size();
    r.logits_out = logits.data() + i * plen;
    r.values_out = raw_values.data() + value_offsets[i];
    r.num_values = items[i].masked_state->num_players();
    r.group = &group;
    reqs.push_back(r);
  }
  group.remaining.store(n, std::memory_order_relaxed);
  submit_and_wait(reqs, group);
  const std::size_t head_off = static_cast<std::size_t>(head_idx) * action_space;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& it = items[i];
    finalize_leaf(logits.data() + i * plen + head_off, action_space,
                  raw_values.data() + value_offsets[i], it.masked_state->num_players(),
                  it.perspective_player, masks[i], *it.legal_actions,
                  it.priors, it.values);
  }
}

std::unique_ptr<search::IPolicyValueEvaluator::AsyncBatchToken>
BatchedPolicyValueEvaluator::start_evaluate_batch(
    std::vector<BatchItem> items) const {
  return start_evaluate_batch_for_head(0, std::move(items));
}

std::unique_ptr<search::IPolicyValueEvaluator::AsyncBatchToken>
BatchedPolicyValueEvaluator::start_evaluate_batch_for_head(
    int head_idx, std::vector<BatchItem> items) const {
  if (items.empty()) return nullptr;
  if (!encoder_) {
    throw std::runtime_error("BatchedPolicyValueEvaluator::start_evaluate_batch: encoder is null");
  }
  if (head_idx < 0 || head_idx >= num_heads()) {
    throw std::runtime_error("BatchedPolicyValueEvaluator::start_evaluate_batch: head_idx out of range");
  }
  struct BatchedAsyncToken final : public AsyncBatchToken {
    const BatchedPolicyValueEvaluator* owner = nullptr;
    std::vector<BatchItem> items;
    std::vector<std::vector<float>> features;
    std::vector<std::vector<float>> masks;
    std::vector<float> logits;
    std::vector<float> raw_values;
    std::vector<std::size_t> value_offsets;
    std::vector<Request> reqs;
    Group group;
    std::size_t action_space = 0;
    std::size_t policy_len = 0;
    int head_idx = 0;
    bool enqueued = false;
    bool waited = false;

    ~BatchedAsyncToken() override {
      if (enqueued && !waited) {
        std::unique_lock<std::mutex> lk(group.mu);
        group.cv.wait(lk, [this] { return group.done; });
      }
    }

    void wait() override {
      if (waited) return;
      waited = true;
      if (!enqueued) return;
      {
        std::unique_lock<std::mutex> lk(group.mu);
        group.cv.wait(lk, [this] { return group.done; });
      }
      if (group.error) std::rethrow_exception(group.error);
      const std::size_t n = items.size();
      const std::size_t head_off = static_cast<std::size_t>(head_idx) * action_space;
      for (std::size_t i = 0; i < n; ++i) {
        const auto& it = items[i];
        finalize_leaf(logits.data() + i * policy_len + head_off, action_space,
                      raw_values.data() + value_offsets[i], it.masked_state->num_players(),
                      it.perspective_player, masks[i], *it.legal_actions,
                      it.priors, it.values);
      }
    }
  };

  auto tok = std::make_unique<BatchedAsyncToken>();
  tok->owner = this;
  tok->items = std::move(items);
  const std::size_t n = tok->items.size();
  tok->action_space = static_cast<std::size_t>(encoder_->action_space());
  tok->policy_len = policy_len();
  tok->head_idx = head_idx;
  tok->features.resize(n);
  tok->masks.resize(n);
  tok->value_offsets.resize(n);
  std::size_t total_values = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto& it = tok->items[i];
    if (!it.masked_state || !it.legal_actions || !it.priors || !it.values) {
      throw std::runtime_error(
          "BatchedPolicyValueEvaluator::start_evaluate_batch: null pointer in batch item");
    }
    tok->value_offsets[i] = total_values;
    total_values += static_cast<std::size_t>(it.masked_state->num_players());
  }
  {
    ActiveCallerGuard guard(active_encode_callers_);
    auto encode_range = [&](std::size_t begin, std::size_t end) {
      for (std::size_t i = begin; i < end; ++i) {
        const auto& it = tok->items[i];
        if (!encoder_->encode_with_masked(
                *it.masked_state, it.perspective_player, it.tracker,
                *it.legal_actions, &tok->features[i], &tok->masks[i])) {
          throw std::runtime_error(
              "BatchedPolicyValueEvaluator::start_evaluate_batch: encoder.encode_with_masked() failed");
        }
      }
    };
    if (guard.count_at_entry == 1 && n >= 32) {
      ParallelEncodePool::instance().run(n, encode_range);
    } else {
      encode_range(0, n);
    }
  }
  tok->logits.resize(n * tok->policy_len);
  tok->raw_values.resize(total_values);
  tok->reqs.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    Request r{};
    r.features = tok->features[i].data();
    r.num_features = tok->features[i].size();
    r.logits_out = tok->logits.data() + i * tok->policy_len;
    r.values_out = tok->raw_values.data() + tok->value_offsets[i];
    r.num_values = tok->items[i].masked_state->num_players();
    r.group = &tok->group;
    tok->reqs.push_back(r);
  }
  tok->group.remaining.store(n, std::memory_order_relaxed);
  submit_async(tok->reqs);
  tok->enqueued = true;
  return tok;
}

void BatchedPolicyValueEvaluator::submit_async(
    std::vector<Request>& reqs) const {
  if (!ready_) {
    throw std::runtime_error("BatchedPolicyValueEvaluator: not ready");
  }
  if (shutdown_.load(std::memory_order_acquire)) {
    throw std::runtime_error("BatchedPolicyValueEvaluator: evaluator shut down");
  }
  auto* self = const_cast<BatchedPolicyValueEvaluator*>(this);
  // Reserve global queue capacity lock-free before locking one device shard.
  const std::size_t add_n = reqs.size();
  std::size_t cur = self->pending_total_.load(std::memory_order_relaxed);
  while (true) {
    if (cur + add_n > cfg_.max_queue_size) {
      throw std::runtime_error(
          "BatchedPolicyValueEvaluator: queue overflow (max_queue_size=" +
          std::to_string(cfg_.max_queue_size) + ", pending=" +
          std::to_string(cur) + ", adding=" +
          std::to_string(add_n) + ")");
    }
    if (self->pending_total_.compare_exchange_weak(
            cur, cur + add_n, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      break;
    }
  }
  const auto now = std::chrono::steady_clock::now();
  const std::size_t shard_idx =
      (self->shards_.size() == 1)
          ? 0
          : (self->next_shard_.fetch_add(1, std::memory_order_relaxed) % self->shards_.size());
  QueueShard& shard = *self->shards_[shard_idx];
  {
    std::unique_lock<std::mutex> lk(shard.mu);
    for (auto& r : reqs) {
      r.enqueued_at = now;
      shard.queue.push_back(r);
    }
  }
  shard.cv.notify_one();
}

void BatchedPolicyValueEvaluator::submit_and_wait(
    std::vector<Request>& reqs, Group& group) const {
  submit_async(reqs);
  {
    std::unique_lock<std::mutex> lk(group.mu);
    group.cv.wait(lk, [&group] { return group.done; });
  }
  if (group.error) std::rethrow_exception(group.error);
}

void BatchedPolicyValueEvaluator::finish(
    const std::vector<Request>& batch, std::exception_ptr error) {
  // Requests of one call are contiguous in the queue, so count runs of the
  // same group instead of touching the shared counter once per leaf.
  std::size_t i = 0;
  while (i < batch.size()) {
    Group* g = batch[i].group;
    std::size_t j = i + 1;
    while (j < batch.size() && batch[j].group == g) ++j;
    const std::size_t k = j - i;
    if (error) {
      std::lock_guard<std::mutex> lk(g->mu);
      if (!g->error) g->error = error;
    }
    if (g->remaining.fetch_sub(k, std::memory_order_acq_rel) == k) {
      // Notify under the lock: once `done` is visible the caller may return
      // and destroy `g`, so nothing may touch it after this scope.
      std::lock_guard<std::mutex> lk(g->mu);
      g->done = true;
      g->cv.notify_one();
    }
    i = j;
  }
}

void BatchedPolicyValueEvaluator::inference_loop(int session_index) {
  QueueShard& shard = *shards_[static_cast<std::size_t>(session_index) % shards_.size()];
  const bool variable_tokens = encoder_->variable_tokens();
  const std::size_t token_dim =
      variable_tokens ? static_cast<std::size_t>(encoder_->token_layout()->token_dim) : 0;
  std::vector<Request> batch;
  batch.reserve(cfg_.batch_size);
  std::vector<std::uint8_t> taken;
  std::vector<Request> kept;
  while (!shutdown_.load(std::memory_order_acquire)) {
    batch.clear();
    {
      std::unique_lock<std::mutex> lk(shard.mu);

      // Wait until shard queue not empty (or shutdown).
      shard.cv.wait(lk, [this, &shard] {
        return shutdown_.load(std::memory_order_acquire) || !shard.queue.empty();
      });
      if (shutdown_.load(std::memory_order_acquire) && shard.queue.empty()) break;

      // Compute timeout deadline based on oldest request's enqueued_at, and
      // wait for batch_size or deadline (whichever first).
      const auto deadline = shard.queue.front().enqueued_at +
          std::chrono::microseconds(cfg_.batch_timeout_us);
      shard.cv.wait_until(lk, deadline, [this, &shard] {
        return shutdown_.load(std::memory_order_acquire) ||
               shard.queue.size() >= cfg_.batch_size;
      });

      const std::size_t q_size = shard.queue.size();
      const std::size_t take = std::min(q_size, cfg_.batch_size);
      if (!variable_tokens || q_size <= cfg_.batch_size) {
        batch.assign(shard.queue.begin(), shard.queue.begin() + static_cast<std::ptrdiff_t>(take));
        shard.queue.erase(shard.queue.begin(), shard.queue.begin() + static_cast<std::ptrdiff_t>(take));
      } else {
        // Length-aware windowed bucketing for variable-length token models:
        // always take queue.front() (starvation-free), then prefer requests in
        // the same or shorter padded-token bucket within a bounded scan window
        // so early-game and endgame states don't pay each other's O(S^2) padding.
        const std::size_t window = std::min(q_size, cfg_.batch_size * 4);
        taken.assign(window, 0);
        auto bucket_of = [token_dim](std::size_t nf) -> int {
          return padded_token_count(static_cast<int>(nf / token_dim));
        };
        const int head_bucket = bucket_of(shard.queue[0].num_features);
        taken[0] = 1;
        batch.push_back(shard.queue[0]);

        // Pass 1: exact same padded bucket (zero extra padding, best Graph hit rate).
        for (std::size_t i = 1; i < window && batch.size() < take; ++i) {
          if (bucket_of(shard.queue[i].num_features) == head_bucket) {
            taken[i] = 1;
            batch.push_back(shard.queue[i]);
          }
        }
        // Pass 2: shorter buckets (never increases this batch's padded length).
        if (batch.size() < take) {
          for (std::size_t i = 1; i < window && batch.size() < take; ++i) {
            if (!taken[i] && bucket_of(shard.queue[i].num_features) < head_bucket) {
              taken[i] = 1;
              batch.push_back(shard.queue[i]);
            }
          }
        }
        // Pass 3: fill any remainder with nearest longer requests in FIFO order.
        if (batch.size() < take) {
          for (std::size_t i = 1; i < window && batch.size() < take; ++i) {
            if (!taken[i]) {
              taken[i] = 1;
              batch.push_back(shard.queue[i]);
            }
          }
        }
        kept.clear();
        kept.reserve(window - batch.size());
        for (std::size_t i = 0; i < window; ++i) {
          if (!taken[i]) kept.push_back(shard.queue[i]);
        }
        shard.queue.erase(shard.queue.begin(), shard.queue.begin() + static_cast<std::ptrdiff_t>(window));
        shard.queue.insert(shard.queue.begin(), kept.begin(), kept.end());
      }
      pending_total_.fetch_sub(batch.size(), std::memory_order_acq_rel);
    }

    if (batch.empty()) continue;

    // Never let an exception escape inference_loop and silently kill the
    // thread: a failed batch is reported to every group it touches.
    std::exception_ptr error;
    try {
      run_batch(batch, session_index);
    } catch (...) {
      error = std::current_exception();
    }
    finish(batch, error);
  }
}

#if defined(BOARD_AI_WITH_ONNX) && BOARD_AI_WITH_ONNX

void BatchedPolicyValueEvaluator::run_batch(
    const std::vector<Request>& batch, int session_index) {
  if (batch.empty()) return;
  SessionState& st = *impl_->sessions[static_cast<std::size_t>(session_index)];
  const std::size_t action_space = policy_len();
  const std::size_t batch_n = batch.size();
  const bool variable_tokens = encoder_->variable_tokens();

  std::size_t feat_dim = static_cast<std::size_t>(encoder_->feature_dim());
  if (variable_tokens) {
    const auto token_dim = static_cast<std::size_t>(encoder_->token_layout()->token_dim);
    std::size_t longest = 0;
    for (const Request& r : batch) longest = std::max(longest, r.num_features / token_dim);
    feat_dim = static_cast<std::size_t>(padded_token_count(static_cast<int>(longest))) * token_dim;
  }

  // Lazy one-time allocation of fixed GPU + pinned host buffers when CUDA
  // IoBinding (and optionally CUDA Graph) is enabled.
  if (st.cuda_iobinding_enabled && !st.cuda_bufs_ready) {
    std::unique_lock<std::shared_mutex> init_lk(cuda_graph_rw_mutex());
    std::size_t vlen = impl_->static_value_len;
    if (vlen == 0 && !batch.empty()) {
      // Dynamic value output dim: will be discovered on the first plain Run().
      vlen = st.value_len;
    }
    if (vlen > 0) {
      const auto& cuda = CudaRuntimeApi::get();
      std::size_t max_feat_dim = feat_dim;
      if (variable_tokens) {
        const auto token_dim = static_cast<std::size_t>(encoder_->token_layout()->token_dim);
        // Reserve enough space for up to 255 padded tokens (~16 MB at B=128) so
        // device pointers never need reallocation across the session's lifetime.
        const std::size_t cap_tokens = static_cast<std::size_t>(padded_token_count(255));
        max_feat_dim = std::max(feat_dim, cap_tokens * token_dim);
      }
      const std::size_t max_b = cfg_.batch_size;
      const std::size_t cap_in = max_b * max_feat_dim;
      const std::size_t cap_p = max_b * action_space;
      const std::size_t cap_v = max_b * vlen;

      OrtMemoryInfo* raw_cmem = nullptr;
      throw_on_ort_error_v2(ort_api_v2().CreateMemoryInfo(
          "Cuda", OrtDeviceAllocator, st.device_id, OrtMemTypeDefault, &raw_cmem));
      st.cuda_meminfo.reset(raw_cmem);
      OrtAllocator* raw_calloc = nullptr;
      throw_on_ort_error_v2(ort_api_v2().CreateAllocator(
          st.session.get(), st.cuda_meminfo.get(), &raw_calloc));
      st.cuda_allocator.reset(raw_calloc);

      if (cuda.set_device(st.device_id) != 0) {
        throw std::runtime_error("BatchedPolicyValueEvaluator: cudaSetDevice failed");
      }
      throw_on_ort_error_v2(ort_api_v2().AllocatorAlloc(
          st.cuda_allocator.get(), cap_in * sizeof(float), &st.d_in));
      throw_on_ort_error_v2(ort_api_v2().AllocatorAlloc(
          st.cuda_allocator.get(), cap_p * sizeof(float), &st.d_policy));
      throw_on_ort_error_v2(ort_api_v2().AllocatorAlloc(
          st.cuda_allocator.get(), cap_v * sizeof(float), &st.d_value));

      void* pin_in = nullptr;
      void* pin_p = nullptr;
      void* pin_v = nullptr;
      if (cuda.host_alloc(&pin_in, cap_in * sizeof(float), 0) != 0 ||
          cuda.host_alloc(&pin_p, cap_p * sizeof(float), 0) != 0 ||
          cuda.host_alloc(&pin_v, cap_v * sizeof(float), 0) != 0) {
        if (pin_in) cuda.free_host(pin_in);
        if (pin_p) cuda.free_host(pin_p);
        if (pin_v) cuda.free_host(pin_v);
        st.release_cuda_resources();
        throw std::runtime_error("BatchedPolicyValueEvaluator: cudaHostAlloc failed");
      }
      OrtIoBinding* raw_plain_bind = nullptr;
      throw_on_ort_error_v2(ort_api_v2().CreateIoBinding(st.session.get(), &raw_plain_bind));
      st.plain_binding.reset(raw_plain_bind);
      st.h_in = static_cast<float*>(pin_in);
      st.h_policy = static_cast<float*>(pin_p);
      st.h_value = static_cast<float*>(pin_v);
      st.cap_in_floats = cap_in;
      st.cap_policy_floats = cap_p;
      st.cap_value_floats = cap_v;
      st.action_space = action_space;
      st.value_len = vlen;
      st.cuda_bufs_ready = true;
    }
  }

  // Fast path: fixed GPU IoBinding + pinned staging + cached CUDA Graph.
  // Small power-of-two buckets (1, 2, 4, 8, ...) let Gumbel halving and
  // low-concurrency serving batches replay graphs without plain-Run overhead.
  if (st.cuda_graph_enabled && st.cuda_bufs_ready) {
    const std::size_t bucket_b = cuda_graph_batch_bucket(batch_n, cfg_.batch_size);
    const std::size_t total_floats = bucket_b * feat_dim;
    const std::uint64_t key =
        (static_cast<std::uint64_t>(bucket_b) << 32) | static_cast<std::uint64_t>(feat_dim);
    auto it = st.graphs.find(key);
    bool want_graph = (it != st.graphs.end());
    if (!want_graph && st.graphs.size() < SessionState::kMaxGraphsPerSession) {
      // Only pay capture cost once a shape proves hot (prevents dozens of
      // one-off variable-length shapes from triggering capture pauses).
      const std::uint32_t hits = ++st.shape_hits[key];
      want_graph = (!variable_tokens || hits >= SessionState::kCaptureAfterHits);
    }
    const bool can_use_graph =
        want_graph &&
        total_floats <= st.cap_in_floats &&
        bucket_b * st.action_space <= st.cap_policy_floats &&
        bucket_b * st.value_len <= st.cap_value_floats;

    if (can_use_graph) {
      if (it == st.graphs.end()) {
        GraphSlot slot;
        std::array<int64_t, 2> si = {static_cast<int64_t>(bucket_b), static_cast<int64_t>(feat_dim)};
        std::array<int64_t, 2> sp = {static_cast<int64_t>(bucket_b), static_cast<int64_t>(st.action_space)};
        std::array<int64_t, 2> sv = {static_cast<int64_t>(bucket_b), static_cast<int64_t>(st.value_len)};
        OrtValue *raw_i = nullptr, *raw_p = nullptr, *raw_v = nullptr;
        throw_on_ort_error_v2(ort_api_v2().CreateTensorWithDataAsOrtValue(
            st.cuda_meminfo.get(), st.d_in, total_floats * sizeof(float),
            si.data(), si.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &raw_i));
        slot.in_val.reset(raw_i);
        throw_on_ort_error_v2(ort_api_v2().CreateTensorWithDataAsOrtValue(
            st.cuda_meminfo.get(), st.d_policy, bucket_b * st.action_space * sizeof(float),
            sp.data(), sp.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &raw_p));
        slot.p_val.reset(raw_p);
        throw_on_ort_error_v2(ort_api_v2().CreateTensorWithDataAsOrtValue(
            st.cuda_meminfo.get(), st.d_value, bucket_b * st.value_len * sizeof(float),
            sv.data(), sv.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &raw_v));
        slot.v_val.reset(raw_v);

        OrtIoBinding* raw_bind = nullptr;
        throw_on_ort_error_v2(ort_api_v2().CreateIoBinding(st.session.get(), &raw_bind));
        slot.binding.reset(raw_bind);
        throw_on_ort_error_v2(ort_api_v2().BindInput(
            slot.binding.get(), impl_->input_name.c_str(), slot.in_val.get()));
        throw_on_ort_error_v2(ort_api_v2().BindOutput(
            slot.binding.get(), impl_->policy_output_name.c_str(), slot.p_val.get()));
        throw_on_ort_error_v2(ort_api_v2().BindOutput(
            slot.binding.get(), impl_->value_output_name.c_str(), slot.v_val.get()));

        OrtRunOptions* raw_ro = nullptr;
        throw_on_ort_error_v2(ort_api_v2().CreateRunOptions(&raw_ro));
        slot.run_opts.reset(raw_ro);
        const std::string gid_str = std::to_string(st.next_graph_id++);
        throw_on_ort_error_v2(ort_api_v2().AddRunConfigEntry(
            slot.run_opts.get(), "gpu_graph_id", gid_str.c_str()));

        it = st.graphs.emplace(key, std::move(slot)).first;
      }

      // Pack directly into pinned host buffer (zero extra host memcpy).
      for (std::size_t i = 0; i < batch_n; ++i) {
        float* dst = st.h_in + i * feat_dim;
        const std::size_t nf = batch[i].num_features;
        std::memcpy(dst, batch[i].features, nf * sizeof(float));
        if (nf < feat_dim) {
          std::memset(dst + nf, 0, (feat_dim - nf) * sizeof(float));
        }
      }
      if (batch_n < bucket_b) {
        std::memset(st.h_in + batch_n * feat_dim, 0, (bucket_b - batch_n) * feat_dim * sizeof(float));
      }

      const auto& cuda = CudaRuntimeApi::get();
      GraphSlot& slot = it->second;
      auto launch_on_stream = [&](bool do_capture) {
        if (cuda.set_device(st.device_id) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaSetDevice failed");
        }
        if (cuda.memcpy_async(st.d_in, st.h_in, total_floats * sizeof(float),
                              CudaRuntimeApi::kMemcpyHostToDevice, st.stream) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaMemcpyAsync H2D failed");
        }
        if (do_capture) {
          // 1st run warms/stabilizes BFC arena; 2nd run captures the CUDA Graph.
          throw_on_ort_error_v2(ort_api_v2().RunWithBinding(
              st.session.get(), slot.run_opts.get(), slot.binding.get()));
        }
        throw_on_ort_error_v2(ort_api_v2().RunWithBinding(
            st.session.get(), slot.run_opts.get(), slot.binding.get()));
        if (cuda.memcpy_async(st.h_policy, st.d_policy, batch_n * st.action_space * sizeof(float),
                              CudaRuntimeApi::kMemcpyDeviceToHost, st.stream) != 0 ||
            cuda.memcpy_async(st.h_value, st.d_value, batch_n * st.value_len * sizeof(float),
                              CudaRuntimeApi::kMemcpyDeviceToHost, st.stream) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaMemcpyAsync D2H failed");
        }
        if (cuda.stream_sync(st.stream) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaStreamSynchronize failed");
        }
      };

      if (!slot.captured) {
        std::unique_lock<std::shared_mutex> cap_lk(cuda_graph_rw_mutex());
        launch_on_stream(true);
        slot.captured = true;
      } else {
        std::shared_lock<std::shared_mutex> rep_lk(cuda_graph_rw_mutex());
        launch_on_stream(false);
      }

      for (std::size_t i = 0; i < batch_n; ++i) {
        const Request& r = batch[i];
        if (static_cast<std::size_t>(r.num_values) > st.value_len) {
          throw std::runtime_error(
              "BatchedPolicyValueEvaluator: value_len " + std::to_string(st.value_len) +
              " < num_players " + std::to_string(r.num_values));
        }
        std::memcpy(r.logits_out, st.h_policy + i * st.action_space,
                    st.action_space * sizeof(float));
        std::memcpy(r.values_out, st.h_value + i * st.value_len,
                    static_cast<std::size_t>(r.num_values) * sizeof(float));
      }
      return;
    }
  }

  // Fast path 2: exact-shape fixed GPU IoBinding + pinned async H2D/D2H on
  // per-session non-blocking stream (multi-GPU default, cold shapes, or when
  // CUDA Graphs are disabled). Zero power-of-two batch padding and zero
  // default-stream serialization.
  if (st.cuda_iobinding_enabled && st.cuda_bufs_ready) {
    const std::size_t total_floats = batch_n * feat_dim;
    if (total_floats <= st.cap_in_floats &&
        batch_n * st.action_space <= st.cap_policy_floats &&
        batch_n * st.value_len <= st.cap_value_floats) {
      for (std::size_t i = 0; i < batch_n; ++i) {
        float* dst = st.h_in + i * feat_dim;
        const std::size_t nf = batch[i].num_features;
        std::memcpy(dst, batch[i].features, nf * sizeof(float));
        if (nf < feat_dim) {
          std::memset(dst + nf, 0, (feat_dim - nf) * sizeof(float));
        }
      }
      std::array<int64_t, 2> si = {static_cast<int64_t>(batch_n), static_cast<int64_t>(feat_dim)};
      std::array<int64_t, 2> sp = {static_cast<int64_t>(batch_n), static_cast<int64_t>(st.action_space)};
      std::array<int64_t, 2> sv = {static_cast<int64_t>(batch_n), static_cast<int64_t>(st.value_len)};
      OrtValue *raw_i = nullptr, *raw_p = nullptr, *raw_v = nullptr;
      throw_on_ort_error_v2(ort_api_v2().CreateTensorWithDataAsOrtValue(
          st.cuda_meminfo.get(), st.d_in, total_floats * sizeof(float),
          si.data(), si.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &raw_i));
      OrtValuePtr2 in_val(raw_i);
      throw_on_ort_error_v2(ort_api_v2().CreateTensorWithDataAsOrtValue(
          st.cuda_meminfo.get(), st.d_policy, batch_n * st.action_space * sizeof(float),
          sp.data(), sp.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &raw_p));
      OrtValuePtr2 p_val(raw_p);
      throw_on_ort_error_v2(ort_api_v2().CreateTensorWithDataAsOrtValue(
          st.cuda_meminfo.get(), st.d_value, batch_n * st.value_len * sizeof(float),
          sv.data(), sv.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &raw_v));
      OrtValuePtr2 v_val(raw_v);

      ort_api_v2().ClearBoundInputs(st.plain_binding.get());
      ort_api_v2().ClearBoundOutputs(st.plain_binding.get());
      throw_on_ort_error_v2(ort_api_v2().BindInput(
          st.plain_binding.get(), impl_->input_name.c_str(), in_val.get()));
      throw_on_ort_error_v2(ort_api_v2().BindOutput(
          st.plain_binding.get(), impl_->policy_output_name.c_str(), p_val.get()));
      throw_on_ort_error_v2(ort_api_v2().BindOutput(
          st.plain_binding.get(), impl_->value_output_name.c_str(), v_val.get()));

      const auto& cuda = CudaRuntimeApi::get();
      {
        std::shared_lock<std::shared_mutex> run_lk(cuda_graph_rw_mutex());
        if (cuda.set_device(st.device_id) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaSetDevice failed");
        }
        if (cuda.memcpy_async(st.d_in, st.h_in, total_floats * sizeof(float),
                              CudaRuntimeApi::kMemcpyHostToDevice, st.stream) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaMemcpyAsync H2D failed");
        }
        throw_on_ort_error_v2(ort_api_v2().RunWithBinding(
            st.session.get(), st.fallback_run_opts.get(), st.plain_binding.get()));
        if (cuda.memcpy_async(st.h_policy, st.d_policy, batch_n * st.action_space * sizeof(float),
                              CudaRuntimeApi::kMemcpyDeviceToHost, st.stream) != 0 ||
            cuda.memcpy_async(st.h_value, st.d_value, batch_n * st.value_len * sizeof(float),
                              CudaRuntimeApi::kMemcpyDeviceToHost, st.stream) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaMemcpyAsync D2H failed");
        }
        if (cuda.stream_sync(st.stream) != 0) {
          throw std::runtime_error("BatchedPolicyValueEvaluator: cudaStreamSynchronize failed");
        }
      }

      for (std::size_t i = 0; i < batch_n; ++i) {
        const Request& r = batch[i];
        if (static_cast<std::size_t>(r.num_values) > st.value_len) {
          throw std::runtime_error(
              "BatchedPolicyValueEvaluator: value_len " + std::to_string(st.value_len) +
              " < num_players " + std::to_string(r.num_values));
        }
        std::memcpy(r.logits_out, st.h_policy + i * st.action_space,
                    st.action_space * sizeof(float));
        std::memcpy(r.values_out, st.h_value + i * st.value_len,
                    static_cast<std::size_t>(r.num_values) * sizeof(float));
      }
      return;
    }
  }

  // Standard path (CPU / TensorRT / rare oversized shape exceeding graph cap).
  std::vector<float>& input_buf = st.input_buf;
  const std::size_t total_floats = batch_n * feat_dim;
  if (input_buf.size() < total_floats) input_buf.resize(total_floats);
  for (std::size_t i = 0; i < batch_n; ++i) {
    float* dst = input_buf.data() + i * feat_dim;
    const std::size_t nf = batch[i].num_features;
    std::memcpy(dst, batch[i].features, nf * sizeof(float));
    if (nf < feat_dim) {
      std::memset(dst + nf, 0, (feat_dim - nf) * sizeof(float));
    }
  }

  std::array<int64_t, 2> shape = {
      static_cast<int64_t>(batch_n), static_cast<int64_t>(feat_dim)};
  OrtValue* raw_input = nullptr;
  throw_on_ort_error_v2(ort_api_v2().CreateTensorWithDataAsOrtValue(
      impl_->cpu_meminfo.get(),
      input_buf.data(),
      total_floats * sizeof(float),
      shape.data(),
      shape.size(),
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
      &raw_input));
  OrtValuePtr2 input(raw_input);

  const char* in_names[] = {impl_->input_name.c_str()};
  const char* out_names[] = {
      impl_->policy_output_name.c_str(),
      impl_->value_output_name.c_str()};
  const OrtValue* input_values[] = {input.get()};
  OrtValue* raw_outputs[2] = {nullptr, nullptr};
  {
    std::shared_lock<std::shared_mutex> fb_lk(cuda_graph_rw_mutex(), std::defer_lock);
    if (st.cuda_graph_enabled) fb_lk.lock();
    throw_on_ort_error_v2(ort_api_v2().Run(
        st.session.get(), st.fallback_run_opts.get(), in_names, input_values, 1,
        out_names, 2, raw_outputs));
  }
  OrtValuePtr2 policy_output(raw_outputs[0]);
  OrtValuePtr2 value_output(raw_outputs[1]);

  const auto output_dims = [](OrtValue* value) {
    OrtTensorTypeAndShapeInfo* raw_shape = nullptr;
    throw_on_ort_error_v2(ort_api_v2().GetTensorTypeAndShape(value, &raw_shape));
    OrtTensorShapePtr2 shape_info(raw_shape);
    size_t ndims = 0;
    throw_on_ort_error_v2(ort_api_v2().GetDimensionsCount(shape_info.get(), &ndims));
    std::vector<int64_t> dims(ndims, 0);
    if (ndims > 0) {
      throw_on_ort_error_v2(ort_api_v2().GetDimensions(shape_info.get(), dims.data(), ndims));
    }
    return dims;
  };
  const std::vector<int64_t> p_dims = output_dims(policy_output.get());
  if (p_dims.size() != 2 || p_dims[0] != static_cast<int64_t>(batch_n) ||
      p_dims[1] != static_cast<int64_t>(action_space)) {
    throw std::runtime_error(
        "BatchedPolicyValueEvaluator: policy output shape mismatch (expected [" +
        std::to_string(batch_n) + ", " + std::to_string(action_space) + "])");
  }
  const std::vector<int64_t> v_dims = output_dims(value_output.get());
  if (v_dims.size() != 2 || v_dims[0] != static_cast<int64_t>(batch_n) || v_dims[1] <= 0) {
    throw std::runtime_error("BatchedPolicyValueEvaluator: value output shape mismatch");
  }
  const std::size_t value_len = static_cast<std::size_t>(v_dims[1]);
  if (st.value_len == 0) st.value_len = value_len;

  void* policy_raw = nullptr;
  throw_on_ort_error_v2(ort_api_v2().GetTensorMutableData(policy_output.get(), &policy_raw));
  const float* policy_ptr = static_cast<const float*>(policy_raw);
  void* value_raw = nullptr;
  throw_on_ort_error_v2(ort_api_v2().GetTensorMutableData(value_output.get(), &value_raw));
  const float* value_ptr = static_cast<const float*>(value_raw);

  for (std::size_t i = 0; i < batch_n; ++i) {
    const Request& r = batch[i];
    if (static_cast<std::size_t>(r.num_values) > value_len) {
      throw std::runtime_error(
          "BatchedPolicyValueEvaluator: value_len " + std::to_string(value_len) +
          " < num_players " + std::to_string(r.num_values));
    }
    std::memcpy(r.logits_out, policy_ptr + i * action_space, action_space * sizeof(float));
    std::memcpy(r.values_out, value_ptr + i * value_len,
                static_cast<std::size_t>(r.num_values) * sizeof(float));
  }
}

#else

void BatchedPolicyValueEvaluator::run_batch(
    const std::vector<Request>& /*batch*/, int /*session_index*/) {
  throw std::runtime_error(
      "BatchedPolicyValueEvaluator: ONNX runtime not enabled at build time");
}

#endif

}  // namespace board_ai::infer
