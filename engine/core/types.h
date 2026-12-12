#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace board_ai {

using ActionId = std::int32_t;
using StateHash64 = std::uint64_t;

constexpr std::uint64_t kGoldenRatio64 = 0x9e3779b97f4a7c15ULL;

// Hash sentinel mixed in by the framework when a schema slot is hidden
// from the hashing perspective (viz=0). Combined into the digest in
// place of the slot's truth value, so "which slots are hidden" is part
// of the hash structure without leaking the truth payload. Picked to be
// a value no game's `hash_field_slot` would naturally mix.
constexpr std::uint64_t kHiddenHashSentinel = 0xD1DAB0A2DD11DD11ULL;

inline void hash_combine(std::size_t& seed, std::size_t v) {
  seed ^= v + kGoldenRatio64 + (seed << 6U) + (seed >> 2U);
}

inline std::uint64_t splitmix64(std::uint64_t& x) {
  x += kGoldenRatio64;
  std::uint64_t z = x;
  z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31U);
}

inline std::uint64_t sanitize_seed(std::uint64_t seed) {
  return seed == 0 ? kGoldenRatio64 : seed;
}

// MurmurHash3 finalizer ("fmix64"). Near-perfect avalanche: each input bit
// flips every output bit with probability ~0.5.
inline std::uint64_t murmur3_fmix64(std::uint64_t k) noexcept {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

// 128-bit multiply-XOR mixer (wyhash/rapidhash core). Full 64-bit cross-bit
// diffusion in ~4 cycles latency (vs ~11 cycles for murmur3_fmix64).
inline std::uint64_t wymix64(std::uint64_t a, std::uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
  const __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
  return static_cast<std::uint64_t>(r) ^ static_cast<std::uint64_t>(r >> 64);
#else
  const std::uint64_t ha = a >> 32, hb = b >> 32;
  const std::uint64_t la = static_cast<std::uint32_t>(a);
  const std::uint64_t lb = static_cast<std::uint32_t>(b);
  const std::uint64_t rh = ha * hb;
  const std::uint64_t rm0 = ha * lb;
  const std::uint64_t rm1 = hb * la;
  const std::uint64_t rl = la * lb;
  const std::uint64_t t = rl + (rm0 << 32);
  const std::uint64_t c = (t < rl) ? 1ULL : 0ULL;
  const std::uint64_t lo = t + (rm1 << 32);
  const std::uint64_t c2 = (lo < t) ? 1ULL : 0ULL;
  const std::uint64_t hi = rh + (rm0 >> 32) + (rm1 >> 32) + c + c2;
  return lo ^ hi;
#endif
}

// Accumulator for building a StateHash64 from game-defined fields. Used by
// IGameState::hash_field_slot / hash_field_bulk — the framework walker visits
// each field and mixes values (visible) or kHiddenHashSentinel (hidden).
//
// Uses rapidhash/wyhash-style 128-bit `wymix64` with fixed odd secrets on the
// hot path (2.5-3x lower per-word latency than sequential fmix64, and >15 GB/s
// multi-lane throughput in `combine_bytes`), finalized by `murmur3_fmix64`
// with input count so every bit has full 0.5 avalanche (preserving BUG-026).
class Hasher {
 public:
  static constexpr std::uint64_t kS0 = 0xa0761d6478bd642fULL;
  static constexpr std::uint64_t kS1 = 0xe7037ed1a0b428dbULL;
  static constexpr std::uint64_t kS2 = 0x8ebc6af09c88c6e3ULL;
  static constexpr std::uint64_t kS3 = 0x589965cc75374cc3ULL;

  inline void combine(std::uint64_t v) noexcept {
    seed_ = wymix64(seed_ ^ (v + kGoldenRatio64), kS0);
    ++count_;
  }
  // Convenience for integral / enum / small POD types. Silently truncates to
  // 64 bits; if your value is wider than uint64_t, combine its halves manually.
  template <typename T>
  inline void add(const T& v) noexcept {
    combine(static_cast<std::uint64_t>(v));
  }
  // Combine a byte range at high throughput using multi-lane 64-bit word loads.
  inline void combine_bytes(const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t s0 = seed_ ^ (static_cast<std::uint64_t>(n) * kS1);
    std::size_t rem = n;
    if (rem >= 24) {
      std::uint64_t s1 = s0 ^ kS2;
      std::uint64_t s2 = s0 ^ kS3;
      while (rem >= 24) {
        std::uint64_t w0, w1, w2;
        std::memcpy(&w0, p, 8);
        std::memcpy(&w1, p + 8, 8);
        std::memcpy(&w2, p + 16, 8);
        s0 = wymix64(s0 ^ (w0 + kGoldenRatio64), kS0);
        s1 = wymix64(s1 ^ (w1 + kGoldenRatio64), kS1);
        s2 = wymix64(s2 ^ (w2 + kGoldenRatio64), kS2);
        p += 24;
        rem -= 24;
      }
      s0 = wymix64(s0 ^ s1, kS0) ^ wymix64(s2, kS3);
    }
    while (rem >= 8) {
      std::uint64_t w;
      std::memcpy(&w, p, 8);
      s0 = wymix64(s0 ^ (w + kGoldenRatio64), kS0);
      p += 8;
      rem -= 8;
    }
    if (rem > 0) {
      std::uint64_t tail = 0;
      std::memcpy(&tail, p, rem);
      s0 = wymix64(s0 ^ (tail + kGoldenRatio64), kS1);
    }
    seed_ = s0;
    count_ += n + 1;
  }
  template <typename T>
  inline void add_pod_array(const T* ptr, std::size_t count) noexcept {
    combine_bytes(ptr, count * sizeof(T));
  }
  StateHash64 finalize() const noexcept {
    return murmur3_fmix64(seed_ ^ (count_ * kS1));
  }

 private:
  std::uint64_t seed_ = 0;
  std::uint64_t count_ = 0;
};

struct UndoToken {
  std::uint32_t undo_depth = 0;
};

}  // namespace board_ai
