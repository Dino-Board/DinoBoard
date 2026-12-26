#include "harmonies_mix_encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "harmonies_board_data.h"
#include "harmonies_card_data.h"
#include "harmonies_mix_rules.h"
#include "harmonies_rules.h"

namespace board_ai::harmonies {

namespace {

constexpr int kInf = 1 << 20;

constexpr int kTowerStack[kTowerTypes][3] = {
    {0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}, {4, 0, 0}, {5, 0, 0}, {6, 0, 0},
    {6, 6, 0}, {3, 3, 0}, {3, 4, 0}, {2, 2, 0}, {3, 3, 4}, {2, 2, 2}};

const std::array<std::array<int, kTowerTypes>, kTowerTypes>& tower_distance() {
  static const auto table = [] {
    std::array<std::array<int, kTowerTypes>, kTowerTypes> d{};
    for (int s = 0; s < kTowerTypes; ++s) {
      d[s].fill(kInf);
      d[s][s] = 0;
      std::array<int, kTowerTypes> queue{};
      int head = 0, tail = 0;
      queue[tail++] = s;
      while (head < tail) {
        const int u = queue[head++];
        for (int c = 0; c < kColors; ++c) {
          const int v = kTowerTransition[u][c];
          if (v >= 0 && d[s][v] == kInf) {
            d[s][v] = d[s][u] + 1;
            queue[tail++] = v;
          }
        }
      }
    }
    return d;
  }();
  return table;
}

using PieceDistance =
    std::array<std::array<std::array<int, kTowerTypes>, kMaxPiecesPerCard>, kNumAllCards>;

const PieceDistance& piece_distance() {
  static const auto table = [] {
    PieceDistance t{};
    const auto& d = tower_distance();
    for (int c = 0; c < kNumAllCards; ++c) {
      for (int i = 0; i < kCards[c].pattern_size; ++i) {
        for (int from = 0; from < kTowerTypes; ++from) {
          int best = kInf;
          for (int to = 0; to < kTowerTypes; ++to) {
            if (kCards[c].pieces[i].tower_mask & (1u << to)) best = std::min(best, d[from][to]);
          }
          t[c][i][from] = best;
        }
      }
    }
    return t;
  }();
  return table;
}

int target_tower(const CardPiece& piece) {
  const auto& d = tower_distance();
  int best = -1;
  for (int to = 0; to < kTowerTypes; ++to) {
    if (!(piece.tower_mask & (1u << to))) continue;
    if (best < 0 || d[0][to] < d[0][best]) best = to;
  }
  if (best < 0) throw std::logic_error("harmonies_mix: animal card piece accepts no tower");
  return best;
}

struct Placement {
  int anchor = 0;
  int n = 0;
  std::array<std::int8_t, kMaxPiecesPerCard> hex{};
};

// Tests all 12 D6 transforms (6 rotations + 6 reflected rotations) for every
// card 1..42 so placement sets are 100% closed under Klein-4 board symmetries.
template <int Side>
const std::vector<Placement>& card_placements(int card_id) {
  using Geo = Board<Side>;
  static const auto table = [] {
    std::array<std::vector<Placement>, kNumAllCards> t;
    for (int c = 0; c < kNumAllCards; ++c) {
      const auto& card = kCards[c];
      const auto& ap = card.pieces[card.anchor_index];
      for (int a = 0; a < Geo::kHexes; ++a) {
        for (int r = 0; r < kNumTransforms; ++r) {
          const auto* m = kTransforms[r];
          const int aq = m[0] * ap.dq + m[1] * ap.dr;
          const int ar = m[2] * ap.dq + m[3] * ap.dr;
          Placement p;
          p.anchor = a;
          p.n = card.pattern_size;
          bool inside = true;
          for (int i = 0; i < card.pattern_size && inside; ++i) {
            const auto& pc = card.pieces[i];
            const int h = Geo::axial_to_hex(
                Geo::kAxialQ[a] + m[0] * pc.dq + m[1] * pc.dr - aq,
                Geo::kAxialR[a] + m[2] * pc.dq + m[3] * pc.dr - ar);
            inside = h >= 0;
            p.hex[i] = static_cast<std::int8_t>(h);
          }
          if (!inside) continue;
          bool dup = false;
          for (const auto& prev : t[c]) {
            if (prev.anchor == p.anchor && prev.hex == p.hex) {
              dup = true;
              break;
            }
          }
          if (!dup) t[c].push_back(p);
        }
      }
    }
    return t;
  }();
  return table[static_cast<std::size_t>(card_id - 1)];
}

template <int Side>
struct MixCardFit {
  static constexpr int kH = Board<Side>::kHexes;
  int card = 0;
  int missing = kInf;
  int ready = 0;
  int one_step_anchors = 0;
  std::array<std::uint8_t, kH> part{}, missing_here{}, ready_at{}, one_step_at{};
  std::vector<int> miss;
};

template <int Side>
MixCardFit<Side> fit_card(const std::array<std::int8_t, Board<Side>::kHexes>& tt,
                          const std::array<std::int8_t, Board<Side>::kHexes>& ha, int card_id) {
  MixCardFit<Side> f;
  f.card = card_id;
  const auto& pls = card_placements<Side>(card_id);
  const auto& pd = piece_distance()[static_cast<std::size_t>(card_id - 1)];
  f.miss.assign(pls.size(), kInf);
  for (std::size_t j = 0; j < pls.size(); ++j) {
    const Placement& p = pls[j];
    if (ha[static_cast<std::size_t>(p.anchor)]) continue;
    int m = 0;
    for (int i = 0; i < p.n && m < kInf; ++i) {
      const int h = p.hex[static_cast<std::size_t>(i)];
      const int d = pd[static_cast<std::size_t>(i)][static_cast<std::size_t>(tt[static_cast<std::size_t>(h)])];
      m = d > 0 && ha[static_cast<std::size_t>(h)] ? kInf : std::min(kInf, m + d);
    }
    f.miss[j] = m;
    f.missing = std::min(f.missing, m);
  }
  for (std::size_t j = 0; j < pls.size(); ++j) {
    const Placement& p = pls[j];
    if (f.miss[j] == 0) f.ready_at[static_cast<std::size_t>(p.anchor)] = 1;
  }
  for (std::size_t j = 0; j < pls.size(); ++j) {
    const Placement& p = pls[j];
    const auto ai = static_cast<std::size_t>(p.anchor);
    if (f.miss[j] == 1 && !f.ready_at[ai]) f.one_step_at[ai] = 1;
    if (f.missing >= kInf || f.miss[j] != f.missing) continue;
    for (int i = 0; i < p.n; ++i) {
      const int h = p.hex[static_cast<std::size_t>(i)];
      f.part[static_cast<std::size_t>(h)] = 1;
      if (pd[static_cast<std::size_t>(i)][static_cast<std::size_t>(tt[static_cast<std::size_t>(h)])] > 0) {
        f.missing_here[static_cast<std::size_t>(h)] = 1;
      }
    }
  }
  for (auto r : f.ready_at) f.ready += r;
  for (auto s1 : f.one_step_at) f.one_step_anchors += s1;
  return f;
}

template <int Side>
std::vector<int> missing_after(const MixCardFit<Side>& f,
                               const std::array<std::int8_t, Board<Side>::kHexes>& tt,
                               const std::array<std::int8_t, Board<Side>::kHexes>& ha) {
  constexpr int kH = Board<Side>::kHexes;
  const auto& pls = card_placements<Side>(f.card);
  const auto& pd = piece_distance()[static_cast<std::size_t>(f.card - 1)];
  std::array<int, kH> best_without{};
  best_without.fill(kInf);
  std::array<std::vector<std::pair<int, int>>, kH> through;
  for (std::size_t j = 0; j < pls.size(); ++j) {
    if (f.miss[j] >= kInf) continue;
    std::array<bool, kH> in{};
    for (int i = 0; i < pls[j].n; ++i) {
      const int h = pls[j].hex[static_cast<std::size_t>(i)];
      in[static_cast<std::size_t>(h)] = true;
      through[static_cast<std::size_t>(h)].emplace_back(static_cast<int>(j), i);
    }
    for (int x = 0; x < kH; ++x) {
      if (!in[static_cast<std::size_t>(x)]) {
        best_without[static_cast<std::size_t>(x)] =
            std::min(best_without[static_cast<std::size_t>(x)], f.miss[j]);
      }
    }
  }
  std::vector<int> out(static_cast<std::size_t>(kH * kColors), -1);
  for (int x = 0; x < kH; ++x) {
    if (ha[static_cast<std::size_t>(x)]) continue;
    const int t = tt[static_cast<std::size_t>(x)];
    for (int c = 0; c < kColors; ++c) {
      const int nt = kTowerTransition[t][c];
      if (nt < 0) continue;
      int m = best_without[static_cast<std::size_t>(x)];
      for (const auto& [j, i] : through[static_cast<std::size_t>(x)]) {
        const int dn = pd[static_cast<std::size_t>(i)][static_cast<std::size_t>(nt)];
        if (dn >= kInf) continue;
        m = std::min(m, f.miss[static_cast<std::size_t>(j)] -
                            pd[static_cast<std::size_t>(i)][static_cast<std::size_t>(t)] + dn);
      }
      out[static_cast<std::size_t>(x * kColors + c)] = m;
    }
  }
  return out;
}

template <int Side>
struct MixBoardFacts {
  static constexpr int kH = Board<Side>::kHexes;
  std::array<int, kH> island{};
  std::array<int, kH> island_size{};
  int islands = 0;
  int river = 0;
  std::array<int, kH> river_reach{};
  std::array<int, kH> river_join{};
  std::array<int, kH> field_group{};
  std::array<int, kH> points{};
  std::array<int, kH> nb_colours{}, nb_empty{}, edge{}, island_split{};
};

template <int Side>
MixBoardFacts<Side> board_facts(const std::array<std::int8_t, Board<Side>::kHexes>& tt) {
  using Geo = Board<Side>;
  constexpr int kH = Geo::kHexes;
  MixBoardFacts<Side> b;
  auto label = [&](auto member, std::array<int, kH>& id, std::array<int, kH>& size) {
    id.fill(-1);
    int n = 0;
    for (int h = 0; h < kH; ++h) {
      if (id[static_cast<std::size_t>(h)] >= 0 || !member(tt[static_cast<std::size_t>(h)])) continue;
      std::array<int, kH> stack{};
      int top = 0, count = 0;
      stack[top++] = h;
      id[static_cast<std::size_t>(h)] = n;
      while (top > 0) {
        const int cur = stack[--top];
        ++count;
        for (int d = 0; d < 6; ++d) {
          const int nb = Geo::neighbor(cur, d);
          if (nb < 0 || id[static_cast<std::size_t>(nb)] >= 0 ||
              !member(tt[static_cast<std::size_t>(nb)])) {
            continue;
          }
          id[static_cast<std::size_t>(nb)] = n;
          stack[top++] = nb;
        }
      }
      size[static_cast<std::size_t>(n++)] = count;
    }
    return n;
  };
  b.islands = label([](int t) { return t != 1; }, b.island, b.island_size);
  if constexpr (!Geo::kIslands) {
    std::array<int, kH> blue_id{}, blue_size{};
    label([](int t) { return t == 1; }, blue_id, blue_size);
    for (int src = 0; src < kH; ++src) {
      if (tt[static_cast<std::size_t>(src)] != 1) continue;
      std::array<int, kH> dist;
      dist.fill(-1);
      dist[static_cast<std::size_t>(src)] = 0;
      std::array<int, kH> queue{};
      int head = 0, tail = 0, far = 0;
      queue[tail++] = src;
      while (head < tail) {
        const int cur = queue[head++];
        far = std::max(far, dist[static_cast<std::size_t>(cur)]);
        for (int d = 0; d < 6; ++d) {
          const int nb = Geo::neighbor(cur, d);
          if (nb < 0 || dist[static_cast<std::size_t>(nb)] >= 0 ||
              tt[static_cast<std::size_t>(nb)] != 1) {
            continue;
          }
          dist[static_cast<std::size_t>(nb)] = dist[static_cast<std::size_t>(cur)] + 1;
          queue[tail++] = nb;
        }
      }
      b.river_reach[static_cast<std::size_t>(src)] = far + 1;
      b.river = std::max(b.river, far + 1);
    }
    for (int h = 0; h < kH; ++h) {
      const auto hi = static_cast<std::size_t>(h);
      if (tt[hi] == 1) {
        b.river_join[hi] = b.river_reach[hi] == b.river ? 1 : 0;
        continue;
      }
      std::array<bool, kH> seen{};
      for (int d = 0; d < 6; ++d) {
        const int nb = Geo::neighbor(h, d);
        if (nb < 0 || tt[static_cast<std::size_t>(nb)] != 1) continue;
        const int g = blue_id[static_cast<std::size_t>(nb)];
        if (!seen[static_cast<std::size_t>(g)]) {
          seen[static_cast<std::size_t>(g)] = true;
          ++b.river_join[hi];
        }
      }
    }
  }
  std::array<int, kH> field_id{}, field_size{};
  label([](int t) { return t == 5; }, field_id, field_size);
  auto is_mountain = [](int t) { return t == 2 || t == 10 || t == 12; };
  for (int h = 0; h < kH; ++h) {
    const int t = tt[static_cast<std::size_t>(h)];
    if (field_id[static_cast<std::size_t>(h)] >= 0) {
      b.field_group[static_cast<std::size_t>(h)] =
          field_size[static_cast<std::size_t>(field_id[static_cast<std::size_t>(h)])];
    }
    unsigned colours = 0;
    std::array<bool, kH + 1> split_seen{};
    bool mountain_nb = false;
    for (int d = 0; d < 6; ++d) {
      const int nb = Geo::neighbor(h, d);
      if (nb < 0) {
        ++b.edge[static_cast<std::size_t>(h)];
        continue;
      }
      const int nt = tt[static_cast<std::size_t>(nb)];
      if (nt == 0) ++b.nb_empty[static_cast<std::size_t>(h)];
      if (kTowerTopColor[nt] > 0) colours |= 1u << kTowerTopColor[nt];
      if (is_mountain(nt)) mountain_nb = true;
      const int isl = b.island[static_cast<std::size_t>(nb)];
      if (t == 1 && isl >= 0 && !split_seen[static_cast<std::size_t>(isl)]) {
        split_seen[static_cast<std::size_t>(isl)] = true;
        ++b.island_split[static_cast<std::size_t>(h)];
      }
    }
    for (unsigned bits = colours; bits; bits &= bits - 1) ++b.nb_colours[static_cast<std::size_t>(h)];
    int pts = 0;
    if (t == 4) pts = 1;
    else if (t == 9) pts = 3;
    else if (t == 11) pts = 7;
    else if (is_mountain(t) && mountain_nb) pts = t == 2 ? 1 : t == 10 ? 3 : 7;
    else if (t == 7 && b.nb_colours[static_cast<std::size_t>(h)] >= 3) pts = 5;
    b.points[static_cast<std::size_t>(h)] = pts;
  }
  return b;
}

template <int NPlayers, int Side>
std::vector<int> landscape_deltas(const std::array<std::int8_t, Board<Side>::kHexes>& tt,
                                  const std::array<std::int8_t, Board<Side>::kHexes>& ha) {
  using Rules = HarmoniesRules<NPlayers, Side>;
  constexpr int kH = Board<Side>::kHexes;
  const int base = Rules::landscape_breakdown(tt).total();
  std::vector<int> out(static_cast<std::size_t>(kH * kColors), 0);
  auto board = tt;
  for (int x = 0; x < kH; ++x) {
    if (ha[static_cast<std::size_t>(x)]) continue;
    const int t = tt[static_cast<std::size_t>(x)];
    for (int c = 0; c < kColors; ++c) {
      const int nt = kTowerTransition[t][c];
      if (nt < 0) continue;
      board[static_cast<std::size_t>(x)] = static_cast<std::int8_t>(nt);
      out[static_cast<std::size_t>(x * kColors + c)] = Rules::landscape_breakdown(board).total() - base;
    }
    board[static_cast<std::size_t>(x)] = static_cast<std::int8_t>(t);
  }
  return out;
}

inline float clip_missing(int m) {
  return m >= kInf ? 1.0f : static_cast<float>(std::min(m, 6)) / 6.0f;
}

template <int NPlayers, int Side>
struct MixBoardCache {
  static constexpr int kH = Board<Side>::kHexes;
  static constexpr int kCacheSlots = 8;

  struct Entry {
    bool valid = false;
    std::uint64_t stamp = 0;
    std::array<std::int8_t, kH> tt{};
    std::array<std::int8_t, kH> ha{};
    MixBoardFacts<Side> facts{};
    std::array<int, kH * kColors> deltas{};
    typename HarmoniesRules<NPlayers, Side>::LandscapeBreakdown breakdown{};
    std::array<bool, kNumAllCards> fit_valid{};
    std::array<MixCardFit<Side>, kNumAllCards> fits{};
    std::array<bool, kNumAllCards> after_valid{};
    std::array<std::array<int, kH * kColors>, kNumAllCards> after{};
  };

  std::uint64_t clock = 0;
  std::array<Entry, kCacheSlots> entries{};

  Entry* lookup(const std::array<std::int8_t, kMaxHexes>& full_tt,
                const std::array<std::int8_t, kMaxHexes>& full_ha) {
    std::array<std::int8_t, kH> tt{}, ha{};
    std::copy_n(full_tt.begin(), kH, tt.begin());
    std::copy_n(full_ha.begin(), kH, ha.begin());
    ++clock;
    int lru = 0;
    for (int i = 0; i < kCacheSlots; ++i) {
      if (entries[static_cast<std::size_t>(i)].valid &&
          entries[static_cast<std::size_t>(i)].tt == tt &&
          entries[static_cast<std::size_t>(i)].ha == ha) {
        entries[static_cast<std::size_t>(i)].stamp = clock;
        return &entries[static_cast<std::size_t>(i)];
      }
      if (!entries[static_cast<std::size_t>(i)].valid ||
          entries[static_cast<std::size_t>(i)].stamp <
              entries[static_cast<std::size_t>(lru)].stamp) {
        lru = i;
      }
    }
    Entry& e = entries[static_cast<std::size_t>(lru)];
    e.valid = true;
    e.stamp = clock;
    e.tt = tt;
    e.ha = ha;
    e.facts = board_facts<Side>(tt);
    const auto dvec = landscape_deltas<NPlayers, Side>(tt, ha);
    std::copy(dvec.begin(), dvec.end(), e.deltas.begin());
    e.breakdown = HarmoniesRules<NPlayers, Side>::landscape_breakdown(tt);
    e.fit_valid.fill(false);
    e.after_valid.fill(false);
    return &e;
  }

  static const MixCardFit<Side>& get_fit(Entry* e, int card_id) {
    const auto idx = static_cast<std::size_t>(card_id - 1);
    if (!e->fit_valid[idx]) {
      e->fits[idx] = fit_card<Side>(e->tt, e->ha, card_id);
      e->fit_valid[idx] = true;
    }
    return e->fits[idx];
  }

  static const std::array<int, kH * kColors>& get_after(Entry* e, int card_id) {
    const auto idx = static_cast<std::size_t>(card_id - 1);
    if (!e->after_valid[idx]) {
      const auto& fit = get_fit(e, card_id);
      const auto avec = missing_after<Side>(fit, e->tt, e->ha);
      std::copy(avec.begin(), avec.end(), e->after[idx].begin());
      e->after_valid[idx] = true;
    }
    return e->after[idx];
  }
};

struct MixReadyPlan {
  int points = 0;
  int cubes = 0;
  std::array<int, kHandSize> per_slot{};
};

template <int NPlayers, int Side>
MixReadyPlan ready_plan_cached(typename MixBoardCache<NPlayers, Side>::Entry* e,
                               const std::array<std::int8_t, kHandSize>& held,
                               const std::array<std::int8_t, kHandSize>& initial,
                               const std::array<std::int8_t, kHandSize>& remaining) {
  static_assert(Board<Side>::kHexes <= 32);
  std::array<std::uint32_t, kHandSize> spots{};
  std::array<int, kHandSize> cap{}, placed{}, cid{};
  for (int i = 0; i < kHandSize; ++i) {
    cid[static_cast<std::size_t>(i)] = held[static_cast<std::size_t>(i)];
    if (cid[static_cast<std::size_t>(i)] <= 0) continue;
    const auto& fit = MixBoardCache<NPlayers, Side>::get_fit(e, cid[static_cast<std::size_t>(i)]);
    for (int h = 0; h < Board<Side>::kHexes; ++h) {
      if (fit.ready_at[static_cast<std::size_t>(h)]) spots[static_cast<std::size_t>(i)] |= 1u << h;
    }
    placed[static_cast<std::size_t>(i)] =
        initial[static_cast<std::size_t>(i)] - remaining[static_cast<std::size_t>(i)];
    cap[static_cast<std::size_t>(i)] =
        std::min<int>(remaining[static_cast<std::size_t>(i)],
                      __builtin_popcount(spots[static_cast<std::size_t>(i)]));
  }
  auto gain = [&](int i, int k) {
    if (k == 0) return 0;
    const auto& card = kCards[cid[static_cast<std::size_t>(i)] - 1];
    const int p = placed[static_cast<std::size_t>(i)];
    return card.scores[p + k - 1] - (p > 0 ? card.scores[p - 1] : 0);
  };
  MixReadyPlan best;
  std::array<int, kHandSize> k{};
  auto feasible = [&]() {
    for (int sub = 1; sub < (1 << kHandSize); ++sub) {
      std::uint32_t hexes = 0;
      int need = 0;
      for (int i = 0; i < kHandSize; ++i) {
        if (!(sub >> i & 1)) continue;
        hexes |= spots[static_cast<std::size_t>(i)];
        need += k[static_cast<std::size_t>(i)];
      }
      if (need > __builtin_popcount(hexes)) return false;
    }
    return true;
  };
  auto search = [&](auto&& self, int i) -> void {
    if (i == kHandSize) {
      if (!feasible()) return;
      int points = 0, cubes = 0;
      for (int j = 0; j < kHandSize; ++j) {
        points += gain(j, k[static_cast<std::size_t>(j)]);
        cubes += k[static_cast<std::size_t>(j)];
      }
      if (points > best.points || (points == best.points && cubes > best.cubes)) {
        best.points = points;
        best.cubes = cubes;
        best.per_slot = k;
      }
      return;
    }
    for (k[static_cast<std::size_t>(i)] = 0;
         k[static_cast<std::size_t>(i)] <= cap[static_cast<std::size_t>(i)];
         ++k[static_cast<std::size_t>(i)]) {
      self(self, i + 1);
    }
  };
  search(search, 0);
  return best;
}

struct MixFeatureDesc {
  const char* name;
  int offset;
  int width;
};

#define HMIX_DESC_TABLE(table, ns, FEATURES) \
  const MixFeatureDesc table[] = {FEATURES(HMIX_DESC_##ns)};
#define HMIX_DESC_hmgf(name, width) {#name, hmgf::name, width},
#define HMIX_DESC_hmpf(name, width) {#name, hmpf::name, width},
#define HMIX_DESC_hmsf(name, width) {#name, hmsf::name, width},
#define HMIX_DESC_hmkf(name, width) {#name, hmkf::name, width},
#define HMIX_DESC_hmcf(name, width) {#name, hmcf::name, width},
#define HMIX_DESC_hmof(name, width) {#name, hmof::name, width},
#define HMIX_DESC_hmqf(name, width) {#name, hmqf::name, width},
HMIX_DESC_TABLE(kMixGlobalDesc, hmgf, HARMONIES_MIX_GLOBAL_FEATURES)
HMIX_DESC_TABLE(kMixPlayerDesc, hmpf, HARMONIES_MIX_PLAYER_FEATURES)
HMIX_DESC_TABLE(kMixSlotDesc, hmsf, HARMONIES_MIX_SLOT_FEATURES)
HMIX_DESC_TABLE(kMixCardDesc, hmkf, HARMONIES_MIX_CARD_FEATURES)
HMIX_DESC_TABLE(kMixCellDesc, hmcf, HARMONIES_MIX_CELL_FEATURES)
HMIX_DESC_TABLE(kMixOppCellDesc, hmof, HARMONIES_MIX_OPP_CELL_FEATURES)
HMIX_DESC_TABLE(kMixCubeDesc, hmqf, HARMONIES_MIX_CUBE_FEATURES)
#undef HMIX_DESC_TABLE

template <std::size_t N>
void append_mix_type(std::string& out, const char* name, const MixFeatureDesc (&table)[N]) {
  out += std::string("{\"name\":\"") + name + "\",\"features\":[";
  for (std::size_t i = 0; i < N; ++i) {
    if (i) out += ',';
    out += std::string("[\"") + table[i].name + "\"," + std::to_string(table[i].offset) + "," +
           std::to_string(table[i].width) + "]";
  }
  out += "]}";
}

void append_mix_range(std::string& out, const char* name, int base, int count, bool last = false) {
  out += std::string("[\"") + name + "\"," + std::to_string(base) + "," +
         std::to_string(count) + "]";
  if (!last) out += ',';
}

template <int NPlayers, int Side>
void encode_for_side(const HarmoniesMixState<NPlayers>& s, int me, std::vector<float>* out) {
  using Encoder = HarmoniesMixTokenEncoder<NPlayers>;
  using Geo = Board<Side>;
  using Cache = MixBoardCache<NPlayers, Side>;
  constexpr int kHexes = Geo::kHexes;
  constexpr int kDim = Encoder::kTokenDim;
  constexpr int kHdr = Encoder::kHeader;

  const bool my_move = s.current_player_ == me && !s.terminal;
  const bool placing = my_move && s.turn_started;
  out->clear();
  out->reserve(static_cast<std::size_t>(96 * kDim));

  auto token = [&](int type, int entity, int anchor_id) {
    const std::size_t base = out->size();
    out->resize(base + static_cast<std::size_t>(kDim), 0.0f);
    float* t = out->data() + base;
    t[0] = 1.0f;
    t[1] = static_cast<float>(entity);
    t[2] = static_cast<float>(anchor_id);
    t[3] = static_cast<float>(type);
    return base;
  };
  auto at = [&](std::size_t base) { return out->data() + base + kHdr; };
  auto rel = [&](std::size_t base) { return out->data() + base + Encoder::kRelKeyCol; };
  auto position = [&](std::size_t base, int hex, int board_group) {
    float* t = out->data() + base;
    t[4] = static_cast<float>(board_group);
    t[5] = static_cast<float>(Geo::kAxialQ[static_cast<std::size_t>(hex)]);
    t[6] = static_cast<float>(Geo::kAxialR[static_cast<std::size_t>(hex)]);
  };

  thread_local Cache board_cache;
  std::array<typename Cache::Entry*, NPlayers> cached{};
  for (int p = 0; p < NPlayers; ++p) {
    const auto pi = static_cast<std::size_t>(p);
    cached[pi] = board_cache.lookup(s.tower_type[pi], s.has_animal[pi]);
  }
  auto* my_cache = cached[static_cast<std::size_t>(me)];
  const auto& my_tt = my_cache->tt;
  const auto& my_ha = my_cache->ha;

  // Per-player held hand slots sorted by card_id (canonical order invariant to board symmetry).
  std::array<std::array<int, kHandSize>, NPlayers> p_slots{};
  std::array<int, NPlayers> p_slots_n{};
  for (int p = 0; p < NPlayers; ++p) {
    const auto pi = static_cast<std::size_t>(p);
    int n = 0;
    for (int i = 0; i < kHandSize; ++i) {
      if (s.held_cards[pi][static_cast<std::size_t>(i)] > 0) p_slots[pi][static_cast<std::size_t>(n++)] = i;
    }
    std::sort(p_slots[pi].begin(), p_slots[pi].begin() + n, [&](int a, int b) {
      return s.held_cards[pi][static_cast<std::size_t>(a)] < s.held_cards[pi][static_cast<std::size_t>(b)];
    });
    p_slots_n[pi] = n;
  }
  const int my_slots_n = p_slots_n[static_cast<std::size_t>(me)];
  const auto& my_slots = p_slots[static_cast<std::size_t>(me)];

  std::array<const MixCardFit<Side>*, kHandSize> my_fit{};
  std::array<const std::array<int, kHexes * kColors>*, kHandSize> my_after{};
  for (int k = 0; k < my_slots_n; ++k) {
    const int cid = s.held_cards[static_cast<std::size_t>(me)][static_cast<std::size_t>(my_slots[static_cast<std::size_t>(k)])];
    my_fit[static_cast<std::size_t>(k)] = &Cache::get_fit(my_cache, cid);
    my_after[static_cast<std::size_t>(k)] = &Cache::get_after(my_cache, cid);
  }

  std::array<bool, kColors> advances{}, completes{}, opp_advances{}, opp_completes{};
  for (int k = 0; k < my_slots_n; ++k) {
    const auto& fit = *my_fit[static_cast<std::size_t>(k)];
    if (fit.missing >= kInf) continue;
    const auto& aft = *my_after[static_cast<std::size_t>(k)];
    for (int x = 0; x < kHexes; ++x) {
      for (int c = 0; c < kColors; ++c) {
        const int m = aft[static_cast<std::size_t>(x * kColors + c)];
        if (m < 0) continue;
        if (m < fit.missing) advances[static_cast<std::size_t>(c)] = true;
        if (m == 0 && fit.missing > 0) completes[static_cast<std::size_t>(c)] = true;
      }
    }
  }
  for (int p = 0; p < NPlayers; ++p) {
    if (p == me) continue;
    const auto pi = static_cast<std::size_t>(p);
    auto* pc = cached[pi];
    for (int i = 0; i < kHandSize; ++i) {
      const int cid = s.held_cards[pi][static_cast<std::size_t>(i)];
      if (cid <= 0) continue;
      const auto& fit = Cache::get_fit(pc, cid);
      if (fit.missing >= kInf) continue;
      const auto& aft = Cache::get_after(pc, cid);
      for (int x = 0; x < kHexes; ++x) {
        for (int c = 0; c < kColors; ++c) {
          const int m = aft[static_cast<std::size_t>(x * kColors + c)];
          if (m < 0) continue;
          if (m < fit.missing) opp_advances[static_cast<std::size_t>(c)] = true;
          if (m == 0 && fit.missing > 0) opp_completes[static_cast<std::size_t>(c)] = true;
        }
      }
    }
  }

  std::array<std::array<float, kColors>, NPlayers> best_color_delta{};
  std::array<std::array<bool, kColors>, NPlayers> has_color_delta{};
  for (int p = 0; p < NPlayers; ++p) {
    const auto pi = static_cast<std::size_t>(p);
    const auto& tt = cached[pi]->tt;
    const auto& ha = cached[pi]->ha;
    const auto& del = cached[pi]->deltas;
    for (int c = 0; c < kColors; ++c) {
      float best = 0.0f;
      bool any = false;
      for (int x = 0; x < kHexes; ++x) {
        if (ha[static_cast<std::size_t>(x)] || kTowerTransition[tt[static_cast<std::size_t>(x)]][c] < 0) continue;
        const float d = static_cast<float>(del[static_cast<std::size_t>(x * kColors + c)]);
        if (!any || d > best) best = d;
        any = true;
      }
      best_color_delta[pi][static_cast<std::size_t>(c)] = best;
      has_color_delta[pi][static_cast<std::size_t>(c)] = any;
    }
  }

  // ---- 1. Global token ----
  {
    float* f = at(token(Encoder::kGlobalToken, 0, 0));
    f[hmgf::board_side_is_b] = (Side == kSideB) ? 1.0f : 0.0f;
    f[hmgf::pulse_enabled] = s.pulse_enabled ? 1.0f : 0.0f;
    const int ph = s.terminal ? 2 : (s.turn_started ? 1 : 0);
    f[hmgf::phase + ph] = 1.0f;
    f[hmgf::turn_started] = s.turn_started ? 1.0f : 0.0f;
    f[hmgf::took_card] = s.took_card_this_turn ? 1.0f : 0.0f;
    f[hmgf::end_triggered] = s.end_triggered ? 1.0f : 0.0f;
    f[hmgf::my_turn] = (s.current_player_ == me) ? 1.0f : 0.0f;
    int pool = 0, pouch = 0, market = 0, min_space = kHexes;
    for (int c = 0; c < kColors; ++c) {
      f[hmgf::pool + c] = static_cast<float>(s.selected_tokens[static_cast<std::size_t>(c)]) / 3.0f;
      f[hmgf::pouch + c] = static_cast<float>(s.pouch_counts[static_cast<std::size_t>(c)]) / 23.0f;
      pool += s.selected_tokens[static_cast<std::size_t>(c)];
      pouch += s.pouch_counts[static_cast<std::size_t>(c)];
    }
    const float pouch_denom = static_cast<float>(std::max(1, pouch));
    for (int c = 0; c < kColors; ++c) {
      f[hmgf::pouch_ratio + c] = static_cast<float>(s.pouch_counts[static_cast<std::size_t>(c)]) / pouch_denom;
    }
    for (int i = 0; i < kSlots; ++i) market += (s.animal_market[static_cast<std::size_t>(i)] > 0);
    for (int p = 0; p < NPlayers; ++p) min_space = std::min<int>(min_space, s.space_remaining[static_cast<std::size_t>(p)]);
    f[hmgf::pool_total] = static_cast<float>(pool) / 3.0f;
    f[hmgf::pouch_total] = static_cast<float>(pouch) / 120.0f;
    f[hmgf::deck_count] = static_cast<float>(s.animal_deck_count) / 37.0f;
    f[hmgf::market_cards] = static_cast<float>(market) / 5.0f;
    f[hmgf::refills_left] = static_cast<float>(pouch / kMaxTokensPerSlot) / 36.0f;
    f[hmgf::min_spaces] = static_cast<float>(min_space) / static_cast<float>(kHexes);

    // Public-derived unseen card distribution (never touches masked s.animal_deck).
    const int active_cards = s.pulse_enabled ? kNumAllCards : kNumBaseCards;
    std::array<bool, kNumAllCards> seen{};
    for (int c = 0; c < active_cards; ++c) {
      if (s.completed_cards[static_cast<std::size_t>(c)] > 0) seen[static_cast<std::size_t>(c)] = true;
    }
    for (int sl = 0; sl < kSlots; ++sl) {
      const int cid = s.animal_market[static_cast<std::size_t>(sl)];
      if (cid > 0 && cid <= active_cards) seen[static_cast<std::size_t>(cid - 1)] = true;
    }
    for (int p = 0; p < NPlayers; ++p) {
      for (int i = 0; i < kHandSize; ++i) {
        const int cid = s.held_cards[static_cast<std::size_t>(p)][static_cast<std::size_t>(i)];
        if (cid > 0 && cid <= active_cards) seen[static_cast<std::size_t>(cid - 1)] = true;
      }
    }
    int u_total = 0, u_3col = 0, u_pulse = 0, u_chiral = 0;
    std::array<int, kColors> u_hab{};
    for (int c = 0; c < active_cards; ++c) {
      if (seen[static_cast<std::size_t>(c)]) continue;
      ++u_total;
      const auto& card = kCards[c];
      const int hab = kTowerTopColor[target_tower(card.pieces[card.anchor_index])];
      if (hab >= 1 && hab <= kColors) ++u_hab[static_cast<std::size_t>(hab - 1)];
      unsigned cmask = 0;
      for (int pc = 0; pc < card.pattern_size; ++pc) {
        const int tw = target_tower(card.pieces[pc]);
        for (int lv = 0; lv < 3 && kTowerStack[tw][lv] > 0; ++lv) cmask |= 1u << kTowerStack[tw][lv];
      }
      if (__builtin_popcount(cmask) >= 3) ++u_3col;
      if (card.is_pulse) ++u_pulse;
      if (card.is_chiral) ++u_chiral;
    }
    if (u_total > 0) {
      const float inv_u = 1.0f / static_cast<float>(u_total);
      for (int c = 0; c < kColors; ++c) f[hmgf::unseen_habitat + c] = static_cast<float>(u_hab[static_cast<std::size_t>(c)]) * inv_u;
      f[hmgf::unseen_3color] = static_cast<float>(u_3col) * inv_u;
      f[hmgf::unseen_pulse] = static_cast<float>(u_pulse) * inv_u;
      f[hmgf::unseen_chiral] = static_cast<float>(u_chiral) * inv_u;
    }
  }

  // ---- 2. Player tokens (me first, then opponents in seat order) ----
  std::array<MixReadyPlan, NPlayers> ready{};
  std::array<int, NPlayers> ready_marg_sum{}, one_step_pts{}, within_1step_pts{};
  for (int p = 0; p < NPlayers; ++p) {
    const auto pi = static_cast<std::size_t>(p);
    ready[pi] = ready_plan_cached<NPlayers, Side>(cached[pi], s.held_cards[pi], s.cube_initial[pi],
                                                  s.cube_remaining[pi]);
    int r_sum = 0, s1_sum = 0;
    for (int i = 0; i < kHandSize; ++i) {
      const int cid = s.held_cards[pi][static_cast<std::size_t>(i)];
      const int rem = s.cube_remaining[pi][static_cast<std::size_t>(i)];
      if (cid <= 0 || rem <= 0) continue;
      const auto& card = kCards[cid - 1];
      const int placed = s.cube_initial[pi][static_cast<std::size_t>(i)] - rem;
      const int next_gain = (placed < card.num_cubes)
                                ? (card.scores[placed] - (placed > 0 ? card.scores[placed - 1] : 0))
                                : 0;
      const auto& fit = Cache::get_fit(cached[pi], cid);
      if (fit.ready > 0) {
        r_sum += next_gain;
      } else if (fit.missing == 1) {
        s1_sum += next_gain;
      }
    }
    ready_marg_sum[pi] = r_sum;
    one_step_pts[pi] = s1_sum;
    within_1step_pts[pi] = ready[pi].points + s1_sum;
  }

  for (int k = 0; k < NPlayers; ++k) {
    const int p = (me + k) % NPlayers;
    const auto pi = static_cast<std::size_t>(p);
    float* f = at(token(Encoder::kPlayerToken, 0, 0));
    f[hmpf::seat + k] = 1.0f;
    f[hmpf::to_move] = (s.current_player_ == p) ? 1.0f : 0.0f;
    f[hmpf::first_player] = (s.game_first_player_ == p) ? 1.0f : 0.0f;
    const int total = s.animal_scores[pi] + s.landscape_scores[pi];
    int best_other = -kInf, best_other_pot = -kInf, best_other_pot1 = -kInf;
    for (int o = 0; o < NPlayers; ++o) {
      if (o == p) continue;
      const auto oi = static_cast<std::size_t>(o);
      const int ot = s.animal_scores[oi] + s.landscape_scores[oi];
      best_other = std::max(best_other, ot);
      best_other_pot = std::max(best_other_pot, ot + ready[oi].points);
      best_other_pot1 = std::max(best_other_pot1, ot + within_1step_pts[oi]);
    }
    f[hmpf::animal_score] = static_cast<float>(s.animal_scores[pi]) / 50.0f;
    f[hmpf::landscape_score] = static_cast<float>(s.landscape_scores[pi]) / 50.0f;
    f[hmpf::total_score] = static_cast<float>(total) / 100.0f;
    f[hmpf::margin] = static_cast<float>(total - best_other) / 50.0f;
    const auto& bd = cached[pi]->breakdown;
    f[hmpf::trees] = static_cast<float>(bd.trees) / 20.0f;
    f[hmpf::mountains] = static_cast<float>(bd.mountains) / 20.0f;
    f[hmpf::fields] = static_cast<float>(bd.fields) / 20.0f;
    f[hmpf::buildings] = static_cast<float>(bd.buildings) / 20.0f;
    f[hmpf::water] = static_cast<float>(bd.water) / 20.0f;
    f[hmpf::water_progress] =
        static_cast<float>(Geo::kIslands ? cached[pi]->facts.islands : cached[pi]->facts.river) / 8.0f;
    f[hmpf::spaces] = static_cast<float>(s.space_remaining[pi]) / static_cast<float>(kHexes);
    f[hmpf::spaces_raw] = static_cast<float>(s.space_remaining[pi]) / 25.0f;

    int cubes = 0, held = 0, open = 0, rem_cap = 0, n_pulse = 0, n_chiral = 0;
    std::array<float, kColors> color_need{};
    for (int h = 0; h < kHexes; ++h) cubes += cached[pi]->ha[static_cast<std::size_t>(h)];
    for (int i = 0; i < kHandSize; ++i) {
      const int cid = s.held_cards[pi][static_cast<std::size_t>(i)];
      if (cid <= 0) continue;
      ++held;
      const auto& card = kCards[cid - 1];
      const int rem = s.cube_remaining[pi][static_cast<std::size_t>(i)];
      const int placed = s.cube_initial[pi][static_cast<std::size_t>(i)] - rem;
      rem_cap += rem;
      if (card.is_pulse) ++n_pulse;
      if (card.is_chiral) ++n_chiral;
      open += card.scores[card.num_cubes - 1] - (placed > 0 ? card.scores[placed - 1] : 0);
      for (int pc = 0; pc < card.pattern_size; ++pc) {
        const int tower = target_tower(card.pieces[pc]);
        for (int lv = 0; lv < 3 && kTowerStack[tower][lv] > 0; ++lv) {
          color_need[static_cast<std::size_t>(kTowerStack[tower][lv] - 1)] += 0.125f;
        }
      }
    }
    f[hmpf::cubes_placed] = static_cast<float>(cubes) / static_cast<float>(kHexes);
    f[hmpf::cards_held] = static_cast<float>(held) / 4.0f;
    f[hmpf::remaining_cube_cap] = static_cast<float>(rem_cap) / 16.0f;
    f[hmpf::held_pulse] = static_cast<float>(n_pulse) / 4.0f;
    f[hmpf::held_chiral] = static_cast<float>(n_chiral) / 4.0f;
    f[hmpf::card_points_open] = static_cast<float>(open) / 40.0f;
    f[hmpf::ready_points] = static_cast<float>(ready[pi].points) / 20.0f;
    f[hmpf::ready_marginal_sum] = static_cast<float>(ready_marg_sum[pi]) / 20.0f;
    f[hmpf::ready_cubes] = static_cast<float>(ready[pi].cubes) / 8.0f;
    f[hmpf::one_step_points] = static_cast<float>(one_step_pts[pi]) / 20.0f;
    f[hmpf::within_one_step_points] = static_cast<float>(within_1step_pts[pi]) / 25.0f;
    const int pot = total + ready[pi].points;
    const int pot1 = total + within_1step_pts[pi];
    f[hmpf::potential_total] = static_cast<float>(pot) / 100.0f;
    f[hmpf::potential_margin] = static_cast<float>(pot - best_other_pot) / 50.0f;
    f[hmpf::potential_1step_total] = static_cast<float>(pot1) / 100.0f;
    f[hmpf::potential_1step_margin] = static_cast<float>(pot1 - best_other_pot1) / 50.0f;
    for (int c = 0; c < kColors; ++c) {
      f[hmpf::color_need + c] = std::min(color_need[static_cast<std::size_t>(c)], 2.0f);
      f[hmpf::best_color_delta + c] = best_color_delta[pi][static_cast<std::size_t>(c)] / 10.0f;
    }
  }

  // ---- 3. Central-board Slot tokens (x5) ----
  for (int sl = 0; sl < kSlots; ++sl) {
    float* f = at(token(Encoder::kSlotToken, 0, 1 + Encoder::kAnchorSlot + sl));
    int total = 0, adv = 0, comp = 0, opp_adv = 0, opp_comp = 0;
    float best = 0.0f, opp_best = 0.0f;
    bool any_best = false, any_opp = false;
    for (int c = 0; c < kColors; ++c) {
      const int n = s.central_board_counts[static_cast<std::size_t>(sl)][static_cast<std::size_t>(c)];
      f[hmsf::tokens + c] = static_cast<float>(n) / 3.0f;
      total += n;
      if (n == 0) continue;
      if (advances[static_cast<std::size_t>(c)]) adv += n;
      if (completes[static_cast<std::size_t>(c)]) comp += n;
      if (opp_advances[static_cast<std::size_t>(c)]) opp_adv += n;
      if (opp_completes[static_cast<std::size_t>(c)]) opp_comp += n;
      if (has_color_delta[static_cast<std::size_t>(me)][static_cast<std::size_t>(c)]) {
        const float d = best_color_delta[static_cast<std::size_t>(me)][static_cast<std::size_t>(c)];
        if (!any_best || d > best) best = d;
        any_best = true;
      }
      for (int o = 0; o < NPlayers; ++o) {
        if (o == me) continue;
        const auto oi = static_cast<std::size_t>(o);
        if (has_color_delta[oi][static_cast<std::size_t>(c)]) {
          const float d = best_color_delta[oi][static_cast<std::size_t>(c)];
          if (!any_opp || d > opp_best) opp_best = d;
          any_opp = true;
        }
      }
    }
    f[hmsf::total] = static_cast<float>(total) / 3.0f;
    f[hmsf::best_landscape] = best / 10.0f;
    f[hmsf::advancing] = static_cast<float>(adv) / 3.0f;
    f[hmsf::completing] = static_cast<float>(comp) / 3.0f;
    f[hmsf::opp_best_landscape] = opp_best / 10.0f;
    f[hmsf::opp_advancing] = static_cast<float>(opp_adv) / 3.0f;
    f[hmsf::opp_completing] = static_cast<float>(opp_comp) / 3.0f;
  }

  // ---- 4. Card tokens (market sorted by cid + players' held hands sorted by cid) ----
  auto write_card = [&](float* f, int cid) {
    const auto& card = kCards[cid - 1];
    f[hmkf::pattern_size] = static_cast<float>(card.pattern_size) / 4.0f;
    f[hmkf::is_pulse] = card.is_pulse ? 1.0f : 0.0f;
    f[hmkf::is_chiral] = card.is_chiral ? 1.0f : 0.0f;
    std::array<int, 4> order{-1, -1, -1, -1};
    int ord_n = 0;
    order[static_cast<std::size_t>(ord_n++)] = card.anchor_index;
    for (int i = 0; i < card.pattern_size; ++i) {
      const int tower = target_tower(card.pieces[i]);
      for (int lv = 0; lv < 3 && kTowerStack[tower][lv] > 0; ++lv) {
        f[hmkf::need + kTowerStack[tower][lv] - 1] += 0.25f;
      }
      if (i == card.anchor_index) {
        f[hmkf::habitat + kTowerTopColor[tower] - 1] = 1.0f;
      } else if (ord_n < 4) {
        order[static_cast<std::size_t>(ord_n++)] = i;
      }
    }
    for (int j = 0; j < ord_n; ++j) {
      const auto& pc = card.pieces[order[static_cast<std::size_t>(j)]];
      const int tower = target_tower(pc);
      const int top = kTowerTopColor[tower];
      float* pd = f + hmkf::piece_desc + j * 8;
      if (top >= 1 && top <= kColors) pd[top - 1] = 1.0f;
      pd[6] = static_cast<float>(HarmoniesMixState<NPlayers>::tower_height(tower)) / 3.0f;
      pd[7] = pc.is_anchor ? 1.0f : 0.0f;
    }
    f[hmkf::cubes_total] = static_cast<float>(card.num_cubes) / 5.0f;
    f[hmkf::full_points] = static_cast<float>(card.scores[card.num_cubes - 1]) / 20.0f;
  };
  auto write_progress = [&](float* f, int cid, int placed, int remaining) {
    const auto& card = kCards[cid - 1];
    const int pts_now = placed > 0 ? card.scores[placed - 1] : 0;
    f[hmkf::cubes_left] = static_cast<float>(remaining) / 5.0f;
    f[hmkf::points_now] = static_cast<float>(pts_now) / 20.0f;
    f[hmkf::remaining_points] = static_cast<float>(card.scores[card.num_cubes - 1] - pts_now) / 20.0f;
    if (placed < card.num_cubes) {
      f[hmkf::next_points] = static_cast<float>(card.scores[placed] - pts_now) / 10.0f;
    }
  };
  auto write_fit = [&](float* f, const MixCardFit<Side>& fit) {
    f[hmkf::missing] = clip_missing(fit.missing);
    f[hmkf::no_fit] = fit.missing >= kInf ? 1.0f : 0.0f;
    f[hmkf::ready] = static_cast<float>(fit.ready) / static_cast<float>(kHexes);
    f[hmkf::one_step_anchors] = static_cast<float>(std::min(fit.one_step_anchors, 6)) / 6.0f;
  };

  std::array<int, kSlots> mkt_cids{};
  int mkt_n = 0;
  for (int sl = 0; sl < kSlots; ++sl) {
    const int cid = s.animal_market[static_cast<std::size_t>(sl)];
    if (cid > 0) mkt_cids[static_cast<std::size_t>(mkt_n++)] = cid;
  }
  std::sort(mkt_cids.begin(), mkt_cids.begin() + mkt_n);
  std::array<const MixCardFit<Side>*, kSlots> mkt_fit{};
  for (int m = 0; m < mkt_n; ++m) {
    const int cid = mkt_cids[static_cast<std::size_t>(m)];
    mkt_fit[static_cast<std::size_t>(m)] = &Cache::get_fit(my_cache, cid);
    const std::size_t base = token(Encoder::kCardToken, cid, 1 + Encoder::kAnchorCard + cid - 1);
    rel(base)[0] = static_cast<float>(Encoder::kRelMarketBase + m);
    float* f = at(base);
    f[hmkf::market] = 1.0f;
    f[hmkf::mkt_rank + m] = 1.0f;
    write_card(f, cid);
    write_progress(f, cid, 0, kCards[cid - 1].num_cubes);
    write_fit(f, *mkt_fit[static_cast<std::size_t>(m)]);
    int opp_best_missing = kInf, opp_max_ready = 0, opp_max_s1 = 0;
    for (int o = 0; o < NPlayers; ++o) {
      if (o == me) continue;
      const auto& ofit = Cache::get_fit(cached[static_cast<std::size_t>(o)], cid);
      opp_best_missing = std::min(opp_best_missing, ofit.missing);
      opp_max_ready = std::max(opp_max_ready, ofit.ready);
      opp_max_s1 = std::max(opp_max_s1, ofit.one_step_anchors);
    }
    f[hmkf::opp_missing] = clip_missing(opp_best_missing);
    f[hmkf::opp_ready] = static_cast<float>(opp_max_ready) / static_cast<float>(kHexes);
    f[hmkf::opp_one_step_anchors] = static_cast<float>(std::min(opp_max_s1, 6)) / 6.0f;
  }

  for (int k = 0; k < NPlayers; ++k) {
    const int p = (me + k) % NPlayers;
    const auto pi = static_cast<std::size_t>(p);
    const int sn = p_slots_n[pi];
    for (int r = 0; r < sn; ++r) {
      const int slot = p_slots[pi][static_cast<std::size_t>(r)];
      const int cid = s.held_cards[pi][static_cast<std::size_t>(slot)];
      const std::size_t base = token(Encoder::kCardToken, cid, 0);
      const int rkey = (k == 0) ? (Encoder::kRelMyHandBase + r)
                                : (Encoder::kRelOppHandBase + (k - 1) * kHandSize + r);
      rel(base)[0] = static_cast<float>(rkey);
      float* f = at(base);
      f[k == 0 ? hmkf::my_hand : hmkf::opp_hand] = 1.0f;
      f[hmkf::holder_seat + k] = 1.0f;
      f[hmkf::rank + r] = 1.0f;
      write_card(f, cid);
      const int remaining = s.cube_remaining[pi][static_cast<std::size_t>(slot)];
      const int placed = s.cube_initial[pi][static_cast<std::size_t>(slot)] - remaining;
      write_progress(f, cid, placed, remaining);
      f[hmkf::placeable] = static_cast<float>(ready[pi].per_slot[static_cast<std::size_t>(slot)]) / 5.0f;
      if (k == 0) {
        write_fit(f, *my_fit[static_cast<std::size_t>(r)]);
        int opp_best_missing = kInf, opp_max_ready = 0, opp_max_s1 = 0;
        for (int o = 0; o < NPlayers; ++o) {
          if (o == me) continue;
          const auto& ofit = Cache::get_fit(cached[static_cast<std::size_t>(o)], cid);
          opp_best_missing = std::min(opp_best_missing, ofit.missing);
          opp_max_ready = std::max(opp_max_ready, ofit.ready);
          opp_max_s1 = std::max(opp_max_s1, ofit.one_step_anchors);
        }
        f[hmkf::opp_missing] = clip_missing(opp_best_missing);
        f[hmkf::opp_ready] = static_cast<float>(opp_max_ready) / static_cast<float>(kHexes);
        f[hmkf::opp_one_step_anchors] = static_cast<float>(std::min(opp_max_s1, 6)) / 6.0f;
      } else {
        const auto& ofit = Cache::get_fit(cached[pi], cid);
        write_fit(f, ofit);
        f[hmkf::opp_missing] = clip_missing(ofit.missing);
        f[hmkf::opp_ready] = static_cast<float>(ofit.ready) / static_cast<float>(kHexes);
        f[hmkf::opp_one_step_anchors] = static_cast<float>(std::min(ofit.one_step_anchors, 6)) / 6.0f;
      }
    }
  }

  auto write_landscape_and_nb = [&](float* f, const MixBoardFacts<Side>& b,
                                    const std::array<std::int8_t, kHexes>& tt,
                                    const std::array<std::int8_t, kHexes>& ha,
                                    int h, int off_tower, int off_nb_dir) {
    const auto hi = static_cast<std::size_t>(h);
    const int t = tt[hi];
    f[off_tower + t] = 1.0f;
    f[off_tower + 13] = static_cast<float>(HarmoniesMixState<NPlayers>::tower_height(t)) / 3.0f;
    f[off_tower + 14 + kTowerTopColor[t]] = 1.0f;  // top_color[0..6]
    f[off_tower + 21] = ha[hi] ? 1.0f : 0.0f;      // animal
    f[off_tower + 22] = static_cast<float>(6 - b.edge[hi]) / 6.0f;  // degree
    f[off_tower + 23] = static_cast<float>(b.points[hi]) / 7.0f;
    f[off_tower + 24] = static_cast<float>(std::min(b.field_group[hi], 5)) / 5.0f;
    if constexpr (Geo::kIslands) {
      f[off_tower + 25] = b.island[hi] >= 0
          ? static_cast<float>(b.island_size[static_cast<std::size_t>(b.island[hi])]) / static_cast<float>(kHexes)
          : 0.0f;
      f[off_tower + 26] = static_cast<float>(b.island_split[hi]) / 3.0f;
    } else {
      f[off_tower + 25] = static_cast<float>(b.river_reach[hi]) / 8.0f;
      f[off_tower + 26] = static_cast<float>(b.river_join[hi]) / 3.0f;
    }
    f[off_tower + 27] = static_cast<float>(b.nb_colours[hi]) / 6.0f;
    f[off_tower + 28] = static_cast<float>(b.nb_empty[hi]) / 6.0f;
    for (int d = 0; d < 6; ++d) {
      const int nb = Geo::neighbor(h, d);
      if (nb < 0) continue;
      const int nt = tt[static_cast<std::size_t>(nb)];
      f[off_nb_dir + 2 * d + 0] = static_cast<float>(1 + kTowerTopColor[nt]) / 7.0f;
      f[off_nb_dir + 2 * d + 1] = static_cast<float>(HarmoniesMixState<NPlayers>::tower_height(nt)) / 3.0f;
    }
  };
  static_assert(hmcf::nb_empty == hmcf::tower + 28 && hmof::nb_empty == hmof::tower + 28);

  // ---- 5. My Cell tokens (board group 1) ----
  const auto& mf = my_cache->facts;
  for (int h = 0; h < kHexes; ++h) {
    const auto hi = static_cast<std::size_t>(h);
    const std::size_t base = token(Encoder::kCellToken, 0, 1 + Encoder::kAnchorCell + h);
    position(base, h, 1);
    float* rl = rel(base);
    rl[0] = static_cast<float>(Encoder::kRelCellBase + h);
    int n_links = 0;
    auto push_link = [&](int key) {
      if (n_links < Encoder::kRelLinkCount) rl[1 + (n_links++)] = static_cast<float>(key);
    };
    float* f = at(base);
    write_landscape_and_nb(f, mf, my_tt, my_ha, h, hmcf::tower, hmcf::nb_dir);
    for (int c = 0; c < kColors; ++c) {
      if (my_ha[hi] || kTowerTransition[my_tt[hi]][c] < 0) continue;
      f[hmcf::can_place + c] = 1.0f;
      f[hmcf::legal + c] = (placing && s.selected_tokens[static_cast<std::size_t>(c)] > 0) ? 1.0f : 0.0f;
      f[hmcf::delta + c] = static_cast<float>(my_cache->deltas[hi * kColors + static_cast<std::size_t>(c)]) / 10.0f;
    }
    for (int ki = 0; ki < my_slots_n; ++ki) {
      const auto& fit = *my_fit[static_cast<std::size_t>(ki)];
      f[hmcf::card_part + ki] = static_cast<float>(fit.part[hi]);
      f[hmcf::card_missing + ki] = static_cast<float>(fit.missing_here[hi]);
      f[hmcf::card_ready + ki] = static_cast<float>(fit.ready_at[hi]);
      f[hmcf::card_missing_1 + ki] = static_cast<float>(fit.one_step_at[hi]);
      if (fit.ready_at[hi] || fit.one_step_at[hi] || fit.missing_here[hi]) {
        push_link(Encoder::kRelMyHandBase + ki);
      }
      if (fit.missing >= kInf) continue;
      const auto& aft = *my_after[static_cast<std::size_t>(ki)];
      for (int c = 0; c < kColors; ++c) {
        int m = aft[hi * kColors + static_cast<std::size_t>(c)];
        if (m < 0) continue;
        if (m >= kInf) m = fit.missing + 3;
        f[hmcf::card_advance + ki * kColors + c] =
            static_cast<float>(std::clamp(fit.missing - m, -3, 3)) / 3.0f;
      }
    }
    for (int m = 0; m < mkt_n; ++m) {
      const auto& fit = *mkt_fit[static_cast<std::size_t>(m)];
      f[hmcf::mkt_part + m] = static_cast<float>(fit.part[hi]);
      f[hmcf::mkt_missing + m] = static_cast<float>(fit.missing_here[hi]);
      f[hmcf::mkt_ready + m] = static_cast<float>(fit.ready_at[hi]);
      if (fit.ready_at[hi] || fit.one_step_at[hi]) push_link(Encoder::kRelMarketBase + m);
    }
  }

  // ---- 6. Opponent Cell tokens (board group 1 + k) ----
  for (int k = 1; k < NPlayers; ++k) {
    const int p = (me + k) % NPlayers;
    const auto pi = static_cast<std::size_t>(p);
    auto* pc = cached[pi];
    const auto& tt = pc->tt;
    const auto& ha = pc->ha;
    const int osn = p_slots_n[pi];
    std::array<const MixCardFit<Side>*, kHandSize> opp_fit{};
    for (int r = 0; r < osn; ++r) {
      const int cid = s.held_cards[pi][static_cast<std::size_t>(p_slots[pi][static_cast<std::size_t>(r)])];
      opp_fit[static_cast<std::size_t>(r)] = &Cache::get_fit(pc, cid);
    }
    for (int h = 0; h < kHexes; ++h) {
      const auto hi = static_cast<std::size_t>(h);
      const std::size_t base = token(Encoder::kOppCellToken, 0, 0);
      position(base, h, 1 + k);
      float* rl = rel(base);
      rl[0] = static_cast<float>(Encoder::kRelCellBase + k * kMaxHexes + h);
      int n_links = 0;
      auto push_link = [&](int key) {
        if (n_links < Encoder::kRelLinkCount) rl[1 + (n_links++)] = static_cast<float>(key);
      };
      float* f = at(base);
      f[hmof::owner_seat + k - 1] = 1.0f;
      write_landscape_and_nb(f, pc->facts, tt, ha, h, hmof::tower, hmof::nb_dir);
      for (int c = 0; c < kColors; ++c) {
        if (ha[hi] || kTowerTransition[tt[hi]][c] < 0) continue;
        f[hmof::delta + c] = static_cast<float>(pc->deltas[hi * kColors + static_cast<std::size_t>(c)]) / 10.0f;
      }
      const int opp_rel_base = Encoder::kRelOppHandBase + (k - 1) * kHandSize;
      for (int r = 0; r < osn; ++r) {
        const auto& fit = *opp_fit[static_cast<std::size_t>(r)];
        f[hmof::opp_card_part + r] = static_cast<float>(fit.part[hi]);
        f[hmof::opp_card_missing + r] = static_cast<float>(fit.missing_here[hi]);
        f[hmof::opp_card_ready + r] = static_cast<float>(fit.ready_at[hi]);
        f[hmof::opp_card_missing_1 + r] = static_cast<float>(fit.one_step_at[hi]);
        if (fit.ready_at[hi] || fit.one_step_at[hi] || fit.missing_here[hi]) {
          push_link(opp_rel_base + r);
        }
      }
      for (int m = 0; m < mkt_n; ++m) {
        const auto& mfit_opp = Cache::get_fit(pc, mkt_cids[static_cast<std::size_t>(m)]);
        if (mfit_opp.ready_at[hi] || mfit_opp.one_step_at[hi]) push_link(Encoder::kRelMarketBase + m);
      }
    }
  }

  // ---- 7. Legal Cube placement tokens (board group 1) ----
  if (placing) {
    for (int k = 0; k < my_slots_n; ++k) {
      const auto slot = static_cast<std::size_t>(my_slots[static_cast<std::size_t>(k)]);
      const int cid = s.held_cards[static_cast<std::size_t>(me)][slot];
      const int remaining = s.cube_remaining[static_cast<std::size_t>(me)][slot];
      if (remaining <= 0) continue;
      const auto& card = kCards[cid - 1];
      const int placed = s.cube_initial[static_cast<std::size_t>(me)][slot] - remaining;
      for (int h = 0; h < kHexes; ++h) {
        if (!my_fit[static_cast<std::size_t>(k)]->ready_at[static_cast<std::size_t>(h)]) continue;
        const std::size_t base =
            token(Encoder::kCubeToken, cid, 1 + Encoder::kAnchorCube + h * kNumAllCards + (cid - 1));
        position(base, h, 1);
        float* rl = rel(base);
        rl[1] = static_cast<float>(Encoder::kRelMyHandBase + k);
        rl[2] = static_cast<float>(Encoder::kRelCellBase + h);
        float* f = at(base);
        f[hmqf::rank + k] = 1.0f;
        f[hmqf::points] =
            static_cast<float>(card.scores[placed] - (placed > 0 ? card.scores[placed - 1] : 0)) / 10.0f;
        f[hmqf::completes] = (remaining == 1) ? 1.0f : 0.0f;
        f[hmqf::cubes_left] = static_cast<float>(remaining - 1) / 5.0f;
        f[hmqf::is_pulse] = card.is_pulse ? 1.0f : 0.0f;
        f[hmqf::is_chiral] = card.is_chiral ? 1.0f : 0.0f;
        auto ha_after = my_ha;
        ha_after[static_cast<std::size_t>(h)] = 1;
        int blocked = 0;
        for (int j = 0; j < my_slots_n; ++j) {
          if (j == k) continue;
          const auto& fit_j = *my_fit[static_cast<std::size_t>(j)];
          if (fit_card<Side>(my_tt, ha_after, fit_j.card).missing > fit_j.missing) ++blocked;
        }
        f[hmqf::blocks] = static_cast<float>(blocked) / 4.0f;
      }
    }
  }
}

}  // namespace

template <int NPlayers>
HarmoniesMixTokenEncoder<NPlayers>::HarmoniesMixTokenEncoder() {
  static_assert(hmgf::kCount <= kFeatures && hmpf::kCount <= kFeatures &&
                hmsf::kCount <= kFeatures && hmkf::kCount <= kFeatures &&
                hmcf::kCount <= kFeatures && hmof::kCount <= kFeatures &&
                hmqf::kCount <= kFeatures);
  layout_.variable_tokens = true;
  layout_.token_positions = true;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kTokenTypeCount;
  layout_.num_entity_ids = kNumEntities;
  layout_.num_pointer_heads = kNumHeads;
  layout_.action_token.assign(static_cast<std::size_t>(kMixActionSpace), -1);
  layout_.action_head.assign(static_cast<std::size_t>(kMixActionSpace), -1);
  layout_.num_anchor_ids = kNumAnchors;
  layout_.anchor_action.assign(static_cast<std::size_t>(kNumAnchors * kNumHeads), -1);
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.graph_sparse_mask = false;

  auto bind = [&](int anchor_idx, int head, int action) {
    layout_.anchor_action[static_cast<std::size_t>(anchor_idx * kNumHeads + head)] = action;
  };
  for (int h = 0; h < kMaxHexes; ++h) {
    for (int c = 0; c < kColors; ++c) bind(kAnchorCell + h, c, encode_mix_place_token(h, c + 1));
    for (int cid = 1; cid <= kNumAllCards; ++cid) {
      bind(kAnchorCube + h * kNumAllCards + (cid - 1), 0, encode_mix_place_cube(h, cid));
    }
  }
  for (int sl = 0; sl < kSlots; ++sl) bind(kAnchorSlot + sl, 0, kMixActSelectSlotBase + sl);
  for (int cid = 1; cid <= kNumAllCards; ++cid) bind(kAnchorCard + (cid - 1), 0, encode_mix_take_card(cid));
  // kMixActEndTurn (987) remains action_token = -1, action_head = -1 (scored by global CLS head).
}

template <int NPlayers>
std::string HarmoniesMixTokenEncoder<NPlayers>::layout_json() {
  std::string out = "{\"token_dim\":" + std::to_string(kTokenDim) +
                    ",\"header\":" + std::to_string(kHeader) +
                    ",\"header_fields\":[\"valid\",\"entity\",\"anchor\",\"type\",\"has_position\",\"q\",\"r\"]"
                    ",\"num_heads\":" + std::to_string(kNumHeads) +
                    ",\"relation_key_column\":" + std::to_string(kRelKeyCol) +
                    ",\"relation_link_column\":" + std::to_string(kRelLinkCol) +
                    ",\"relation_link_count\":" + std::to_string(kRelLinkCount) +
                    ",\"relation_max_id\":" + std::to_string(kRelMaxId) +
                    ",\"graph_sparse_mask\":false,\"types\":[";
  append_mix_type(out, "global", kMixGlobalDesc);
  out += ',';
  append_mix_type(out, "player", kMixPlayerDesc);
  out += ',';
  append_mix_type(out, "slot", kMixSlotDesc);
  out += ',';
  append_mix_type(out, "card", kMixCardDesc);
  out += ',';
  append_mix_type(out, "cell", kMixCellDesc);
  out += ',';
  append_mix_type(out, "opp_cell", kMixOppCellDesc);
  out += ',';
  append_mix_type(out, "cube", kMixCubeDesc);
  out += "],\"entities\":[";
  append_mix_range(out, "card", 1, kNumAllCards, true);
  out += "],\"anchors\":[";
  append_mix_range(out, "cell", 1 + kAnchorCell, kMaxHexes);
  append_mix_range(out, "slot", 1 + kAnchorSlot, kSlots);
  append_mix_range(out, "market_card", 1 + kAnchorCard, kNumAllCards);
  append_mix_range(out, "cube", 1 + kAnchorCube, kMaxHexes * kNumAllCards, true);
  out += "]}";
  return out;
}

template <int NPlayers>
void HarmoniesMixTokenEncoder<NPlayers>::encode_features(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* /*tracker*/, std::vector<float>* out) const {
  const auto& s = checked_cast<HarmoniesMixState<NPlayers>>(masked_state);
  if (perspective_player < 0 || perspective_player >= NPlayers) {
    throw std::invalid_argument("HarmoniesMixTokenEncoder: perspective out of range");
  }
  if (out == nullptr) {
    throw std::invalid_argument("HarmoniesMixTokenEncoder: output is null");
  }
  if (s.board_side == kSideB) {
    encode_for_side<NPlayers, kSideB>(s, perspective_player, out);
  } else if (s.board_side == kSideA) {
    encode_for_side<NPlayers, kSideA>(s, perspective_player, out);
  } else {
    throw std::invalid_argument("HarmoniesMixTokenEncoder: invalid board_side");
  }
}

template <int NPlayers>
void HarmoniesMixTokenEncoder<NPlayers>::apply_sample_symmetry(
    int g, float* features, std::size_t feature_len,
    float* const* action_rows, int num_action_rows) const {
  if (g < 0 || g >= 4) {
    throw std::invalid_argument("HarmoniesMixTokenEncoder: symmetry index out of range");
  }
  constexpr std::size_t kDim = static_cast<std::size_t>(kTokenDim);
  if (features == nullptr || feature_len == 0 || (feature_len % kDim) != 0) {
    throw std::invalid_argument("HarmoniesMixTokenEncoder: invalid feature buffer");
  }
  for (int r = 0; r < num_action_rows; ++r) {
    if (action_rows == nullptr || action_rows[r] == nullptr) {
      throw std::invalid_argument("HarmoniesMixTokenEncoder: null action row");
    }
  }
  if (g == 0) return;

  const int n_tokens = static_cast<int>(feature_len / kDim);
  auto tok_ptr = [&](int idx) -> float* { return features + static_cast<std::size_t>(idx) * kDim; };

  int global_idx = -1;
  for (int i = 0; i < n_tokens; ++i) {
    float* t = tok_ptr(i);
    if (t[0] == 0.0f) continue;
    if (static_cast<int>(std::lround(t[3])) == kGlobalToken) {
      if (global_idx >= 0) {
        throw std::invalid_argument("HarmoniesMixTokenEncoder: multiple Global tokens");
      }
      global_idx = i;
    }
  }
  if (global_idx < 0) {
    throw std::invalid_argument("HarmoniesMixTokenEncoder: missing Global token");
  }

  const bool is_b = tok_ptr(global_idx)[kHeader + hmgf::board_side_is_b] > 0.5f;
  const int num_hexes = is_b ? BoardData<kSideB>::kHexes : BoardData<kSideA>::kHexes;
  const auto gu = static_cast<std::size_t>(g);
  auto sym_hex = [&](int h) -> int {
    return is_b ? static_cast<int>(BoardData<kSideB>::kSymHex[gu][static_cast<std::size_t>(h)])
                : static_cast<int>(BoardData<kSideA>::kSymHex[gu][static_cast<std::size_t>(h)]);
  };
  auto sym_dir = [&](int d) -> int {
    return is_b ? static_cast<int>(BoardData<kSideB>::kSymDir[gu][static_cast<std::size_t>(d)])
                : static_cast<int>(BoardData<kSideA>::kSymDir[gu][static_cast<std::size_t>(d)]);
  };
  const auto ax = is_b ? BoardData<kSideB>::kSymAxial[gu] : BoardData<kSideA>::kSymAxial[gu];

  for (int i = 0; i < n_tokens; ++i) {
    float* t = tok_ptr(i);
    if (t[0] == 0.0f) continue;
    const int type = static_cast<int>(std::lround(t[3]));

    if (t[4] > 0.0f) {
      const int q = static_cast<int>(std::lround(t[5]));
      const int r = static_cast<int>(std::lround(t[6]));
      t[5] = static_cast<float>(ax[0] * q + ax[1] * r + ax[4]);
      t[6] = static_cast<float>(ax[2] * q + ax[3] * r + ax[5]);
    }

    const int anc = static_cast<int>(std::lround(t[2]));
    if (anc >= 1 + kAnchorCell && anc < 1 + kAnchorCell + num_hexes) {
      const int h = anc - (1 + kAnchorCell);
      t[2] = static_cast<float>(1 + kAnchorCell + sym_hex(h));
    } else if (anc >= 1 + kAnchorCube && anc < 1 + kAnchorCube + kMaxHexes * kNumAllCards) {
      const int rel_anc = anc - (1 + kAnchorCube);
      const int h = rel_anc / kNumAllCards;
      const int kc = rel_anc % kNumAllCards;
      if (h < num_hexes) {
        t[2] = static_cast<float>(1 + kAnchorCube + sym_hex(h) * kNumAllCards + kc);
      }
    }

    if (type == kCellToken || type == kOppCellToken) {
      const int nb_off = (type == kCellToken) ? static_cast<int>(hmcf::nb_dir)
                                              : static_cast<int>(hmof::nb_dir);
      float* nb = t + kHeader + nb_off;
      std::array<float, 12> old_nb{};
      std::copy_n(nb, 12, old_nb.begin());
      for (int d = 0; d < 6; ++d) {
        const int gd = sym_dir(d);
        nb[2 * gd + 0] = old_nb[2 * d + 0];
        nb[2 * gd + 1] = old_nb[2 * d + 1];
      }
    }

    for (int col = kRelKeyCol; col <= kRelKeyCol + kRelLinkCount; ++col) {
      const int rid = static_cast<int>(std::lround(t[col]));
      if (rid >= kRelCellBase) {
        const int rel_c = rid - kRelCellBase;
        const int seat_k = rel_c / kMaxHexes;
        const int h = rel_c % kMaxHexes;
        if (h < num_hexes) {
          t[col] = static_cast<float>(kRelCellBase + seat_k * kMaxHexes + sym_hex(h));
        }
      }
    }
  }

  // Restore canonical hex ordering within Cell, OppCell, and Cube token spans.
  int i = 0;
  while (i < n_tokens) {
    if (tok_ptr(i)[0] == 0.0f) {
      ++i;
      continue;
    }
    const int type = static_cast<int>(std::lround(tok_ptr(i)[3]));
    int j = i + 1;
    while (j < n_tokens && tok_ptr(j)[0] != 0.0f &&
           static_cast<int>(std::lround(tok_ptr(j)[3])) == type) {
      ++j;
    }
    if ((type == kCellToken || type == kOppCellToken || type == kCubeToken) && (j - i) > 1) {
      const int span = j - i;
      std::vector<std::array<float, kTokenDim>> buf(static_cast<std::size_t>(span));
      for (int m = 0; m < span; ++m) {
        std::copy_n(tok_ptr(i + m), kTokenDim, buf[static_cast<std::size_t>(m)].begin());
      }
      if (type == kCubeToken) {
        std::sort(buf.begin(), buf.end(), [](const auto& a, const auto& b) {
          const int ra = static_cast<int>(std::lround(a[kRelLinkCol]));
          const int rb = static_cast<int>(std::lround(b[kRelLinkCol]));
          if (ra != rb) return ra < rb;
          return static_cast<int>(std::lround(a[kRelLinkCol + 1])) <
                 static_cast<int>(std::lround(b[kRelLinkCol + 1]));
        });
      } else {
        std::sort(buf.begin(), buf.end(), [](const auto& a, const auto& b) {
          return static_cast<int>(std::lround(a[kRelKeyCol])) <
                 static_cast<int>(std::lround(b[kRelKeyCol]));
        });
      }
      for (int m = 0; m < span; ++m) {
        std::copy_n(buf[static_cast<std::size_t>(m)].begin(), kTokenDim, tok_ptr(i + m));
      }
    }
    i = j;
  }

  // Permute policy / legal-mask action vectors across [0..1247].
  std::array<float, kMixActionSpace> old_row{};
  for (int r = 0; r < num_action_rows; ++r) {
    float* row = action_rows[r];
    std::copy_n(row, kMixActionSpace, old_row.begin());
    for (int h = 0; h < num_hexes; ++h) {
      const int gh = sym_hex(h);
      for (int c = 1; c <= kColors; ++c) {
        row[encode_mix_place_token(gh, c)] = old_row[static_cast<std::size_t>(encode_mix_place_token(h, c))];
      }
      for (int cid = 1; cid <= kNumAllCards; ++cid) {
        row[encode_mix_place_cube(gh, cid)] = old_row[static_cast<std::size_t>(encode_mix_place_cube(h, cid))];
      }
    }
  }
}

template class HarmoniesMixTokenEncoder<2>;

void HarmoniesMixToLegacySideBV1Encoder::encode_features(
    const IGameState& masked_state, int perspective_player,
    const IBeliefTracker* tracker, std::vector<float>* out) const {
  if (const auto* legacy_direct = dynamic_cast<const HarmoniesState<2, kSideB>*>(&masked_state)) {
    inner_.encode_features(*legacy_direct, perspective_player, tracker, out);
    return;
  }
  const auto& ms = checked_cast<HarmoniesMixState<2>>(masked_state);
  if (ms.board_side != kSideB || ms.pulse_enabled) {
    throw std::invalid_argument(
        "HarmoniesMixToLegacySideBV1Encoder requires Side B with pulse_enabled == false");
  }

  HarmoniesState<2, kSideB> legacy;
  legacy.current_player_ = ms.current_player_;
  legacy.game_first_player_ = ms.game_first_player_;
  legacy.winner_ = ms.winner_;
  legacy.terminal = ms.terminal;
  legacy.end_triggered = ms.end_triggered;
  legacy.turn_started = ms.turn_started;
  legacy.took_card_this_turn = ms.took_card_this_turn;
  legacy.selected_tokens = ms.selected_tokens;
  legacy.central_board_counts = ms.central_board_counts;
  for (int sl = 0; sl < kSlots; ++sl) {
    const int cid = ms.animal_market[static_cast<std::size_t>(sl)];
    if (cid > kNumBaseCards) {
      throw std::invalid_argument("HarmoniesMixToLegacySideBV1Encoder: Pulse card in market");
    }
    legacy.animal_market[static_cast<std::size_t>(sl)] = static_cast<std::int8_t>(cid);
  }
  std::copy_n(ms.animal_deck.begin(), kAnimalCards, legacy.animal_deck.begin());
  legacy.animal_deck_count = ms.animal_deck_count;
  std::copy_n(ms.completed_cards.begin(), kAnimalCards, legacy.completed_cards.begin());
  legacy.pouch_counts = ms.pouch_counts;
  for (int p = 0; p < 2; ++p) {
    const auto pu = static_cast<std::size_t>(p);
    legacy.tower_type[pu] = ms.tower_type[pu];
    legacy.has_animal[pu] = ms.has_animal[pu];
    for (int i = 0; i < kHandSize; ++i) {
      const int cid = ms.held_cards[pu][static_cast<std::size_t>(i)];
      if (cid > kNumBaseCards) {
        throw std::invalid_argument("HarmoniesMixToLegacySideBV1Encoder: Pulse card in hand");
      }
      legacy.held_cards[pu][static_cast<std::size_t>(i)] = static_cast<std::int8_t>(cid);
    }
    legacy.cube_remaining[pu] = ms.cube_remaining[pu];
    legacy.cube_initial[pu] = ms.cube_initial[pu];
    legacy.space_remaining[pu] = ms.space_remaining[pu];
    legacy.animal_scores[pu] = ms.animal_scores[pu];
    legacy.landscape_scores[pu] = ms.landscape_scores[pu];
  }

  inner_.encode_features(legacy, perspective_player, tracker, out);
}

}  // namespace board_ai::harmonies
