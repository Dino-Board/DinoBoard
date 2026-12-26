// Cards and Build actions (ark-nova-ai arknova/actions/cards_action.py, actions/build.py).

#include <algorithm>

#include "arknova_internal.h"

namespace board_ai::arknova {
namespace {

// ---- cards: advance the break 2, then draw (deck, or display in range on side II) or snap ----

bool cards_feasible(State&, int, int) { return true; }

void cards_start(State& s, int p, int strength) {
  bool upgraded = is_upgraded(s, p, kCards);
  const int var = s.marine_worlds ? action_variant(s, p, kCards) : 0;
  const CardsRow& row = kCardsTable[upgraded][std::min(strength, 5) - 1];
  int fi = push(s, FrameKind::act_cards, p);
  Frame& f = frame(s, fi);
  f.d[fd::cards_draw] = row.draw;
  f.d[fd::cards_discard] = (var == 1) ? 0 : row.discard;
  bool may_snap = row.may_snap;
  int snap_left = 1;
  if (var == 3) {
    if (!upgraded && strength >= 3) may_snap = true;
    if (upgraded && strength >= 2) may_snap = true;
    if (upgraded && strength >= 5) snap_left = 2;
  }
  f.d[fd::cards_may_snap] = may_snap;
  f.d[fd::cards_upgraded] = upgraded;
  f.d[fd::cards_drawn] = 0;
  f.d[fd::cards_snap_left] = static_cast<std::int16_t>(snap_left);
  advance_break(s, p, 2);
  // MW Cards 4: after finishing this action, Clever (pay 2m on Side I, free on Side II).
  if (var == 4) {
    Frame af;
    af.kind = upgraded ? FrameKind::clever : FrameKind::act_cards_clever;
    af.player = static_cast<std::int8_t>(p);
    after_finishing(s, af);
  }
  // MW Cards 2: Digging 1 (Side I) / 2 (Side II) BEFORE drawing new cards.
  if (var == 2) {
    int di = push(s, FrameKind::ab_dig, p);
    frame(s, di).d[fd::left] = upgraded ? 2 : 1;
  }
}

void cards_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  std::size_t n0 = out.size();
  // Cards 3 II at strength 5 after snapping 1st card: only snap 2nd or skip!
  const bool mid_multi_snap = (f.d[fd::cards_may_snap] == 2);
  if (!mid_multi_snap) {
    if (!s.deck.empty() || !s.discard.empty()) out.push_back(opt(Head::deck));
    if (f.d[fd::cards_upgraded]) {
      for (int i : cards_in_range(s, f.player)) out.push_back(opt(Head::display, i));
    }
  }
  if ((f.d[fd::cards_may_snap] && f.d[fd::cards_drawn] == 0) || mid_multi_snap) {
    for (int i = 0; i < kDisplaySize; ++i) {
      if (s.display[i] != kNoCard) out.push_back(opt(Head::snap, i));
    }
  }
  if (mid_multi_snap || out.size() == n0) out.push_back(opt_skip());
}

void finish_cards(State& s, int fi, int p, int discard) {
  pop(s, fi);
  if (discard > 0 && s.players[p].hand_size > 0) {
    int d = push(s, FrameKind::discard_hand, p);
    frame(s, d).d[fd::discard_count] =
        static_cast<std::int16_t>(std::min<int>(discard, s.players[p].hand_size));
  }
}

void cards_apply(State& s, int fi, const Option& o, Chance& ch) {
  Frame& f = frame(s, fi);
  int p = f.player;
  if (o.head == Head::skip) {
    int discard = f.d[fd::cards_drawn] > 0 ? f.d[fd::cards_discard] : 0;
    finish_cards(s, fi, p, discard);
    return;
  }
  if (o.head == Head::snap) {
    to_hand(s, p, take_from_display(s, o.a[0]), true);
    int left = f.d[fd::cards_snap_left] - 1;
    f.d[fd::cards_snap_left] = static_cast<std::int16_t>(left);
    bool any_disp = false;
    for (int i = 0; i < kDisplaySize; ++i) any_disp |= (s.display[i] != kNoCard);
    if (left > 0 && any_disp) {
      f.d[fd::cards_may_snap] = 2;  // 2nd snap (don't refill in between)
    } else {
      pop(s, fi);
    }
    return;
  }
  if (o.head == Head::deck && !f.d[fd::cards_upgraded]) {
    for (int i = 0; i < f.d[fd::cards_draw]; ++i) {
      CardIdx c = draw_from_deck(s, ch);
      if (c != kNoCard) to_hand(s, p, c, false);
    }
    f.d[fd::cards_drawn] = f.d[fd::cards_draw];
  } else {
    if (o.head == Head::deck) {
      to_hand(s, p, draw_from_deck(s, ch), false);
    } else {
      to_hand(s, p, take_from_display(s, o.a[0]), true);
    }
    ++f.d[fd::cards_drawn];
  }
  if (f.d[fd::cards_drawn] >= f.d[fd::cards_draw]) {
    finish_cards(s, fi, p, f.d[fd::cards_discard]);
  }
}

// ---- build: side I one building (size <= strength); side II several different ones ------------

constexpr KindSize kSideI[] = {
    {BuildingKind::kKiosk, 1},     {BuildingKind::kPavilion, 1},  {BuildingKind::kEnclosure, 1},
    {BuildingKind::kEnclosure, 2}, {BuildingKind::kEnclosure, 3}, {BuildingKind::kEnclosure, 4},
    {BuildingKind::kEnclosure, 5}, {BuildingKind::kPettingZoo, 3},
};
constexpr KindSize kSideIMW[] = {
    {BuildingKind::kSmallAquarium, 2}, {BuildingKind::kLargeAquarium, 5},
};
constexpr KindSize kSideIIExtra[] = {{BuildingKind::kReptileHouse, 5}, {BuildingKind::kAviary, 5}};

bool built_contains(const Frame* f, BuildingKind kind, int size) {
  if (!f) return false;
  for (int i = 0; i < f->d[fd::build_built_n]; ++i) {
    if (f->d[fd::build_built + 2 * i] == static_cast<int>(kind) && f->d[fd::build_built + 2 * i + 1] == size) return true;
  }
  return false;
}

bool cells_cover_terrain(const Zoo& zoo, CellMask cells) {
  for (int c = 0; c < kMapCells; ++c) {
    if (((cells >> c) & 1) && zoo.cell(c).terrain != Terrain::kPlain) return true;
  }
  return false;
}

// Calls fn(kind, size, placements) for every building that can be built right now; stops early
// when fn returns false.
template <class Fn>
void build_candidates(const State& s, int p, int budget, const Frame* built, Fn&& fn) {
  const Player& pl = s.players[p];
  const bool upgraded = built ? (built->d[fd::build_upgraded] != 0) : is_upgraded(s, p, kBuild);
  const int var = s.marine_worlds ? action_variant(s, p, kBuild) : 0;
  const bool b3_repeat_enc = (var == 3 && upgraded);
  const bool b4_terrain = (var == 4 && !s.build4_terrain_used && !sr::ignores_terrain(pl));
  auto visit = [&](const KindSize& ks) {
    if (ks.size > budget) return true;
    if (!(b3_repeat_enc && ks.kind == BuildingKind::kEnclosure) && built_contains(built, ks.kind, ks.size)) return true;
    int base_cost = kBuildCostPerSpace * ks.size;
    if (base_cost > pl.money) return true;
    PlacementQuery q;
    q.kind = ks.kind;
    q.size = ks.size;
    q.build2 = upgraded;
    q.any_terrain = sr::ignores_terrain(pl);
    q.allow_one_terrain = b4_terrain;
    std::vector<CellMask> placements = pl.zoo.legal_placements(q);
    if (b4_terrain && !upgraded && base_cost + 2 > pl.money) {
      // Build 4 Side I needs +2 money to cover 1 rock/water space; filter out terrain-covering placements.
      placements.erase(std::remove_if(placements.begin(), placements.end(),
                                      [&](CellMask c) { return cells_cover_terrain(pl.zoo, c); }),
                       placements.end());
    }
    if (placements.empty()) return true;
    return fn(ks.kind, ks.size, placements);
  };
  for (const KindSize& ks : kSideI) {
    if (!visit(ks)) return;
  }
  if (s.marine_worlds) {
    for (const KindSize& ks : kSideIMW) {
      if (!visit(ks)) return;
    }
  }
  if (upgraded) {
    for (const KindSize& ks : kSideIIExtra) {
      if (!visit(ks)) return;
    }
  }
}

template <class Fn>
void extra_build_candidates(const State& s, int p, const Frame* f, Fn&& fn) {
  if (!s.marine_worlds) return;
  if (f && f->d[fd::build_extra_used]) return;
  const int var = action_variant(s, p, kBuild);
  if (var != 1 && var != 2) return;
  const Player& pl = s.players[p];
  const bool upgraded = f ? (f->d[fd::build_upgraded] != 0) : is_upgraded(s, p, kBuild);
  const int cost = upgraded ? 2 : 3;
  if (pl.money < cost) return;
  BuildingKind kind = (var == 1) ? BuildingKind::kPavilion : BuildingKind::kKiosk;
  PlacementQuery q;
  q.kind = kind;
  q.size = 1;
  q.build2 = upgraded;
  q.any_terrain = sr::ignores_terrain(pl);
  std::vector<CellMask> placements = pl.zoo.legal_placements(q);
  if (!placements.empty()) fn(kind, 1, placements);
}

bool build_feasible(State& s, int p, int strength) {
  const int var = s.marine_worlds ? action_variant(s, p, kBuild) : 0;
  const int budget = (var == 3) ? strength + 1 : strength;
  bool any = false;
  build_candidates(s, p, budget, nullptr, [&](BuildingKind, int, const std::vector<CellMask>&) {
    any = true;
    return false;
  });
  if (!any) {
    extra_build_candidates(s, p, nullptr, [&](BuildingKind, int, const std::vector<CellMask>&) {
      any = true;
      return false;
    });
  }
  return any;
}

void build_start(State& s, int p, int strength) {
  const int var = s.marine_worlds ? action_variant(s, p, kBuild) : 0;
  s.build4_terrain_used = false;
  int fi = push(s, FrameKind::act_build, p);
  Frame& f = frame(s, fi);
  f.d[fd::build_budget] = static_cast<std::int16_t>(var == 3 ? strength + 1 : strength);
  f.d[fd::build_upgraded] = is_upgraded(s, p, kBuild);
  f.d[fd::build_normal_done] = 0;
  f.d[fd::build_engineer_used] = 0;
  f.d[fd::build_built_n] = 0;
  f.d[fd::build_extra_used] = 0;
}

bool normal_open(const State& s, int p, const Frame& f) {
  if (f.d[fd::build_normal_done] || f.d[fd::build_budget] <= 0) return false;
  bool any = false;
  build_candidates(s, p, f.d[fd::build_budget], &f, [&](BuildingKind, int, const std::vector<CellMask>&) {
    any = true;
    return false;
  });
  return any;
}

template <class Fn>
void engineer_candidates(const State& s, int p, const Frame& f, Fn&& fn) {
  const Player& pl = s.players[p];
  if (f.d[fd::build_engineer_used] || !sr::has_engineer(pl)) return;
  for (int i = 0; i < f.d[fd::build_built_n]; ++i) {
    auto kind = static_cast<BuildingKind>(f.d[fd::build_built + 2 * i]);
    int size = f.d[fd::build_built + 2 * i + 1];
    bool seen = false;
    for (int j = 0; j < i; ++j) {
      if (f.d[fd::build_built + 2 * j] == static_cast<int>(kind) &&
          f.d[fd::build_built + 2 * j + 1] == size) {
        seen = true;
        break;
      }
    }
    if (seen || !sr::engineer_kind(kind) || kBuildCostPerSpace * size > pl.money) continue;
    PlacementQuery q;
    q.kind = kind;
    q.size = size;
    q.build2 = f.d[fd::build_upgraded];
    q.any_terrain = sr::ignores_terrain(pl);
    std::vector<CellMask> placements = pl.zoo.legal_placements(q);
    if (!placements.empty() && !fn(kind, size, placements)) return;
  }
}

void build_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  int p = f.player;
  std::size_t n0 = out.size();
  auto add = [&](Head h) {
    return [&out, h](BuildingKind kind, int size, const std::vector<CellMask>& placements) {
      for (CellMask c : placements) {
        Option o = opt(h, static_cast<int>(kind), size);
        o.cells = c;
        out.push_back(o);
      }
      return true;
    };
  };
  if (!f.d[fd::build_normal_done]) build_candidates(s, p, f.d[fd::build_budget], &f, add(Head::build));
  extra_build_candidates(s, p, &f, add(Head::build_extra));
  engineer_candidates(s, p, f, add(Head::engineer));
  if (f.d[fd::build_built_n] || f.d[fd::build_extra_used]) {
    out.push_back(opt(Head::done));
  } else if (out.size() == n0) {
    out.push_back(opt_skip());
  }
}

void build_apply(State& s, int fi, const Option& o, Chance& ch) {
  if (o.head != Head::build && o.head != Head::engineer && o.head != Head::build_extra) {
    pop(s, fi);
    return;
  }
  Frame& f = frame(s, fi);
  int p = f.player;
  std::uint16_t uid = f.uid;
  auto kind = static_cast<BuildingKind>(o.a[0]);
  int size = o.a[1];
  const int var = s.marine_worlds ? action_variant(s, p, kBuild) : 0;
  if (o.head == Head::build_extra) {
    int cost = f.d[fd::build_upgraded] ? 2 : 3;
    s.players[p].money -= cost;
    f.d[fd::build_extra_used] = 1;
  } else {
    s.players[p].money -= kBuildCostPerSpace * size;
    if (o.head == Head::engineer) {
      f.d[fd::build_engineer_used] = 1;
    } else {
      // MW Build 4: covering 1 rock/water space costs 2m on Side I, gains 2m on Side II.
      if (var == 4 && !s.build4_terrain_used && !sr::ignores_terrain(s.players[p]) &&
          cells_cover_terrain(s.players[p].zoo, o.cells)) {
        s.build4_terrain_used = true;
        if (f.d[fd::build_upgraded]) {
          gain(s, p, EffectKind::kEffMoney, 2);
        } else {
          s.players[p].money -= 2;
        }
      }
      f.d[fd::build_budget] -= size;
      int n = f.d[fd::build_built_n];
      if (n >= fd::kMaxBuilt) engine_error("act_build: too many buildings");
      f.d[fd::build_built + 2 * n] = static_cast<std::int16_t>(kind);
      f.d[fd::build_built + 2 * n + 1] = static_cast<std::int16_t>(size);
      f.d[fd::build_built_n] = static_cast<std::int16_t>(n + 1);
      if (!f.d[fd::build_upgraded] || f.d[fd::build_budget] <= 0) f.d[fd::build_normal_done] = 1;
    }
  }
  bool extra_possible = s.marine_worlds && (var == 1 || var == 2) && !f.d[fd::build_extra_used];
  bool engineer_possible = sr::has_engineer(s.players[p]) && !f.d[fd::build_engineer_used];
  bool finished = f.d[fd::build_normal_done] && !engineer_possible && !extra_possible;
  if (finished) pop(s, fi);
  place_building(s, p, kind, size, o.cells, ch);
  if (finished) return;
  int cur = find_frame(s, uid);
  if (cur < 0) engine_error("act_build: frame vanished");
  // When place_building pushed sub-frames (e.g. a conservation tile or Archaeologist that may pay
  // money), wait until they finish and settle() re-checks build_action_open at the top of the stack.
  if ((g_upstream_rules || cur == s.stack_n - 1) && !build_action_open(s, cur)) pop(s, cur);
}

}  // namespace

bool build_action_open(const State& s, int fi) {
  const Frame& f = frame(s, fi);
  const int p = f.player;
  if (normal_open(s, p, f)) return true;
  bool extra_any = false;
  extra_build_candidates(s, p, &f, [&](BuildingKind, int, const std::vector<CellMask>&) {
    extra_any = true;
    return false;
  });
  if (extra_any) return true;
  bool engineer_any = false;
  engineer_candidates(s, p, f, [&](BuildingKind, int, const std::vector<CellMask>&) {
    engineer_any = true;
    return false;
  });
  return engineer_any;
}

std::vector<KindSize> placeable_buildings(const State& s, int p) {
  const Player& pl = s.players[p];
  const bool upgraded = is_upgraded(s, p, kBuild);
  const bool allow_one_terrain = action_variant(s, p, kBuild) == 4 && !s.build4_terrain_used;
  std::vector<KindSize> out;
  auto visit = [&](const KindSize& ks) {
    PlacementQuery q;
    q.kind = ks.kind;
    q.size = ks.size;
    q.build2 = upgraded;
    q.any_terrain = sr::ignores_terrain(pl);
    q.allow_one_terrain = allow_one_terrain;
    if (!pl.zoo.legal_placements(q).empty()) out.push_back(ks);
  };
  for (const KindSize& ks : kSideI) visit(ks);
  if (s.marine_worlds) {
    for (const KindSize& ks : kSideIMW) visit(ks);
  }
  if (upgraded) {
    for (const KindSize& ks : kSideIIExtra) visit(ks);
  }
  return out;
}

void register_cards_action() {
  register_action(kCards, cards_feasible, cards_start);
  register_choice(FrameKind::act_cards, cards_options, cards_apply);
}

void register_build_action() {
  register_action(kBuild, build_feasible, build_start);
  register_choice(FrameKind::act_build, build_options, build_apply);
}

}  // namespace board_ai::arknova
