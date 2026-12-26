// Sponsors action, sponsor buildings, paid sponsors (actions/sponsors.py) and moving animals into
// a new reptile house or aviary (actions/relocate.py).

#include <algorithm>

#include "arknova_internal.h"

namespace board_ai::arknova {

void add_zoo_card(Player& pl, CardIdx c) {
  if (pl.n_zoo_cards >= kMaxZooCards) engine_error("too many zoo cards");
  pl.zoo_cards[pl.n_zoo_cards++] = c;
}

std::vector<CellMask> building_spots(const State& s, int p, CardIdx c, bool* has_building) {
  const BuildingSpec& spec = card(c).building;
  *has_building = spec.present;
  if (!spec.present) return {};
  const Player& pl = s.players[p];
  Shape shape = card_shape(c);
  PlacementQuery q;
  q.kind = BuildingKind::kUnique;
  q.size = spec.size;
  q.build2 = pl.is_upgraded(kBuild);
  q.shape = &shape;
  q.need_rock = spec.rock;
  q.need_water = (s.marine_worlds && card(c).id == 250) ? 2 : spec.water;
  q.min_border = spec.min_border;
  q.adjacent = spec.needs_adjacency;
  q.water_only = (card(c).id == 279);
  q.any_terrain = pl.in_zoo(card_by_id(219));
  return pl.zoo.legal_placements(q);
}

bool can_play_sponsor(const State& s, int p, CardIdx c) {
  if (!is_sponsor(c) || unmet_requirements(s, p, c) != 0) return false;
  bool has_building = false;
  std::vector<CellMask> spots = building_spots(s, p, c, &has_building);
  return !has_building || !spots.empty();
}

void play_sponsor(State& s, int p, CardIdx c, Chance& ch) {
  Player& pl = s.players[p];
  const CardDef& d = card(c);
  IconCounts before = icons(pl);
  add_zoo_card(pl, c);
  IconCounts added{};
  const auto& ci = card_icons(c);
  for (int k = 0; k < kNumIcons; ++k) added[k] = ci[k];
  if (s.marine_worlds && d.id == 250) { ++added[kIcon_sea_animal]; ++added[kIcon_water]; }
  icons_played(s, p, added, before, ch);
  if (!g_upstream_rules) {
    // Push conservation first so conservation_tile resolves last; apply reputation before
    // immediate_effect (so Zoo School 254 sees updated reputation range) and rotate any
    // reputation milestone frame (upgrade / rep_bonus_tile) back on top of immediate_effect,
    // matching BGA's synchronous +reputation child state and play_animal.
    gain(s, p, EffectKind::kEffAppeal, d.appeal);
    gain(s, p, EffectKind::kEffConservation, d.conservation);
    const int rep_from = s.stack_n;
    gain(s, p, EffectKind::kEffReputation, d.reputation);
    const int imm_from = s.stack_n;
    if (has_immediate(c)) immediate_effect(s, c, p);
    if (imm_from > rep_from && s.stack_n > imm_from) {
      std::rotate(s.stack + rep_from, s.stack + imm_from, s.stack + s.stack_n);
    }
  } else {
    if (has_immediate(c)) immediate_effect(s, c, p);
    gain(s, p, EffectKind::kEffReputation, d.reputation);
    gain(s, p, EffectKind::kEffConservation, d.conservation);
    gain(s, p, EffectKind::kEffAppeal, d.appeal);
  }
  if (d.building.present) {
    int fi = push(s, FrameKind::sponsor_building, p);
    frame(s, fi).d[sponsor_building_card] = c;
  }
}

namespace {

int sponsor_budget(const State& s, int p, int strength) { return is_upgraded(s, p, kSponsors) ? strength + 1 : strength; }

}  // namespace

int sponsor_strength_needed(const State& s, int p, CardIdx c) {
  return std::max(1, sr::sponsor_level(s, p, c) - (s.players[p].is_upgraded(kSponsors) ? 1 : 0));
}

namespace {

struct Playable {
  Option key;
  CardIdx card;
};

// Side II (playing from the display, multiple sponsors, double break money) is fixed at start:
// an upgrade during the action counts from the next action on (official FAQ).
bool sponsors_side2(const State& s, const Frame& f) {
  const std::int16_t at_start = f.d[sponsors_upgraded];
  return at_start == kNull ? is_upgraded(s, f.player, kSponsors) : at_start != 0;
}

std::vector<Playable> playable(const State& s, int p, int budget, bool side2) {
  const Player& pl = s.players[p];
  std::vector<Playable> out;
  auto consider = [&](Option key, CardIdx c, int extra) {
    if (is_sponsor(c) && sr::sponsor_level(s, p, c) <= budget && pl.money >= extra && can_play_sponsor(s, p, c)) {
      out.push_back({key, c});
    }
  };
  for (CardIdx c : pl.hand_cards()) consider(opt(Head::play, c), c, 0);
  if (side2) {
    for (int i : cards_in_range(s, p)) consider(opt(Head::play_display, i), s.display[i], i + 1);
  }
  return out;
}

bool sponsors_feasible(State&, int, int) { return true; }

bool sponsors_bonus_open(const State& s, int p, int var, bool side2, int stage) {
  const Player& pl = s.players[p];
  if (var == 1) {
    return pl.xtokens >= 1 || pl.money >= 5;
  }
  if (var == 3) {
    for (CardIdx c : pl.hand_cards()) {
      if (side2 || is_sponsor(c)) return true;
    }
    return false;
  }
  if (var == 4) {
    if (stage == 2 && side2) {
      if (pl.hand_size < 2) return false;
      for (CardIdx sp : pl.hand_cards()) {
        if (can_play_sponsor(s, p, sp) && pl.money >= sr::sponsor_level(s, p, sp)) return true;
      }
      return false;
    }
    if (!side2) {
      bool has_sp_hand = false, has_sp_disp = false;
      for (CardIdx c : pl.hand_cards()) has_sp_hand |= is_sponsor(c);
      for (int i = 0; i < kDisplaySize; ++i) has_sp_disp |= (s.display[i] != kNoCard && is_sponsor(s.display[i]));
      return has_sp_hand && has_sp_disp;
    }
  }
  return false;
}

void push_sponsors_bonus(State& s, int p, int var, bool side2, int stage) {
  if (!sponsors_bonus_open(s, p, var, side2, stage)) return;
  int bi = push(s, FrameKind::act_sponsors_bonus, p);
  Frame& bf = frame(s, bi);
  bf.d[0] = static_cast<std::int16_t>(var);
  bf.d[1] = side2 ? 1 : 0;
  bf.d[2] = static_cast<std::int16_t>(stage);
}

void sponsors_start(State& s, int p, int strength) {
  // Note: sponsors2_money_gained is cleared on bonus trigger and at turn_end/extra_end; do not
  // wipe it here so Multiplier repeats preserve money gained during the first execution.
  s.sponsors3_discount = 0;
  int fi = push(s, FrameKind::act_sponsors, p);
  Frame& f = frame(s, fi);
  const bool upg = is_upgraded(s, p, kSponsors);
  f.d[sponsors_strength] = static_cast<std::int16_t>(strength);
  f.d[sponsors_budget] = static_cast<std::int16_t>(sponsor_budget(s, p, strength));
  f.d[sponsors_played] = 0;
  f.d[sponsors_bonus_used] = 0;
  if (!g_upstream_rules) f.d[sponsors_upgraded] = upg;
  if (s.marine_worlds) {
    int var = action_variant(s, p, kSponsors);
    if (var == 1 || var == 3 || (var == 4 && !upg)) {
      push_sponsors_bonus(s, p, var, upg, 0);
    }
  }
}

void sponsors_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  if (f.d[sponsors_played] == 0) out.push_back(opt(Head::break_));
  for (const Playable& pl : playable(s, f.player, f.d[sponsors_budget], sponsors_side2(s, f))) out.push_back(pl.key);
  if (f.d[sponsors_played]) out.push_back(opt(Head::done));
}

void sponsors_apply(State& s, int fi, const Option& o, Chance& ch) {
  Frame& f = frame(s, fi);
  int p = f.player;
  Player& pl = s.players[p];
  bool side2 = sponsors_side2(s, f);
  bool bonus_used = f.d[sponsors_bonus_used] != 0;
  const int var = s.marine_worlds ? action_variant(s, p, kSponsors) : 0;
  if (o.head == Head::break_ || o.head == Head::done) {
    int strength = f.d[sponsors_strength];
    pop(s, fi);
    if (o.head == Head::break_) {
      gain(s, p, EffectKind::kEffMoney, strength * (side2 ? 2 : 1));
      advance_break(s, p, strength);
      // LIFO: push bonus frame AFTER advance_break so it resolves BEFORE any triggered break_.
      if (!bonus_used) {
        if (var == 4 && side2) {
          push_sponsors_bonus(s, p, 4, true, 2);
        } else if (var == 1 || var == 3 || (var == 4 && !side2)) {
          push_sponsors_bonus(s, p, var, side2, 1);
        }
      }
    } else if (!bonus_used && (var == 1 || var == 3 || (var == 4 && !side2))) {
      push_sponsors_bonus(s, p, var, side2, 1);
    }
    return;
  }
  CardIdx c;
  if (o.head == Head::play) {
    c = o.a[0];
    remove_from_hand(s, p, c);
  } else {
    pl.money -= o.a[0] + 1;
    c = take_from_display(s, o.a[0]);
  }
  int lvl = sr::sponsor_level(s, p, c);
  if (s.sponsors3_discount > 0) s.sponsors3_discount = 0;  // applies to 1 sponsor card
  f.d[sponsors_budget] -= lvl;
  ++f.d[sponsors_played];
  if (!side2) {
    pop(s, fi);
    if (!bonus_used && (var == 1 || var == 3 || var == 4)) {
      // Push after-bonus BEFORE play_sponsor so play_sponsor's sub-frames resolve first, then after-bonus.
      push_sponsors_bonus(s, p, var, side2, 1);
    }
  }
  play_sponsor(s, p, c, ch);
}

void building_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  bool has_building = false;
  std::vector<CellMask> spots = building_spots(s, f.player, f.d[sponsor_building_card], &has_building);
  for (CellMask c : spots) {
    Option o = opt(Head::place);
    o.cells = c;
    out.push_back(o);
  }
  if (spots.empty()) out.push_back(opt_skip());
}

void building_apply(State& s, int fi, const Option& o, Chance& ch) {
  const Frame f = frame(s, fi);
  pop(s, fi);
  if (o.head != Head::place) return;
  CardIdx c = f.d[sponsor_building_card];
  place_building(s, f.player, BuildingKind::kUnique, card(c).building.size, o.cells, ch, c);
}

void paid_options(State& s, int fi, std::vector<Option>& out) {
  int p = frame(s, fi).player;
  const Player& pl = s.players[p];
  for (CardIdx c : pl.hand_cards()) {
    if (can_play_sponsor(s, p, c) && pl.money >= sr::sponsor_level(s, p, c)) out.push_back(opt(Head::play, c));
  }
  out.push_back(opt_skip());
}

void paid_apply(State& s, int fi, const Option& o, Chance& ch) {
  const Frame f = frame(s, fi);
  int p = f.player;
  pop(s, fi);
  if (o.head != Head::play) return;
  if (f.d[0] == 1) s.players[p].gray_tiles &= static_cast<std::uint8_t>(~(1u << kGraySponsor));
  s.players[p].money -= sr::sponsor_level(s, p, o.a[0]);
  if (s.sponsors3_discount > 0) s.sponsors3_discount = 0;  // applies to 1 sponsor card
  remove_from_hand(s, p, o.a[0]);
  play_sponsor(s, p, o.a[0], ch);
}

// ---- relocate --------------------------------------------------------------------------

struct Movable {
  CardIdx card;
  int spaces;
};

bool is_aquarium_reloc(const Building& b) {
  return is_aquarium(b.kind) || (b.kind == BuildingKind::kUnique && b.name == card_by_id(279));
}

std::vector<Movable> movable(const State& s, int p, int building) {
  const Player& pl = s.players[p];
  const Building& b = pl.zoo.buildings[building];
  const bool dest_aq = is_aquarium_reloc(b);
  std::vector<Movable> found;
  for (int h = 0; h < pl.n_housing; ++h) {
    const HousingEntry& e = pl.housing[h];
    if (e.building < 0 || e.building >= pl.zoo.n_buildings || e.building == building) continue;
    if (std::any_of(found.begin(), found.end(), [&](const Movable& m) { return m.card == e.card; })) continue;
    const Building& src = pl.zoo.buildings[e.building];
    // Base game: standard enclosure -> Reptile House / Aviary.
    // Marine Worlds: also standard -> Aquarium, Reptile House <-> Aquarium (including split-aquarium sea reptiles).
    bool src_ok = (src.kind == BuildingKind::kEnclosure);
    if (s.marine_worlds && !src_ok) {
      if (dest_aq && src.kind == BuildingKind::kReptileHouse) {
        int count = 0;
        for (int j = 0; j < pl.n_housing; ++j) count += (pl.housing[j].card == e.card);
        src_ok = (count == 1);
      } else if (b.kind == BuildingKind::kReptileHouse && is_aquarium_reloc(src)) {
        int total_aq_cubes = 0;
        bool all_aq = true;
        for (int j = 0; j < pl.n_housing; ++j) {
          if (pl.housing[j].card != e.card) continue;
          const int jb = pl.housing[j].building;
          if (jb < 0 || jb >= pl.zoo.n_buildings || !is_aquarium_reloc(pl.zoo.buildings[jb])) {
            all_aq = false;
            break;
          }
          total_aq_cubes += pl.housing[j].used;
        }
        src_ok = all_aq && total_aq_cubes > 0;
      }
    }
    if (!src_ok) continue;
    const CardDef& d = card(e.card);
    for (int i = 0; i < d.n_special; ++i) {
      bool kind_ok = (d.special[i].kind == SpecialKind::kAquarium) ? dest_aq
                                                                    : (special_building(d.special[i].kind) == b.kind);
      if (kind_ok && b.size - b.used >= d.special[i].size && terrain_ok(pl, b, d)) {
        found.push_back({e.card, d.special[i].size});
        break;
      }
    }
  }
  return found;
}

void move_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  for (const Movable& m : movable(s, f.player, f.d[move_animals_building])) out.push_back(opt(Head::move, m.card));
  out.push_back(opt(Head::done));
}

void move_apply(State& s, int fi, const Option& o, Chance&) {
  if (o.head == Head::done) {
    pop(s, fi);
    return;
  }
  const Frame& f = frame(s, fi);
  int p = f.player;
  int building = f.d[move_animals_building];
  Player& pl = s.players[p];
  int spaces = -1;
  for (const Movable& m : movable(s, p, building)) {
    if (m.card == o.a[0]) spaces = m.spaces;
  }
  if (spaces < 0) engine_error("move_animals: animal cannot move");
  int kept = -1;
  for (int idx = pl.n_housing - 1; idx >= 0; --idx) {
    if (pl.housing[idx].card != o.a[0]) continue;
    const int bi = pl.housing[idx].building;
    if (bi < 0 || bi >= pl.zoo.n_buildings) engine_error("move_animals: invalid source building");
    Building& old_b = pl.zoo.buildings[bi];
    if (old_b.kind == BuildingKind::kEnclosure) {
      if (g_upstream_rules) {
        old_b.occupied = false;
      } else {
        vacate_standard_enclosure(pl, idx);
      }
    } else {
      old_b.used -= pl.housing[idx].used;
    }
    if (kept < 0) {
      kept = idx;
    } else {
      for (int i = idx + 1; i < pl.n_housing; ++i) pl.housing[i - 1] = pl.housing[i];
      --pl.n_housing;
      --kept;
    }
  }
  if (kept < 0) engine_error("move_animals: invalid source building");
  pl.zoo.buildings[building].used += spaces;
  pl.housing[kept].building = static_cast<std::int8_t>(building);
  pl.housing[kept].used = static_cast<std::int8_t>(spaces);
  if (movable(s, p, building).empty()) pop(s, fi);
  map_animal_housed(s, p, o.a[0], building);
}

}  // namespace

void after_special_built(State& s, int p, int building) {
  const Building& b = s.players[p].zoo.buildings[building];
  BuildingKind k = b.kind;
  bool triggers = (k == BuildingKind::kReptileHouse || k == BuildingKind::kAviary ||
                   (s.marine_worlds && is_aquarium_reloc(b)));
  if (triggers && !movable(s, p, building).empty()) {
    int fi = push(s, FrameKind::move_animals, p);
    frame(s, fi).d[move_animals_building] = static_cast<std::int16_t>(building);
  }
}

bool paid_sponsor_open(const State& s, int p) {
  const Player& pl = s.players[p];
  for (CardIdx c : pl.hand_cards()) {
    if (can_play_sponsor(s, p, c) && pl.money >= sr::sponsor_level(s, p, c)) return true;
  }
  return false;
}

bool sponsors_action_open(const State& s, int fi) {
  const Frame& f = frame(s, fi);
  return !playable(s, f.player, f.d[sponsors_budget], sponsors_side2(s, f)).empty();
}

void finish_sponsors_action(State& s, int fi) {
  const Frame f = frame(s, fi);
  const int p = f.player;
  const bool side2 = sponsors_side2(s, f);
  const bool bonus_used = f.d[sponsors_bonus_used] != 0;
  const int var = s.marine_worlds ? action_variant(s, p, kSponsors) : 0;
  pop(s, fi);
  if (s.marine_worlds && !bonus_used && (var == 1 || var == 3 || (var == 4 && !side2))) {
    push_sponsors_bonus(s, p, var, side2, 1);
  }
}

void register_sponsors_action() {
  register_action(kSponsors, sponsors_feasible, sponsors_start);
  register_choice(FrameKind::act_sponsors, sponsors_options, sponsors_apply);
  register_choice(FrameKind::sponsor_building, building_options, building_apply);
  register_choice(FrameKind::paid_sponsor, paid_options, paid_apply);
}

void register_relocate_frames() { register_choice(FrameKind::move_animals, move_options, move_apply); }

}  // namespace board_ai::arknova
