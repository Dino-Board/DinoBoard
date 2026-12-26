// Animals action: play animal cards from hand (or from the display on side II) into enclosures
// (ark-nova-ai arknova/actions/animals.py).

#include <algorithm>

#include "arknova_internal.h"

namespace board_ai::arknova {

int animal_count(const State& s, int p, int strength) {
  return kAnimalsTable[is_upgraded(s, p, kAnimals)][std::min(strength, 5) - 1];
}

int animals_strength_needed(const Player& pl) {
  const auto& row = kAnimalsTable[pl.is_upgraded(kAnimals)];
  int strength = 1;
  while (strength < 5 && row[strength - 1] <= 0) ++strength;
  return strength;
}

bool terrain_ok(const Player& pl, const Building& b, const CardDef& c) {
  if (sr::ignores_terrain(pl)) return true;
  int rock = pl.zoo.adjacent_terrain(b.cells, Terrain::kRock);
  int water = pl.zoo.adjacent_terrain(b.cells, Terrain::kWater);
  // S279 Underwater Tunnel sits on 2 water spaces and counts as adjacent to water.
  if (b.kind == BuildingKind::kUnique && b.name == card_by_id(279)) water = std::max(water, 2);
  return rock >= c.enc_rock && water >= c.enc_water;
}

bool is_aquarium_building(const Building& b) {
  return is_aquarium(b.kind) || (b.kind == BuildingKind::kUnique && b.name == card_by_id(279));
}

BuildingKind special_building(SpecialKind k) {
  switch (k) {
    case SpecialKind::kReptileHouse: return BuildingKind::kReptileHouse;
    case SpecialKind::kAviary: return BuildingKind::kAviary;
    case SpecialKind::kPettingZoo: return BuildingKind::kPettingZoo;
    default: engine_error("bad special enclosure");
  }
}

int animal_cost(const Player& pl, CardIdx c) {
  const CardDef& d = card(c);
  int discount = 0;
  for (int k = 0; k < kNumContinents; ++k) {
    discount += kPartnerZooDiscount * pl.partner_zoo_count(k) * d.continent_icons[k];
  }
  return std::max(0, d.cost - discount - sr::animal_cost_reduction(pl, c));
}

std::vector<Housing> housings(const Player& pl, CardIdx c) {
  const CardDef& d = card(c);
  std::vector<Housing> found;
  const Zoo& zoo = pl.zoo;
  if (d.enc_standard >= 0) {
    for (int b = 0; b < zoo.n_buildings; ++b) {
      const Building& bb = zoo.buildings[b];
      if (bb.kind == BuildingKind::kEnclosure && !bb.occupied && effective_capacity(pl, bb) >= d.enc_standard &&
          terrain_ok(pl, bb, d)) {
        found.push_back({b, 0});
      }
    }
    int flock = -1;
    for (int i = 0; i < d.n_abilities; ++i) {
      if (d.abilities[i].keyword == Keyword::kFLOCK_ANIMAL) {
        flock = d.abilities[i].value;
        break;
      }
    }
    // Glossary, Flock Animal: it needs no enclosure of its own when another herbivore in the zoo
    // requires an enclosure of at least the same size (that herbivore's card, not its enclosure).
    if (flock >= 0) {
      for (int b = 0; b < zoo.n_buildings; ++b) {
        const Building& bb = zoo.buildings[b];
        if (bb.kind != BuildingKind::kEnclosure || !bb.occupied || !terrain_ok(pl, bb, d)) continue;
        bool herbivore = false;
        for (int h = 0; h < pl.n_housing; ++h) {
          const CardDef& other = card(pl.housing[h].card);
          if (pl.housing[h].building == b && other.tags[kIcon_herbivore] && other.enc_standard >= flock) herbivore = true;
        }
        if (herbivore) found.push_back({b, 0});
      }
    }
  }
  for (int i = 0; i < d.n_special; ++i) {
    if (d.special[i].kind == SpecialKind::kAquarium) {
      int need = d.special[i].size;
      std::vector<int> aqs;
      for (int b = 0; b < zoo.n_buildings; ++b) {
        const Building& bb = zoo.buildings[b];
        if (!is_aquarium_building(bb) || !terrain_ok(pl, bb, d)) continue;
        int free_sp = bb.size - bb.used;
        if (free_sp >= need) found.push_back({b, need});
        if (free_sp > 0) aqs.push_back(b);
      }
      // Marine Worlds: Sea animals needing >= 2 cubes may split cubes across multiple aquariums.
      if (need >= 2 && aqs.size() >= 2) {
        // 2-aquarium splits
        for (std::size_t x = 0; x < aqs.size(); ++x) {
          for (std::size_t y = x + 1; y < aqs.size(); ++y) {
            int fx = zoo.buildings[aqs[x]].size - zoo.buildings[aqs[x]].used;
            int fy = zoo.buildings[aqs[y]].size - zoo.buildings[aqs[y]].used;
            for (int ux = 1; ux <= std::min(fx, need - 1); ++ux) {
              int uy = need - ux;
              if (uy >= 1 && uy <= fy) {
                Housing h;
                h.building = aqs[x];
                h.spaces = need;
                h.n_split = 2;
                h.split_b[0] = aqs[x];
                h.split_u[0] = ux;
                h.split_b[1] = aqs[y];
                h.split_u[1] = uy;
                found.push_back(h);
              }
            }
          }
        }
        // 3-aquarium splits (Small + Large + Underwater Tunnel)
        if (need >= 3 && aqs.size() >= 3) {
          int fx = zoo.buildings[aqs[0]].size - zoo.buildings[aqs[0]].used;
          int fy = zoo.buildings[aqs[1]].size - zoo.buildings[aqs[1]].used;
          int fz = zoo.buildings[aqs[2]].size - zoo.buildings[aqs[2]].used;
          for (int ux = 1; ux <= std::min(fx, need - 2); ++ux) {
            for (int uy = 1; uy <= std::min(fy, need - ux - 1); ++uy) {
              int uz = need - ux - uy;
              if (uz >= 1 && uz <= fz) {
                Housing h;
                h.building = aqs[0];
                h.spaces = need;
                h.n_split = 3;
                h.split_b[0] = aqs[0];
                h.split_u[0] = ux;
                h.split_b[1] = aqs[1];
                h.split_u[1] = uy;
                h.split_b[2] = aqs[2];
                h.split_u[2] = uz;
                found.push_back(h);
              }
            }
          }
        }
      }
      continue;
    }
    BuildingKind kind = special_building(d.special[i].kind);
    for (int b = 0; b < zoo.n_buildings; ++b) {
      const Building& bb = zoo.buildings[b];
      if (bb.kind == kind && bb.size - bb.used >= d.special[i].size && terrain_ok(pl, bb, d)) {
        found.push_back({b, d.special[i].size});
      }
    }
  }
  return found;
}

HousingEntry* find_housing(Player& pl, CardIdx c) {
  for (int i = 0; i < pl.n_housing; ++i) {
    if (pl.housing[i].card == c) return &pl.housing[i];
  }
  return nullptr;
}

void remove_zoo_card(Player& pl, CardIdx c) {
  auto* end = pl.zoo_cards + pl.n_zoo_cards;
  auto* it = std::find(pl.zoo_cards, end, c);
  if (it == end) engine_error("card not in the zoo");
  std::copy(it + 1, end, it);
  --pl.n_zoo_cards;
}

namespace {

bool is_flock_animal(CardIdx c) {
  const CardDef& d = card(c);
  for (int i = 0; i < d.n_abilities; ++i) {
    if (d.abilities[i].keyword == Keyword::kFLOCK_ANIMAL) return true;
  }
  return false;
}

}  // namespace

void vacate_standard_enclosure(Player& pl, int& h) {
  const int home = pl.housing[h].building;
  if (home < 0 || home >= pl.zoo.n_buildings) engine_error("vacate_standard_enclosure: invalid building");
  if (!g_upstream_rules) {
    const bool leaver_flock = is_flock_animal(pl.housing[h].card);
    bool home_has_keeper = false;
    for (int i = 0; i < pl.n_housing; ++i) {
      if (i == h || pl.housing[i].building != home) continue;
      if (leaver_flock || !is_flock_animal(pl.housing[i].card)) {
        home_has_keeper = true;
        break;
      }
    }
    // If a Flock guest leaves (or another non-Flock host remains), keep home occupied; if the host
    // Herbivore leaves and only Flock guest(s) remain, orphan those guests and vacate the enclosure.
    if (home_has_keeper) {
      pl.zoo.buildings[home].occupied = true;
      return;
    }
    for (int i = pl.n_housing - 1; i >= 0; --i) {
      if (i == h || pl.housing[i].building != home) continue;
      for (int j = i + 1; j < pl.n_housing; ++j) pl.housing[j - 1] = pl.housing[j];
      --pl.n_housing;
      if (i < h) --h;
    }
  }
  const CardDef& d = card(pl.housing[h].card);
  const Building& home_b = pl.zoo.buildings[home];
  auto can_move_to_home = [&](int b) {
    if (g_upstream_rules || b == home) return true;
    const int home_cap = effective_capacity(pl, home_b);
    for (int i = 0; i < pl.n_housing; ++i) {
      if (i == h || pl.housing[i].building != b) continue;
      const CardDef& occ = card(pl.housing[i].card);
      if (home_cap < occ.enc_standard || !terrain_ok(pl, home_b, occ)) return false;
    }
    return true;
  };
  int fits = -1, sized = -1;
  for (int b = 0; b < pl.zoo.n_buildings; ++b) {
    const Building& bb = pl.zoo.buildings[b];
    if (bb.kind != BuildingKind::kEnclosure || !bb.occupied || effective_capacity(pl, bb) < d.enc_standard) continue;
    if (!can_move_to_home(b)) continue;
    if (sized < 0 || effective_capacity(pl, bb) < effective_capacity(pl, pl.zoo.buildings[sized])) sized = b;
    if (terrain_ok(pl, bb, d) && (fits < 0 || effective_capacity(pl, bb) < effective_capacity(pl, pl.zoo.buildings[fits]))) fits = b;
  }
  const int flipped = g_upstream_rules ? home : fits >= 0 ? fits : sized >= 0 ? sized : home;
  pl.housing[h].building = static_cast<std::int8_t>(flipped);
  for (int i = 0; i < pl.n_housing; ++i) {
    if (i != h && pl.housing[i].building == flipped) pl.housing[i].building = static_cast<std::int8_t>(home);
  }
  for (int b : {home, flipped}) {
    bool occupied = false;
    for (int i = 0; i < pl.n_housing; ++i) occupied |= i != h && pl.housing[i].building == b;
    pl.zoo.buildings[b].occupied = occupied;
  }
}

void release_animal(State& s, int p, CardIdx c) {
  Player& pl = s.players[p];
  remove_zoo_card(pl, c);
  bool found = false;
  for (int idx = pl.n_housing - 1; idx >= 0; --idx) {
    if (pl.housing[idx].card != c) continue;
    found = true;
    Building& b = pl.zoo.buildings[pl.housing[idx].building];
    if (b.kind == BuildingKind::kEnclosure) {
      vacate_standard_enclosure(pl, idx);
    } else {
      b.used -= pl.housing[idx].used;
    }
    for (int i = idx + 1; i < pl.n_housing; ++i) pl.housing[i - 1] = pl.housing[i];
    --pl.n_housing;
  }
  if (!found && !is_flock_animal(c)) engine_error("release_animal: animal has no housing");
  pl.appeal = static_cast<std::int16_t>(std::max(0, pl.appeal - card(c).appeal));
  push_discard(s, c, kDiscardVisPublic);
}

namespace {

struct Play {
  Option key;
  CardIdx card;
  int building;
  int spaces;
  int n_split = 0;
  int split_b[3] = {-1, -1, -1};
  int split_u[3] = {0, 0, 0};
  int cost;
  bool used_a1_ignore = false;
};

// Side II (playing from the display) is the side the action started on: an upgrade during the
// action counts from the next action on (official FAQ).
bool side2(const State& s, const Frame& f) {
  const std::int16_t at_start = f.d[fd::animals_upgraded];
  return at_start == kNull ? is_upgraded(s, f.player, kAnimals) : at_start != 0;
}

bool req_ok_with_extra(const State& s, int p, CardIdx c, int extra_allow) {
  if (sr::requirements_ok(s, p, c)) return true;
  if (extra_allow <= 0) return false;
  const Player& pl = s.players[p];
  int unmet = unmet_requirements(s, p, c);
  int allowance = (sr::has(pl, 263) && is_large(c) ? 1 : 0) + map_condition_allowance(pl);
  if (s.marine_worlds) {
    if (pl.camouflage_left > 0) allowance += 1;
    if (s.ignore3_active) allowance += 3;
  }
  return unmet <= allowance + extra_allow;
}

std::vector<Play> plays(const State& s, int p, bool side2_flag, bool small_only = false, bool can_a1 = false,
                        int a3_discount = 0) {
  const Player& pl = s.players[p];
  struct Source {
    Head head;
    Head split_head;
    int ref;
    CardIdx card;
    int extra;
  };
  std::vector<Source> sources;
  for (CardIdx c : pl.hand_cards()) sources.push_back({Head::play, Head::play_split, c, c, 0});
  if (side2_flag) {
    for (int i : cards_in_range(s, p)) {
      sources.push_back({Head::play_display, Head::play_display_split, i, s.display[i], i + 1});
    }
  }
  std::vector<Play> out;
  for (const Source& src : sources) {
    CardIdx c = src.card;
    if (!is_animal(c) || !sr::animal_allowed(pl, c) || (small_only && !is_small(c))) continue;
    bool base_ok = sr::requirements_ok(s, p, c);
    if (!base_ok && !(can_a1 && req_ok_with_extra(s, p, c, 1))) continue;
    int base_cost = std::max(0, animal_cost(pl, c) - a3_discount);
    int cost = base_cost + src.extra;
    if (cost > pl.money) continue;
    for (const Housing& h : housings(pl, c)) {
      Play pl_entry;
      pl_entry.card = c;
      pl_entry.building = h.building;
      pl_entry.spaces = h.spaces;
      pl_entry.cost = cost;
      pl_entry.used_a1_ignore = !base_ok;
      if (h.n_split >= 2) {
        pl_entry.n_split = h.n_split;
        for (int k = 0; k < 3; ++k) {
          pl_entry.split_b[k] = h.split_b[k];
          pl_entry.split_u[k] = h.split_u[k];
        }
        Option o;
        o.head = src.split_head;
        o.n = static_cast<std::int8_t>(1 + 2 * h.n_split);
        o.a[0] = static_cast<std::int16_t>(src.ref);
        for (int k = 0; k < h.n_split; ++k) {
          o.a[1 + 2 * k] = static_cast<std::int16_t>(h.split_b[k]);
          o.a[2 + 2 * k] = static_cast<std::int16_t>(h.split_u[k]);
        }
        pl_entry.key = o;
      } else {
        pl_entry.key = opt(src.head, src.ref, h.building);
      }
      out.push_back(pl_entry);
    }
  }
  return out;
}

// Side II at strength 5+ gains its reputation before playing, so judge the display range after it.
bool animals_feasible(State& s, int p, int strength) {
  int cnt = animal_count(s, p, strength);
  if (cnt <= 0) return false;
  Player& pl = s.players[p];
  const auto reputation = pl.reputation;
  const bool upg = is_upgraded(s, p, kAnimals);
  if (!g_upstream_rules && upg && strength >= kAnimalsIIReputationStrength &&
      pl.reputation < kReputationMax &&
      (pl.reputation < kReputationCapWithoutCardsII || pl.is_upgraded(kCards))) {
    ++pl.reputation;
  }
  const int var = s.marine_worlds ? action_variant(s, p, kAnimals) : 0;
  const bool can_a1 = (var == 1 && cnt >= 2);
  const int a3_disc = (var == 3 && !upg) ? 2 : 0;
  bool any = !plays(s, p, upg, false, can_a1, a3_disc).empty();
  if (!any && s.marine_worlds && !s.ignore3_active && (pl.gray_tiles & (1u << kGrayIgnore3))) {
    s.ignore3_active = true;
    any = !plays(s, p, upg, false, can_a1, a3_disc).empty();
    s.ignore3_active = false;
  }
  pl.reputation = reputation;
  return any;
}

void animals_start(State& s, int p, int strength) {
  int fi = push(s, FrameKind::act_animals, p);
  Frame& f = frame(s, fi);
  const bool upg = is_upgraded(s, p, kAnimals);
  const int cnt = animal_count(s, p, strength);
  const int var = s.marine_worlds ? action_variant(s, p, kAnimals) : 0;
  f.d[fd::animals_remaining] = static_cast<std::int16_t>(cnt);
  f.d[fd::animals_played] = 0;
  f.d[fd::animals_phase] = fd::kAnimalsPlay;
  f.d[fd::animals_all_small] = 1;
  if (!g_upstream_rules) f.d[fd::animals_upgraded] = upg;
  f.d[fd::animals_can_a1] = (var == 1 && cnt >= 2) ? 1 : 0;
  if (upg && strength >= kAnimalsIIReputationStrength) gain(s, p, EffectKind::kEffReputation, 1);
  if (var == 2) {  // Animals 2: after finishing, if 0 animals in hand, Hunter 4 (I) / 6 (II)
    Frame af;
    af.kind = FrameKind::act_animals_bonus;
    af.player = static_cast<std::int8_t>(p);
    af.d[0] = 2;
    af.d[1] = upg ? 6 : 4;
    after_finishing(s, af);
  } else if (var == 4) {  // Animals 4: after finishing, Mark 1 animal in display
    gain(s, p, EffectKind::kEffMark, 1);
  }
}

// Card 228 (WAZA Small Animals Program) snaps any small animal from the display regardless of
// reputation range (upstream ark-nova-ai limited this to reputation range).
std::vector<int> small_in_display(const State& s, int p) {
  std::vector<int> out;
  if (g_upstream_rules) {
    for (int i : cards_in_range(s, p)) {
      if (is_animal(s.display[i]) && is_small(s.display[i])) out.push_back(i);
    }
    return out;
  }
  for (int i = 0; i < kDisplaySize; ++i) {
    if (s.display[i] != kNoCard && is_animal(s.display[i]) && is_small(s.display[i])) out.push_back(i);
  }
  return out;
}

// Card 228's extra small animal is played from hand only, even with Animals II.
bool allow_display_play(const State& s, const Frame& f) {
  return side2(s, f) && (g_upstream_rules || f.d[fd::animals_phase] != fd::kAnimalsBonus);
}

void frame_play_modifiers(const State& s, const Frame& f, bool* can_a1, int* a3_disc) {
  const int var = s.marine_worlds ? action_variant(s, f.player, kAnimals) : 0;
  const bool in_play = f.d[fd::animals_phase] == fd::kAnimalsPlay;
  *can_a1 = in_play && f.d[fd::animals_can_a1] && f.d[fd::animals_played] == 0 && f.d[fd::animals_remaining] >= 2;
  *a3_disc = (in_play && var == 3 && !side2(s, f) && f.d[fd::animals_played] == 0) ? 2 : 0;
}

void advance(State& s, int fi) {
  Frame& f = frame(s, fi);
  int p = f.player;
  if (f.d[fd::animals_phase] == fd::kAnimalsPlay) {
    if (!(f.d[fd::animals_played] && f.d[fd::animals_all_small] && sr::has_small_program(s.players[p]))) {
      pop(s, fi);
      return;
    }
    f.d[fd::animals_phase] = fd::kAnimalsBonus;
    if (!plays(s, p, allow_display_play(s, f), true).empty()) return;
    if (s.marine_worlds && !s.ignore3_active && (s.players[p].gray_tiles & (1u << kGrayIgnore3))) {
      s.ignore3_active = true;
      bool can_bonus = !plays(s, p, allow_display_play(s, f), true).empty();
      s.ignore3_active = false;
      if (can_bonus) return;
    }
  }
  if (f.d[fd::animals_phase] == fd::kAnimalsBonus) {
    f.d[fd::animals_phase] = fd::kAnimalsTake;
    if (!small_in_display(s, p).empty()) return;
  }
  pop(s, fi);
}

void animals_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  int p = f.player;
  if (f.d[fd::animals_phase] == fd::kAnimalsTake) {
    std::vector<int> small = small_in_display(s, p);
    for (int i : small) out.push_back(opt(Head::take_small, i));
    if (small.empty()) out.push_back(opt(Head::done));
    return;
  }
  bool can_a1 = false;
  int a3_disc = 0;
  frame_play_modifiers(s, f, &can_a1, &a3_disc);
  std::vector<Play> ps =
      plays(s, p, allow_display_play(s, f), f.d[fd::animals_phase] == fd::kAnimalsBonus, can_a1, a3_disc);
  for (const Play& pl : ps) out.push_back(pl.key);
  if (f.d[fd::animals_played] || ps.empty() || f.d[fd::animals_phase] == fd::kAnimalsBonus) out.push_back(opt(Head::done));
}

void animals_apply(State& s, int fi, const Option& o, Chance& ch) {
  Frame& f = frame(s, fi);
  int p = f.player;
  Player& pl = s.players[p];
  if (o.head == Head::done) {
    if (f.d[fd::animals_phase] == fd::kAnimalsTake) {
      pop(s, fi);
    } else {
      advance(s, fi);
    }
    return;
  }
  if (o.head == Head::take_small) {
    pop(s, fi);
    to_hand(s, p, take_from_display(s, o.a[0]), true);
    return;
  }
  bool can_a1 = false;
  int a3_disc = 0;
  frame_play_modifiers(s, f, &can_a1, &a3_disc);
  std::vector<Play> ps =
      plays(s, p, allow_display_play(s, f), f.d[fd::animals_phase] == fd::kAnimalsBonus, can_a1, a3_disc);
  auto match = std::find_if(ps.begin(), ps.end(), [&](const Play& m) { return m.key == o; });
  if (match == ps.end()) engine_error("act_animals: play not found");
  Play m = *match;
  // Consume temporary condition ignores if needed (permanent -> Camouflage -> Ignore3 -> Animals 1).
  if (s.marine_worlds) {
    int unmet = unmet_requirements(s, p, m.card);
    int perm = (sr::has(pl, 263) && is_large(m.card) ? 1 : 0) + map_condition_allowance(pl);
    int rem = std::max(0, unmet - perm);
    if (rem > 0 && pl.camouflage_left > 0) {
      --pl.camouflage_left;
      --rem;
    }
    if (rem > 0 && s.ignore3_active) {
      s.ignore3_active = false;
      rem = std::max(0, rem - 3);
    }
  }
  pl.money -= m.cost;
  bool was_own_marked_display = false;
  if (o.head == Head::play || o.head == Head::play_split) {
    remove_from_hand(s, p, m.card);
  } else {
    was_own_marked_display = (s.display_mark[o.a[0]] == p);
    take_from_display(s, o.a[0]);
  }
  bool filled = false;
  if (m.n_split >= 2) {
    for (int k = 0; k < m.n_split; ++k) {
      int bi = m.split_b[k];
      int u = m.split_u[k];
      pl.zoo.buildings[bi].used = static_cast<std::int8_t>(pl.zoo.buildings[bi].used + u);
      if (pl.n_housing >= kMaxHousing) engine_error("too many housed animals");
      pl.housing[pl.n_housing++] = {m.card, static_cast<std::int8_t>(bi), static_cast<std::int8_t>(u)};
    }
  } else {
    Building& b = pl.zoo.buildings[m.building];
    filled = b.kind == BuildingKind::kEnclosure && !b.occupied;
    if (b.kind == BuildingKind::kEnclosure) {
      b.occupied = true;
    } else {
      b.used += m.spaces;
    }
    if (pl.n_housing >= kMaxHousing) engine_error("too many housed animals");
    pl.housing[pl.n_housing++] = {m.card, static_cast<std::int8_t>(m.building), static_cast<std::int8_t>(m.spaces)};
  }
  IconCounts before = icons(pl);
  if (pl.n_zoo_cards >= kMaxZooCards) engine_error("too many zoo cards");
  pl.zoo_cards[pl.n_zoo_cards++] = m.card;
  const bool was_side2 = side2(s, f);
  const int var = s.marine_worlds ? action_variant(s, p, kAnimals) : 0;
  --f.d[fd::animals_remaining];
  if (m.used_a1_ignore) f.d[fd::animals_remaining] = 0;  // Animals 1: playing only 1 animal consumes the 2nd slot
  ++f.d[fd::animals_played];
  bool in_play_phase = f.d[fd::animals_phase] == fd::kAnimalsPlay;
  f.d[fd::animals_all_small] = f.d[fd::animals_all_small] && is_small(m.card);
  if (!in_play_phase || f.d[fd::animals_remaining] <= 0 || (g_upstream_rules && plays(s, p, was_side2).empty())) {
    advance(s, fi);
  }
  const CardDef& c = card(m.card);
  // Official Ark Nova rules & BGA allow resolving interactive attack abilities (Venom,
  // Constriction, Pilfering, Hypnosis) before gaining the animal's own appeal/conservation.
  if (!g_upstream_rules) resolve_interactive_abilities(s, p, m.card, ch);
  const int gains_from = s.stack_n;
  gain(s, p, EffectKind::kEffAppeal, c.appeal);
  gain(s, p, EffectKind::kEffConservation, c.conservation);
  gain(s, p, EffectKind::kEffReputation, c.reputation);
  // MW Animals 4 II: playing an animal from display with your own Mark token gives +1 reputation.
  if (var == 4 && was_side2 && was_own_marked_display) gain(s, p, EffectKind::kEffReputation, 1);
  // MW Animals 3 II: for each animal played with this action, may pay 2 money for +1 appeal.
  if (var == 3 && was_side2 && in_play_phase && pl.money >= 2) {
    int bi = push(s, FrameKind::act_animals_bonus, p);
    frame(s, bi).d[0] = 0;
  }
  sr::on_animal_played(s, p, m.card);
  if (filled) map_enclosure_filled(s, p, m.building);
  // A Flock Animal joining an occupied standard enclosure has no enclosure of its own.
  if (filled || (m.n_split == 0 && pl.zoo.buildings[m.building].kind != BuildingKind::kEnclosure)) {
    map_animal_housed(s, p, m.card, m.building);
  } else if (m.n_split >= 2) {
    map_animal_housed(s, p, m.card, m.split_b[0]);
  }
  const int abilities_from = s.stack_n;
  resolve_abilities(s, p, m.card, ch);
  // What the gains ask (a conservation bonus tile, a reputation bonus) is taken at once, before the
  // ability: the frames they pushed go back on top of the ability's.
  if (!g_upstream_rules && abilities_from > gains_from && s.stack_n > abilities_from) {
    std::rotate(s.stack + gains_from, s.stack + abilities_from, s.stack + s.stack_n);
  }
  const int icons_from = s.stack_n;
  IconCounts added{};
  const auto& ci = card_icons(m.card);
  for (int k = 0; k < kNumIcons; ++k) added[k] = ci[k];
  icons_played(s, p, added, before, ch);
  // BGA resolves the animal's own gains & abilities before passive icon triggers (e.g. S270 Expedition).
  if (!g_upstream_rules && icons_from > gains_from && s.stack_n > icons_from) {
    std::rotate(s.stack + gains_from, s.stack + icons_from, s.stack + s.stack_n);
  }
}

}  // namespace

void register_animals_action() {
  register_action(kAnimals, animals_feasible, animals_start);
  register_choice(FrameKind::act_animals, animals_options, animals_apply);
}

}  // namespace board_ai::arknova
