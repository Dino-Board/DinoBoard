// Card effects: sponsor rules (sponsor_rules.py), sponsor passives / immediate / income / endgame
// effects (sponsor_effects.py), the map facts they score (mapinfo.py), and the endgame cards
// (final_scoring.py). Effects are dispatched by printed card id.

#include <algorithm>

#include "arknova_internal.h"

namespace board_ai::arknova {

// ---- card tokens ------------------------------------------------------------------------

CardTokens* find_card_tokens(Player& pl, CardIdx c) {
  for (int i = 0; i < pl.n_card_tokens; ++i) {
    if (pl.card_tokens[i].card == c) return &pl.card_tokens[i];
  }
  return nullptr;
}

const CardTokens* find_card_tokens(const Player& pl, CardIdx c) { return find_card_tokens(const_cast<Player&>(pl), c); }

int card_tokens_get(const Player& pl, CardIdx c, int fallback) {
  const CardTokens* t = find_card_tokens(pl, c);
  return t ? t->n : fallback;
}

void card_tokens_set(Player& pl, CardIdx c, int value) {
  CardTokens* t = find_card_tokens(pl, c);
  if (!t) {
    if (pl.n_card_tokens >= kMaxCardTokens) engine_error("too many card token entries");
    t = &pl.card_tokens[pl.n_card_tokens++];
    t->card = c;
  }
  t->n = static_cast<std::int8_t>(value);
}

int card_tokens_setdefault(Player& pl, CardIdx c, int value) {
  if (const CardTokens* t = find_card_tokens(pl, c)) return t->n;
  card_tokens_set(pl, c, value);
  return value;
}

// ---- conditions ---------------------------------------------------------------------------

namespace {

int unmet_requirements_impl(const Player& pl, CardIdx c, bool animals_ii, bool sponsors_ii) {
  const CardDef& d = card(c);
  IconCounts have = icons(pl);
  int unmet = 0;
  for (int r = 0; r < kNumReqs; ++r) {
    int n = d.req[r];
    if (!n) continue;
    if (r == kReqAnimalsII) {
      unmet += !animals_ii;
    } else if (r == kReqSponsorsII) {
      unmet += !sponsors_ii;
    } else if (r == kReqPartnerZoo) {
      int owned = 0;
      for (int i = 0; i < pl.n_partner_zoos; ++i) owned += !d.continents || (d.continents >> pl.partner_zoos[i] & 1);
      int need = d.continents ? 1 : n;
      if (owned < need) unmet += g_upstream_rules ? 1 : (need - owned);
    } else if (r == kReqReputation) {
      unmet += pl.reputation < d.min_reputation;
    } else if (r == kReqAppeal) {
      unmet += pl.appeal > d.max_appeal;
    } else if (r == kReqUniversity) {
      if (pl.n_universities < n) unmet += g_upstream_rules ? 1 : (n - pl.n_universities);
    } else if (r == kReqKiosk) {
      int k = pl.zoo.count(BuildingKind::kKiosk);
      if (k < n) unmet += g_upstream_rules ? 1 : (n - k);
    } else {
      if (have[r] < n) unmet += g_upstream_rules ? 1 : (n - have[r]);
    }
  }
  return unmet;
}

}  // namespace

int unmet_requirements(const Player& pl, CardIdx c) {
  return unmet_requirements_impl(pl, c, pl.is_upgraded(kAnimals), pl.is_upgraded(kSponsors));
}

int unmet_requirements(const State& s, int p, CardIdx c) {
  return unmet_requirements_impl(s.players[p], c, is_upgraded(s, p, kAnimals), is_upgraded(s, p, kSponsors));
}

// ---- sponsor rules ------------------------------------------------------------------------

namespace sr {
namespace {
constexpr int kVeterinarianProjectValue = 4;
constexpr int kBreedingTokens = 2;
constexpr int kOkapiTokens = 3;
constexpr int kExpertSmallDiscount = 3, kExpertLargeDiscount = 4;
constexpr int kBreeding[] = {215, 218};
}  // namespace

bool has(const Player& pl, int printed_id) { return pl.in_zoo(card_by_id(printed_id)); }

int task_value(const Player& pl, int task) {
  int value = kTaskValue[task];
  if (task == kTaskProject && has(pl, 203)) value = std::min(value, kVeterinarianProjectValue);
  return value;
}

std::vector<CardIdx> breeding_cards(const Player& pl) {
  std::vector<CardIdx> out;
  for (int id : kBreeding) {
    CardIdx c = card_by_id(id);
    if (pl.in_zoo(c) && card_tokens_get(pl, c) > 0) out.push_back(c);
  }
  return out;
}

void spend_breeding_token(Player& pl, CardIdx c) {
  int n = card_tokens_get(pl, c);
  if (n <= 0) engine_error("no breeding token left");
  card_tokens_set(pl, c, n - 1);
}

bool multi_support_release(const Player& pl) { return has(pl, 224); }

void release_bonus(State& s, int p) {
  if (has(s.players[p], 224)) gain(s, p, EffectKind::kEffConservation, 1);
}

std::vector<CardIdx> releasable(const Player& pl, CardIdx project, int slot_index) {
  const CardDef& pj = card(project);
  const ProjectSlot& slot = pj.slots[slot_index];
  int lo = slot.size_min >= 0 ? slot.size_min : 0;
  int hi = slot.size_max >= 0 ? slot.size_max : 99;
  std::vector<CardIdx> found;
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    CardIdx c = pl.zoo_cards[i];
    if (!is_animal(c) || is_rescued(pl, c) || !project_icon_is_plain(pj.proj_icon) ||
        !card(c).tags[project_icon(pj.proj_icon)]) {
      continue;
    }
    if (card(c).size >= lo && card(c).size <= hi) found.push_back(c);
  }
  return found;
}

int waza_kind(const Player& pl) {
  CardIdx w = card_by_id(227);
  if (!pl.in_zoo(w)) return 0;
  int k = card_tokens_get(pl, w);
  return k == kWazaSmall || k == kWazaLarge ? k : 0;
}

bool animal_allowed(const Player& pl, CardIdx c) {
  int kind = waza_kind(pl);
  if (kind == kWazaSmall) return !is_large(c);
  if (kind == kWazaLarge) return !is_small(c);
  return true;
}

int animal_cost_reduction(const Player& pl, CardIdx c) {
  int reduction = 0;
  if (is_small(c) && has(pl, 229)) reduction += kExpertSmallDiscount;
  if (is_large(c) && has(pl, 230)) reduction += kExpertLargeDiscount;
  return reduction;
}

bool requirements_ok(const State& s, int p, CardIdx c) {
  const Player& pl = s.players[p];
  int unmet = unmet_requirements(s, p, c);
  if (unmet == 0) return true;
  int allowance = has(pl, 263) && is_large(c) ? 1 : 0;
  if (is_animal(c)) allowance += map_condition_allowance(pl);
  if (s.marine_worlds && is_animal(c)) {
    if (pl.camouflage_left > 0) allowance += 1;
    if (s.ignore3_active) allowance += 3;
  }
  return unmet <= allowance;
}

int sponsor_level(const State& s, int p, CardIdx c) {
  int delta = map_sponsor_level_delta(s.players[p]) - (s.marine_worlds ? s.sponsors3_discount : 0);
  return std::max<int>(0, card(c).level + delta);
}

void on_animal_played(State& s, int p, CardIdx c) {
  int kind = waza_kind(s.players[p]);
  if (kind == kWazaSmall && is_small(c)) gain(s, p, EffectKind::kEffAppeal, 2);
  if (kind == kWazaLarge && is_large(c)) gain(s, p, EffectKind::kEffAppeal, 4);
}

bool has_small_program(const Player& pl) { return has(pl, 228); }
bool ignores_terrain(const Player& pl) { return has(pl, 219); }
bool has_engineer(const Player& pl) { return has(pl, 217); }

CardIdx reveal_until(State& s, int p, bool (*test)(CardIdx), Chance& ch) {
  std::vector<CardIdx> revealed;
  CardIdx found = kNoCard;
  bool reshuffled = false;
  while (true) {
    if (s.deck.empty()) {
      if (reshuffled || s.discard.empty()) break;
      reshuffle_discard_into_deck(s, ch);
      reshuffled = true;
    }
    CardIdx c = s.deck.back();
    s.deck.pop_back();
    if (test(c)) {
      found = c;
      break;
    }
    revealed.push_back(c);
  }
  append_discard(s, revealed, kDiscardVisPublic);
  if (found != kNoCard) to_hand(s, p, found, true);
  return found;
}

}  // namespace sr

// ---- map facts (mapinfo.py) ------------------------------------------------------------------

namespace {

bool next_to_building(const Zoo& zoo, int cell) {
  for (int n : map_cell(cell).nbr) {
    if (n >= 0 && zoo.cell_owner[n] != kNoBuilding) return true;
  }
  return false;
}

// (connected, unconnected) counts of water or rock spaces.
std::pair<int, int> connected_terrain(const Zoo& zoo, Terrain t) {
  int total = 0, connected = 0;
  for (int c = 0; c < kMapCells; ++c) {
    if (zoo.cell(c).terrain != t) continue;
    ++total;
    connected += (zoo.cell_owner[c] != kNoBuilding || next_to_building(zoo, c));
  }
  return {connected, total - connected};
}

std::vector<int> empty_spaces(const Zoo& zoo) {
  std::vector<int> out;
  for (int c = 0; c < kMapCells; ++c) {
    if (zoo.cell(c).terrain == Terrain::kPlain && zoo.cell_owner[c] == kNoBuilding) out.push_back(c);
  }
  return out;
}

int connected_empty_border(const Zoo& zoo) {
  int n = 0;
  for (int c : empty_spaces(zoo)) n += map_cell(c).border && next_to_building(zoo, c);
  return n;
}

bool all_border_covered(const Zoo& zoo) {
  for (int c : empty_spaces(zoo)) {
    if (map_cell(c).border) return false;
  }
  return true;
}

std::pair<int, int> bonus_spaces(const Zoo& zoo) {
  int total = 0, connected = 0;
  for (int c : empty_spaces(zoo)) {
    if (zoo.cell(c).bonus == kPBNone) continue;
    ++total;
    connected += next_to_building(zoo, c);
  }
  return {connected, total - connected};
}

// ---- sponsor effects ---------------------------------------------------------------------------

int pid(CardIdx c) { return card(c).id; }

int distinct(const State& s, int p, bool continents, bool categories) {
  IconCounts have = icons(s.players[p]);
  int n = 0;
  if (categories) {
    for (int k = 0; k < kNumAnimalCategories; ++k) n += have[k] > 0;
    if (s.marine_worlds && have[kIcon_sea_animal] > 0) ++n;
  }
  if (continents) {
    for (int k = 0; k < kNumContinents; ++k) n += have[kContinentIcon0 + k] > 0;
  }
  return n;
}

void give_others_money(State& s, int p, int conservation) {
  for (int q = 0; q < kPlayers; ++q) {
    if (q != p) gain(s, q, EffectKind::kEffMoney, 2 * conservation);
  }
}

int own_icon(int id, EffectKind* kind, int* amount) {
  *amount = 1;
  switch (id) {
    case 202: *kind = EffectKind::kEffReputation; return kIcon_science;
    case 204: *kind = EffectKind::kEffConservation; return kIcon_science;
    case 243: *kind = EffectKind::kEffAppeal; *amount = 2; return kIcon_herbivore;
    case 244: *kind = EffectKind::kEffAppeal; *amount = 2; return kIcon_bird;
    case 245: *kind = EffectKind::kEffAppeal; *amount = 2; return kIcon_water;
    case 246: *kind = EffectKind::kEffAppeal; *amount = 2; return kIcon_rock;
    case 247: *kind = EffectKind::kEffAppeal; *amount = 2; return kIcon_primate;
    case 248: *kind = EffectKind::kEffXtoken; return kIcon_primate;
    default: return -1;
  }
}

int any_icon(int id, EffectKind* kind, int* amount) {
  switch (id) {
    case 208: *kind = EffectKind::kEffMoney; *amount = 2; return kIcon_science;
    case 236: *kind = EffectKind::kEffMoney; *amount = 3; return kIcon_primate;
    case 237: *kind = EffectKind::kEffMoney; *amount = 3; return kIcon_reptile;
    case 238: *kind = EffectKind::kEffMoney; *amount = 3; return kIcon_bird;
    case 239: *kind = EffectKind::kEffMoney; *amount = 3; return kIcon_predator;
    case 240: *kind = EffectKind::kEffMoney; *amount = 3; return kIcon_herbivore;
    case 251: *kind = EffectKind::kEffAppeal; *amount = 2; return kIcon_bear;
    case 266: *kind = EffectKind::kEffMoney; *amount = 3; return kIcon_sea_animal;
    case 275: *kind = EffectKind::kEffMoney; *amount = 2; return kIcon_pet;
    default: return -1;
  }
}

// The icon of the other icon triggers (free buildings, Pouch, Clever, card picks, Sun Bathing,
// Hunter, Okapi Stable, MW Mark / Increase Size / Expedition).
int effect_icon(int id) {
  switch (id) {
    case 210: return kIcon_americas;
    case 211: return kIcon_europe;
    case 213: return kIcon_asia;
    case 212: return kIcon_australia;
    case 214: return kIcon_africa;
    case 249: return kIcon_bird;
    case 250: return kIcon_reptile;
    case 252: return kIcon_predator;
    case 253: return kIcon_herbivore;
    case 268: return kIcon_europe;
    case 269: return kIcon_australia;
    case 270: return kIcon_sea_animal;
    default: return -1;
  }
}

int category_card_icon(int id) {
  switch (id) {
    case 231: return kIcon_primate;
    case 232: return kIcon_reptile;
    case 233: return kIcon_bird;
    case 234: return kIcon_predator;
    case 235: return kIcon_herbivore;
    default: return -1;
  }
}

bool okapi_playable(const State& s, int p) {
  const Player& pl = s.players[p];
  for (CardIdx c : pl.hand_cards()) {
    if (can_play_sponsor(s, p, c) && pl.money >= sr::sponsor_level(s, p, c)) return true;
  }
  return false;
}

void push_free_build(State& s, int p, BuildingKind kind, int size) {
  int fi = push(s, FrameKind::free_build, p);
  Frame& f = frame(s, fi);
  f.d[fd::free_build_n] = 1;
  f.d[fd::free_build_kinds] = static_cast<std::int16_t>(kind);
  f.d[fd::free_build_kinds + 1] = static_cast<std::int16_t>(size);
}

void free_build_trigger(State& s, int owner, int count, BuildingKind kind, int size) {
  const Player& pl = s.players[owner];
  for (int i = 0; i < count; ++i) {
    PlacementQuery q;
    q.kind = kind;
    q.size = size;
    q.build2 = pl.is_upgraded(kBuild);
    q.any_terrain = pl.in_zoo(card_by_id(219));
    if (!pl.zoo.legal_placements(q).empty()) push_free_build(s, owner, kind, size);
  }
}

}  // namespace

bool has_icon_trigger(CardIdx c) {
  switch (pid(c)) {
    case 202: case 204: case 208: case 210: case 211: case 212: case 213: case 214: case 236: case 237: case 238:
    case 239: case 240: case 243: case 244: case 245: case 246: case 247: case 248: case 249: case 250: case 251:
    case 252: case 253: case 262: case 266: case 268: case 269: case 270: case 275:
      return true;
    default:
      return false;
  }
}

void icon_trigger(State& s, CardIdx trigger, int owner, int p, const IconCounts& added, const std::vector<int>& new_icons,
                  Chance& ch) {
  int id = pid(trigger);
  EffectKind kind{};
  int amount = 0;
  if (int icon = any_icon(id, &kind, &amount); icon >= 0) {
    gain(s, owner, kind, amount * added[icon]);
    return;
  }
  if (p != owner) return;
  if (int icon = own_icon(id, &kind, &amount); icon >= 0) {
    gain(s, owner, kind, amount * added[icon]);
    return;
  }
  const int icon = effect_icon(id);
  switch (id) {
    case 210: free_build_trigger(s, owner, added[icon], BuildingKind::kKiosk, 1); return;
    case 211: free_build_trigger(s, owner, added[icon], BuildingKind::kEnclosure, 1); return;
    case 213: free_build_trigger(s, owner, added[icon], BuildingKind::kPavilion, 1); return;
    case 212:
      for (int i = 0; i < added[icon]; ++i) {
        if (s.players[owner].hand_size) {
          int fi = push(s, FrameKind::ab_pouch, owner);
          frame(s, fi).d[fd::left] = 1;
        }
      }
      return;
    case 214:  // Clever: after finishing the action (glossary; BGA resolves it then)
      for (int i = 0; i < added[icon]; ++i) {
        if (s.turn_depth > 0) {
          Frame f;
          f.kind = FrameKind::clever;
          f.player = static_cast<std::int8_t>(owner);
          after_finishing(s, f);
        } else {
          push(s, FrameKind::clever, owner);
        }
      }
      return;
    case 249:
      for (int i = 0; i < added[icon]; ++i) {
        std::vector<CardIdx> drawn;
        for (int k = 0; k < 2; ++k) drawn.push_back(draw_from_deck(s, ch));
        offer_pick(s, owner, drawn, 1);
      }
      return;
    case 250:
      for (int i = 0; i < added[icon]; ++i) {
        if (s.players[owner].hand_size) {
          int fi = push(s, FrameKind::ab_sun, owner);
          frame(s, fi).d[fd::left] = 2;
        }
      }
      return;
    case 252:
      for (int i = 0; i < added[icon]; ++i) hunter(s, owner, icons(s.players[owner])[kIcon_predator], ch);
      return;
    case 262: {
      int n = 0;
      for (int icon : new_icons) n += is_animal_category(icon) || (icon >= kContinentIcon0 && icon < kContinentIcon0 + kNumContinents);
      gain(s, owner, EffectKind::kEffAppeal, n);
      gain(s, owner, EffectKind::kEffMoney, 2 * n);
      return;
    }
    case 253: {
      if (!added[icon]) return;
      Player& me = s.players[owner];
      if (card_tokens_setdefault(me, trigger, sr::kOkapiTokens) > 0 && okapi_playable(s, owner)) {
        push(s, FrameKind::okapi_stable, owner);
      }
      return;
    }
    case 268:  // Conference on Europe: Mark per Europe icon played into own zoo
      if (added[icon] > 0) gain(s, owner, EffectKind::kEffMark, added[icon]);
      return;
    case 269:  // Conference on Australia: increase standard enclosure size by 1 per Australia icon
      for (int i = 0; i < added[icon]; ++i) mw::push_increase_size(s, owner);
      return;
    case 270:  // Marine Research Expedition: discard person sponsor -> +1 CP OR Scuba Dive 3
      for (int i = 0; i < added[icon]; ++i) mw::push_expedition(s, owner, ch);
      return;
    default:
      engine_error("icon trigger not implemented");
  }
}

IconTriggerSpec icon_trigger_spec(CardIdx c) {
  IconTriggerSpec t;
  if (!has_icon_trigger(c)) return t;
  const int id = pid(c);
  if ((t.icon = any_icon(id, &t.kind, &t.amount)) >= 0) {
    t.any_zoo = true;
  } else if ((t.icon = own_icon(id, &t.kind, &t.amount)) < 0) {
    t.icon = effect_icon(id);
    t.amount = 0;
    t.free_building = id == 210 || id == 211 || id == 213;
    t.card_pick = id == 249;
  }
  return t;
}

bool has_immediate(CardIdx c) {
  switch (pid(c)) {
    case 201: case 203: case 204: case 206: case 207: case 208: case 209: case 210: case 211: case 212: case 213:
    case 214: case 215: case 216: case 218: case 219: case 220: case 222: case 224: case 225: case 227: case 228:
    case 229: case 230: case 231: case 232: case 233: case 234: case 235: case 241: case 242: case 253: case 254:
    case 258: case 259: case 260: case 261: case 262: case 263: case 264:
    case 265: case 267: case 268: case 272: case 273: case 275: case 276: case 280:
      return true;
    default:
      return false;
  }
}

void immediate_effect(State& s, CardIdx c, int p) {
  Player& pl = s.players[p];
  int id = pid(c);
  if (int icon = category_card_icon(id); icon >= 0) {
    gain(s, p, EffectKind::kEffAppeal, icons(pl)[icon]);
    return;
  }
  auto animals = [&](bool (*test)(CardIdx)) {
    int n = 0;
    for (int i = 0; i < pl.n_zoo_cards; ++i) n += test(pl.zoo_cards[i]);
    return n;
  };
  switch (id) {
    case 201: case 254: gain(s, p, EffectKind::kEffCard, 1); return;
    case 216: gain(s, p, EffectKind::kEffWorker, 1); return;
    case 203: {
      const int u = pl.n_universities;
      gain(s, p, EffectKind::kEffMoney, u >= 3 ? 10 : u == 2 ? 5 : u == 1 ? 2 : 0);
      return;
    }
    case 204: gain(s, p, EffectKind::kEffMoney, 2 * icons(pl)[kIcon_science]); return;
    case 206: gain(s, p, EffectKind::kEffAppeal, 2 * pl.projects_supported()); return;
    case 209: case 224: case 225: gain(s, p, EffectKind::kEffXtoken, 1); return;
    case 210: gain(s, p, EffectKind::kEffAppeal, icons(pl)[kIcon_americas]); return;
    case 211: gain(s, p, EffectKind::kEffAppeal, icons(pl)[kIcon_europe]); return;
    case 212: gain(s, p, EffectKind::kEffAppeal, icons(pl)[kIcon_australia]); return;
    case 213: gain(s, p, EffectKind::kEffAppeal, icons(pl)[kIcon_asia]); return;
    case 214: gain(s, p, EffectKind::kEffAppeal, icons(pl)[kIcon_africa]); return;
    case 220: gain(s, p, EffectKind::kEffMoney, 3); return;
    case 228: gain(s, p, EffectKind::kEffMoney, 2 * animals(is_small)); return;
    case 229: gain(s, p, EffectKind::kEffAppeal, animals(is_small)); return;
    case 230: gain(s, p, EffectKind::kEffAppeal, 2 * animals(is_large)); return;
    case 261:
      gain(s, p, EffectKind::kEffConservation, 1);
      gain(s, p, EffectKind::kEffAppeal, 1);
      return;
    case 207: {
      int n = distinct(s, p, true, true) / 2;
      give_others_money(s, p, n);
      gain(s, p, EffectKind::kEffConservation, n);
      return;
    }
    case 222: {
      int n = std::min<int>(3, icons(pl)[kIcon_science]);
      give_others_money(s, p, n);
      gain(s, p, EffectKind::kEffConservation, n);
      return;
    }
    case 208: gain(s, p, EffectKind::kEffAppeal, icons(pl)[kIcon_science]); return;
    case 241: gain(s, p, EffectKind::kEffAppeal, icons(pl)[kIcon_water]); return;
    case 242: gain(s, p, EffectKind::kEffAppeal, 3 * (icons(pl)[kIcon_rock] / 2)); return;
    case 258: gain(s, p, EffectKind::kEffAppeal, connected_terrain(pl.zoo, Terrain::kWater).first); return;
    case 259: gain(s, p, EffectKind::kEffAppeal, connected_terrain(pl.zoo, Terrain::kRock).first); return;
    case 260: gain(s, p, EffectKind::kEffAppeal, connected_empty_border(pl.zoo)); return;
    case 264: gain(s, p, EffectKind::kEffAppeal, bonus_spaces(pl.zoo).first); return;
    case 262: gain(s, p, EffectKind::kEffMoney, 2 * distinct(s, p, true, true)); return;
    case 215: case 218:
      for (int b : sr::kBreeding) {
        if (sr::has(pl, b)) card_tokens_setdefault(pl, card_by_id(b), sr::kBreedingTokens);
      }
      return;
    case 219: {
      IconCounts have = icons(pl);
      gain(s, p, EffectKind::kEffMoney, 2 * (have[kIcon_water] + have[kIcon_rock]));
      return;
    }
    case 263: push_free_build(s, p, BuildingKind::kEnclosure, 5); return;
    case 227: push(s, FrameKind::waza_kind, p); return;
    case 253: card_tokens_setdefault(pl, c, sr::kOkapiTokens); return;
    // Marine Worlds Sponsors
    case 265: push_free_build(s, p, BuildingKind::kKiosk, 1); return;
    case 267: {
      int n = pl.zoo.count(BuildingKind::kKiosk) + pl.zoo.count(BuildingKind::kPavilion);
      gain(s, p, EffectKind::kEffAppeal, n >= 7 ? 5 : n >= 4 ? 3 : n >= 1 ? 1 : 0);
      return;
    }
    case 268: {
      int eu = icons(pl)[kIcon_europe];
      gain(s, p, EffectKind::kEffMoney, eu >= 5 ? 10 : eu >= 3 ? 5 : eu >= 1 ? 2 : 0);
      return;
    }
    case 272: push_free_build(s, p, BuildingKind::kEnclosure, 3); return;
    case 273: {  // Publications: may make 1 donation even without upgraded Association
      int base_cost = s.donations < kNumDonationCosts ? kDonationCosts[s.donations] : kDonationFinalCost;
      int cost = std::max(0, base_cost - static_cast<int>(icons(pl)[kIcon_science]));
      if (pl.money >= cost) {
        int fi = push(s, FrameKind::act_association, p);
        Frame& f = frame(s, fi);
        f.d[fd::assoc_strength] = 0;  // 0 = Publications donation only (not a real Assoc action)
        f.d[fd::assoc_remaining] = 0;
        f.d[fd::assoc_used] = 1;
        f.d[fd::assoc_donated] = 0;
        f.d[fd::assoc_side2] = 1;
      }
      return;
    }
    case 275: mw::push_search_pet(s, p); return;
    case 276: {  // Landscape Gardener: 1 appeal per prior pavilion + free pavilion (+1 appeal from pavilion itself)
      gain(s, p, EffectKind::kEffAppeal, pl.zoo.count(BuildingKind::kPavilion));
      push_free_build(s, p, BuildingKind::kPavilion, 1);
      return;
    }
    case 280:  // Reconstruction: no placement bonuses from now on; rearrange up to 3 buildings + free pav/kiosk
      pl.no_placement_bonuses = true;
      mw::push_reconstruction(s, p);
      return;
    default: engine_error("immediate effect not implemented");
  }
}

bool has_income(CardIdx c) {
  switch (pid(c)) {
    case 201: case 206: case 209: case 220: case 231: case 232: case 233: case 234: case 235: case 257:
    case 265: case 274: case 281:
      return true;
    default:
      return false;
  }
}

void income_effect(State& s, CardIdx c, int p) {
  const Player& pl = s.players[p];
  int id = pid(c);
  if (int icon = category_card_icon(id); icon >= 0) {
    int n = icons(pl)[icon];
    gain(s, p, EffectKind::kEffMoney, n >= 5 ? 9 : n >= 3 ? 6 : n >= 1 ? 3 : 0);
    return;
  }
  switch (id) {
    case 201: gain(s, p, EffectKind::kEffCard, 1); return;
    case 206: gain(s, p, EffectKind::kEffConservation, 1); return;
    case 209: gain(s, p, EffectKind::kEffXtoken, 1); return;
    case 220: gain(s, p, EffectKind::kEffMoney, 3); return;
    case 265: {  // Franchise Business: +1 money per kiosk all other players have
      int n = 0;
      for (int q = 0; q < kPlayers; ++q) {
        if (q != p) n += s.players[q].zoo.count(BuildingKind::kKiosk);
      }
      gain(s, p, EffectKind::kEffMoney, n);
      return;
    }
    case 274: gain(s, p, EffectKind::kEffAppeal, 1); return;
    case 281: gain(s, p, EffectKind::kEffMoney, pl.appeal / 10); return;
    case 257: {
      const Zoo& zoo = pl.zoo;
      int entrance = -1;
      for (int b = 0; b < zoo.n_buildings; ++b) {
        if (zoo.buildings[b].name == c) {
          entrance = b;
          break;
        }
      }
      if (entrance < 0) return;
      int n = 0;
      for (int a : zoo.adjacent_buildings(entrance)) {
        const Building& o = zoo.buildings[a];
        n += !(o.kind == BuildingKind::kEnclosure && !o.occupied);
      }
      gain(s, p, EffectKind::kEffMoney, 2 * n);
      return;
    }
    default: engine_error("income effect not implemented");
  }
}

// ---- build hooks -------------------------------------------------------------------------------

namespace {

void after_build_hooks_impl(State& s, int p, int building, Chance& ch, CellMask added_mask) {
  Player& pl = s.players[p];
  map_after_build(s, p, building, ch, added_mask);
  const Building& b = pl.zoo.buildings[building];
  const CellMask newly_covered = b.cells & added_mask;
  for (auto [id, terrain] : {std::pair<int, Terrain>{241, Terrain::kWater}, {242, Terrain::kRock}}) {
    if (!sr::has(pl, id)) continue;
    int n = 0;
    for (int c = 0; c < kMapCells; ++c) {
      if (!(newly_covered >> c & 1)) continue;
      bool near = false;
      for (int nb : map_cell(c).nbr) {
        if (nb < 0 || pl.zoo.cell(nb).terrain != terrain) continue;
        const int owner = pl.zoo.cell_owner[nb];
        bool ok = owner == kNoBuilding || (owner == building && (added_mask >> nb & 1));
        if (!ok && terrain == Terrain::kWater && owner != kNoBuilding) {
          const Building& b_nb = pl.zoo.buildings[owner];
          ok = b_nb.kind == BuildingKind::kUnique && b_nb.name != kNoCard && card(b_nb.name).id == 279;
        }
        near |= ok;
      }
      n += near;
    }
    gain(s, p, EffectKind::kEffMoney, n);
  }
  after_special_built(s, p, building);
  // Archaeologist (glossary 221): each border placement bonus covered brings another free placement
  // bonus of the player's choice, from the bonus spaces of the zoo not yet covered.
  if (sr::has(pl, 221) && !pl.no_placement_bonuses && !archaeologist_spaces(pl.zoo).empty()) {
    for (int c = 0; c < kMapCells; ++c) {
      if ((newly_covered >> c & 1) && pl.zoo.cell(c).bonus != kPBNone && map_cell(c).border) {
        push(s, FrameKind::ab_archaeologist, p);
      }
    }
  }
}

}  // namespace

void after_build_hooks(State& s, int p, int building, Chance& ch, CellMask added_mask) {
  after_build_hooks_impl(s, p, building, ch, added_mask);
}

std::vector<int> archaeologist_spaces(const Zoo& zoo) {
  std::vector<int> out;
  bool seen[kNumPlacementBonuses] = {};
  const CellMask covered = zoo.covered();
  for (int c = 0; c < kMapCells; ++c) {
    const PlacementBonus b = zoo.cell(c).bonus;
    // Artificial Intelligence's strength spaces conceal card slots; they are not placement bonuses.
    if (b == kPBNone || b == kPBStrength || (covered >> c & 1) || seen[b]) continue;
    seen[b] = true;  // spaces with the same bonus are the same choice
    out.push_back(c);
  }
  return out;
}

// ---- endgame -----------------------------------------------------------------------------------

namespace {

constexpr int kMaxEndgamePoints = 4;

void award(State& s, int p, int points) {
  if (points > 0) score(s, p, EffectKind::kEffConservation, std::min(points, kMaxEndgamePoints));
}

void threshold(State& s, int p, CardIdx c, int count) {
  const CardDef& d = card(c);
  if (s.marine_worlds) {
    int mw_pts = mw::final_scoring_thresholds(d.id, count);
    if (mw_pts >= 0) {
      award(s, p, std::min(mw_pts, kMaxEndgamePoints));
      return;
    }
  }
  int points = 0;
  for (int i = 0; i < d.n_scoring; ++i) {
    if (count >= d.scoring[i].threshold) points = d.scoring[i].conservation;
  }
  award(s, p, std::min(points, kMaxEndgamePoints));
}

// Canonical hex shape for F012 Designer Zoo (invariant to all 12 rotations & reflections).
std::vector<std::pair<int, int>> canonical_shape(CellMask cells) {
  std::vector<std::pair<int, int>> pts;
  for (int c = 0; c < kMapCells; ++c) {
    if ((cells >> c) & 1) pts.push_back({map_cell(c).q, map_cell(c).r});
  }
  std::vector<std::pair<int, int>> best;
  for (int refl = 0; refl < 2; ++refl) {
    auto cur = pts;
    if (refl) {
      for (auto& [q, r] : cur) std::swap(q, r);
    }
    for (int rot = 0; rot < 6; ++rot) {
      auto norm = cur;
      std::sort(norm.begin(), norm.end());
      if (!norm.empty()) {
        int q0 = norm[0].first, r0 = norm[0].second;
        for (auto& [q, r] : norm) {
          q -= q0;
          r -= r0;
        }
      }
      if (best.empty() || norm < best) best = norm;
      for (auto& [q, r] : cur) {
        int nq = q + r, nr = -q;
        q = nq;
        r = nr;
      }
    }
  }
  return best;
}

bool player_supported_base_project_icon(const State& s, int p, ProjIcon picon) {
  for (int i = 0; i < s.n_base_projects; ++i) {
    CardIdx pid_card = s.base_projects[i];
    if (card(pid_card).proj_icon != picon) continue;
    const ProjectTokens* t = s.tokens_of(pid_card);
    if (!t) continue;
    for (int k = 0; k < 3; ++k) {
      if (t->slot[k] == p) return true;
    }
  }
  return false;
}

void score_steps(State& s, int p, int have, std::initializer_list<std::pair<int, int>> steps) {
  for (auto [need, c] : steps) {
    if (have >= need) {
      score(s, p, EffectKind::kEffConservation, c);
      return;
    }
  }
}

}  // namespace

bool has_endgame(CardIdx c) {
  int id = pid(c);
  if (id >= 1 && id <= 17) return true;
  switch (id) {
    case 201: case 203: case 208: case 209: case 210: case 211: case 214: case 215: case 216: case 217: case 218:
    case 219: case 220: case 221: case 225: case 226: case 241: case 242: case 243: case 244: case 245: case 246:
    case 247: case 251: case 257: case 258: case 259: case 260: case 261: case 264: case 265: case 267: case 268:
    case 269: case 271: case 272: case 274: case 279: case 280: case 281:
      return true;
    default:
      return false;
  }
}

void endgame_effect(State& s, CardIdx c, int p) {
  const Player& pl = s.players[p];
  IconCounts have = icons(pl);
  int id = pid(c);
  auto count_cards = [&](bool (*test)(CardIdx)) {
    int n = 0;
    for (int i = 0; i < pl.n_zoo_cards; ++i) n += test(pl.zoo_cards[i]);
    return n;
  };
  EffectKind kind{};
  int amount = 0;
  switch (id) {
    case 1: threshold(s, p, c, count_cards(is_large)); return;
    case 2: threshold(s, p, c, count_cards(is_small)); return;
    case 3: threshold(s, p, c, have[kIcon_science]); return;
    case 4: {
      int n = (connected_terrain(pl.zoo, Terrain::kWater).second == 0) + (connected_terrain(pl.zoo, Terrain::kRock).second == 0) +
              all_border_covered(pl.zoo) + pl.zoo.is_fully_covered();
      award(s, p, n);
      return;
    }
    case 5: threshold(s, p, c, pl.projects_supported()); return;
    case 6: threshold(s, p, c, static_cast<int>(empty_spaces(pl.zoo).size())); return;
    case 7: threshold(s, p, c, pl.reputation); return;
    case 8: threshold(s, p, c, count_cards(is_sponsor)); return;
    case 9: {
      IconCounts theirs = icons(s.players[(p + kPlayers - 1) % kPlayers]);
      int more = 0;
      for (int k = 0; k < kNumAnimalCategories; ++k) more += have[k] > theirs[k];
      if (s.marine_worlds) more += have[kIcon_sea_animal] > theirs[kIcon_sea_animal];
      award(s, p, std::min(more, kMaxEndgamePoints));
      return;
    }
    case 10: threshold(s, p, c, have[kIcon_rock]); return;
    case 11: threshold(s, p, c, have[kIcon_water]); return;
    // Marine Worlds Final Scoring cards (012..017)
    case 12: {  // Designer Zoo: distinct building shapes
      std::vector<std::vector<std::pair<int, int>>> shapes;
      for (int b = 0; b < pl.zoo.n_buildings; ++b) {
        auto sh = canonical_shape(pl.zoo.buildings[b].cells);
        if (std::find(shapes.begin(), shapes.end(), sh) == shapes.end()) shapes.push_back(std::move(sh));
      }
      threshold(s, p, c, static_cast<int>(shapes.size()));
      return;
    }
    case 13: {  // Specialized Habitat Zoo: max continent icon without supported base project
      static constexpr ProjIcon kContPIcon[kNumContinents] = {
          ProjIcon::kPIcon_africa, ProjIcon::kPIcon_americas, ProjIcon::kPIcon_asia, ProjIcon::kPIcon_australia,
          ProjIcon::kPIcon_europe};
      int best = 0;
      for (int k = 0; k < kNumContinents; ++k) {
        if (!player_supported_base_project_icon(s, p, kContPIcon[k])) {
          best = std::max<int>(best, have[kContinentIcon0 + k]);
        }
      }
      threshold(s, p, c, best);
      return;
    }
    case 14: {  // Specialized Species Zoo: max animal category icon without supported base project
      static constexpr ProjIcon kCatPIcon[kNumAnimalCategories] = {
          ProjIcon::kPIcon_bird, ProjIcon::kPIcon_herbivore, ProjIcon::kPIcon_predator, ProjIcon::kPIcon_primate,
          ProjIcon::kPIcon_reptile, ProjIcon::kNone, ProjIcon::kNone};
      int best = 0;
      for (int k = 0; k < kNumAnimalCategories; ++k) {
        if (kCatPIcon[k] == ProjIcon::kNone || !player_supported_base_project_icon(s, p, kCatPIcon[k])) {
          best = std::max<int>(best, have[k]);
        }
      }
      if (s.marine_worlds && !player_supported_base_project_icon(s, p, ProjIcon::kPIcon_sea_animal)) {
        best = std::max<int>(best, have[kIcon_sea_animal]);
      }
      threshold(s, p, c, best);
      return;
    }
    case 15:  // Catered Picnic Areas: min(kiosks, pavilions)
      threshold(s, p, c, std::min(pl.zoo.count(BuildingKind::kKiosk), pl.zoo.count(BuildingKind::kPavilion)));
      return;
    case 16: {  // Accessible Zoo: total conditions printed on cards in zoo
      int total = 0;
      for (int i = 0; i < pl.n_zoo_cards; ++i) {
        const CardDef& d = card(pl.zoo_cards[i]);
        for (int r = 0; r < kNumReqs; ++r) total += d.req[r];
      }
      threshold(s, p, c, total);
      return;
    }
    case 17: {  // International Zoo: continents with more icons than neighbor (own partner zoos count as 2)
      IconCounts theirs = icons(s.players[(p + kPlayers - 1) % kPlayers]);
      int more = 0;
      for (int k = 0; k < kNumContinents; ++k) {
        int mine = have[kContinentIcon0 + k] + pl.partner_zoo_count(k);
        more += mine > theirs[kContinentIcon0 + k];
      }
      award(s, p, std::min(more, kMaxEndgamePoints));
      return;
    }
    case 201: score_steps(s, p, have[kIcon_science], {{6, 2}, {3, 1}}); return;
    case 251: score_steps(s, p, have[kIcon_bear], {{6, 2}, {3, 1}}); return;
    case 243: case 244: case 245: case 246: case 247:
      score_steps(s, p, have[own_icon(id, &kind, &amount)], {{6, 1}});
      return;
    case 208: case 261:
      if (distinct(s, p, false, true) >= 5) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 225: case 226:
      if (distinct(s, p, true, false) >= 5) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 215: case 218:
      if (pl.projects_supported() >= 5) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 241:
      if (connected_terrain(pl.zoo, Terrain::kWater).second == 0) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 242:
      if (connected_terrain(pl.zoo, Terrain::kRock).second == 0) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 217: case 257:
      if (pl.zoo.is_fully_covered()) score(s, p, EffectKind::kEffAppeal, 5);
      return;
    case 203: case 209:
      if (pl.n_universities >= 3) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 210: case 211: {
      int n = 0;
      for (int b = 0; b < pl.zoo.n_buildings; ++b) {
        const Building& o = pl.zoo.buildings[b];
        n += id == 210 ? o.kind == BuildingKind::kKiosk
                       : o.kind == BuildingKind::kEnclosure && o.size == 1 && o.occupied;
      }
      if (n >= 5) score(s, p, EffectKind::kEffConservation, 1);
      return;
    }
    case 214: score(s, p, EffectKind::kEffAppeal, pl.xtokens); return;
    case 216: case 220:
      if (pl.reputation >= 9) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 219: score(s, p, EffectKind::kEffAppeal, 2 * std::min({3, int{have[kIcon_water]}, int{have[kIcon_rock]}})); return;
    case 221: {
      bool covered = true;
      for (int c : empty_spaces(pl.zoo)) covered &= !map_cell(c).border;
      if (covered) score(s, p, EffectKind::kEffConservation, 1);
      return;
    }
    case 258: score(s, p, EffectKind::kEffConservation, connected_terrain(pl.zoo, Terrain::kWater).second / 2); return;
    case 259: score(s, p, EffectKind::kEffConservation, connected_terrain(pl.zoo, Terrain::kRock).second / 2); return;
    case 260: {  // Native Farm Animals: 1 CP per contiguous group of 6 empty buildable spaces
      CellMask rem = 0;
      for (int cell : empty_spaces(pl.zoo)) rem |= (CellMask{1} << cell);
      int cp = 0;
      while (rem) {
        int start = __builtin_ctzll(rem);
        CellMask q = CellMask{1} << start;
        CellMask comp = q;
        rem &= ~q;
        while (q) {
          CellMask nxt = neighbor_mask(q) & rem;
          comp |= nxt;
          rem &= ~nxt;
          q = nxt;
        }
        cp += __builtin_popcountll(comp) / 6;
      }
      score(s, p, EffectKind::kEffConservation, cp);
      return;
    }
    case 264: score(s, p, EffectKind::kEffConservation, bonus_spaces(pl.zoo).second / 2); return;
    // Marine Worlds Sponsors endgame
    case 265:
      if (pl.zoo.count(BuildingKind::kKiosk) >= 5) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 267: {  // Farm Cat: 1 CP per kiosk with >= 3 empty adjacent plain spaces (max 3)
      int n = 0;
      for (int b = 0; b < pl.zoo.n_buildings; ++b) {
        if (pl.zoo.buildings[b].kind != BuildingKind::kKiosk) continue;
        CellMask adj = neighbor_mask(pl.zoo.buildings[b].cells);
        int empty = 0;
        for (int cell = 0; cell < kMapCells; ++cell) {
          if (((adj >> cell) & 1) && pl.zoo.cell(cell).terrain == Terrain::kPlain &&
              pl.zoo.cell_owner[cell] == kNoBuilding) {
            ++empty;
          }
        }
        if (empty >= 3) ++n;
      }
      score(s, p, EffectKind::kEffConservation, std::min(3, n));
      return;
    }
    case 268:
      if (pl.donations_made >= 3) score(s, p, EffectKind::kEffConservation, 1);
      return;
    case 269:
      score(s, p, EffectKind::kEffAppeal, std::min<int>(5, pl.n_tucked));
      return;
    case 271: {  // Excavation Site: 1 CP if all placement bonuses on map are covered
      bool all_cov = true;
      const CellMask cov = pl.zoo.covered();
      for (int cell = 0; cell < kMapCells; ++cell) {
        PlacementBonus b = pl.zoo.cell(cell).bonus;
        if (b != kPBNone && b != kPBStrength && !((cov >> cell) & 1)) {
          all_cov = false;
          break;
        }
      }
      if (all_cov) score(s, p, EffectKind::kEffConservation, 1);
      return;
    }
    case 272: {  // Expansion Area: 1 CP if all border building spaces are covered
      bool covered = true;
      for (int cell : empty_spaces(pl.zoo)) covered &= !map_cell(cell).border;
      if (covered) score(s, p, EffectKind::kEffConservation, 1);
      return;
    }
    case 279: {  // Underwater Tunnel: +3 appeal for 1 adjacent aquarium, +5 for both
      int tunnel = -1;
      for (int b = 0; b < pl.zoo.n_buildings; ++b) {
        if (pl.zoo.buildings[b].name == c) {
          tunnel = b;
          break;
        }
      }
      if (tunnel < 0) return;
      int adj_aq = 0;
      for (int a : pl.zoo.adjacent_buildings(tunnel)) {
        if (is_aquarium(pl.zoo.buildings[a].kind)) ++adj_aq;
      }
      if (adj_aq >= 2) score(s, p, EffectKind::kEffAppeal, 5);
      else if (adj_aq == 1) score(s, p, EffectKind::kEffAppeal, 3);
      return;
    }
    case 280:
      if (pl.zoo.is_fully_covered()) score(s, p, EffectKind::kEffAppeal, 5);
      return;
    case 274: case 281: {  // Victory Column: 2 per zoo with more appeal; Arcade: 2 per zoo with less, at most 4
      int n = 0;
      for (int q = 0; q < kPlayers; ++q) {
        if (q != p) n += id == 274 ? s.players[q].appeal > pl.appeal : s.players[q].appeal < pl.appeal;
      }
      score(s, p, EffectKind::kEffAppeal, id == 274 ? 2 * n : std::min(2 * n, 4));
      return;
    }
    default: engine_error("endgame effect not implemented");
  }
}

std::pair<int, int> endgame_yield(State& scratch, CardIdx c, int p) {
  Player& pl = scratch.players[p];
  const auto appeal = pl.appeal, conservation = pl.conservation;
  endgame_effect(scratch, c, p);
  const std::pair<int, int> out{pl.appeal - appeal, pl.conservation - conservation};
  pl.appeal = appeal;
  pl.conservation = conservation;
  return out;
}

int break_income(const State& s, int p) {
  State x = s;
  Player& pl = x.players[p];
  const int before = pl.money;
  pl.money += appeal_income(pl.appeal) + pl.zoo.kiosk_income();
  token_income(x, p);
  for (int i = pl.n_zoo_cards - 1; i >= 0; --i) {
    if (has_income(pl.zoo_cards[i])) income_effect(x, pl.zoo_cards[i], p);
  }
  map_break_income(x, p);
  if (const int pack_money = total_map_break_money(pl) - map_break_money(pl); pack_money > 0) {
    gain(x, p, EffectKind::kEffMoney, pack_money);
  }
  return pl.money - before;
}

// ---- frames: Waza Special Assignment, Okapi Stable ------------------------------------------------

namespace {

void waza_options(State&, int, std::vector<Option>& out) {
  out.push_back(opt(Head::kind, kWazaSmall));
  out.push_back(opt(Head::kind, kWazaLarge));
}

void waza_apply(State& s, int fi, const Option& o, Chance& ch) {
  int p = frame(s, fi).player;
  pop(s, fi);
  card_tokens_set(s.players[p], card_by_id(227), o.a[0]);
  sr::reveal_until(s, p, o.a[0] == kWazaSmall ? is_small : is_large, ch);
}

void okapi_options(State& s, int fi, std::vector<Option>& out) {
  int p = frame(s, fi).player;
  if (okapi_stable_open(s, p)) out.push_back(opt(Head::yes));
  out.push_back(opt(Head::no));
}

void okapi_apply(State& s, int fi, const Option& o, Chance&) {
  int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head != Head::yes) return;
  CardIdx okapi = card_by_id(253);
  card_tokens_set(s.players[p], okapi, card_tokens_get(s.players[p], okapi) - 1);
  push(s, FrameKind::paid_sponsor, p);
}

}  // namespace

namespace {

void archaeologist_options(State& s, int fi, std::vector<Option>& out) {
  for (int c : archaeologist_spaces(s.players[frame(s, fi).player].zoo)) out.push_back(opt(Head::bonus, c));
  if (out.empty()) out.push_back(opt_skip());  // the last bonus space was covered meanwhile
}

void archaeologist_apply(State& s, int fi, const Option& o, Chance&) {
  const int p = frame(s, fi).player;
  pop(s, fi);
  if (o.head == Head::bonus) gain(s, p, placement_bonus_effect(s.players[p].zoo.cell(o.a[0]).bonus));
}

}  // namespace

bool okapi_stable_open(const State& s, int p) {
  return card_tokens_get(s.players[p], card_by_id(253)) > 0 && okapi_playable(s, p);
}

void register_sponsor_effect_frames() {
  register_choice(FrameKind::ab_archaeologist, archaeologist_options, archaeologist_apply);
  register_choice(FrameKind::waza_kind, waza_options, waza_apply);
  register_choice(FrameKind::okapi_stable, okapi_options, okapi_apply);
}

}  // namespace board_ai::arknova
