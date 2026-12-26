#include "tm_rules.h"

#include <algorithm>
#include <deque>
#include <stdexcept>
#include <vector>

#ifdef TM_DIFF_HOOK
namespace board_ai::terraformingmars {
static std::deque<std::vector<int>> g_tm_diff_reshuffle_queue;
void tm_diff_clear_reshuffles() { g_tm_diff_reshuffle_queue.clear(); }
void tm_diff_push_reshuffle(std::vector<int> deck_order) {
  g_tm_diff_reshuffle_queue.push_back(std::move(deck_order));
}
}  // namespace board_ai::terraformingmars
#endif

namespace board_ai::terraformingmars {

namespace {

inline std::size_t at(int i) noexcept { return static_cast<std::size_t>(i); }

inline int safe_map_id(const TMStateData& d) noexcept {
  return (d.map_id >= 0 && d.map_id < kNumMaps) ? static_cast<int>(d.map_id) : 0;
}

inline const auto& current_map(const TMStateData& d) noexcept {
  return kMaps[at(safe_map_id(d))];
}

inline bool is_hex_open(const TMStateData& d, int player, int h) noexcept {
  return d.hex_tile[at(h)] == kTileEmpty &&
         (d.land_claim[at(h)] < 0 || d.land_claim[at(h)] == player);
}

inline bool is_normal_land(const TMStateData& d, int h) noexcept {
  const auto& hx = current_map(d)[at(h)];
  return !hx.is_space && !hx.is_ocean_reserved && !hx.is_noctis;
}

inline int count_adj_cities(const TMStateData& d, int h) noexcept {
  int cnt = 0;
  for (int adj : current_map(d)[at(h)].neighbors) {
    if (adj >= 0 && is_city_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) {
      ++cnt;
    }
  }
  return cnt;
}

inline int count_adj_real_tiles(const TMStateData& d, int h) noexcept {
  int cnt = 0;
  for (int adj : current_map(d)[at(h)].neighbors) {
    if (adj >= 0 && is_real_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) {
      ++cnt;
    }
  }
  return cnt;
}

inline bool has_adj_own_tile(const TMStateData& d, int player, int h) noexcept {
  for (int adj : current_map(d)[at(h)].neighbors) {
    if (adj >= 0 && is_real_tile(static_cast<TMTileType>(d.hex_tile[at(adj)])) &&
        d.hex_owner[at(adj)] == player) {
      return true;
    }
  }
  return false;
}

inline bool has_adj_greenery(const TMStateData& d, int h) noexcept {
  for (int adj : current_map(d)[at(h)].neighbors) {
    if (adj >= 0 && is_greenery_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) {
      return true;
    }
  }
  return false;
}

inline bool map_has_volcanic(const TMStateData& d) noexcept {
  const auto& m = current_map(d);
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (m[at(h)].is_volcanic) return true;
  }
  return false;
}

inline bool map_has_noctis(const TMStateData& d) noexcept {
  const auto& m = current_map(d);
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (m[at(h)].is_noctis) return true;
  }
  return false;
}

inline int resolve_avail_mc(const TMStateData& d, int player,
                            int available_mc_after_cost) noexcept {
  if (available_mc_after_cost >= 0) return available_mc_after_cost;
  if (player < 0 || player >= d.num_players) return 0;
  int avail = static_cast<int>(d.res[at(player)][kStdMC]);
  if (d.corp_of[at(player)] == 3) {  // Helion
    avail += static_cast<int>(d.res[at(player)][kStdHeat]);
  }
  return avail;
}

inline bool can_afford_hex_cost(const TMStateData& d, int h, int avail_mc) noexcept {
  const int cost = static_cast<int>(current_map(d)[at(h)].place_cost_mc);
  return cost <= 0 || avail_mc >= cost;
}

void reshuffle_discard_into_deck(TMState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  int n = 0;
#ifdef TM_DIFF_HOOK
  if (!g_tm_diff_reshuffle_queue.empty()) {
    auto forced = std::move(g_tm_diff_reshuffle_queue.front());
    g_tm_diff_reshuffle_queue.pop_front();
    for (int c = 0; c < kNumProjectCards; ++c) {
      if (d.discard[at(c)] != 0) {
        d.discard[at(c)] = 0;
        tm_viz_reset_to_base(st, "discard", {c});
      }
    }
    d.discard_size = 0;
    n = std::min(static_cast<int>(forced.size()), kNumProjectCards);
    for (int i = 0; i < n; ++i) {
      d.deck[at(i)] = static_cast<std::int16_t>(forced[at(i)]);
    }
    for (int i = n; i < kNumProjectCards; ++i) d.deck[at(i)] = -1;
    for (int i = 0; i < kNumProjectCards; ++i) tm_viz_reset_to_base(st, "deck", {i});
    d.deck_size = static_cast<std::int16_t>(n);
    return;
  }
#endif
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.discard[at(c)] != 0) {
      d.deck[at(n++)] = static_cast<std::int16_t>(c);
      d.discard[at(c)] = 0;
      tm_viz_reset_to_base(st, "discard", {c});
    }
  }
  d.discard_size = 0;
  for (int i = n - 1; i > 0; --i) {
    const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(d.deck[at(i)], d.deck[at(j)]);
  }
  for (int i = n; i < kNumProjectCards; ++i) {
    d.deck[at(i)] = -1;
  }
  for (int i = 0; i < kNumProjectCards; ++i) {
    tm_viz_reset_to_base(st, "deck", {i});
  }
  d.deck_size = static_cast<std::int16_t>(n);
}

}  // namespace

void push_pending_op(TMState& st, const PendingOp& op) { st.push_op(op); }
PendingOp pop_pending_op(TMState& st) { return st.pop_op(); }

void add_card_to_hand(TMState& st, int player, int card_id) {
  if (player < 0 || player >= st.data.num_players) return;
  if (card_id < 0 || card_id >= kNumProjectCards) return;
  if (st.data.hand[at(player)][at(card_id)] == 0) {
    st.data.hand[at(player)][at(card_id)] = 1;
    ++st.data.hand_count[at(player)];
    tm_viz_reset_to_base(st, "hand", {player, card_id});
    tm_viz_reveal_slot_to(st, "hand", {player, card_id}, player);
  }
}

int draw_raw_card(TMState& st, std::mt19937_64& rng) {
  auto& d = st.data;
  if (d.deck_size <= 0) {
    if (d.discard_size <= 0) return -1;
    reshuffle_discard_into_deck(st, rng);
    if (d.deck_size <= 0) return -1;
  }
  const int idx = --d.deck_size;
  const int cid = static_cast<int>(d.deck[at(idx)]);
  d.deck[at(idx)] = -1;
  tm_viz_reset_to_base(st, "deck", {idx});
  return cid;
}

int draw_cards_to_hand(TMState& st, int player, int count, std::mt19937_64& rng) {
  int drawn = 0;
  for (int i = 0; i < count; ++i) {
    const int cid = draw_raw_card(st, rng);
    if (cid < 0) break;
    add_card_to_hand(st, player, cid);
    ++drawn;
  }
  return drawn;
}

void discard_card(TMState& st, int card_id) {
  if (card_id < 0 || card_id >= kNumProjectCards) return;
  auto& d = st.data;
  if (d.discard[at(card_id)] == 0) {
    d.discard[at(card_id)] = 1;
    ++d.discard_size;
    tm_viz_reset_to_base(st, "discard", {card_id});
  }
}

void discard_from_hand(TMState& st, int player, int card_id) {
  if (player < 0 || player >= st.data.num_players) return;
  if (card_id < 0 || card_id >= kNumProjectCards) return;
  auto& d = st.data;
  if (d.hand[at(player)][at(card_id)] != 0) {
    d.hand[at(player)][at(card_id)] = 0;
    --d.hand_count[at(player)];
    tm_viz_reset_to_base(st, "hand", {player, card_id});
    discard_card(st, card_id);
  }
}

int reveal_draw_peek(TMState& st, int player, int count, std::mt19937_64& rng) {
  if (player < 0 || player >= st.data.num_players) return 0;
  auto& d = st.data;
  d.draw_peek[at(player)].fill(-1);
  int drawn = 0;
  const int cap = std::min(count, kMaxPeekCards);
  for (int i = 0; i < cap; ++i) {
    const int cid = draw_raw_card(st, rng);
    if (cid < 0) break;
    d.draw_peek[at(player)][at(i)] = static_cast<std::int16_t>(cid);
    tm_viz_reset_to_base(st, "draw_peek", {player, i});
    tm_viz_reveal_slot_to(st, "draw_peek", {player, i}, player);
    ++drawn;
  }
  d.draw_peek_count[at(player)] = static_cast<std::int8_t>(drawn);
  return drawn;
}

int reveal_draw_by_tag(TMState& st, int player, TMTag tag, int count,
                       std::mt19937_64& rng) {
  if (player < 0 || player >= st.data.num_players || count <= 0) return 0;
  std::vector<int> revealed_other;
  int found = 0;
  while (found < count) {
    const int cid = draw_raw_card(st, rng);
    if (cid < 0) break;
    if (kCards[cid].tag_counts[at(static_cast<int>(tag))] > 0) {
      add_card_to_hand(st, player, cid);
      ++found;
    } else {
      revealed_other.push_back(cid);
    }
  }
  for (int cid : revealed_other) {
    discard_card(st, cid);
  }
  return found;
}

void gain_tr(TMState& st, int player, int steps) {
  if (player < 0 || player >= st.data.num_players || steps <= 0) return;
  st.data.tr[at(player)] = static_cast<std::int16_t>(st.data.tr[at(player)] + steps);
  st.data.terraformed_this_gen[at(player)] = 1;
}

void add_tr(TMState& st, int player, int delta) {
  if (player < 0 || player >= st.data.num_players) return;
  if (delta > 0) {
    gain_tr(st, player, delta);
  } else if (delta < 0) {
    const int cur = static_cast<int>(st.data.tr[at(player)]);
    st.data.tr[at(player)] = static_cast<std::int16_t>(std::max(0, cur + delta));
  }
}

bool can_reduce_prod(const TMStateData& d, int player, int res_type, int amount) noexcept {
  if (player < 0 || player >= d.num_players || res_type < 0 || res_type >= kNumStdRes) {
    return false;
  }
  const int min_prod = (res_type == kStdMC) ? -5 : 0;
  return static_cast<int>(d.prod[at(player)][at(res_type)]) - amount >= min_prod;
}

void add_prod(TMState& st, int player, int res_type, int delta) {
  if (player < 0 || player >= st.data.num_players || res_type < 0 || res_type >= kNumStdRes) {
    return;
  }
  const int min_prod = (res_type == kStdMC) ? -5 : 0;
  const int cur = static_cast<int>(st.data.prod[at(player)][at(res_type)]);
  st.data.prod[at(player)][at(res_type)] = static_cast<std::int16_t>(std::max(min_prod, cur + delta));
}

void add_res(TMState& st, int player, int res_type, int delta) {
  if (player < 0 || player >= st.data.num_players || res_type < 0 || res_type >= kNumStdRes) {
    return;
  }
  const int cur = static_cast<int>(st.data.res[at(player)][at(res_type)]);
  st.data.res[at(player)][at(res_type)] = static_cast<std::int16_t>(std::max(0, cur + delta));
}

void increase_temp(TMState& st, int player, int steps) {
  for (int i = 0; i < steps; ++i) {
    if (st.data.temp >= kMaxTemp) break;
    st.data.temp = static_cast<std::int8_t>(st.data.temp + kTempStep);
    gain_tr(st, player, 1);
    if (st.data.temp == -24 || st.data.temp == -20) {
      add_prod(st, player, kStdHeat, 1);
    } else if (st.data.temp == 0 && st.data.oceans < kMaxOceans &&
               has_legal_ocean_hex(st.data, player)) {
      PendingOp op;
      op.kind = PendingOpKind::kPlaceOcean;
      op.player = static_cast<std::int8_t>(player);
      op.card_id = -1;
      st.push_op(op);
    }
  }
}

void increase_oxy(TMState& st, int player, int steps) {
  for (int i = 0; i < steps; ++i) {
    if (st.data.oxy >= kMaxOxy) break;
    st.data.oxy = static_cast<std::int8_t>(st.data.oxy + 1);
    gain_tr(st, player, 1);
    if (st.data.oxy == 8) {
      increase_temp(st, player, 1);
    }
  }
}

void raise_temperature(TMState& st, int player, int steps) { increase_temp(st, player, steps); }
void raise_oxygen(TMState& st, int player, int steps) { increase_oxy(st, player, steps); }

bool is_card_in_play(const TMStateData& d, int player, int card_id) noexcept {
  if (card_id < 0 || card_id >= kNumProjectCards) return false;
  return d.played_by[at(card_id)] == player;
}

bool has_protected_habitats(const TMStateData& d, int player) noexcept {
  return is_card_in_play(d, player, 172);  // #173 Protected Habitats
}

int count_player_cities(const TMStateData& d, int player) noexcept {
  int cnt = 0;
  for (int h = 0; h < kNumTharsisHexes; ++h) {
    if (is_city_tile(static_cast<TMTileType>(d.hex_tile[at(h)])) && d.hex_owner[at(h)] == player) {
      ++cnt;
    }
  }
  return cnt;
}

int count_player_greeneries(const TMStateData& d, int player) noexcept {
  int cnt = 0;
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (is_greenery_tile(static_cast<TMTileType>(d.hex_tile[at(h)])) && d.hex_owner[at(h)] == player) {
      ++cnt;
    }
  }
  return cnt;
}

int count_all_cities(const TMStateData& d) noexcept {
  int cnt = 0;
  for (int h = 0; h < kNumTharsisHexes; ++h) {
    if (is_city_tile(static_cast<TMTileType>(d.hex_tile[at(h)]))) ++cnt;
  }
  return cnt;
}

int count_all_greeneries(const TMStateData& d) noexcept {
  int cnt = 0;
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (is_greenery_tile(static_cast<TMTileType>(d.hex_tile[at(h)]))) ++cnt;
  }
  return cnt;
}

int effective_tag_count(const TMStateData& d, int player, int tag, bool include_wild) noexcept {
  if (player < 0 || player >= d.num_players || tag < 0 || tag >= kNumTags) return 0;
  int cnt = static_cast<int>(d.tags[at(player)][at(tag)]);
  if (include_wild && tag != kTagWild && tag != kTagEvent) {
    cnt += static_cast<int>(d.tags[at(player)][kTagWild]);
  }
  return cnt;
}

bool has_all_tags_with_wild(const TMStateData& d, int player,
                            std::initializer_list<TMTag> required) noexcept {
  if (player < 0 || player >= d.num_players) return false;
  int missing = 0;
  for (TMTag t : required) {
    if (d.tags[at(player)][at(static_cast<int>(t))] <= 0) {
      ++missing;
    }
  }
  return static_cast<int>(d.tags[at(player)][kTagWild]) >= missing;
}

std::vector<int> legal_hexes_for_ocean(const TMStateData& d, int player,
                                       int available_mc_after_cost) {
  std::vector<int> out;
  const auto& m = current_map(d);
  const int avail = resolve_avail_mc(d, player, available_mc_after_cost);
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (m[at(h)].is_ocean_reserved && is_hex_open(d, player, h) &&
        can_afford_hex_cost(d, h, avail)) {
      out.push_back(h);
    }
  }
  return out;
}

std::vector<int> legal_hexes_for_greenery(const TMStateData& d, int player,
                                          GreeneryPlaceMode mode,
                                          int available_mc_after_cost) {
  if (mode == GreeneryPlaceMode::kOceanReserved) {
    return legal_hexes_for_ocean(d, player, available_mc_after_cost);
  }
  const int avail = resolve_avail_mc(d, player, available_mc_after_cost);
  std::vector<int> adj_own;
  std::vector<int> all_land;
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (is_normal_land(d, h) && is_hex_open(d, player, h) &&
        can_afford_hex_cost(d, h, avail)) {
      all_land.push_back(h);
      if (has_adj_own_tile(d, player, h)) {
        adj_own.push_back(h);
      }
    }
  }
  return adj_own.empty() ? all_land : adj_own;
}

std::vector<int> legal_hexes_for_city(const TMStateData& d, int player, CityPlaceMode mode,
                                      int available_mc_after_cost) {
  std::vector<int> out;
  const auto& m = current_map(d);
  const int avail = resolve_avail_mc(d, player, available_mc_after_cost);
  if (mode == CityPlaceMode::kNoctis) {
    if (map_has_noctis(d)) {
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (m[at(h)].is_noctis && is_hex_open(d, player, h) &&
            can_afford_hex_cost(d, h, avail)) {
          out.push_back(h);
        }
      }
      return out;
    }
    mode = CityPlaceMode::kNormal;
  }
  if (mode == CityPlaceMode::kLavaTube) {
    if (map_has_volcanic(d)) {
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        if (is_normal_land(d, h) && m[at(h)].is_volcanic && is_hex_open(d, player, h) &&
            can_afford_hex_cost(d, h, avail)) {
          out.push_back(h);
        }
      }
      return out;
    }
    mode = CityPlaceMode::kNormal;
  }
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (!is_normal_land(d, h) || !is_hex_open(d, player, h) ||
        !can_afford_hex_cost(d, h, avail)) {
      continue;
    }
    if (mode == CityPlaceMode::kNormal || mode == CityPlaceMode::kCapital) {
      if (count_adj_cities(d, h) == 0) out.push_back(h);
    } else if (mode == CityPlaceMode::kIsolated) {
      if (count_adj_real_tiles(d, h) == 0) out.push_back(h);
    } else if (mode == CityPlaceMode::kUrbanized) {
      if (count_adj_cities(d, h) >= 2) out.push_back(h);
    }
  }
  return out;
}

std::vector<int> legal_hexes_for_special(const TMStateData& d, int player, TilePlaceMode mode,
                                         int available_mc_after_cost) {
  std::vector<int> out;
  const auto& m = current_map(d);
  const int avail = resolve_avail_mc(d, player, available_mc_after_cost);
  const bool has_volcanic = map_has_volcanic(d);
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (!is_hex_open(d, player, h) || !can_afford_hex_cost(d, h, avail)) continue;
    const auto& hx = m[at(h)];
    switch (mode) {
      case TilePlaceMode::kLand:
        if (is_normal_land(d, h)) out.push_back(h);
        break;
      case TilePlaceMode::kOceanReserved:
        if (hx.is_ocean_reserved) out.push_back(h);
        break;
      case TilePlaceMode::kVolcanic:
        if (is_normal_land(d, h) && (!has_volcanic || hx.is_volcanic)) out.push_back(h);
        break;
      case TilePlaceMode::kIsolated:
        if (is_normal_land(d, h) && count_adj_real_tiles(d, h) == 0) out.push_back(h);
        break;
      case TilePlaceMode::kAdjGreenery:
        if (is_normal_land(d, h) && has_adj_greenery(d, h)) out.push_back(h);
        break;
      case TilePlaceMode::kAdjCity:
        if (is_normal_land(d, h) && count_adj_cities(d, h) > 0) out.push_back(h);
        break;
      case TilePlaceMode::kMiningArea:
        if (is_normal_land(d, h) && (hx.bonus_steel > 0 || hx.bonus_titanium > 0) &&
            has_adj_own_tile(d, player, h)) {
          out.push_back(h);
        }
        break;
      case TilePlaceMode::kMiningRights:
        if (is_normal_land(d, h) && (hx.bonus_steel > 0 || hx.bonus_titanium > 0)) {
          out.push_back(h);
        }
        break;
    }
  }
  return out;
}

std::vector<int> legal_hexes_for_land_claim(const TMStateData& d) {
  std::vector<int> out;
  for (int h = 0; h < kNumPlanetHexes; ++h) {
    if (is_normal_land(d, h) && d.hex_tile[at(h)] == kTileEmpty && d.land_claim[at(h)] < 0) {
      out.push_back(h);
    }
  }
  return out;
}

std::uint64_t compute_valid_hex_mask(const TMStateData& d, int player,
                                     PendingOpKind op_kind, int mode,
                                     int available_mc_after_cost) noexcept {
  std::uint64_t mask = 0;
  std::vector<int> hexes;
  switch (op_kind) {
    case PendingOpKind::kPlaceOcean:
      if (d.oceans < kMaxOceans) {
        hexes = legal_hexes_for_ocean(d, player, available_mc_after_cost);
      }
      break;
    case PendingOpKind::kPlaceGreenery:
      hexes = legal_hexes_for_greenery(d, player, static_cast<GreeneryPlaceMode>(mode),
                                       available_mc_after_cost);
      break;
    case PendingOpKind::kPlaceCity:
      hexes = legal_hexes_for_city(d, player, static_cast<CityPlaceMode>(mode),
                                   available_mc_after_cost);
      break;
    case PendingOpKind::kPlaceSpecialTile:
      hexes = legal_hexes_for_special(d, player, static_cast<TilePlaceMode>(mode),
                                      available_mc_after_cost);
      break;
    case PendingOpKind::kLandClaim:
      hexes = legal_hexes_for_land_claim(d);
      break;
    default:
      break;
  }
  for (int h : hexes) {
    if (h >= 0 && h < kNumMapHexes) {
      mask |= (std::uint64_t{1} << h);
    }
  }
  return mask;
}

bool has_legal_ocean_hex(const TMStateData& d, int player, int available_mc_after_cost) {
  return !legal_hexes_for_ocean(d, player, available_mc_after_cost).empty();
}

bool has_legal_greenery_hex(const TMStateData& d, int player, GreeneryPlaceMode mode,
                            int available_mc_after_cost) {
  return !legal_hexes_for_greenery(d, player, mode, available_mc_after_cost).empty();
}

bool has_legal_city_hex(const TMStateData& d, int player, CityPlaceMode mode,
                        int available_mc_after_cost) {
  return !legal_hexes_for_city(d, player, mode, available_mc_after_cost).empty();
}

bool has_legal_special_hex(const TMStateData& d, int player, TilePlaceMode mode,
                           int available_mc_after_cost) {
  return !legal_hexes_for_special(d, player, mode, available_mc_after_cost).empty();
}

void place_tile(TMState& st, int player, int hex_id, TMTileType tile,
                std::mt19937_64& rng, bool grant_bonuses) {
  if (player < 0 || player >= st.data.num_players) return;
  if (hex_id < 0 || hex_id >= kNumMapHexes) return;
  if (is_ocean_tile(tile) && st.data.oceans >= kMaxOceans) return;

  auto& d = st.data;
  d.hex_tile[at(hex_id)] = static_cast<std::int8_t>(tile);
  d.hex_owner[at(hex_id)] = is_ocean_tile(tile) ? -1 : static_cast<std::int8_t>(player);
  d.land_claim[at(hex_id)] = -1;

  const auto& hx = current_map(d)[at(hex_id)];
  if (grant_bonuses && !hx.is_space) {
    if (hx.bonus_steel > 0) add_res(st, player, kStdSteel, hx.bonus_steel);
    if (hx.bonus_titanium > 0) add_res(st, player, kStdTitanium, hx.bonus_titanium);
    if (hx.bonus_plant > 0) add_res(st, player, kStdPlant, hx.bonus_plant);
    if (hx.bonus_heat > 0) add_res(st, player, kStdHeat, hx.bonus_heat);
    if (hx.bonus_card > 0) draw_cards_to_hand(st, player, hx.bonus_card, rng);
    if (d.corp_of[at(player)] == 6 && (hx.bonus_steel > 0 || hx.bonus_titanium > 0)) {
      add_prod(st, player, kStdSteel, 1);  // Mining Guild
    }
    int adj_oceans = 0;
    for (int adj : hx.neighbors) {
      if (adj >= 0 && is_ocean_tile(static_cast<TMTileType>(d.hex_tile[at(adj)]))) {
        ++adj_oceans;
      }
    }
    if (adj_oceans > 0) add_res(st, player, kStdMC, 2 * adj_oceans);
  }

  if (grant_bonuses && !hx.is_space) {
    if (hx.bonus_temp > 0 && d.temp < kMaxTemp) {
      st.push_op(PendingOp{PendingOpKind::kBonusTemp, static_cast<std::int8_t>(player),
                           -1, static_cast<std::int16_t>(hx.place_cost_mc), 0, 0});
    }
    if (hx.bonus_ocean > 0 && d.oceans < kMaxOceans) {
      st.push_op(PendingOp{PendingOpKind::kBonusOcean, static_cast<std::int8_t>(player),
                           -1, static_cast<std::int16_t>(hx.place_cost_mc), 0, 0});
    }
  }

  if (is_ocean_tile(tile)) {
    if (d.op_top > 0 &&
        static_cast<PendingOpKind>(d.op_kind[at(d.op_top - 1)]) == PendingOpKind::kFloodingPenalty) {
      d.op_param1[at(d.op_top - 1)] = static_cast<std::int16_t>(hex_id + 1);
    }
    ++d.oceans;
    gain_tr(st, player, 1);
    for (int q = 0; q < d.num_players; ++q) {
      if (is_card_in_play(d, q, 22)) add_res(st, q, kStdPlant, 2);  // #023 Arctic Algae
    }
  } else if (is_greenery_tile(tile)) {
    increase_oxy(st, player, 1);
    if (is_card_in_play(d, player, 146)) {
      ++d.card_res[146];  // #147 Herbivores
    }
  } else if (is_city_tile(tile)) {
    for (int q = 0; q < d.num_players; ++q) {
      if (is_card_in_play(d, q, 37)) add_res(st, q, kStdMC, 2);   // #038 Rover Construction
      if (is_card_in_play(d, q, 171)) ++d.card_res[171];           // #172 Pets
      if (is_card_in_play(d, q, 199)) add_prod(st, q, kStdMC, 1);  // #200 Immigrant City
      if (d.corp_of[at(q)] == 10) {                                // Tharsis Republic
        if (q == player) add_res(st, q, kStdMC, 3);
        if (!hx.is_space) add_prod(st, q, kStdMC, 1);
      }
    }
  } else if (tile == kTileMiningArea || tile == kTileMiningRights) {
    if (hx.bonus_titanium > 0) {
      add_prod(st, player, kStdTitanium, 1);
    } else if (hx.bonus_steel > 0) {
      add_prod(st, player, kStdSteel, 1);
    }
  }
}

int steel_value(const TMStateData& d, int player) noexcept {
  return 2 + (is_card_in_play(d, player, 70) ? 1 : 0);  // #071 Advanced Alloys
}

int titanium_value(const TMStateData& d, int player) noexcept {
  int val = 3;
  if (is_card_in_play(d, player, 70)) ++val;  // #071 Advanced Alloys
  if (player >= 0 && player < d.num_players && d.corp_of[at(player)] == 8) ++val;  // PhoboLog
  return val;
}

int compute_card_discount(const TMStateData& d, int player, int card_id) noexcept {
  if (player < 0 || player >= d.num_players || card_id < 0 || card_id >= kNumProjectCards) {
    return 0;
  }
  const auto& card = kCards[card_id];
  int disc = static_cast<int>(d.indentured_discount[at(player)]);
  if (d.free_card_play_flag == 2 && d.current_player == player) {
    disc += 25;  // #P11 Eccentric Sponsor
  }
  const int corp = d.corp_of[at(player)];
  if (corp >= 0 && corp < kNumCorporations) {
    disc += static_cast<int>(card.tag_counts[kTagEarth]) * static_cast<int>(kCorps[corp].discount_earth);
    disc += static_cast<int>(card.tag_counts[kTagPower]) * static_cast<int>(kCorps[corp].discount_power);
    disc += static_cast<int>(card.tag_counts[kTagBuilding]) * static_cast<int>(kCorps[corp].discount_building);
    disc += static_cast<int>(card.tag_counts[kTagScience]) * static_cast<int>(kCorps[corp].discount_science);
  }
  for (int c = 0; c < kNumProjectCards; ++c) {
    if (d.played_by[at(c)] != player) continue;
    disc += static_cast<int>(kCards[c].discount_all);
    if (c == 93) {  // #094 Mass Converter: per: 'card' (once per space-tagged card)
      if (card.tag_counts[kTagSpace] > 0) disc += static_cast<int>(kCards[c].discount_space);
    } else {
      disc += static_cast<int>(card.tag_counts[kTagSpace]) * static_cast<int>(kCards[c].discount_space);
    }
    disc += static_cast<int>(card.tag_counts[kTagEarth]) * static_cast<int>(kCards[c].discount_earth);
    disc += static_cast<int>(card.tag_counts[kTagPower]) * static_cast<int>(kCards[c].discount_power);
    disc += static_cast<int>(card.tag_counts[kTagBuilding]) * static_cast<int>(kCards[c].discount_building);
    disc += static_cast<int>(card.tag_counts[kTagScience]) * static_cast<int>(kCards[c].discount_science);
  }
  return disc;
}

bool can_afford_mc_or_heat(const TMStateData& d, int player, int mc_cost) noexcept {
  if (mc_cost <= 0) return true;
  if (player < 0 || player >= d.num_players) return false;
  int avail = static_cast<int>(d.res[at(player)][kStdMC]);
  if (d.corp_of[at(player)] == 3) {  // Helion
    avail += static_cast<int>(d.res[at(player)][kStdHeat]);
  }
  return avail >= mc_cost;
}

int max_payable_for_card(const TMStateData& d, int player,
                         bool allow_steel, bool allow_titanium,
                         bool allow_microbe) noexcept {
  if (player < 0 || player >= d.num_players) return 0;
  int avail = static_cast<int>(d.res[at(player)][kStdMC]);
  if (d.corp_of[at(player)] == 3) {  // Helion
    avail += static_cast<int>(d.res[at(player)][kStdHeat]);
  }
  if (allow_steel) {
    avail += static_cast<int>(d.res[at(player)][kStdSteel]) * steel_value(d, player);
  }
  if (allow_titanium) {
    avail += static_cast<int>(d.res[at(player)][kStdTitanium]) * titanium_value(d, player);
  }
  if (allow_microbe && is_card_in_play(d, player, 211)) {  // #P39 Psychrophiles
    avail += static_cast<int>(d.card_res[211]) * 2;
  }
  return avail;
}

bool can_afford_cost(const TMStateData& d, int player, int cost,
                     bool allow_steel, bool allow_titanium,
                     bool allow_microbe) noexcept {
  if (cost <= 0) return true;
  return max_payable_for_card(d, player, allow_steel, allow_titanium, allow_microbe) >= cost;
}

bool can_afford_card(const TMState& st, int player, int card_id) noexcept {
  if (card_id < 0 || card_id >= kNumProjectCards) return false;
  const int disc = compute_card_discount(st.data, player, card_id);
  const int net_cost = std::max(0, static_cast<int>(kCards[card_id].cost) - disc);
  const bool allow_steel = kCards[card_id].tag_counts[kTagBuilding] > 0;
  const bool allow_ti = kCards[card_id].tag_counts[kTagSpace] > 0;
  const bool allow_microbe = kCards[card_id].tag_counts[kTagPlant] > 0 &&
                             is_card_in_play(st.data, player, 211) &&
                             st.data.card_res[211] > 0;
  return can_afford_cost(st.data, player, net_cost, allow_steel, allow_ti, allow_microbe);
}

void start_payment(TMState& st, int player, int cost, bool allow_steel,
                   bool allow_titanium, const PendingOp& next_op,
                   bool allow_microbe, int reserve_heat) {
  auto& d = st.data;
  if (cost <= 0) {
    st.push_op(next_op);
    return;
  }
  const bool can_steel = allow_steel && d.res[at(player)][kStdSteel] > 0;
  const bool can_ti = allow_titanium && d.res[at(player)][kStdTitanium] > 0;
  const bool can_heat = (d.corp_of[at(player)] == 3) &&
                        static_cast<int>(d.res[at(player)][kStdHeat]) > reserve_heat;
  const bool can_microbe = allow_microbe && is_card_in_play(d, player, 211) &&
                           d.card_res[211] > 0;
  if (!can_steel && !can_ti && !can_heat && !can_microbe) {
    add_res(st, player, kStdMC, -cost);
    st.push_op(next_op);
    return;
  }
  d.pay_rem = static_cast<std::int16_t>(cost);
  d.pay_min_res = 0;
  d.pay_allow_steel = allow_steel ? 1 : 0;
  d.pay_allow_titanium = allow_titanium ? 1 : 0;
  d.pay_allow_heat = can_heat ? 1 : 0;
  d.pay_allow_microbe = can_microbe ? 1 : 0;
  d.pay_steel_used = 0;
  d.pay_titanium_used = 0;
  d.pay_heat_used = 0;
  d.pay_microbe_used = 0;
  st.push_op(next_op);
  d.phase = kPhasePay;
  d.current_player = static_cast<std::int8_t>(player);
}

int milestone_cost(const TMStateData& /*d*/) noexcept { return 8; }

int milestone_progress(const TMStateData& d, int player, int milestone_id) noexcept {
  if (player < 0 || player >= d.num_players) return 0;
  if (milestone_id < 0 || milestone_id >= kMilestonesCount) return 0;
  const int mid = safe_map_id(d);
  const auto& m = kMaps[at(mid)];
  const TMMilestoneKind kind = kMapMilestones[at(mid)][at(milestone_id)].kind;
  switch (kind) {
    case TMMilestoneKind::kMsTerraformer:
      return static_cast<int>(d.tr[at(player)]);
    case TMMilestoneKind::kMsMayor:
      return count_player_cities(d, player);
    case TMMilestoneKind::kMsGardener:
      return count_player_greeneries(d, player);
    case TMMilestoneKind::kMsBuilder:
      return effective_tag_count(d, player, kTagBuilding, true);
    case TMMilestoneKind::kMsPlanner:
      return static_cast<int>(d.hand_count[at(player)]);
    case TMMilestoneKind::kMsGeneralist: {
      const int req = (d.opt_corporate_era != 0) ? 1 : 2;
      int cnt = 0;
      for (int r = 0; r < kNumStdRes; ++r) {
        if (static_cast<int>(d.prod[at(player)][at(r)]) >= req) ++cnt;
      }
      return cnt;
    }
    case TMMilestoneKind::kMsSpecialist: {
      int best = static_cast<int>(d.prod[at(player)][0]);
      for (int r = 1; r < kNumStdRes; ++r) {
        best = std::max(best, static_cast<int>(d.prod[at(player)][at(r)]));
      }
      return best;
    }
    case TMMilestoneKind::kMsEcologist:
      return static_cast<int>(d.tags[at(player)][kTagPlant]) +
             static_cast<int>(d.tags[at(player)][kTagMicrobe]) +
             static_cast<int>(d.tags[at(player)][kTagAnimal]) +
             static_cast<int>(d.tags[at(player)][kTagWild]);
    case TMMilestoneKind::kMsTycoon: {
      int cnt = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.played_by[at(c)] == player && kCards[c].type != TMCardType::kEvent) ++cnt;
      }
      return cnt;
    }
    case TMMilestoneKind::kMsLegend:
      return static_cast<int>(d.event_count[at(player)]);
    case TMMilestoneKind::kMsDiversifier: {
      // Count distinct non-Event/non-Wild persistent tags (0..9), then add Wild tags (capped at 10).
      int distinct = 0;
      for (int t = 0; t < kTagEvent; ++t) {
        if (d.tags[at(player)][at(t)] > 0) ++distinct;
      }
      return std::min(static_cast<int>(kTagEvent),
                      distinct + static_cast<int>(d.tags[at(player)][kTagWild]));
    }
    case TMMilestoneKind::kMsTactician: {
      int cnt = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.played_by[at(c)] == player && kCards[c].type != TMCardType::kEvent &&
            kCards[c].req.type != TMReqType::kReqNone) {
          ++cnt;
        }
      }
      return cnt;
    }
    case TMMilestoneKind::kMsPolarExplorer: {
      int cnt = 0;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        const auto t = static_cast<TMTileType>(d.hex_tile[at(h)]);
        if (is_real_tile(t) && !is_ocean_tile(t) && d.hex_owner[at(h)] == player &&
            !m[at(h)].is_space && m[at(h)].r >= 3) {
          ++cnt;
        }
      }
      return cnt;
    }
    case TMMilestoneKind::kMsEnergizer:
      return static_cast<int>(d.prod[at(player)][kStdEnergy]);
    case TMMilestoneKind::kMsRimSettler:
      return effective_tag_count(d, player, kTagJovian, true);
    case TMMilestoneKind::kMsAgronomist:
      return effective_tag_count(d, player, kTagPlant, true);
    case TMMilestoneKind::kMsEngineer:
      return static_cast<int>(d.prod[at(player)][kStdEnergy]) +
             static_cast<int>(d.prod[at(player)][kStdHeat]);
    case TMMilestoneKind::kMsSpacefarer:
      return effective_tag_count(d, player, kTagSpace, true);
    case TMMilestoneKind::kMsGeologist: {
      int cnt = 0;
      for (int h = 0; h < kNumPlanetHexes; ++h) {
        const auto t = static_cast<TMTileType>(d.hex_tile[at(h)]);
        if (!is_real_tile(t) || is_ocean_tile(t) || d.hex_owner[at(h)] != player) continue;
        bool on_or_adj_volc = m[at(h)].is_volcanic;
        if (!on_or_adj_volc) {
          for (int adj : m[at(h)].neighbors) {
            if (adj >= 0 && m[at(adj)].is_volcanic) {
              on_or_adj_volc = true;
              break;
            }
          }
        }
        if (on_or_adj_volc) ++cnt;
      }
      return cnt;
    }
    case TMMilestoneKind::kMsFarmer: {
      int cnt = 0;
      for (int c = 0; c < kNumProjectCards; ++c) {
        if (d.played_by[at(c)] == player &&
            (kCards[c].holds_res == TMResType::kResAnimal ||
             kCards[c].holds_res == TMResType::kResMicrobe)) {
          cnt += static_cast<int>(d.card_res[at(c)]);
        }
      }
      return cnt;
    }
  }
  return 0;
}

bool can_claim_milestone(const TMStateData& d, int player, int milestone_id) noexcept {
  if (milestone_id < 0 || milestone_id >= kMilestonesCount) return false;
  if (d.milestones_claimed_count >= kMaxMilestonesClaimed) return false;
  if (d.milestone_owner[at(milestone_id)] >= 0) return false;
  if (!can_afford_mc_or_heat(d, player, milestone_cost(d))) return false;
  const int mid = safe_map_id(d);
  const auto& def = kMapMilestones[at(mid)][at(milestone_id)];
  const int target = (def.kind == TMMilestoneKind::kMsGeneralist)
                         ? 6
                         : static_cast<int>(def.threshold);
  return milestone_progress(d, player, milestone_id) >= target;
}

void claim_milestone(TMState& st, int player, int milestone_id) {
  if (!can_claim_milestone(st.data, player, milestone_id)) return;
  st.data.milestone_owner[at(milestone_id)] = static_cast<std::int8_t>(player);
  ++st.data.milestones_claimed_count;
}

int award_cost(const TMStateData& d) noexcept {
  switch (d.awards_funded_count) {
    case 0: return 8;
    case 1: return 14;
    case 2: return 20;
    default: return 999;
  }
}

bool can_fund_award(const TMStateData& d, int player, int award_id) noexcept {
  if (award_id < 0 || award_id >= kAwardsCount) return false;
  if (d.awards_funded_count >= kMaxAwardsFunded) return false;
  if (d.award_funded_by[at(award_id)] >= 0) return false;
  return can_afford_mc_or_heat(d, player, award_cost(d));
}

void fund_award(TMState& st, int player, int award_id) {
  if (!can_fund_award(st.data, player, award_id)) return;
  st.data.award_funded_by[at(award_id)] = static_cast<std::int8_t>(player);
  ++st.data.awards_funded_count;
}

void fund_award_free(TMState& st, int player, int award_id) {
  auto& d = st.data;
  if (award_id < 0 || award_id >= kAwardsCount) return;
  if (d.awards_funded_count >= kMaxAwardsFunded) return;
  if (d.award_funded_by[at(award_id)] >= 0) return;
  d.award_funded_by[at(award_id)] = static_cast<std::int8_t>(player);
  ++d.awards_funded_count;
}

int standard_project_cost(const TMStateData& d, int player, ActionId stan_proj_action) noexcept {
  switch (stan_proj_action) {
    case kActStanSellPatents: return 0;
    case kActStanPowerPlant: {
      int disc = 0;
      if (player >= 0 && player < d.num_players && d.corp_of[at(player)] >= 0) {
        disc = static_cast<int>(kCorps[d.corp_of[at(player)]].discount_power);
      }
      return std::max(0, 11 - disc);
    }
    case kActStanAsteroid: return 14;
    case kActStanAquifer: return 18;
    case kActStanGreenery: return 23;
    case kActStanCity: return 25;
    default: return 999;
  }
}

bool can_play_standard_project(const TMStateData& d, int player, ActionId stan_proj_action) noexcept {
  if (player < 0 || player >= d.num_players) return false;
  if (stan_proj_action < kActStanSellPatents || stan_proj_action > kActStanCity) return false;
  const int cost = standard_project_cost(d, player, stan_proj_action);
  const int avail_after = resolve_avail_mc(d, player, -1) - cost;
  if (avail_after < 0) return false;
  switch (stan_proj_action) {
    case kActStanSellPatents: return d.hand_count[at(player)] > 0;
    case kActStanPowerPlant:
    case kActStanAsteroid:
    case kActStanAquifer: return true;
    case kActStanGreenery: return has_legal_greenery_hex(d, player, GreeneryPlaceMode::kNormal, avail_after);
    case kActStanCity: return has_legal_city_hex(d, player, CityPlaceMode::kNormal, avail_after);
    default: return false;
  }
}

void on_standard_project_triggers(TMState& st, int player, ActionId stan_proj_action) {
  if (player < 0 || player >= st.data.num_players) return;
  if (stan_proj_action != kActStanSellPatents && is_card_in_play(st.data, player, 155)) {
    add_res(st, player, kStdMC, 3);  // #156 Standard Technology
  }
  if (st.data.corp_of[at(player)] == 1 &&
      (stan_proj_action == kActStanGreenery || stan_proj_action == kActStanCity)) {
    add_res(st, player, kStdMC, 4);  // CrediCor (base cost >= 20)
  }
}

void apply_standard_project_effect(TMState& st, int player, ActionId stan_proj_action,
                                   std::mt19937_64& /*rng*/) {
  on_standard_project_triggers(st, player, stan_proj_action);
  PendingOp op;
  op.player = static_cast<std::int8_t>(player);
  op.card_id = -1;
  switch (stan_proj_action) {
    case kActStanSellPatents:
      op.kind = PendingOpKind::kSellPatents;
      st.push_op(op);
      break;
    case kActStanPowerPlant:
      add_prod(st, player, kStdEnergy, 1);
      break;
    case kActStanAsteroid:
      increase_temp(st, player, 1);
      break;
    case kActStanAquifer:
      op.kind = PendingOpKind::kPlaceOcean;
      st.push_op(op);
      break;
    case kActStanGreenery:
      op.kind = PendingOpKind::kPlaceGreenery;
      op.param0 = static_cast<std::int16_t>(GreeneryPlaceMode::kNormal);
      st.push_op(op);
      break;
    case kActStanCity:
      add_prod(st, player, kStdMC, 1);
      op.kind = PendingOpKind::kPlaceCity;
      op.param0 = static_cast<std::int16_t>(CityPlaceMode::kNormal);
      st.push_op(op);
      break;
    default:
      break;
  }
}

namespace {

void trigger_tag_effects(TMState& st, int player,
                         const std::array<std::uint8_t, kNumTags>& tag_counts,
                         int source_card_id, TMResType holds_res,
                         std::mt19937_64& rng) {
  auto& d = st.data;
  const int earth = static_cast<int>(tag_counts[kTagEarth]);
  if (earth > 0 && d.corp_of[at(player)] == 13) {  // Point Luna
    draw_cards_to_hand(st, player, earth, rng);
  }
  const int jovian = static_cast<int>(tag_counts[kTagJovian]);
  if (jovian > 0) {
    for (int q = 0; q < d.num_players; ++q) {
      if (d.corp_of[at(q)] == 7) add_prod(st, q, kStdMC, jovian);  // Saturn Systems
    }
  }
  const int bio_pa = static_cast<int>(tag_counts[kTagPlant]) +
                     static_cast<int>(tag_counts[kTagAnimal]);
  const int bio_all = bio_pa + static_cast<int>(tag_counts[kTagMicrobe]);
  if (bio_pa > 0 && is_card_in_play(d, player, 127)) {
    d.card_res[127] = static_cast<std::int16_t>(d.card_res[127] + bio_pa);  // #128 Ecological Zone
  }
  if (bio_all > 0 && is_card_in_play(d, player, 130)) {
    d.card_res[130] = static_cast<std::int16_t>(d.card_res[130] + bio_all);  // #131 Decomposers
  }
  if (bio_all > 0 && is_card_in_play(d, player, 73)) {  // #074 Viral Enhancers
    if (source_card_id >= 0 &&
        (holds_res == TMResType::kResAnimal || holds_res == TMResType::kResMicrobe)) {
      for (int i = 0; i < bio_all; ++i) {
        st.push_op(PendingOp{PendingOpKind::kViralEnhancersTrigger,
                             static_cast<std::int8_t>(player),
                             static_cast<std::int16_t>(source_card_id), 0, 0, 0});
      }
    } else {
      add_res(st, player, kStdPlant, bio_all);
    }
  }
  const int sci = static_cast<int>(tag_counts[kTagScience]);
  if (sci > 0 && is_card_in_play(d, player, 72)) {  // #073 Mars University
    for (int i = 0; i < sci; ++i) {
      st.push_op(PendingOp{PendingOpKind::kDiscardHand,
                           static_cast<std::int8_t>(player), 72, 1, 1, 0});
    }
  }
  if (sci > 0 && is_card_in_play(d, player, 184)) {  // #185 Olympus Conference
    for (int i = 0; i < sci; ++i) {
      if (i == 0 && d.card_res[184] == 0) {
        ++d.card_res[184];
      } else {
        st.push_op(PendingOp{PendingOpKind::kOlympusConfTrigger,
                             static_cast<std::int8_t>(player), 184, 0, 0, 0});
      }
    }
  }
}

void trigger_on_card_played_impl(TMState& st, int player, int card_id,
                                 std::mt19937_64& rng) {
  if (player < 0 || player >= st.data.num_players || card_id < 0 || card_id >= kNumProjectCards) {
    return;
  }
  auto& d = st.data;
  const auto& card = kCards[card_id];
  if (d.corp_of[at(player)] == 1 && card.cost >= 20) {
    st.push_op(PendingOp{PendingOpKind::kDeferredGainMC, static_cast<std::int8_t>(player),
                         static_cast<std::int16_t>(card_id), 4, 0, 0});  // CrediCor
  }
  if (d.corp_of[at(player)] == 17 &&
      (card.vp.type != TMVpType::kVpStatic || card.vp.value > 0)) {
    add_res(st, player, kStdMC, 3);  // Vitor (+3 MC on card with positive/dynamic VP icon)
  }
  if (card.type == TMCardType::kEvent) {
    if (d.corp_of[at(player)] == 4) {
      st.push_op(PendingOp{PendingOpKind::kDeferredGainMC, static_cast<std::int8_t>(player),
                           static_cast<std::int16_t>(card_id), 2, 0, 0});  // Interplanetary Cinematics
    }
    if (is_card_in_play(d, player, 108)) {
      st.push_op(PendingOp{PendingOpKind::kDeferredGainMC, static_cast<std::int8_t>(player),
                           static_cast<std::int16_t>(card_id), 3, 0, 0});  // #109 Media Group
    }
    if (is_card_in_play(d, player, 30) && card.tag_counts[kTagSpace] > 0) {
      add_res(st, player, kStdMC, 3);
      add_res(st, player, kStdHeat, 3);  // #031 Optimal Aerobraking
    }
  }
  trigger_tag_effects(st, player, card.tag_counts, card_id, card.holds_res, rng);
}

}  // namespace

void trigger_on_card_played(TMState& st, int player, int card_id) {
  std::mt19937_64 det_rng(0x544D3250ULL);
  trigger_on_card_played_impl(st, player, card_id, det_rng);
}

void on_card_played_triggers(TMState& st, int player, int card_id, std::mt19937_64& rng) {
  trigger_on_card_played_impl(st, player, card_id, rng);
}

void trigger_on_prelude_played(TMState& st, int player, int prelude_id, std::mt19937_64& rng) {
  if (player < 0 || player >= st.data.num_players || prelude_id < 0 ||
      prelude_id >= kNumPreludes) {
    return;
  }
  trigger_tag_effects(st, player, kPreludes[prelude_id].tag_counts, -1,
                      TMResType::kResNone, rng);
}

void push_opp_attack_ops(TMState& st, int player, int card_id) {
  if (card_id < 0 || card_id >= kNumProjectCards) return;
  const auto& card = kCards[card_id];
  if (card.opp_delta_prod_type != kStdNone && card.opp_delta_prod_amt < 0) {
    st.push_op(PendingOp{PendingOpKind::kOppDeltaProd, static_cast<std::int8_t>(player),
                         static_cast<std::int16_t>(card_id),
                         static_cast<std::int16_t>(card.opp_delta_prod_type),
                         static_cast<std::int16_t>(card.opp_delta_prod_amt), 0});
  }
  if (card.opp_delta_res_type != kStdNone && card.opp_delta_res_amt < 0) {
    bool has_target = false;
    for (int q = 0; q < st.data.num_players; ++q) {
      if (q != player && !has_protected_habitats(st.data, q) &&
          st.data.res[at(q)][card.opp_delta_res_type] > 0) {
        has_target = true;
        break;
      }
    }
    if (has_target) {
      st.push_op(PendingOp{PendingOpKind::kOppDeltaRes, static_cast<std::int8_t>(player),
                           static_cast<std::int16_t>(card_id),
                           static_cast<std::int16_t>(card.opp_delta_res_type),
                           static_cast<std::int16_t>(card.opp_delta_res_amt), 0});
    }
  }
}

void push_standard_card_effects(TMState& st, int player, int card_id, std::mt19937_64& rng) {
  if (card_id < 0 || card_id >= kNumProjectCards) return;
  const auto& card = kCards[card_id];
  for (int r = 0; r < kNumStdRes; ++r) {
    if (card.delta_prod[at(r)] != 0) add_prod(st, player, r, card.delta_prod[at(r)]);
    if (card.delta_res[at(r)] != 0) add_res(st, player, r, card.delta_res[at(r)]);
  }
  if (card.delta_tr != 0) add_tr(st, player, card.delta_tr);
  if (card.delta_temp > 0) increase_temp(st, player, card.delta_temp);
  if (card.delta_oxy > 0) increase_oxy(st, player, card.delta_oxy);
  for (int i = 0; i < card.delta_ocean; ++i) {
    st.push_op(PendingOp{PendingOpKind::kPlaceOcean, static_cast<std::int8_t>(player),
                         static_cast<std::int16_t>(card_id), 0, 0, 0});
  }
  if (card.draw_cards > 0) {
    if (card.draw_keep >= card.draw_cards) {
      draw_cards_to_hand(st, player, card.draw_cards, rng);
    } else if (static_cast<int>(st.data.deck_size) + static_cast<int>(st.data.discard_size) > 0) {
      // Defer reveal_draw_peek until kBuyOrKeepPeek reaches top of stack so
      // higher-priority triggers (e.g. Olympus Conference) draw first, matching OSS.
      st.push_op(PendingOp{PendingOpKind::kBuyOrKeepPeek, static_cast<std::int8_t>(player),
                           static_cast<std::int16_t>(card_id),
                           static_cast<std::int16_t>(card.draw_keep), 0, 0});
    }
  }
  push_opp_attack_ops(st, player, card_id);
}

}  // namespace board_ai::terraformingmars
