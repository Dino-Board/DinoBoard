#include "seasalt_belief.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "../../engine/core/viz_runtime.h"
#include "seasalt_rules.h"

namespace board_ai::seasalt {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

int get_int(const AnyMap& m, const char* key) {
  const auto it = m.find(key);
  if (it == m.end()) {
    throw std::invalid_argument(std::string("seasalt belief missing key: ") + key);
  }
  return std::any_cast<int>(it->second);
}

int opt_int(const AnyMap& m, const char* key, int def_val) {
  const auto it = m.find(key);
  if (it == m.end()) return def_val;
  return std::any_cast<int>(it->second);
}

void sync_pile_seen_to_stack(SeaSaltBeliefMemory& mem, int pile) {
  const auto& stack = mem.pile_stack[at(pile)];
  const int max_sum = static_cast<int>(stack.size());
  if (max_sum == 0) {
    mem.pile_seen_counts[at(pile)].fill(0);
    return;
  }
  std::array<int, kNumArchetypes> known_cnt{};
  for (std::int8_t v : stack) {
    if (v >= 0 && v < kNumArchetypes) ++known_cnt[at(v)];
  }
  int total = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (mem.pile_seen_counts[at(pile)][at(a)] < known_cnt[at(a)]) {
      mem.pile_seen_counts[at(pile)][at(a)] = static_cast<std::int8_t>(known_cnt[at(a)]);
    }
    total += mem.pile_seen_counts[at(pile)][at(a)];
  }
  if (total > max_sum) {
    int excess = total - max_sum;
    for (int a = 0; a < kNumArchetypes && excess > 0; ++a) {
      const int avail = static_cast<int>(mem.pile_seen_counts[at(pile)][at(a)]) - known_cnt[at(a)];
      if (avail > 0) {
        const int drop = std::min(avail, excess);
        mem.pile_seen_counts[at(pile)][at(a)] =
            static_cast<std::int8_t>(mem.pile_seen_counts[at(pile)][at(a)] - drop);
        excess -= drop;
      }
    }
  }
}

void init_piles_from_state(SeaSaltBeliefMemory& mem, const SeaSaltData& d) {
  for (int pile = 0; pile < 2; ++pile) {
    const int sz = d.discard_size[at(pile)];
    const int top = d.discard_top[at(pile)];
    mem.pile_stack[at(pile)].clear();
    mem.pile_seen_counts[at(pile)].fill(0);
    if (sz <= 0) continue;
    mem.pile_stack[at(pile)].assign(at(sz), -1);
    if (top >= 0 && top < kNumArchetypes) {
      mem.pile_stack[at(pile)].back() = static_cast<std::int8_t>(top);
      mem.pile_seen_counts[at(pile)][at(top)] = 1;
    }
  }
}

}  // namespace

std::vector<PublicEvent> extract_events_seasalt(const IGameState& before, ActionId action,
                                                const IGameState& after, int /*perspective*/) {
  const auto& db = checked_cast<SeaSaltState>(before).data;
  const auto& da = checked_cast<SeaSaltState>(after).data;
  const int actor = db.current_player;
  const int opp = 1 - actor;
  std::vector<PublicEvent> events;

  if (da.round > db.round) {
    AnyMap p;
    p["top0"] = std::any(static_cast<int>(da.discard_top[0]));
    p["top1"] = std::any(static_cast<int>(da.discard_top[1]));
    events.emplace_back("round_reset", std::move(p));
    return events;
  }

  switch (static_cast<SeaSaltPhase>(db.phase)) {
    case kPhaseDraw: {
      if (action == kActTakeDiscard0 || action == kActTakeDiscard1) {
        const int pile = action - kActTakeDiscard0;
        AnyMap p;
        p["actor"] = std::any(actor);
        p["pile"] = std::any(pile);
        p["arch"] = std::any(static_cast<int>(db.discard_top[at(pile)]));
        p["after_top"] = std::any(static_cast<int>(da.discard_top[at(pile)]));
        p["after_size"] = std::any(static_cast<int>(da.discard_size[at(pile)]));
        p["ply"] = std::any(da.ply);
        events.emplace_back("take_top", std::move(p));
      } else if (action == kActDrawDeck) {
        AnyMap p;
        p["actor"] = std::any(actor);
        p["top0"] = std::any(static_cast<int>(db.discard_size[0] > 0 ? db.discard_top[0] : -1));
        p["top1"] = std::any(static_cast<int>(db.discard_size[1] > 0 ? db.discard_top[1] : -1));
        p["ply"] = std::any(da.ply);
        events.emplace_back("pass_top", std::move(p));
      }
      break;
    }
    case kPhaseDiscardDrawn: {
      const int pile = action - kActDiscardPile0;
      AnyMap p;
      p["actor"] = std::any(actor);
      p["pile"] = std::any(pile);
      p["arch"] = std::any(static_cast<int>(da.discard_top[at(pile)]));
      p["ply"] = std::any(da.ply);
      events.emplace_back("discard_card", std::move(p));
      break;
    }
    case kPhasePlay: {
      if (action >= kActPlayDuoBase && action < kActPlayDuoBase + kNumDuos) {
        const int duo_id = action - kActPlayDuoBase;
        const auto& duo = all_duos()[at(duo_id)];
        AnyMap p;
        p["actor"] = std::any(actor);
        p["duo_id"] = std::any(duo_id);
        p["arch1"] = std::any(static_cast<int>(duo.arch1));
        p["arch2"] = std::any(static_cast<int>(duo.arch2));
        p["stole_random"] = std::any(da.hand_size[at(opp)] < db.hand_size[at(opp)] ? 1 : 0);
        p["ply"] = std::any(da.ply);
        events.emplace_back("play_duo", std::move(p));
      } else if (action >= kActPlaceShieldBase && action < kActPlaceShieldBase + kNumShellArchs) {
        AnyMap p;
        p["actor"] = std::any(actor);
        p["ply"] = std::any(da.ply);
        events.emplace_back("place_shield", std::move(p));
      } else if (action == kActCallStop) {
        AnyMap p;
        p["actor"] = std::any(actor);
        p["ply"] = std::any(da.ply);
        events.emplace_back("call_stop", std::move(p));
      } else if (action == kActCallLastChance) {
        AnyMap p;
        p["actor"] = std::any(actor);
        p["ply"] = std::any(da.ply);
        events.emplace_back("call_lc", std::move(p));
      }
      break;
    }
    case kPhaseTrioDuo: {
      const int duo_id = action - kActPlayTrioDuoBase;
      const auto& duo = all_duos()[at(duo_id)];
      int sf_arch = kFirstStarfishArch;
      for (int s = 0; s < kNumStarfishArchs; ++s) {
        const int cand = kFirstStarfishArch + s;
        if (da.played_trio_card_counts[at(actor)][at(cand)] >
            db.played_trio_card_counts[at(actor)][at(cand)]) {
          sf_arch = cand;
          break;
        }
      }
      AnyMap p;
      p["actor"] = std::any(actor);
      p["duo_id"] = std::any(duo_id);
      p["arch1"] = std::any(static_cast<int>(duo.arch1));
      p["arch2"] = std::any(static_cast<int>(duo.arch2));
      p["sf_arch"] = std::any(sf_arch);
      p["ply"] = std::any(da.ply);
      events.emplace_back("play_trio", std::move(p));
      break;
    }
    case kPhaseCrabCard: {
      const int pile = db.pending_pile;
      const int known_arch =
          (da.discard_top[at(pile)] != db.discard_top[at(pile)]) ? db.discard_top[at(pile)] : -1;
      AnyMap p;
      p["actor"] = std::any(actor);
      p["pile"] = std::any(pile);
      p["known_arch"] = std::any(known_arch);
      p["after_top"] = std::any(static_cast<int>(da.discard_top[at(pile)]));
      p["after_size"] = std::any(static_cast<int>(da.discard_size[at(pile)]));
      p["ply"] = std::any(da.ply);
      events.emplace_back("crab_take", std::move(p));
      break;
    }
    case kPhaseSwapGive: {
      AnyMap p;
      p["actor"] = std::any(actor);
      p["target"] = std::any(opp);
      p["ply"] = std::any(da.ply);
      events.emplace_back("swap_cards", std::move(p));
      break;
    }
    case kPhaseStealPair: {
      const int duo_id = action - kActStealDuoBase;
      AnyMap p;
      p["actor"] = std::any(actor);
      p["duo_id"] = std::any(duo_id);
      p["ply"] = std::any(da.ply);
      events.emplace_back("steal_duo", std::move(p));
      break;
    }
    case kPhaseAngelfish: {
      const int pile = action - kActAngelfishPile0;
      AnyMap p;
      p["actor"] = std::any(actor);
      p["pile"] = std::any(pile);
      p["arch"] = std::any(static_cast<int>(db.discard_top[at(pile)]));
      p["after_top"] = std::any(static_cast<int>(da.discard_top[at(pile)]));
      p["after_size"] = std::any(static_cast<int>(da.discard_size[at(pile)]));
      p["ply"] = std::any(da.ply);
      events.emplace_back("angelfish", std::move(p));
      break;
    }
    default:
      break;
  }
  return events;
}

void SeaSaltBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  auto& d = checked_cast<SeaSaltState>(state).data;
  if (perspective >= 0 && perspective < kNumPlayers) {
    auto load_vec = [&](const char* key, std::array<std::int8_t, kNumArchetypes>& dst) {
      const auto it = payload.find(key);
      if (it != payload.end()) {
        const auto vec = any_int_list(it->second, key);
        if (static_cast<int>(vec.size()) == kNumArchetypes) {
          for (int a = 0; a < kNumArchetypes; ++a) dst[at(a)] = static_cast<std::int8_t>(vec[at(a)]);
        }
      }
    };
    load_vec("own_hand", d.hand_counts[at(perspective)]);
    load_vec("own_drawn", d.drawn_counts[at(perspective)]);
    const auto it_pend = payload.find("own_pending_arch");
    if (it_pend != payload.end()) {
      d.private_pending_arch[at(perspective)] =
          static_cast<std::int8_t>(std::any_cast<int>(it_pend->second));
    }
    const auto it_sh = payload.find("own_shield_arch");
    if (it_sh != payload.end()) {
      d.shield_arch[at(perspective)] = static_cast<std::int8_t>(std::any_cast<int>(it_sh->second));
    }
  }

  mem_ = SeaSaltBeliefMemory{};
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  init_piles_from_state(mem_, d);

  const auto it_k = payload.find("min_known_flat");
  if (it_k != payload.end()) {
    const auto flat = any_int_list(it_k->second, "min_known_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumArchetypes) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          mem_.min_known_hand[at(p)][at(a)] =
              static_cast<std::int8_t>(flat[at(p * kNumArchetypes + a)]);
        }
      }
    }
  }
  const auto it_ps = payload.find("pile_seen_flat");
  if (it_ps != payload.end()) {
    const auto flat = any_int_list(it_ps->second, "pile_seen_flat");
    if (static_cast<int>(flat.size()) == 2 * kNumArchetypes) {
      for (int pile = 0; pile < 2; ++pile) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          mem_.pile_seen_counts[at(pile)][at(a)] =
              static_cast<std::int8_t>(flat[at(pile * kNumArchetypes + a)]);
        }
      }
    }
  }
  const std::array<const char*, 2> stack_keys{"pile_stack_0", "pile_stack_1"};
  for (int pile = 0; pile < 2; ++pile) {
    const auto it_st = payload.find(stack_keys[at(pile)]);
    if (it_st != payload.end()) {
      const auto vec = any_int_list(it_st->second, stack_keys[at(pile)]);
      if (static_cast<int>(vec.size()) == d.discard_size[at(pile)]) {
        mem_.pile_stack[at(pile)].resize(vec.size());
        for (std::size_t i = 0; i < vec.size(); ++i) {
          mem_.pile_stack[at(pile)][i] = static_cast<std::int8_t>(vec[i]);
        }
      }
    } else if (d.discard_size[at(pile)] == 2 && d.discard_top[at(pile)] >= 0) {
      // Deduce single buried card if pile_seen_counts accounts for both cards.
      int sum_seen = 0;
      for (int a = 0; a < kNumArchetypes; ++a) {
        sum_seen += mem_.pile_seen_counts[at(pile)][at(a)];
      }
      if (sum_seen == 2) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          const int rem = static_cast<int>(mem_.pile_seen_counts[at(pile)][at(a)]) -
                          (a == d.discard_top[at(pile)] ? 1 : 0);
          if (rem == 1) {
            mem_.pile_stack[at(pile)][0] = static_cast<std::int8_t>(a);
            break;
          }
        }
      }
    }
  }
  const auto it_cu = payload.find("crab_uncertain_flat");
  if (it_cu != payload.end()) {
    const auto flat = any_int_list(it_cu->second, "crab_uncertain_flat");
    if (static_cast<int>(flat.size()) == 2 * kNumArchetypes) {
      for (int pile = 0; pile < 2; ++pile) {
        for (int a = 0; a < kNumArchetypes; ++a) {
          mem_.crab_uncertain_pool[at(pile)][at(a)] =
              static_cast<std::int8_t>(flat[at(pile * kNumArchetypes + a)]);
        }
      }
    }
  }
  const auto it_cm = payload.find("crab_missing");
  if (it_cm != payload.end()) {
    const auto vec = any_int_list(it_cm->second, "crab_missing");
    if (vec.size() == 2) {
      mem_.crab_missing_count = {static_cast<std::int8_t>(vec[0]), static_cast<std::int8_t>(vec[1])};
    }
  }
  const auto it_ca = payload.find("crab_last_actor");
  if (it_ca != payload.end()) {
    const auto vec = any_int_list(it_ca->second, "crab_last_actor");
    if (vec.size() == 2) {
      mem_.crab_last_actor = {static_cast<std::int8_t>(vec[0]), static_cast<std::int8_t>(vec[1])};
    }
  }
  const auto it_cc = payload.find("crab_actor_clean");
  if (it_cc != payload.end()) {
    const auto vec = any_int_list(it_cc->second, "crab_actor_clean");
    if (vec.size() == 2) {
      mem_.crab_actor_clean = {vec[0] != 0, vec[1] != 0};
    }
  }
  const auto it_re = payload.find("recent_events_flat");
  if (it_re != payload.end()) {
    const auto flat = any_int_list(it_re->second, "recent_events_flat");
    if (flat.size() % 5 == 0) {
      const std::size_t n = flat.size() / 5;
      const std::size_t start = (n > static_cast<std::size_t>(kMaxRecentEvents))
                                    ? (n - static_cast<std::size_t>(kMaxRecentEvents))
                                    : 0;
      for (std::size_t i = start; i < n; ++i) {
        SeaSaltEventRecord rec;
        rec.actor = static_cast<std::int8_t>(flat[i * 5 + 0]);
        rec.kind = static_cast<std::int8_t>(flat[i * 5 + 1]);
        rec.arg0 = static_cast<std::int8_t>(flat[i * 5 + 2]);
        rec.arg1 = static_cast<std::int8_t>(flat[i * 5 + 3]);
        rec.ply = static_cast<std::int16_t>(flat[i * 5 + 4]);
        mem_.recent_events.push_back(rec);
      }
    }
  }
  const auto it_dc = payload.find("discard_colors_flat");
  if (it_dc != payload.end()) {
    const auto flat = any_int_list(it_dc->second, "discard_colors_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumColors) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumColors; ++c) {
          mem_.discard_color_counts[at(p)][at(c)] =
              static_cast<std::int8_t>(flat[at(p * kNumColors + c)]);
        }
      }
    }
  }
  const auto it_tc = payload.find("take_colors_flat");
  if (it_tc != payload.end()) {
    const auto flat = any_int_list(it_tc->second, "take_colors_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumColors) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumColors; ++c) {
          mem_.take_color_counts[at(p)][at(c)] =
              static_cast<std::int8_t>(flat[at(p * kNumColors + c)]);
        }
      }
    }
  }
  const auto it_pc = payload.find("pass_colors_flat");
  if (it_pc != payload.end()) {
    const auto flat = any_int_list(it_pc->second, "pass_colors_flat");
    if (static_cast<int>(flat.size()) == kNumPlayers * kNumColors) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumColors; ++c) {
          mem_.pass_top_color_counts[at(p)][at(c)] =
              static_cast<std::int8_t>(flat[at(p * kNumColors + c)]);
        }
      }
    }
  }
  auto load_kinds_flat = [&](const char* key,
                             std::array<std::array<std::int8_t, kNumCardKinds>, kNumPlayers>& dst) {
    const auto it = payload.find(key);
    if (it != payload.end()) {
      const auto flat = any_int_list(it->second, key);
      if (static_cast<int>(flat.size()) == kNumPlayers * kNumCardKinds) {
        for (int p = 0; p < kNumPlayers; ++p) {
          for (int k = 0; k < kNumCardKinds; ++k) {
            dst[at(p)][at(k)] = static_cast<std::int8_t>(flat[at(p * kNumCardKinds + k)]);
          }
        }
      }
    }
  };
  load_kinds_flat("take_kinds_flat", mem_.take_kind_counts);
  load_kinds_flat("discard_kinds_flat", mem_.discard_kind_counts);
  load_kinds_flat("pass_kinds_flat", mem_.pass_top_kind_counts);
}

AnyMap SeaSaltBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  AnyMap out;
  const auto& d = checked_cast<SeaSaltState>(gt_state).data;
  if (perspective >= 0 && perspective < kNumPlayers) {
    std::vector<int> own_hand(kNumArchetypes, 0);
    std::vector<int> own_drawn(kNumArchetypes, 0);
    for (int a = 0; a < kNumArchetypes; ++a) {
      own_hand[at(a)] = static_cast<int>(d.hand_counts[at(perspective)][at(a)]);
      own_drawn[at(a)] = static_cast<int>(d.drawn_counts[at(perspective)][at(a)]);
    }
    out["own_hand"] = std::any(std::move(own_hand));
    out["own_drawn"] = std::any(std::move(own_drawn));
    out["own_pending_arch"] = std::any(static_cast<int>(d.private_pending_arch[at(perspective)]));
    out["own_shield_arch"] = std::any(static_cast<int>(d.shield_arch[at(perspective)]));
  }

  std::vector<int> mk_flat(kNumPlayers * kNumArchetypes, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      mk_flat[at(p * kNumArchetypes + a)] = static_cast<int>(mem_.min_known_hand[at(p)][at(a)]);
    }
  }
  out["min_known_flat"] = std::any(std::move(mk_flat));

  std::vector<int> ps_flat(2 * kNumArchetypes, 0);
  if (d.ply == 0) {
    if (d.discard_top[0] >= 0) ps_flat[at(d.discard_top[0])] = 1;
    if (d.discard_top[1] >= 0) ps_flat[at(kNumArchetypes + d.discard_top[1])] = 1;
  } else {
    for (int pile = 0; pile < 2; ++pile) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        ps_flat[at(pile * kNumArchetypes + a)] =
            static_cast<int>(mem_.pile_seen_counts[at(pile)][at(a)]);
      }
    }
  }
  out["pile_seen_flat"] = std::any(std::move(ps_flat));

  std::vector<int> dc_flat(kNumPlayers * kNumColors, 0);
  std::vector<int> tc_flat(kNumPlayers * kNumColors, 0);
  std::vector<int> pc_flat(kNumPlayers * kNumColors, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int c = 0; c < kNumColors; ++c) {
      dc_flat[at(p * kNumColors + c)] = static_cast<int>(mem_.discard_color_counts[at(p)][at(c)]);
      tc_flat[at(p * kNumColors + c)] = static_cast<int>(mem_.take_color_counts[at(p)][at(c)]);
      pc_flat[at(p * kNumColors + c)] = static_cast<int>(mem_.pass_top_color_counts[at(p)][at(c)]);
    }
  }
  out["discard_colors_flat"] = std::any(std::move(dc_flat));
  out["take_colors_flat"] = std::any(std::move(tc_flat));
  out["pass_colors_flat"] = std::any(std::move(pc_flat));

  std::vector<int> tk_flat(kNumPlayers * kNumCardKinds, 0);
  std::vector<int> dk_flat(kNumPlayers * kNumCardKinds, 0);
  std::vector<int> pk_flat(kNumPlayers * kNumCardKinds, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int k = 0; k < kNumCardKinds; ++k) {
      tk_flat[at(p * kNumCardKinds + k)] = static_cast<int>(mem_.take_kind_counts[at(p)][at(k)]);
      dk_flat[at(p * kNumCardKinds + k)] = static_cast<int>(mem_.discard_kind_counts[at(p)][at(k)]);
      pk_flat[at(p * kNumCardKinds + k)] = static_cast<int>(mem_.pass_top_kind_counts[at(p)][at(k)]);
    }
  }
  out["take_kinds_flat"] = std::any(std::move(tk_flat));
  out["discard_kinds_flat"] = std::any(std::move(dk_flat));
  out["pass_kinds_flat"] = std::any(std::move(pk_flat));

  for (int pile = 0; pile < 2; ++pile) {
    const char* key = (pile == 0) ? "pile_stack_0" : "pile_stack_1";
    std::vector<int> st_vec;
    if (d.ply == 0) {
      if (d.discard_size[at(pile)] == 1 && d.discard_top[at(pile)] >= 0) {
        st_vec.push_back(static_cast<int>(d.discard_top[at(pile)]));
      }
    } else {
      st_vec.reserve(mem_.pile_stack[at(pile)].size());
      for (std::int8_t v : mem_.pile_stack[at(pile)]) st_vec.push_back(static_cast<int>(v));
    }
    out[key] = std::any(std::move(st_vec));
  }

  std::vector<int> cu_flat(2 * kNumArchetypes, 0);
  for (int pile = 0; pile < 2; ++pile) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      cu_flat[at(pile * kNumArchetypes + a)] =
          static_cast<int>(mem_.crab_uncertain_pool[at(pile)][at(a)]);
    }
  }
  out["crab_uncertain_flat"] = std::any(std::move(cu_flat));
  out["crab_missing"] = std::any(std::vector<int>{static_cast<int>(mem_.crab_missing_count[0]),
                                                  static_cast<int>(mem_.crab_missing_count[1])});
  out["crab_last_actor"] = std::any(std::vector<int>{static_cast<int>(mem_.crab_last_actor[0]),
                                                     static_cast<int>(mem_.crab_last_actor[1])});
  out["crab_actor_clean"] = std::any(std::vector<int>{mem_.crab_actor_clean[0] ? 1 : 0,
                                                      mem_.crab_actor_clean[1] ? 1 : 0});

  std::vector<int> re_flat;
  re_flat.reserve(mem_.recent_events.size() * 5);
  for (const auto& rec : mem_.recent_events) {
    re_flat.push_back(static_cast<int>(rec.actor));
    re_flat.push_back(static_cast<int>(rec.kind));
    re_flat.push_back(static_cast<int>(rec.arg0));
    re_flat.push_back(static_cast<int>(rec.arg1));
    re_flat.push_back(static_cast<int>(rec.ply));
  }
  out["recent_events_flat"] = std::any(std::move(re_flat));
  return out;
}

void SeaSaltBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                                const std::vector<PublicEvent>& events) {
  auto dec_known = [&](int p, int a) {
    if (a >= 0 && a < kNumArchetypes && mem_.min_known_hand[at(p)][at(a)] > 0) {
      --mem_.min_known_hand[at(p)][at(a)];
    }
  };
  auto clear_crab_clean_for_card = [&](int p, int a) {
    for (int pile = 0; pile < 2; ++pile) {
      if (mem_.crab_last_actor[at(pile)] == p) {
        if (a < 0 || a >= kNumArchetypes || mem_.crab_uncertain_pool[at(pile)][at(a)] > 0) {
          mem_.crab_actor_clean[at(pile)] = false;
        }
      }
    }
  };
  auto clear_crab_clean_all = [&](int p) {
    for (int pile = 0; pile < 2; ++pile) {
      if (mem_.crab_last_actor[at(pile)] == p) {
        mem_.crab_actor_clean[at(pile)] = false;
      }
    }
  };
  auto push_recent = [&](int p, int ev_kind, int arg0, int arg1, int ply_val) {
    if (static_cast<int>(mem_.recent_events.size()) >= kMaxRecentEvents) {
      mem_.recent_events.erase(mem_.recent_events.begin());
    }
    SeaSaltEventRecord rec;
    rec.actor = static_cast<std::int8_t>(p);
    rec.kind = static_cast<std::int8_t>(ev_kind);
    rec.arg0 = static_cast<std::int8_t>(arg0);
    rec.arg1 = static_cast<std::int8_t>(arg1);
    rec.ply = static_cast<std::int16_t>(ply_val);
    mem_.recent_events.push_back(rec);
  };
  auto pop_pile_top = [&](int pile, int popped_arch, int after_top) {
    auto& stack = mem_.pile_stack[at(pile)];
    if (!stack.empty()) {
      const int back_v = stack.back();
      stack.pop_back();
      const int dec_a = (back_v >= 0 && back_v < kNumArchetypes) ? back_v : popped_arch;
      if (dec_a >= 0 && dec_a < kNumArchetypes && mem_.pile_seen_counts[at(pile)][at(dec_a)] > 0) {
        --mem_.pile_seen_counts[at(pile)][at(dec_a)];
      }
    } else if (popped_arch >= 0 && popped_arch < kNumArchetypes &&
               mem_.pile_seen_counts[at(pile)][at(popped_arch)] > 0) {
      --mem_.pile_seen_counts[at(pile)][at(popped_arch)];
    }

    if (stack.empty()) {
      mem_.pile_seen_counts[at(pile)].fill(0);
      mem_.crab_uncertain_pool[at(pile)].fill(0);
      mem_.crab_missing_count[at(pile)] = 0;
      mem_.crab_last_actor[at(pile)] = -1;
      mem_.crab_actor_clean[at(pile)] = false;
      return;
    }

    if (after_top >= 0 && after_top < kNumArchetypes && stack.back() == -1) {
      stack.back() = static_cast<std::int8_t>(after_top);
      if (mem_.crab_uncertain_pool[at(pile)][at(after_top)] > 0) {
        --mem_.crab_uncertain_pool[at(pile)][at(after_top)];
      }
      sync_pile_seen_to_stack(mem_, pile);
      if (stack.size() == 1) {
        if (mem_.crab_missing_count[at(pile)] == 1 && mem_.crab_actor_clean[at(pile)]) {
          int pool_sum = 0;
          int deduced = -1;
          for (int a = 0; a < kNumArchetypes; ++a) {
            const int c = mem_.crab_uncertain_pool[at(pile)][at(a)];
            if (c > 0) {
              pool_sum += c;
              deduced = a;
            }
          }
          const int c_actor = mem_.crab_last_actor[at(pile)];
          if (pool_sum == 1 && deduced >= 0 && c_actor >= 0 && c_actor < kNumPlayers) {
            ++mem_.min_known_hand[at(c_actor)][at(deduced)];
          }
        }
        mem_.crab_uncertain_pool[at(pile)].fill(0);
        mem_.crab_missing_count[at(pile)] = 0;
        mem_.crab_last_actor[at(pile)] = -1;
        mem_.crab_actor_clean[at(pile)] = false;
      }
    }
  };
  auto next_fallback_ply = [&]() {
    return mem_.recent_events.empty() ? 1 : static_cast<int>(mem_.recent_events.back().ply) + 1;
  };

  for (const auto& [kind, payload] : events) {
    if (kind == "round_reset") {
      mem_ = SeaSaltBeliefMemory{};
      samples_.reset();
      samples_observer_ = -1;
      samples_state_ = 0;
      const int t0 = get_int(payload, "top0");
      const int t1 = get_int(payload, "top1");
      if (t0 >= 0 && t0 < kNumArchetypes) {
        mem_.pile_seen_counts[0][at(t0)] = 1;
        mem_.pile_stack[0].push_back(static_cast<std::int8_t>(t0));
      }
      if (t1 >= 0 && t1 < kNumArchetypes) {
        mem_.pile_seen_counts[1][at(t1)] = 1;
        mem_.pile_stack[1].push_back(static_cast<std::int8_t>(t1));
      }
    } else if (kind == "take_top" || kind == "angelfish") {
      const int p = get_int(payload, "actor");
      const int pile = get_int(payload, "pile");
      const int arch = get_int(payload, "arch");
      const int after_top = opt_int(payload, "after_top", -1);
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      if (arch >= 0 && arch < kNumArchetypes) {
        ++mem_.min_known_hand[at(p)][at(arch)];
        pop_pile_top(pile, arch, after_top);
        const int col = kArchetypes[at(arch)].color;
        if (mem_.take_color_counts[at(p)][at(col)] < 60) ++mem_.take_color_counts[at(p)][at(col)];
        const int k_idx = kind_to_rel_id(kArchetypes[at(arch)].kind) - 1;
        if (k_idx >= 0 && k_idx < kNumCardKinds && mem_.take_kind_counts[at(p)][at(k_idx)] < 60) {
          ++mem_.take_kind_counts[at(p)][at(k_idx)];
        }
      }
      push_recent(p, (kind == "angelfish") ? 11 : 2, pile, arch, ply_val);
    } else if (kind == "discard_card") {
      const int p = get_int(payload, "actor");
      const int pile = get_int(payload, "pile");
      const int arch = get_int(payload, "arch");
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      if (arch >= 0 && arch < kNumArchetypes) {
        mem_.pile_stack[at(pile)].push_back(static_cast<std::int8_t>(arch));
        ++mem_.pile_seen_counts[at(pile)][at(arch)];
        const int col = kArchetypes[at(arch)].color;
        if (mem_.discard_color_counts[at(p)][at(col)] < 60) {
          ++mem_.discard_color_counts[at(p)][at(col)];
        }
        const int k_idx = kind_to_rel_id(kArchetypes[at(arch)].kind) - 1;
        if (k_idx >= 0 && k_idx < kNumCardKinds && mem_.discard_kind_counts[at(p)][at(k_idx)] < 60) {
          ++mem_.discard_kind_counts[at(p)][at(k_idx)];
        }
      }
      push_recent(p, 3, pile, arch, ply_val);
    } else if (kind == "pass_top") {
      const int p = get_int(payload, "actor");
      const int top0 = get_int(payload, "top0");
      const int top1 = get_int(payload, "top1");
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      for (int arch : {top0, top1}) {
        if (arch >= 0 && arch < kNumArchetypes) {
          const int col = kArchetypes[at(arch)].color;
          if (mem_.pass_top_color_counts[at(p)][at(col)] < 60) {
            ++mem_.pass_top_color_counts[at(p)][at(col)];
          }
          const int k_idx = kind_to_rel_id(kArchetypes[at(arch)].kind) - 1;
          if (k_idx >= 0 && k_idx < kNumCardKinds &&
              mem_.pass_top_kind_counts[at(p)][at(k_idx)] < 60) {
            ++mem_.pass_top_kind_counts[at(p)][at(k_idx)];
          }
        }
      }
      push_recent(p, 1, top0, top1, ply_val);
    } else if (kind == "play_duo") {
      const int p = get_int(payload, "actor");
      const int arch1 = get_int(payload, "arch1");
      const int arch2 = get_int(payload, "arch2");
      const int stole_random = get_int(payload, "stole_random");
      const int duo_id = opt_int(payload, "duo_id", -1);
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      dec_known(p, arch1);
      dec_known(p, arch2);
      clear_crab_clean_for_card(p, arch1);
      clear_crab_clean_for_card(p, arch2);
      push_recent(p, 4, duo_id, stole_random != 0 ? 1 : 0, ply_val);
      if (stole_random != 0) {
        const int opp = 1 - p;
        for (int a = 0; a < kNumArchetypes; ++a) dec_known(opp, a);
        clear_crab_clean_all(opp);
        push_recent(p, 8, -1, -1, ply_val);
      }
    } else if (kind == "place_shield") {
      const int p = get_int(payload, "actor");
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      for (int sh = 0; sh < kNumShellArchs; ++sh) {
        dec_known(p, kFirstShellArch + sh);
        clear_crab_clean_for_card(p, kFirstShellArch + sh);
      }
      push_recent(p, 6, -1, -1, ply_val);
    } else if (kind == "play_trio") {
      const int p = get_int(payload, "actor");
      const int arch1 = get_int(payload, "arch1");
      const int arch2 = get_int(payload, "arch2");
      const int sf_arch = get_int(payload, "sf_arch");
      const int duo_id = opt_int(payload, "duo_id", -1);
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      dec_known(p, arch1);
      dec_known(p, arch2);
      dec_known(p, sf_arch);
      clear_crab_clean_for_card(p, arch1);
      clear_crab_clean_for_card(p, arch2);
      clear_crab_clean_for_card(p, sf_arch);
      push_recent(p, 5, sf_arch, duo_id, ply_val);
    } else if (kind == "crab_take") {
      const int p = get_int(payload, "actor");
      const int pile = get_int(payload, "pile");
      const int ka = get_int(payload, "known_arch");
      const int after_top = opt_int(payload, "after_top", -1);
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      if (ka >= 0 && ka < kNumArchetypes) {
        ++mem_.min_known_hand[at(p)][at(ka)];
        pop_pile_top(pile, ka, after_top);
      } else {
        auto& stack = mem_.pile_stack[at(pile)];
        const int sz = static_cast<int>(stack.size());
        if (sz >= 2) {
          bool all_same_known = (stack[0] >= 0 && stack[0] < kNumArchetypes);
          const int u = all_same_known ? static_cast<int>(stack[0]) : -1;
          if (all_same_known) {
            for (int i = 1; i < sz - 1; ++i) {
              if (stack[at(i)] != u) {
                all_same_known = false;
                break;
              }
            }
          }
          if (all_same_known) {
            stack.erase(stack.begin());
            if (mem_.pile_seen_counts[at(pile)][at(u)] > 0) {
              --mem_.pile_seen_counts[at(pile)][at(u)];
            }
            ++mem_.min_known_hand[at(p)][at(u)];
          } else {
            for (int i = 0; i < sz - 1; ++i) {
              const int v = stack[at(i)];
              if (v >= 0 && v < kNumArchetypes) {
                ++mem_.crab_uncertain_pool[at(pile)][at(v)];
              }
            }
            ++mem_.crab_missing_count[at(pile)];
            mem_.crab_last_actor[at(pile)] = static_cast<std::int8_t>(p);
            mem_.crab_actor_clean[at(pile)] = (mem_.crab_missing_count[at(pile)] == 1);
            const std::int8_t top_card = stack.back();
            stack.assign(at(sz - 1), -1);
            stack.back() = top_card;
            sync_pile_seen_to_stack(mem_, pile);
          }
        }
      }
      push_recent(p, 7, pile, ka, ply_val);
    } else if (kind == "swap_cards") {
      const int p = get_int(payload, "actor");
      const int t = get_int(payload, "target");
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      for (int a = 0; a < kNumArchetypes; ++a) {
        dec_known(p, a);
        dec_known(t, a);
      }
      clear_crab_clean_all(p);
      clear_crab_clean_all(t);
      push_recent(p, 9, -1, -1, ply_val);
    } else if (kind == "steal_duo") {
      const int p = get_int(payload, "actor");
      const int duo_id = opt_int(payload, "duo_id", -1);
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      push_recent(p, 10, duo_id, -1, ply_val);
    } else if (kind == "call_stop") {
      const int p = get_int(payload, "actor");
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      push_recent(p, 12, -1, -1, ply_val);
    } else if (kind == "call_lc") {
      const int p = get_int(payload, "actor");
      const int ply_val = opt_int(payload, "ply", next_fallback_ply());
      push_recent(p, 13, -1, -1, ply_val);
    }
  }
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
}

AnyMap SeaSaltBeliefTracker::serialize() const {
  AnyMap m;
  std::vector<std::vector<int>> known(kNumPlayers, std::vector<int>(kNumArchetypes, 0));
  std::vector<std::vector<int>> disc_col(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> take_col(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> pass_col(kNumPlayers, std::vector<int>(kNumColors, 0));
  std::vector<std::vector<int>> take_kind(kNumPlayers, std::vector<int>(kNumCardKinds, 0));
  std::vector<std::vector<int>> disc_kind(kNumPlayers, std::vector<int>(kNumCardKinds, 0));
  std::vector<std::vector<int>> pass_kind(kNumPlayers, std::vector<int>(kNumCardKinds, 0));
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      known[at(p)][at(a)] = static_cast<int>(mem_.min_known_hand[at(p)][at(a)]);
    }
    for (int c = 0; c < kNumColors; ++c) {
      disc_col[at(p)][at(c)] = static_cast<int>(mem_.discard_color_counts[at(p)][at(c)]);
      take_col[at(p)][at(c)] = static_cast<int>(mem_.take_color_counts[at(p)][at(c)]);
      pass_col[at(p)][at(c)] = static_cast<int>(mem_.pass_top_color_counts[at(p)][at(c)]);
    }
    for (int k = 0; k < kNumCardKinds; ++k) {
      take_kind[at(p)][at(k)] = static_cast<int>(mem_.take_kind_counts[at(p)][at(k)]);
      disc_kind[at(p)][at(k)] = static_cast<int>(mem_.discard_kind_counts[at(p)][at(k)]);
      pass_kind[at(p)][at(k)] = static_cast<int>(mem_.pass_top_kind_counts[at(p)][at(k)]);
    }
  }
  std::vector<std::vector<int>> stacks(2);
  for (int pile = 0; pile < 2; ++pile) {
    stacks[at(pile)].reserve(mem_.pile_stack[at(pile)].size());
    for (std::int8_t v : mem_.pile_stack[at(pile)]) stacks[at(pile)].push_back(static_cast<int>(v));
  }
  std::vector<std::vector<int>> recent;
  recent.reserve(mem_.recent_events.size());
  for (const auto& rec : mem_.recent_events) {
    recent.push_back({static_cast<int>(rec.actor), static_cast<int>(rec.kind),
                      static_cast<int>(rec.arg0), static_cast<int>(rec.arg1),
                      static_cast<int>(rec.ply)});
  }
  m["min_known_hand"] = std::any(std::move(known));
  m["discard_color_counts"] = std::any(std::move(disc_col));
  m["take_color_counts"] = std::any(std::move(take_col));
  m["pass_top_color_counts"] = std::any(std::move(pass_col));
  m["take_kind_counts"] = std::any(std::move(take_kind));
  m["discard_kind_counts"] = std::any(std::move(disc_kind));
  m["pass_top_kind_counts"] = std::any(std::move(pass_kind));
  m["pile_stack"] = std::any(std::move(stacks));
  m["recent_events"] = std::any(std::move(recent));
  return m;
}

void SeaSaltBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                            std::mt19937_64& rng) const {
  if (observer < 0 || observer >= kNumPlayers) return;
  auto& st = checked_cast<SeaSaltState>(state);
  const bool use_neural = samples_ && !samples_->empty() && samples_observer_ == observer &&
                          samples_state_ == state.state_hash_for_perspective(observer);
  const SeaSaltData base_data = st.data;
  for (int t = 0; t < 256; ++t) {
    if (t > 0) st.data = base_data;
    if (try_sample_world(st, observer, use_neural && (t < 16), rng)) return;
  }
  throw std::runtime_error("seasalt randomize_unseen: failed to sample consistent world");
}

std::array<int, kNumArchetypes> effective_min_opp_hand(const SeaSaltState& st, int observer,
                                                       const SeaSaltBeliefMemory* mem) {
  std::array<int, kNumArchetypes> out{};
  const int opp = 1 - observer;
  const auto& d = st.data;
  static const std::string kHandCountsKey("hand_counts");
  const auto& hv = viz::viz_get(st, kHandCountsKey);
  const bool opp_vis =
      (hv.data[at((opp * kNumArchetypes + 0) * kNumPlayers + observer)] != 0);
  if (opp_vis) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      out[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    }
    return out;
  }
  static const std::string kPeekedKey("peeked_opp_hand");
  const auto& pv = viz::viz_get(st, kPeekedKey);
  for (int a = 0; a < kNumArchetypes; ++a) {
    int v = (mem != nullptr) ? std::max(0, static_cast<int>(mem->min_known_hand[at(opp)][at(a)]))
                             : 0;
    if (pv.data[at((observer * kNumArchetypes + a) * kNumPlayers + observer)] != 0) {
      const int pval = static_cast<int>(d.peeked_opp_hand[at(observer)][at(a)]);
      if (pval != kPlaceholderInt8 && pval > v) {
        v = pval;
      }
    }
    out[at(a)] = v;
  }
  return out;
}

namespace {

std::array<std::array<int, kNumArchetypes>, kNumPlayers> compute_played_table_counts(
    const SeaSaltData& d) {
  std::array<std::array<int, kNumArchetypes>, kNumPlayers> tbl{};
  const auto& duos = all_duos();
  for (int seat = 0; seat < kNumPlayers; ++seat) {
    for (int i = 0; i < kNumDuos; ++i) {
      const int cnt = d.played_duo_counts[at(seat)][at(i)];
      if (cnt > 0) {
        tbl[at(seat)][at(duos[at(i)].arch1)] += cnt;
        tbl[at(seat)][at(duos[at(i)].arch2)] += cnt;
      }
    }
    for (int a = 0; a < kNumArchetypes; ++a) {
      tbl[at(seat)][at(a)] +=
          std::max(0, static_cast<int>(d.played_trio_card_counts[at(seat)][at(a)]));
    }
  }
  return tbl;
}

const std::array<int, kNumArchetypes>& first_cid_table() {
  static const std::array<int, kNumArchetypes> tbl = []() {
    std::array<int, kNumArchetypes> out{};
    out.fill(-1);
    for (int cid = 0; cid < kNumCards; ++cid) {
      const int a = kCardIdToArch[at(cid)];
      if (out[at(a)] < 0) out[at(a)] = cid;
    }
    return out;
  }();
  return tbl;
}

int collector_points_for_kind(int kind, int count, bool dance_shells, bool kraken) {
  if (count <= 0) return 0;
  if (kind == kKindShell) return dance_shells ? (2 * count) : (2 * std::max(0, count - 1));
  if (kind == kKindOctopus) return kraken ? count : (3 * std::max(0, count - 1));
  if (kind == kKindPenguin) return 2 * count - 1;
  if (kind == kKindSailor) return count >= 2 ? 5 : 0;
  return 0;
}

std::array<std::array<int, kNumArchetypes>, 2> compute_buried_known_counts(
    const SeaSaltState& st, const SeaSaltBeliefMemory* mem,
    const std::array<bool, 2>& buried_vis) {
  std::array<std::array<int, kNumArchetypes>, 2> out{};
  const auto& d = st.data;
  for (int pile = 0; pile < 2; ++pile) {
    if (buried_vis[at(pile)]) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        out[at(pile)][at(a)] =
            std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
      }
    } else if (mem != nullptr) {
      const int sz = d.discard_size[at(pile)];
      const auto& stack = mem->pile_stack[at(pile)];
      if (sz >= 2 && static_cast<int>(stack.size()) == sz) {
        for (int idx = 0; idx < sz - 1; ++idx) {
          const int ka = stack[at(idx)];
          if (ka >= 0 && ka < kNumArchetypes) ++out[at(pile)][at(ka)];
        }
      }
    }
  }
  return out;
}

std::array<int, kNumArchetypes> compute_unseen_archetype_pool(const SeaSaltState& st,
                                                              int observer,
                                                              bool* out_opp_vis,
                                                              std::array<bool, 2>* out_buried_vis = nullptr) {
  const auto& d = st.data;
  const int opp = 1 - observer;
  std::array<int, kNumArchetypes> pool{};
  const bool use_extra_salt = (d.extra_salt != 0);
  for (int a = 0; a < kNumArchetypes; ++a) pool[at(a)] = active_arch_copies(a, use_extra_salt);

  const auto& duos = all_duos();
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < kNumDuos; ++i) {
      const int cnt = d.played_duo_counts[at(p)][at(i)];
      if (cnt > 0) {
        pool[at(duos[at(i)].arch1)] -= cnt;
        pool[at(duos[at(i)].arch2)] -= cnt;
      }
    }
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.played_trio_card_counts[at(p)][at(a)]));
    }
  }
  for (int pile = 0; pile < 2; ++pile) {
    if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] >= 0) {
      --pool[at(d.discard_top[at(pile)])];
    }
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(observer)][at(a)]));
    pool[at(a)] -= std::max(0, static_cast<int>(d.drawn_counts[at(observer)][at(a)]));
  }
  if (d.current_player == observer && d.phase == kPhaseDiscardDrawn &&
      d.private_pending_arch[at(observer)] >= 0) {
    --pool[at(d.private_pending_arch[at(observer)])];
  }
  if (d.has_shield[at(observer)] && d.shield_arch[at(observer)] >= 0) {
    --pool[at(d.shield_arch[at(observer)])];
  }

  static const std::string kHandCountsKey("hand_counts");
  const auto& hv = viz::viz_get(st, kHandCountsKey);
  const bool opp_vis =
      (hv.data[at((opp * kNumArchetypes + 0) * kNumPlayers + observer)] != 0);
  if (out_opp_vis != nullptr) *out_opp_vis = opp_vis;
  if (opp_vis) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    }
  }

  static const std::string kDiscardBuriedKey("discard_buried_counts");
  const auto& bv = viz::viz_get(st, kDiscardBuriedKey);
  for (int pile = 0; pile < 2; ++pile) {
    const bool bvis = (bv.data[at((pile * kNumArchetypes + 0) * kNumPlayers + observer)] != 0);
    if (out_buried_vis != nullptr) (*out_buried_vis)[at(pile)] = bvis;
    if (bvis) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        pool[at(a)] -= std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
      }
    }
  }
  for (int a = 0; a < kNumArchetypes; ++a) pool[at(a)] = std::max(0, pool[at(a)]);
  return pool;
}

}  // namespace

bool SeaSaltBeliefTracker::try_sample_world(SeaSaltState& st, int observer, bool use_neural_samples,
                                            std::mt19937_64& rng) const {
  auto& d = st.data;
  const int opp = 1 - observer;

  std::array<int, kNumArchetypes> pool{};
  const bool use_extra_salt = (d.extra_salt != 0);
  for (int a = 0; a < kNumArchetypes; ++a) pool[at(a)] = active_arch_copies(a, use_extra_salt);

  const auto& duos = all_duos();
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < kNumDuos; ++i) {
      const int cnt = d.played_duo_counts[at(p)][at(i)];
      if (cnt > 0) {
        pool[at(duos[at(i)].arch1)] -= cnt;
        pool[at(duos[at(i)].arch2)] -= cnt;
      }
    }
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.played_trio_card_counts[at(p)][at(a)]));
    }
  }
  for (int pile = 0; pile < 2; ++pile) {
    if (d.discard_size[at(pile)] > 0 && d.discard_top[at(pile)] >= 0) {
      --pool[at(d.discard_top[at(pile)])];
    }
  }

  // Subtract observer-owned private cards.
  for (int a = 0; a < kNumArchetypes; ++a) {
    pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(observer)][at(a)]));
    pool[at(a)] -= std::max(0, static_cast<int>(d.drawn_counts[at(observer)][at(a)]));
  }
  if (d.current_player == observer && d.phase == kPhaseDiscardDrawn &&
      d.private_pending_arch[at(observer)] >= 0) {
    --pool[at(d.private_pending_arch[at(observer)])];
  }
  if (d.has_shield[at(observer)] && d.shield_arch[at(observer)] >= 0) {
    --pool[at(d.shield_arch[at(observer)])];
  }

  // Check dynamic reveals on opp hand and discard buried counts.
  static const std::string kHandCountsKey("hand_counts");
  const auto& hv = viz::viz_get(st, kHandCountsKey);
  const bool opp_hand_vis =
      (hv.data[at((opp * kNumArchetypes + 0) * kNumPlayers + observer)] != 0);
  if (opp_hand_vis) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      pool[at(a)] -= std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    }
  }

  static const std::string kDiscardBuriedKey("discard_buried_counts");
  const auto& bv = viz::viz_get(st, kDiscardBuriedKey);
  std::array<bool, 2> buried_vis{
      bv.data[at((0 * kNumArchetypes + 0) * kNumPlayers + observer)] != 0,
      bv.data[at((1 * kNumArchetypes + 0) * kNumPlayers + observer)] != 0,
  };
  for (int pile = 0; pile < 2; ++pile) {
    if (buried_vis[at(pile)]) {
      for (int a = 0; a < kNumArchetypes; ++a) {
        pool[at(a)] -= std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
      }
    }
  }

  for (int a = 0; a < kNumArchetypes; ++a) {
    if (pool[at(a)] < 0) return false;
  }

  // 1. Reserve known opp hand cards FIRST (fusing min_known_hand & peeked_opp_hand)
  // before sampling opp's hidden Coral Reef shield so shield cannot steal a known Shell.
  int placed = 0;
  if (!opp_hand_vis) {
    const auto eff_min_opp = effective_min_opp_hand(st, observer, &mem_);
    d.hand_counts[at(opp)].fill(0);
    for (int a = 0; a < kNumArchetypes; ++a) {
      const int n = eff_min_opp[at(a)];
      if (n > pool[at(a)]) return false;
      d.hand_counts[at(opp)][at(a)] = static_cast<std::int8_t>(n);
      pool[at(a)] -= n;
      placed += n;
    }
  }

  // 1b. Reserve known buried discard cards BEFORE sampling shield / opp hand /
  // drawn slots so hidden hand/shield sampling cannot consume cards that are
  // deterministically known to sit buried in a discard pile.
  std::array<std::vector<int>, 2> buried_slots_pre;
  std::array<std::vector<int>, 2> unknown_indices_pre;
  for (int pile = 0; pile < 2; ++pile) {
    const int sz = d.discard_size[at(pile)];
    if (buried_vis[at(pile)] || sz < 2) continue;
    const int need_b = sz - 1;
    buried_slots_pre[at(pile)].assign(at(need_b), -1);
    d.discard_buried_counts[at(pile)].fill(0);
    const auto& stack = mem_.pile_stack[at(pile)];
    const bool have_stack = (static_cast<int>(stack.size()) == sz);
    if (have_stack) {
      for (int idx = 0; idx < need_b; ++idx) {
        const int ka = stack[at(idx)];
        if (ka >= 0 && ka < kNumArchetypes) {
          if (pool[at(ka)] <= 0) return false;
          buried_slots_pre[at(pile)][at(idx)] = ka;
          --pool[at(ka)];
          ++d.discard_buried_counts[at(pile)][at(ka)];
        } else {
          unknown_indices_pre[at(pile)].push_back(idx);
        }
      }
    } else {
      for (int idx = 0; idx < need_b; ++idx) unknown_indices_pre[at(pile)].push_back(idx);
    }
  }

  // 2. Sample opp face-down Coral Reef shield if present.
  if (d.has_shield[at(opp)]) {
    std::vector<int> shells;
    for (int sh = 0; sh < kNumShellArchs; ++sh) {
      const int a = kFirstShellArch + sh;
      if (pool[at(a)] > 0) shells.push_back(a);
    }
    if (shells.empty()) return false;
    const int pick = shells[at(static_cast<int>(rng() % shells.size()))];
    d.shield_arch[at(opp)] = static_cast<std::int8_t>(pick);
    --pool[at(pick)];
  } else {
    d.shield_arch[at(opp)] = -1;
  }

  // 3. Complete opp hand if hidden.
  if (!opp_hand_vis) {
    if (d.current_player == opp && d.phase == kPhaseTrioDuo) {
      std::vector<int> held_sf;
      for (int s = 0; s < kNumStarfishArchs; ++s) {
        if (d.hand_counts[at(opp)][at(kFirstStarfishArch + s)] > 0) {
          held_sf.push_back(kFirstStarfishArch + s);
        }
      }
      if (held_sf.empty()) {
        std::vector<int> avail_sf;
        for (int s = 0; s < kNumStarfishArchs; ++s) {
          if (pool[at(kFirstStarfishArch + s)] > 0) avail_sf.push_back(kFirstStarfishArch + s);
        }
        if (avail_sf.empty()) return false;
        const int sf = avail_sf[at(static_cast<int>(rng() % avail_sf.size()))];
        ++d.hand_counts[at(opp)][at(sf)];
        --pool[at(sf)];
        ++placed;
        d.private_pending_arch[at(opp)] = static_cast<std::int8_t>(sf);
      } else {
        d.private_pending_arch[at(opp)] =
            static_cast<std::int8_t>(held_sf[at(static_cast<int>(rng() % held_sf.size()))]);
      }
    }
    const int rem = d.hand_size[at(opp)] - placed;
    if (rem < 0) return false;
    if (rem > 0) {
      bool applied_neural = false;
      if (use_neural_samples && samples_ && !samples_->empty()) {
        const auto& deal = (*samples_)[at(static_cast<int>(rng() % samples_->size()))];
        if (!deal.empty() && static_cast<int>(deal[0].size()) == rem) {
          std::array<int, kNumArchetypes> need_arch{};
          bool ok = true;
          for (int cid : deal[0]) {
            if (cid < 0 || cid >= kNumCards || (!use_extra_salt && is_extra_salt_card(cid))) {
              ok = false;
              break;
            }
            const int a = kCardIdToArch[at(cid)];
            if (++need_arch[at(a)] > pool[at(a)]) { ok = false; break; }
          }
          if (ok) {
            for (int a = 0; a < kNumArchetypes; ++a) {
              if (need_arch[at(a)] > 0) {
                d.hand_counts[at(opp)][at(a)] =
                    static_cast<std::int8_t>(d.hand_counts[at(opp)][at(a)] + need_arch[at(a)]);
                pool[at(a)] -= need_arch[at(a)];
              }
            }
            applied_neural = true;
          }
        }
      }
      if (!applied_neural) {
        std::vector<int> flat;
        for (int a = 0; a < kNumArchetypes; ++a) {
          for (int k = 0; k < pool[at(a)]; ++k) flat.push_back(a);
        }
        if (static_cast<int>(flat.size()) < rem) return false;
        std::shuffle(flat.begin(), flat.end(), rng);
        for (int i = 0; i < rem; ++i) {
          ++d.hand_counts[at(opp)][at(flat[at(i)])];
          --pool[at(flat[at(i)])];
        }
      }
    }
  } else if (d.current_player == opp && d.phase == kPhaseTrioDuo) {
    std::vector<int> held_sf;
    for (int s = 0; s < kNumStarfishArchs; ++s) {
      if (d.hand_counts[at(opp)][at(kFirstStarfishArch + s)] > 0) {
        held_sf.push_back(kFirstStarfishArch + s);
      }
    }
    if (held_sf.empty()) return false;
    d.private_pending_arch[at(opp)] =
        static_cast<std::int8_t>(held_sf[at(static_cast<int>(rng() % held_sf.size()))]);
  }

  // 4. Sample opp mid-turn transient private slots.
  d.drawn_counts[at(opp)].fill(0);
  if (!(d.current_player == opp && d.phase == kPhaseTrioDuo)) {
    d.private_pending_arch[at(opp)] = -1;
  }
  if (d.current_player == opp && d.phase == kPhaseKeepDrawn) {
    std::vector<int> flat;
    for (int a = 0; a < kNumArchetypes; ++a) {
      for (int k = 0; k < pool[at(a)]; ++k) flat.push_back(a);
    }
    if (static_cast<int>(flat.size()) < d.pending_drawn_count) return false;
    std::shuffle(flat.begin(), flat.end(), rng);
    for (int i = 0; i < d.pending_drawn_count; ++i) {
      ++d.drawn_counts[at(opp)][at(flat[at(i)])];
      --pool[at(flat[at(i)])];
    }
  } else if (d.current_player == opp && d.phase == kPhaseDiscardDrawn) {
    std::vector<int> flat;
    for (int a = 0; a < kNumArchetypes; ++a) {
      for (int k = 0; k < pool[at(a)]; ++k) flat.push_back(a);
    }
    if (flat.empty()) return false;
    const int pick = flat[at(static_cast<int>(rng() % flat.size()))];
    d.private_pending_arch[at(opp)] = static_cast<std::int8_t>(pick);
    --pool[at(pick)];
  } else if (d.current_player == opp && d.phase == kPhaseSwapGive) {
    std::vector<int> obs_hand;
    for (int a = 0; a < kNumArchetypes; ++a) {
      for (int k = 0; k < d.hand_counts[at(observer)][at(a)]; ++k) obs_hand.push_back(a);
    }
    if (obs_hand.empty()) return false;
    d.private_pending_arch[at(opp)] =
        static_cast<std::int8_t>(obs_hand[at(static_cast<int>(rng() % obs_hand.size()))]);
  }

  // 5. Sample discard buried cards preserving exact LIFO stack order.
  for (int pile = 0; pile < 2; ++pile) {
    const int sz = d.discard_size[at(pile)];
    d.discard_pile[at(pile)].fill(-1);
    if (sz <= 0) {
      d.discard_buried_counts[at(pile)].fill(0);
      continue;
    }
    if (sz == 1) {
      d.discard_buried_counts[at(pile)].fill(0);
      d.discard_pile[at(pile)][0] = d.discard_top[at(pile)];
      continue;
    }
    const int need_b = sz - 1;
    std::vector<int> buried_slots(at(need_b), -1);

    if (buried_vis[at(pile)]) {
      const auto& stack = mem_.pile_stack[at(pile)];
      const bool have_stack = (static_cast<int>(stack.size()) == sz);
      std::array<int, kNumArchetypes> rem_b{};
      int total_b = 0;
      for (int a = 0; a < kNumArchetypes; ++a) {
        rem_b[at(a)] = std::max(0, static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]));
        total_b += rem_b[at(a)];
      }
      if (total_b != need_b) return false;
      if (have_stack) {
        for (int idx = 0; idx < need_b; ++idx) {
          const int ka = stack[at(idx)];
          if (ka >= 0 && ka < kNumArchetypes && rem_b[at(ka)] > 0) {
            buried_slots[at(idx)] = ka;
            --rem_b[at(ka)];
          }
        }
      }
      std::vector<int> rem_vec;
      for (int a = 0; a < kNumArchetypes; ++a) {
        for (int k = 0; k < rem_b[at(a)]; ++k) rem_vec.push_back(a);
      }
      std::shuffle(rem_vec.begin(), rem_vec.end(), rng);
      std::size_t rpos = 0;
      for (int idx = 0; idx < need_b; ++idx) {
        if (buried_slots[at(idx)] < 0) {
          buried_slots[at(idx)] = rem_vec[rpos++];
        }
      }
    } else {
      buried_slots = std::move(buried_slots_pre[at(pile)]);
      const auto& unknown_indices = unknown_indices_pre[at(pile)];

      if (!unknown_indices.empty()) {
        std::vector<int> crab_cands;
        for (int a = 0; a < kNumArchetypes; ++a) {
          const int cap =
              std::min(pool[at(a)], static_cast<int>(mem_.crab_uncertain_pool[at(pile)][at(a)]));
          for (int k = 0; k < cap; ++k) crab_cands.push_back(a);
        }
        std::shuffle(crab_cands.begin(), crab_cands.end(), rng);

        std::vector<int> seen_cands;
        for (int a = 0; a < kNumArchetypes; ++a) {
          const int top_sub = (a == d.discard_top[at(pile)]) ? 1 : 0;
          const int placed_b = static_cast<int>(d.discard_buried_counts[at(pile)][at(a)]);
          const int rem_seen =
              std::max(0, static_cast<int>(mem_.pile_seen_counts[at(pile)][at(a)]) - top_sub - placed_b);
          const int cap = std::min(pool[at(a)], rem_seen);
          for (int k = 0; k < cap; ++k) seen_cands.push_back(a);
        }
        std::shuffle(seen_cands.begin(), seen_cands.end(), rng);

        std::size_t fill_pos = 0;
        auto try_fill = [&](const std::vector<int>& cands) {
          for (int a : cands) {
            if (fill_pos >= unknown_indices.size()) break;
            if (pool[at(a)] <= 0) continue;
            const int idx = unknown_indices[fill_pos++];
            buried_slots[at(idx)] = a;
            --pool[at(a)];
            ++d.discard_buried_counts[at(pile)][at(a)];
          }
        };
        try_fill(crab_cands);
        if (fill_pos < unknown_indices.size()) try_fill(seen_cands);
        if (fill_pos < unknown_indices.size()) {
          std::vector<int> rem_pool;
          for (int a = 0; a < kNumArchetypes; ++a) {
            for (int k = 0; k < pool[at(a)]; ++k) rem_pool.push_back(a);
          }
          std::shuffle(rem_pool.begin(), rem_pool.end(), rng);
          if (rem_pool.size() < unknown_indices.size() - fill_pos) return false;
          try_fill(rem_pool);
        }
        if (fill_pos < unknown_indices.size()) return false;
      }
    }

    for (int i = 0; i < need_b; ++i) {
      d.discard_pile[at(pile)][at(i)] = static_cast<std::int8_t>(buried_slots[at(i)]);
    }
    d.discard_pile[at(pile)][at(sz - 1)] = d.discard_top[at(pile)];
  }

  // 6. Fill unseen draw deck with exact remaining unseen cards.
  d.deck.fill(-1);
  std::vector<int> deck_vec;
  for (int a = 0; a < kNumArchetypes; ++a) {
    for (int k = 0; k < pool[at(a)]; ++k) deck_vec.push_back(a);
  }
  if (static_cast<int>(deck_vec.size()) != d.deck_size) return false;
  std::shuffle(deck_vec.begin(), deck_vec.end(), rng);
  for (int i = 0; i < d.deck_size; ++i) {
    d.deck[at(i)] = static_cast<std::int8_t>(deck_vec[at(i)]);
  }

  // 7. Fill unseen event deck.
  d.event_deck.fill(0);
  if (d.extra_pepper != 0) {
    std::vector<int> ev_vec;
    for (int ev = 1; ev <= kNumEvents; ++ev) {
      if (ev == d.table_event || ev == d.player_event[0] || ev == d.player_event[1]) continue;
      if ((d.event_discard_mask & (1 << (ev - 1))) != 0) continue;
      ev_vec.push_back(ev);
    }
    if (static_cast<int>(ev_vec.size()) != d.event_deck_size) return false;
    std::shuffle(ev_vec.begin(), ev_vec.end(), rng);
    for (int i = 0; i < d.event_deck_size; ++i) {
      d.event_deck[at(i)] = static_cast<std::int8_t>(ev_vec[at(i)]);
    }
  } else {
    d.event_deck_size = 0;
  }

  if (!d.terminal && SeaSaltRules().legal_actions(st).empty()) return false;
  return true;
}

void SeaSaltBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                            const IBeliefFeatureExtractor* extractor,
                                            const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kNumCards || layout.segments != 1) {
    throw std::logic_error("seasalt tracker: unexpected belief sequence layout");
  }

  const auto& st = checked_cast<SeaSaltState>(root_state);
  if (st.is_terminal()) return;
  const int opp = 1 - root_player;
  bool opp_vis = false;
  std::array<bool, 2> buried_vis{false, false};
  auto pool_arch = compute_unseen_archetype_pool(st, root_player, &opp_vis, &buried_vis);
  if (opp_vis) return;

  const auto eff_min_opp = effective_min_opp_hand(st, root_player, &mem_);
  int known_cnt = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int k = std::min(pool_arch[at(a)], eff_min_opp[at(a)]);
    pool_arch[at(a)] -= k;
    known_cnt += k;
  }
  const int need_unknown = static_cast<int>(st.data.hand_size[at(opp)]) - known_cnt;
  if (need_unknown <= 0) return;

  // Subtract known buried cards from hidden discard stacks so neural samples cannot consume them.
  for (int pile = 0; pile < 2; ++pile) {
    if (buried_vis[at(pile)]) continue;
    const int sz = st.data.discard_size[at(pile)];
    const auto& stack = mem_.pile_stack[at(pile)];
    if (sz >= 2 && static_cast<int>(stack.size()) == sz) {
      for (int idx = 0; idx < sz - 1; ++idx) {
        const int ka = stack[at(idx)];
        if (ka >= 0 && ka < kNumArchetypes && pool_arch[at(ka)] > 0) {
          --pool_arch[at(ka)];
        }
      }
    }
  }

  // Reserve 1 unseen Shell for opponent's face-down Coral Reef shield before neural sampling.
  if (st.data.has_shield[at(opp)] != 0 && st.data.shield_arch[at(opp)] < 0) {
    int best_sh = -1;
    int best_cnt = 0;
    for (int s = 0; s < kNumShellArchs; ++s) {
      const int sh = kFirstShellArch + s;
      if (pool_arch[at(sh)] > best_cnt) {
        best_cnt = pool_arch[at(sh)];
        best_sh = sh;
      }
    }
    if (best_sh >= 0) {
      --pool_arch[at(best_sh)];
    }
  }

  belief_sequence::Problem problem;
  problem.pool.assign(at(kNumCards), 0);
  std::array<int, kNumArchetypes> emitted{};
  int total_pool = 0;
  const bool use_extra_salt = (st.data.extra_salt != 0);
  for (int cid = 0; cid < kNumCards; ++cid) {
    if (!use_extra_salt && is_extra_salt_card(cid)) continue;
    const int a = kCardIdToArch[at(cid)];
    if (emitted[at(a)] < pool_arch[at(a)]) {
      problem.pool[at(cid)] = 1;
      ++emitted[at(a)];
      ++total_pool;
    }
  }
  if (need_unknown > total_pool) return;
  problem.sizes = {need_unknown};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("seasalt tracker: belief feature size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x53454153414c5442ULL);
  samples_ = std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_ = hash;
}

SeaSaltAnalyticBeliefSummary compute_analytic_belief_summary(
    const SeaSaltState& masked_st, int observer, const SeaSaltBeliefMemory* mem) {
  SeaSaltAnalyticBeliefSummary out;
  if (observer < 0 || observer >= kNumPlayers) return out;

  const auto& d = masked_st.data;
  const int opp = 1 - observer;
  const auto tbl = compute_played_table_counts(d);

  bool opp_vis = false;
  std::array<bool, 2> buried_vis{false, false};
  const auto pool_arch = compute_unseen_archetype_pool(masked_st, observer, &opp_vis, &buried_vis);
  const auto buried_known = compute_buried_known_counts(masked_st, mem, buried_vis);

  std::array<float, kNumArchetypes> free_pool{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    free_pool[at(a)] = static_cast<float>(pool_arch[at(a)]);
  }
  // Remove known buried cards from free unseen pool when pile buried counts are not revealed.
  for (int pile = 0; pile < 2; ++pile) {
    if (buried_vis[at(pile)]) continue;
    for (int a = 0; a < kNumArchetypes; ++a) {
      free_pool[at(a)] = std::max(0.0f, free_pool[at(a)] - static_cast<float>(buried_known[at(pile)][at(a)]));
    }
  }

  // Reserve 1 unseen Shell proportionally if opponent has a face-down Coral Reef shield.
  if (d.has_shield[at(opp)] != 0) {
    bool shield_known = false;
    static const std::string kShieldKey("shield_arch");
    const auto& sv = viz::viz_get(masked_st, kShieldKey);
    if (sv.data[at(opp * kNumPlayers + observer)] != 0 && d.shield_arch[at(opp)] >= 0) {
      shield_known = true;
      const int sa = d.shield_arch[at(opp)];
      if (sa >= 0 && sa < kNumArchetypes) {
        free_pool[at(sa)] = std::max(0.0f, free_pool[at(sa)] - 1.0f);
      }
    }
    if (!shield_known) {
      float shell_sum = 0.0f;
      for (int s = 0; s < kNumShellArchs; ++s) {
        shell_sum += free_pool[at(kFirstShellArch + s)];
      }
      if (shell_sum > 1e-6f) {
        const float take = std::min(1.0f, shell_sum) / shell_sum;
        for (int s = 0; s < kNumShellArchs; ++s) {
          free_pool[at(kFirstShellArch + s)] =
              std::max(0.0f, free_pool[at(kFirstShellArch + s)] * (1.0f - take));
        }
      }
    }
  }

  if (opp_vis) {
    for (int a = 0; a < kNumArchetypes; ++a) {
      out.opp_expected_arch[at(a)] =
          static_cast<float>(std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)])));
    }
  } else {
    const auto eff_min_opp = effective_min_opp_hand(masked_st, observer, mem);
    float placed_expected = 0.0f;
    for (int a = 0; a < kNumArchetypes; ++a) {
      const float known = std::min(free_pool[at(a)], static_cast<float>(eff_min_opp[at(a)]));
      out.opp_expected_arch[at(a)] = known;
      free_pool[at(a)] = std::max(0.0f, free_pool[at(a)] - known);
      placed_expected += known;
    }

    float rem_unknown_slots =
        std::max(0.0f, static_cast<float>(d.hand_size[at(opp)]) - placed_expected);

    // Apply clean Crab-uncertain deduction boost when opponent took from a known pool.
    if (mem != nullptr && rem_unknown_slots > 1e-6f) {
      for (int pile = 0; pile < 2; ++pile) {
        if (mem->crab_last_actor[at(pile)] == opp && mem->crab_actor_clean[at(pile)] &&
            mem->crab_missing_count[at(pile)] > 0 && rem_unknown_slots > 1e-6f) {
          float crab_sum = 0.0f;
          for (int a = 0; a < kNumArchetypes; ++a) {
            crab_sum +=
                std::min(free_pool[at(a)], static_cast<float>(mem->crab_uncertain_pool[at(pile)][at(a)]));
          }
          if (crab_sum > 1e-6f) {
            const float take_cnt = std::min(
                rem_unknown_slots,
                std::min(crab_sum, static_cast<float>(mem->crab_missing_count[at(pile)])));
            for (int a = 0; a < kNumArchetypes; ++a) {
              const float w = std::min(
                  free_pool[at(a)], static_cast<float>(mem->crab_uncertain_pool[at(pile)][at(a)]));
              if (w > 0.0f) {
                const float add = take_cnt * (w / crab_sum);
                out.opp_expected_arch[at(a)] += add;
                free_pool[at(a)] = std::max(0.0f, free_pool[at(a)] - add);
              }
            }
            rem_unknown_slots = std::max(0.0f, rem_unknown_slots - take_cnt);
          }
        }
      }
    }

    // Distribute remaining unknown opponent hand slots uniformly over free unseen pool.
    if (rem_unknown_slots > 1e-6f) {
      float total_free = 0.0f;
      for (int a = 0; a < kNumArchetypes; ++a) total_free += free_pool[at(a)];
      if (total_free > 1e-6f) {
        const float ratio = std::min(1.0f, rem_unknown_slots / total_free);
        for (int a = 0; a < kNumArchetypes; ++a) {
          const float add = free_pool[at(a)] * ratio;
          out.opp_expected_arch[at(a)] += add;
          free_pool[at(a)] = std::max(0.0f, free_pool[at(a)] - add);
        }
      }
    }
  }

  // Remaining free pool goes to draw deck (plus any unknown buried discard slots).
  float total_deck_pool = 0.0f;
  for (int a = 0; a < kNumArchetypes; ++a) total_deck_pool += free_pool[at(a)];
  if (total_deck_pool > 1e-6f && d.deck_size > 0) {
    const float scale = std::min(1.0f, static_cast<float>(d.deck_size) / total_deck_pool);
    for (int a = 0; a < kNumArchetypes; ++a) {
      out.deck_expected_arch[at(a)] = free_pool[at(a)] * scale;
    }
  }

  for (int a = 0; a < kNumArchetypes; ++a) {
    const int c = kArchetypes[at(a)].color;
    out.opp_expected_color[at(c)] +=
        static_cast<float>(tbl[at(opp)][at(a)]) + out.opp_expected_arch[at(a)];
  }
  return out;
}

void SeaSaltV1BeliefFeatureExtractor::extract(const IGameState& masked_state,
                                              int perspective_player,
                                              const IBeliefTracker* tracker,
                                              std::vector<float>* out) const {
  out->assign(at(kV1BeliefFeatureDim), 0.0f);
  if (perspective_player < 0 || perspective_player >= kNumPlayers) return;
  const auto& st = checked_cast<SeaSaltState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* bt = dynamic_cast<const SeaSaltBeliefTracker*>(tracker);

  const auto tbl = compute_played_table_counts(d);
  bool opp_vis = false;
  const auto pool_arch = compute_unseen_archetype_pool(st, me, &opp_vis);
  std::array<int, kNumArchetypes> opp_mk{};
  for (int a = 0; a < kNumArchetypes; ++a) {
    if (opp_vis) {
      opp_mk[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]));
    } else if (bt != nullptr) {
      opp_mk[at(a)] = std::max(0, static_cast<int>(bt->memory().min_known_hand[at(opp)][at(a)]));
    }
  }

  int off = 0;
  // 1. 6 * 54 = 324 archetype vectors.
  for (int a = 0; a < kNumArchetypes; ++a) {
    (*out)[at(off++)] = static_cast<float>(std::max(0, static_cast<int>(d.hand_counts[at(me)][at(a)]))) / 4.0f;
  }
  for (int a = 0; a < kNumArchetypes; ++a) (*out)[at(off++)] = static_cast<float>(tbl[at(me)][at(a)]) / 4.0f;
  for (int a = 0; a < kNumArchetypes; ++a) (*out)[at(off++)] = static_cast<float>(tbl[at(opp)][at(a)]) / 4.0f;
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int rem_pool = opp_vis ? pool_arch[at(a)] : std::max(0, pool_arch[at(a)] - opp_mk[at(a)]);
    (*out)[at(off++)] = static_cast<float>(rem_pool) / 4.0f;
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    (*out)[at(off++)] = static_cast<float>(opp_mk[at(a)]) / 4.0f;
  }
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int ps = (bt != nullptr) ? (static_cast<int>(bt->memory().pile_seen_counts[0][at(a)]) +
                                      static_cast<int>(bt->memory().pile_seen_counts[1][at(a)]))
                                   : 0;
    (*out)[at(off++)] = static_cast<float>(ps) / 4.0f;
  }

  // 2. Opponent behavioral kind vectors (3 * 19 = 57).
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int tk = (bt != nullptr) ? static_cast<int>(bt->memory().take_kind_counts[at(opp)][at(k)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(tk) / 4.0f);
  }
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int dk = (bt != nullptr) ? static_cast<int>(bt->memory().discard_kind_counts[at(opp)][at(k)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(dk) / 4.0f);
  }
  for (int k = 0; k < kNumCardKinds; ++k) {
    const int pk = (bt != nullptr) ? static_cast<int>(bt->memory().pass_top_kind_counts[at(opp)][at(k)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(pk) / 5.0f);
  }

  // 3. Color behavioral vectors (5 * 11 = 55).
  for (int seat : {me, opp}) {
    for (int c = 0; c < kNumColors; ++c) {
      const int tc = (bt != nullptr) ? static_cast<int>(bt->memory().take_color_counts[at(seat)][at(c)]) : 0;
      (*out)[at(off++)] = std::min(1.5f, static_cast<float>(tc) / 5.0f);
    }
    for (int c = 0; c < kNumColors; ++c) {
      const int dc = (bt != nullptr) ? static_cast<int>(bt->memory().discard_color_counts[at(seat)][at(c)]) : 0;
      (*out)[at(off++)] = std::min(1.5f, static_cast<float>(dc) / 5.0f);
    }
  }
  for (int c = 0; c < kNumColors; ++c) {
    const int pc = (bt != nullptr) ? static_cast<int>(bt->memory().pass_top_color_counts[at(opp)][at(c)]) : 0;
    (*out)[at(off++)] = std::min(1.5f, static_cast<float>(pc) / 5.0f);
  }

  // 4. Proper 12-dim one-hot event vectors + event_discard_mask (4 * 12 = 48).
  if (d.extra_pepper != 0) {
    for (int ev = 1; ev <= kNumEvents; ++ev) (*out)[at(off++)] = (d.table_event == ev) ? 1.0f : 0.0f;
    for (int ev = 1; ev <= kNumEvents; ++ev) (*out)[at(off++)] = (d.player_event[at(me)] == ev) ? 1.0f : 0.0f;
    for (int ev = 1; ev <= kNumEvents; ++ev) (*out)[at(off++)] = (d.player_event[at(opp)] == ev) ? 1.0f : 0.0f;
    for (int ev = 1; ev <= kNumEvents; ++ev) {
      (*out)[at(off++)] = ((d.event_discard_mask & (1 << (ev - 1))) != 0) ? 1.0f : 0.0f;
    }
  } else {
    off += 4 * kNumEvents;
  }

  // 5. Visible discard_top[0/1] presence / kind-category / color features (15).
  for (int pile = 0; pile < 2; ++pile) {
    const int top_a = (d.discard_size[at(pile)] > 0) ? static_cast<int>(d.discard_top[at(pile)]) : -1;
    const bool present = (top_a >= 0 && top_a < kNumArchetypes);
    (*out)[at(off++)] = present ? 1.0f : 0.0f;
    const int cat_idx = present ? ((kArchetypes[at(top_a)].kind / 10) - 1) : -1;
    for (int cat = 0; cat < 5; ++cat) {
      (*out)[at(off++)] = (cat_idx == cat) ? 1.0f : 0.0f;
    }
    (*out)[at(off++)] = present ? (static_cast<float>(kArchetypes[at(top_a)].color + 1) / 11.0f) : 0.0f;
  }
  const bool same_top_col = (d.discard_size[0] > 0 && d.discard_size[1] > 0 &&
                             d.discard_top[0] >= 0 && d.discard_top[1] >= 0 &&
                             kArchetypes[at(d.discard_top[0])].color ==
                                 kArchetypes[at(d.discard_top[1])].color);
  (*out)[at(off++)] = same_top_col ? 1.0f : 0.0f;

  // 6. Match / round / hand / deck / shield / stunned / turn scalars (13 -> total 512).
  (*out)[at(off++)] = static_cast<float>(d.scores[at(me)]) / 40.0f;
  (*out)[at(off++)] = static_cast<float>(d.scores[at(opp)]) / 40.0f;
  (*out)[at(off++)] = static_cast<float>(d.hand_size[at(me)]) / 16.0f;
  (*out)[at(off++)] = static_cast<float>(d.hand_size[at(opp)]) / 16.0f;
  const float total_cards = static_cast<float>(active_num_cards(d.extra_salt != 0));
  (*out)[at(off++)] = static_cast<float>(d.deck_size) / total_cards;
  (*out)[at(off++)] = static_cast<float>(d.discard_size[0]) / 33.0f;
  (*out)[at(off++)] = static_cast<float>(d.discard_size[1]) / 33.0f;
  (*out)[at(off++)] = static_cast<float>(d.round) / 12.0f;
  (*out)[at(off++)] = d.has_shield[at(me)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = d.has_shield[at(opp)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = d.stunned[at(me)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = d.stunned[at(opp)] ? 1.0f : 0.0f;
  (*out)[at(off++)] = (d.turn_player == me) ? 1.0f : 0.0f;
  if (off != kV1BeliefFeatureDim) {
    throw std::logic_error("seasalt v1 belief feature offset mismatch");
  }
}

void SeaSaltBeliefFeatureExtractor::extract(const IGameState& masked_state,
                                            int perspective_player,
                                            const IBeliefTracker* tracker,
                                            std::vector<float>* out) const {
  out->assign(at(kBeliefFeatureDim), 0.0f);
  if (perspective_player < 0 || perspective_player >= kNumPlayers) return;
  const auto& st = checked_cast<SeaSaltState>(masked_state);
  const auto& d = st.data;
  const int me = perspective_player;
  const int opp = 1 - me;
  const auto* bt = dynamic_cast<const SeaSaltBeliefTracker*>(tracker);
  const SeaSaltBeliefMemory* mem = (bt != nullptr) ? &bt->memory() : nullptr;

  const auto tbl = compute_played_table_counts(d);
  bool opp_vis = false;
  std::array<bool, 2> buried_vis{false, false};
  const auto pool_arch = compute_unseen_archetype_pool(st, me, &opp_vis, &buried_vis);
  const auto eff_min_opp = effective_min_opp_hand(st, me, mem);
  const auto buried_known = compute_buried_known_counts(st, mem, buried_vis);

  std::array<int, kNumArchetypes> my_hand{};
  std::array<int, kNumArchetypes> rem_unseen_pool{};
  int opp_known_total = 0;
  for (int a = 0; a < kNumArchetypes; ++a) {
    my_hand[at(a)] = std::max(0, static_cast<int>(d.hand_counts[at(me)][at(a)]));
    rem_unseen_pool[at(a)] =
        opp_vis ? pool_arch[at(a)] : std::max(0, pool_arch[at(a)] - eff_min_opp[at(a)]);
    opp_known_total += eff_min_opp[at(a)];
  }

  std::array<int, kNumColors> opp_known_color{};
  std::array<int, kNumColors> my_known_color{};
  std::array<int, kNumColors> unseen_color{};
  std::array<int, kNumColors> total_active_color{};
  std::array<int, kNumCardKinds> opp_known_kind{};
  const bool use_extra_salt = (d.extra_salt != 0);
  for (int a = 0; a < kNumArchetypes; ++a) {
    const int col = kArchetypes[at(a)].color;
    const int k_idx = kind_to_rel_id(kArchetypes[at(a)].kind) - 1;
    const int opp_k = eff_min_opp[at(a)] + tbl[at(opp)][at(a)];
    const int my_k = my_hand[at(a)] + tbl[at(me)][at(a)];
    opp_known_color[at(col)] += opp_k;
    my_known_color[at(col)] += my_k;
    unseen_color[at(col)] += rem_unseen_pool[at(a)];
    total_active_color[at(col)] += active_arch_copies(a, use_extra_salt);
    if (k_idx >= 0 && k_idx < kNumCardKinds) {
      opp_known_kind[at(k_idx)] += opp_k;
    }
  }

  // Opponent known counts by raw card kind (for multiplier/collector synergy).
  auto opp_kind_total = [&](int kind) {
    const int k_idx = kind_to_rel_id(kind) - 1;
    return (k_idx >= 0 && k_idx < kNumCardKinds) ? opp_known_kind[at(k_idx)] : 0;
  };

  const bool dance_shells = player_has_event(d, opp, kEventDanceShells);
  const bool kraken = player_has_event(d, opp, kEventKraken);
  const bool water_rodeo = player_has_event(d, opp, kEventWaterRodeo);
  const bool dance_mermaids = player_has_event(d, opp, kEventDanceMermaids);
  const bool dolphins = player_has_event(d, opp, kEventDolphins);
  const auto& first_cid = first_cid_table();
  const auto& duos = all_duos();

  auto tok_ptr = [&](int tok) { return &(*out)[at(tok * kBeliefTokenDim)]; };
  auto set_card_kind_onehot = [](float* dst, int offset, int arch) {
    if (arch < 0 || arch >= kNumArchetypes) return;
    const int k_idx = kind_to_rel_id(kArchetypes[at(arch)].kind) - 1;
    if (k_idx >= 0 && k_idx < kNumCardKinds) dst[offset + k_idx] = 1.0f;
  };
  auto set_card_color_onehot = [](float* dst, int offset, int arch) {
    if (arch < 0 || arch >= kNumArchetypes) return;
    const int c = kArchetypes[at(arch)].color;
    if (c >= 0 && c < kNumColors) dst[offset + c] = 1.0f;
  };

  // 1. Tokens [0..65]: 66 physical card tokens.
  for (int cid = 0; cid < kNumCards; ++cid) {
    float* t = tok_ptr(cid);
    const int arch = kCardIdToArch[at(cid)];
    const auto& info = kArchetypes[at(arch)];
    const int copy_ord = cid - first_cid[at(arch)];
    const bool enabled = use_extra_salt || !is_extra_salt_card(cid);
    const int k_idx = kind_to_rel_id(info.kind) - 1;
    const int col = info.color;

    t[0] = 1.0f;  // type = Card [1,0,0,0,0]
    t[5] = enabled ? 1.0f : 0.0f;
    if (k_idx >= 0 && k_idx < kNumCardKinds) t[6 + k_idx] = 1.0f;
    if (col >= 0 && col < kNumColors) t[25 + col] = 1.0f;

    if (!enabled) continue;

    t[36] = (copy_ord < my_hand[at(arch)]) ? 1.0f : 0.0f;
    t[37] = (copy_ord < eff_min_opp[at(arch)]) ? 1.0f : 0.0f;
    t[38] = (copy_ord < rem_unseen_pool[at(arch)]) ? 1.0f : 0.0f;
    t[39] = static_cast<float>(copy_ord) / 3.0f;

    t[40] = static_cast<float>(my_hand[at(arch)]) / 4.0f;
    t[41] = static_cast<float>(eff_min_opp[at(arch)]) / 4.0f;
    t[42] = static_cast<float>(rem_unseen_pool[at(arch)]) / 4.0f;
    t[43] = (d.discard_size[0] > 0 && d.discard_top[0] == arch) ? 1.0f : 0.0f;
    t[44] = (d.discard_size[1] > 0 && d.discard_top[1] == arch) ? 1.0f : 0.0f;
    t[45] = (mem != nullptr && mem->second_from_top(0) == arch) ? 1.0f : 0.0f;
    t[46] = (mem != nullptr && mem->second_from_top(1) == arch) ? 1.0f : 0.0f;
    t[47] = static_cast<float>(buried_known[0][at(arch)]) / 2.0f;
    t[48] = static_cast<float>(buried_known[1][at(arch)]) / 2.0f;
    t[49] = (mem != nullptr) ? static_cast<float>(mem->crab_uncertain_pool[0][at(arch)]) / 3.0f : 0.0f;
    t[50] = (mem != nullptr) ? static_cast<float>(mem->crab_uncertain_pool[1][at(arch)]) / 3.0f : 0.0f;
    t[51] = static_cast<float>(tbl[at(opp)][at(arch)]) / 4.0f;

    if (mem != nullptr && k_idx >= 0 && k_idx < kNumCardKinds) {
      t[52] = std::min(1.5f, static_cast<float>(mem->take_kind_counts[at(opp)][at(k_idx)]) / 4.0f);
      t[53] = std::min(1.5f, static_cast<float>(mem->discard_kind_counts[at(opp)][at(k_idx)]) / 4.0f);
      t[54] = std::min(1.5f, static_cast<float>(mem->pass_top_kind_counts[at(opp)][at(k_idx)]) / 4.0f);
    }
    if (mem != nullptr && col >= 0 && col < kNumColors) {
      t[55] = std::min(1.5f, static_cast<float>(mem->take_color_counts[at(opp)][at(col)]) / 6.0f);
      t[56] = std::min(1.5f, static_cast<float>(mem->discard_color_counts[at(opp)][at(col)]) / 6.0f);
      t[57] = std::min(1.5f, static_cast<float>(mem->pass_top_color_counts[at(opp)][at(col)]) / 6.0f);
    }
    t[58] = (col >= 0 && col < kNumColors) ? static_cast<float>(opp_known_color[at(col)]) / 8.0f : 0.0f;
    t[59] = (k_idx >= 0 && k_idx < kNumCardKinds) ? static_cast<float>(opp_known_kind[at(k_idx)]) / 6.0f : 0.0f;

    // [60]: opp_pair_ready (known duo partner in opp hand OR known multiplier synergy).
    bool pair_ready = false;
    for (int b = 0; b < kNumArchetypes; ++b) {
      if (eff_min_opp[at(b)] <= 0) continue;
      const int did = find_duo_id(arch, b);
      if (did >= 0 && (!duos[at(did)].requires_water_rodeo || water_rodeo)) {
        pair_ready = true;
        break;
      }
    }
    if (!pair_ready) {
      if ((info.kind == kKindBoat && opp_kind_total(kKindLighthouse) > 0) ||
          (info.kind == kKindLighthouse && opp_kind_total(kKindBoat) > 0) ||
          (info.kind == kKindFish && opp_kind_total(kKindShoalFish) > 0) ||
          (info.kind == kKindShoalFish && opp_kind_total(kKindFish) > 0) ||
          (info.kind == kKindPenguin && opp_kind_total(kKindPenguinColony) > 0) ||
          (info.kind == kKindPenguinColony && opp_kind_total(kKindPenguin) > 0) ||
          (info.kind == kKindSailor && opp_kind_total(kKindCaptain) > 0) ||
          (info.kind == kKindCaptain && opp_kind_total(kKindSailor) > 0) ||
          (info.kind == kKindCrab && opp_kind_total(kKindCastCrabs) > 0) ||
          (info.kind == kKindCastCrabs && opp_kind_total(kKindCrab) > 0) ||
          (info.kind == kKindSeahorse &&
           (opp_kind_total(kKindShell) > 0 || opp_kind_total(kKindOctopus) > 0 ||
            opp_kind_total(kKindPenguin) > 0 || opp_kind_total(kKindSailor) > 0))) {
        pair_ready = true;
      }
    }
    t[60] = pair_ready ? 1.0f : 0.0f;

    // [61]: opp_collector_marginal / 5.0f.
    int col_marginal = 0;
    if (info.kind == kKindShell || info.kind == kKindOctopus ||
        info.kind == kKindPenguin || info.kind == kKindSailor) {
      const int cur = opp_kind_total(info.kind);
      col_marginal = collector_points_for_kind(info.kind, cur + 1, dance_shells, kraken) -
                     collector_points_for_kind(info.kind, cur, dance_shells, kraken);
    } else if (info.kind == kKindLighthouse) {
      col_marginal = opp_kind_total(kKindBoat);
    } else if (info.kind == kKindShoalFish) {
      col_marginal = opp_kind_total(kKindFish);
    } else if (info.kind == kKindPenguinColony) {
      col_marginal = 2 * opp_kind_total(kKindPenguin);
    } else if (info.kind == kKindCaptain) {
      col_marginal = 3 * opp_kind_total(kKindSailor);
    } else if (info.kind == kKindCastCrabs) {
      col_marginal = opp_kind_total(kKindCrab);
    } else if (info.kind == kKindSeahorse && opp_kind_total(kKindSeahorse) == 0) {
      constexpr int kCK[4] = {kKindShell, kKindOctopus, kKindPenguin, kKindSailor};
      constexpr int kCM[4] = {6, 5, 3, 2};
      constexpr int kCC[4] = {10, 12, 5, 5};
      for (int i = 0; i < 4; ++i) {
        const int c = opp_kind_total(kCK[i]);
        if (c > 0 && c < kCM[i]) {
          const int cur_p = collector_points_for_kind(kCK[i], c, dance_shells, kraken);
          const int nxt_p = std::min(kCC[i], collector_points_for_kind(kCK[i], c + 1, dance_shells, kraken));
          col_marginal = std::max(col_marginal, nxt_p - cur_p);
        }
      }
    }
    t[61] = std::min(1.5f, static_cast<float>(std::max(0, col_marginal)) / 5.0f);

    // [62]: event_synergy (Water Rodeo / Kraken / Dance of Shells / Dance of Mermaids / Dolphins).
    const bool ev_syn =
        (water_rodeo && (info.kind == kKindSwimmer || info.kind == kKindShark)) ||
        (kraken && info.kind == kKindOctopus) ||
        (dance_shells && info.kind == kKindShell) ||
        (dance_mermaids && info.kind == kKindMermaid) ||
        (dolphins && is_collector_for_dolphins(arch));
    t[62] = ev_syn ? 1.0f : 0.0f;
    t[63] = static_cast<float>(tbl[at(me)][at(arch)]) / 4.0f;
  }

  // 2. Token [66]: Global Context Token.
  {
    float* t = tok_ptr(66);
    t[1] = 1.0f;  // type = Global [0,1,0,0,0]
    t[5] = use_extra_salt ? 1.0f : 0.0f;
    t[6] = (d.extra_pepper != 0) ? 1.0f : 0.0f;
    t[7] = static_cast<float>(d.round) / 6.0f;
    t[8] = static_cast<float>(d.ply) / 80.0f;
    const float active_cards = static_cast<float>(active_num_cards(use_extra_salt));
    t[9] = static_cast<float>(d.deck_size) / active_cards;
    t[10] = static_cast<float>(d.event_deck_size) / 12.0f;
    t[11] = static_cast<float>(d.hand_size[at(opp)]) / 10.0f;
    t[12] = static_cast<float>(d.hand_size[at(me)]) / 10.0f;
    const int opp_unknown_slots = std::max(0, static_cast<int>(d.hand_size[at(opp)]) - opp_known_total);
    t[13] = static_cast<float>(opp_unknown_slots) / 10.0f;
    t[14] = static_cast<float>(d.scores[at(opp)]) / 40.0f;
    t[15] = static_cast<float>(d.scores[at(me)]) / 40.0f;

    // Viz-safe public + known opponent round points.
    SeaSaltData pub_d = d;
    pub_d.hand_counts[at(opp)].fill(0);
    for (int a = 0; a < kNumArchetypes; ++a) {
      pub_d.hand_counts[at(opp)][at(a)] = static_cast<std::int8_t>(eff_min_opp[at(a)]);
    }
    const int opp_public_pts = compute_card_points(pub_d, opp);
    const int opp_gap = std::max(0, points_to_end_round(d, opp) - opp_public_pts);
    t[16] = static_cast<float>(opp_public_pts) / 15.0f;
    t[17] = static_cast<float>(opp_gap) / 10.0f;
    t[18] = d.has_shield[at(opp)] ? 1.0f : 0.0f;
    t[19] = d.has_shield[at(me)] ? 1.0f : 0.0f;
    t[20] = d.stunned[at(opp)] ? 1.0f : 0.0f;
    t[21] = d.stunned[at(me)] ? 1.0f : 0.0f;
    if (d.phase >= 0 && d.phase <= kPhaseKeepEvent) t[22 + d.phase] = 1.0f;
    if (d.announcement >= 0 && d.announcement <= kAnnMermaids) t[35 + d.announcement] = 1.0f;
    t[40] = (d.caller == opp) ? 1.0f : 0.0f;
    t[41] = (d.caller == me) ? 1.0f : 0.0f;
    if (d.extra_pepper != 0) {
      if (d.table_event >= 1 && d.table_event <= kNumEvents) t[42 + (d.table_event - 1)] = 1.0f;
      t[54] = (d.player_event[at(opp)] > 0) ? 1.0f : 0.0f;
      t[55] = (d.player_event[at(me)] > 0) ? 1.0f : 0.0f;
    }
    t[56] = (d.turn_player == opp) ? 1.0f : 0.0f;
    t[57] = (d.bga_rules != 0) ? 1.0f : 0.0f;
  }

  // 3. Tokens [67..77]: 11 Color Tokens.
  std::array<int, kNumColors> color_rank_order{};
  for (int c = 0; c < kNumColors; ++c) color_rank_order[at(c)] = c;
  std::sort(color_rank_order.begin(), color_rank_order.end(), [&](int a, int b) {
    if (opp_known_color[at(a)] != opp_known_color[at(b)]) {
      return opp_known_color[at(a)] > opp_known_color[at(b)];
    }
    return a < b;
  });
  std::array<int, kNumColors> opp_color_rank{};
  opp_color_rank.fill(-1);
  for (int r = 0; r < 4; ++r) {
    const int c = color_rank_order[at(r)];
    if (opp_known_color[at(c)] > 0) opp_color_rank[at(c)] = r;
  }
  for (int c = 0; c < kNumColors; ++c) {
    float* t = tok_ptr(67 + c);
    t[2] = 1.0f;  // type = Color [0,0,1,0,0]
    t[5 + c] = 1.0f;
    t[16] = static_cast<float>(opp_known_color[at(c)]) / 8.0f;
    t[17] = static_cast<float>(my_known_color[at(c)]) / 8.0f;
    t[18] = static_cast<float>(unseen_color[at(c)]) / 8.0f;
    t[19] = static_cast<float>(total_active_color[at(c)]) / 10.0f;
    if (mem != nullptr) {
      t[20] = std::min(1.5f, static_cast<float>(mem->take_color_counts[at(opp)][at(c)]) / 6.0f);
      t[21] = std::min(1.5f, static_cast<float>(mem->discard_color_counts[at(opp)][at(c)]) / 6.0f);
      t[22] = std::min(1.5f, static_cast<float>(mem->pass_top_color_counts[at(opp)][at(c)]) / 6.0f);
      t[23] = std::min(1.5f, static_cast<float>(mem->take_color_counts[at(me)][at(c)]) / 6.0f);
      t[24] = std::min(1.5f, static_cast<float>(mem->discard_color_counts[at(me)][at(c)]) / 6.0f);
      t[25] = std::min(1.5f, static_cast<float>(mem->pass_top_color_counts[at(me)][at(c)]) / 6.0f);
    }
    if (opp_color_rank[at(c)] >= 0 && opp_color_rank[at(c)] < 4) {
      t[26 + opp_color_rank[at(c)]] = 1.0f;
    }
  }

  // 4. Tokens [78..79]: 2 DiscardPile Stack Tokens.
  for (int p = 0; p < 2; ++p) {
    float* t = tok_ptr(78 + p);
    t[3] = 1.0f;  // type = DiscardPile [0,0,0,1,0]
    t[5] = static_cast<float>(p);
    t[6] = static_cast<float>(d.discard_size[at(p)]) / 20.0f;
    t[7] = (d.discard_size[at(p)] == 0) ? 1.0f : 0.0f;
    if (d.discard_size[at(p)] > 0 && d.discard_top[at(p)] >= 0) {
      set_card_kind_onehot(t, 8, d.discard_top[at(p)]);
      set_card_color_onehot(t, 27, d.discard_top[at(p)]);
    }
    const int sec = (mem != nullptr) ? mem->second_from_top(p) : -1;
    if (sec >= 0 && sec < kNumArchetypes) {
      set_card_kind_onehot(t, 38, sec);
      t[57] = 1.0f;
    }
    if (mem != nullptr) {
      t[58] = static_cast<float>(mem->crab_missing_count[at(p)]) / 3.0f;
      t[59] = (mem->crab_last_actor[at(p)] == opp) ? 1.0f : 0.0f;
      t[60] = mem->crab_actor_clean[at(p)] ? 1.0f : 0.0f;
    }
  }

  // 5. Tokens [80..95]: 16 Chronological Recent Public Event Tokens.
  if (mem != nullptr) {
    const std::size_t n_ev = std::min(mem->recent_events.size(), static_cast<std::size_t>(kMaxRecentEvents));
    for (std::size_t i = 0; i < n_ev; ++i) {
      const auto& ev = mem->recent_events[i];
      float* t = tok_ptr(80 + static_cast<int>(i));
      t[4] = 1.0f;  // type = Event [0,0,0,0,1]
      t[5] = 1.0f;  // valid
      t[6] = (ev.actor == opp) ? 1.0f : 0.0f;
      t[7] = (ev.actor == me) ? 1.0f : 0.0f;
      t[8] = static_cast<float>(i + 1) / static_cast<float>(n_ev);
      t[9] = static_cast<float>(ev.ply) / 80.0f;
      if (ev.kind >= 1 && ev.kind <= 14) t[10 + (ev.kind - 1)] = 1.0f;

      int assoc_arch = -1;
      int assoc_pile = -1;
      if (ev.kind == 2 || ev.kind == 3 || ev.kind == 11) {
        assoc_pile = ev.arg0;
        assoc_arch = ev.arg1;
      } else if (ev.kind == 7) {
        assoc_pile = ev.arg0;
        assoc_arch = ev.arg1;
      } else if (ev.kind == 4 || ev.kind == 10) {
        if (ev.arg0 >= 0 && ev.arg0 < kNumDuos) assoc_arch = duos[at(ev.arg0)].arch1;
      } else if (ev.kind == 5) {
        assoc_arch = ev.arg0;
      } else if (ev.kind == 1) {
        assoc_arch = ev.arg0;
      }
      if (assoc_arch >= 0 && assoc_arch < kNumArchetypes) {
        set_card_kind_onehot(t, 24, assoc_arch);
        set_card_color_onehot(t, 43, assoc_arch);
      }
      if (assoc_pile == 0 || assoc_pile == 1) t[54 + assoc_pile] = 1.0f;
    }
    for (std::size_t i = n_ev; i < static_cast<std::size_t>(kMaxRecentEvents); ++i) {
      float* t = tok_ptr(80 + static_cast<int>(i));
      t[4] = 1.0f;  // type = Event [0,0,0,0,1], [5..63] all 0.0f
    }
  } else {
    for (int i = 0; i < kMaxRecentEvents; ++i) {
      tok_ptr(80 + i)[4] = 1.0f;
    }
  }
}

void SeaSaltBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                          std::vector<std::vector<int>>* out_hand_counts,
                                          std::vector<int>* out_remaining,
                                          std::vector<int>* out_alive) const {
  out_hand_counts->assign(1, std::vector<int>(at(kNumCards), 0));
  out_remaining->assign(at(kNumCards), 0);
  out_alive->assign(1, 0);
  if (observer < 0 || observer >= kNumPlayers) return;

  const auto& st = checked_cast<SeaSaltState>(truth_state);
  const auto& d = st.data;
  const int opp = 1 - observer;
  bool opp_vis = false;
  const auto pool_arch = compute_unseen_archetype_pool(st, observer, &opp_vis);

  std::array<int, kNumArchetypes> emitted_pool{};
  std::array<int, kNumArchetypes> emitted_hand{};
  int held = 0;
  const bool use_extra_salt = (d.extra_salt != 0);
  for (int cid = 0; cid < kNumCards; ++cid) {
    if (!use_extra_salt && is_extra_salt_card(cid)) continue;
    const int a = kCardIdToArch[at(cid)];
    if (emitted_pool[at(a)] < pool_arch[at(a)]) {
      (*out_remaining)[at(cid)] = 1;
      ++emitted_pool[at(a)];
      if (!opp_vis && emitted_hand[at(a)] < std::max(0, static_cast<int>(d.hand_counts[at(opp)][at(a)]))) {
        (*out_hand_counts)[0][at(cid)] = 1;
        ++emitted_hand[at(a)];
        ++held;
      }
    }
  }
  (*out_alive)[0] = (held > 0) ? 1 : 0;
}

}  // namespace board_ai::seasalt
