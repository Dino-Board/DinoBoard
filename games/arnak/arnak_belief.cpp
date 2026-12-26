#include "games/arnak/arnak_belief.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/core/belief_sequence.h"
#include "engine/core/schema_hash.h"
#include "engine/core/viz_runtime.h"

namespace board_ai::arnak {

namespace {

inline std::size_t at(int i) { return static_cast<std::size_t>(i); }

inline bool valid_card(int cid) noexcept {
  return cid >= 0 && cid < kNumCardInstances;
}

inline bool is_player_basic(int cid, int p) noexcept {
  return (p == 0 && cid >= 0 && cid < 4) || (p == 1 && cid >= 4 && cid < 8);
}

inline bool is_fear_card(int cid) noexcept {
  return cid >= kFearInstFirst && cid < kItemInstFirst;
}

inline bool is_item_card(int cid) noexcept {
  return cid >= kItemInstFirst && cid < kArtifactInstFirst;
}

inline bool is_artifact_card(int cid) noexcept {
  return cid >= kArtifactInstFirst && cid < kNumCardInstances;
}

int get_int(const AnyMap& m, const char* key, int def_val = 0) {
  const auto it = m.find(key);
  if (it == m.end()) return def_val;
  if (it->second.type() == typeid(int)) return std::any_cast<int>(it->second);
  if (it->second.type() == typeid(std::int8_t)) {
    return static_cast<int>(std::any_cast<std::int8_t>(it->second));
  }
  if (it->second.type() == typeid(std::int32_t)) {
    return static_cast<int>(std::any_cast<std::int32_t>(it->second));
  }
  return def_val;
}

std::uint8_t travel_vec_to_signals(const TravelVec& tv, bool paid_coins) noexcept {
  std::uint8_t sig = 0;
  if (tv[0] > 0) sig |= kSignalBoot;
  if (tv[1] > 0) sig |= kSignalCar;
  if (tv[2] > 0) sig |= kSignalBoat;
  if (tv[3] > 0) sig |= kSignalPlane;
  if (paid_coins) sig |= (kSignalPlane | kSignalPaidCoinsForPlane);
  return sig;
}

std::uint8_t guardian_boon_travel_signal(GuardianBoon boon) noexcept {
  switch (boon) {
    case GuardianBoon::kTravelPlane:
      return kSignalPlane;
    case GuardianBoon::kTravelCar:
      return kSignalCar;
    case GuardianBoon::kTravelBoat:
      return kSignalBoat;
    default:
      return 0;
  }
}

void push_recent_action(ArnakBeliefMemory& mem, const PublicActionRecord& rec) {
  if (static_cast<int>(mem.recent_public_actions.size()) >= kMaxRecentPublicActions) {
    mem.recent_public_actions.erase(mem.recent_public_actions.begin());
  }
  mem.recent_public_actions.push_back(rec);
}

void sync_site_bottom_limit(std::vector<std::int8_t>& q, int deck_count) {
  const int limit = std::max(0, deck_count);
  while (static_cast<int>(q.size()) > limit) {
    q.erase(q.begin());
  }
}

void push_cohort_top(std::vector<DeckCohort>& cohorts, DeckCohort c) {
  if (c.remaining_slots <= 0) return;
  cohorts.insert(cohorts.begin(), std::move(c));
}

void push_cohort_bottom(std::vector<DeckCohort>& cohorts, DeckCohort c) {
  if (c.remaining_slots <= 0) return;
  cohorts.push_back(std::move(c));
}

void consume_cohorts_front(ArnakBeliefMemory& mem, int p, int count, bool to_hand) {
  auto& cohorts = mem.deck_cohorts[at(p)];
  auto& acc = mem.players[at(p)];
  int rem = count;
  while (rem > 0 && !cohorts.empty()) {
    auto& front = cohorts.front();
    if (front.remaining_slots <= rem) {
      const int take = front.remaining_slots;
      if (to_hand && front.exact_known) {
        for (std::int8_t cid : front.known_cards) {
          if (valid_card(cid)) {
            acc.hand_known[at(cid)] = 1;
            acc.owned_known[at(cid)] = 1;
          }
        }
      }
      rem -= take;
      cohorts.erase(cohorts.begin());
    } else {
      front.remaining_slots = static_cast<std::int16_t>(front.remaining_slots - rem);
      front.exact_known = false;
      rem = 0;
    }
  }
}

void consume_cohorts_back(ArnakBeliefMemory& mem, int p, int count, bool to_hand) {
  auto& cohorts = mem.deck_cohorts[at(p)];
  auto& acc = mem.players[at(p)];
  int rem = count;
  while (rem > 0 && !cohorts.empty()) {
    auto& back = cohorts.back();
    if (back.remaining_slots <= rem) {
      const int take = back.remaining_slots;
      if (to_hand && back.exact_known) {
        for (std::int8_t cid : back.known_cards) {
          if (valid_card(cid)) {
            acc.hand_known[at(cid)] = 1;
            acc.owned_known[at(cid)] = 1;
          }
        }
      }
      rem -= take;
      cohorts.pop_back();
    } else {
      back.remaining_slots = static_cast<std::int16_t>(back.remaining_slots - rem);
      back.exact_known = false;
      rem = 0;
    }
  }
}

void mark_card_owned(PlayerCardAccounting& acc, int cid) {
  if (!valid_card(cid)) return;
  if (acc.owned_known[at(cid)] == 0) {
    acc.owned_known[at(cid)] = 1;
    if (is_fear_card(cid) && acc.unidentified_fear_count > 0) {
      --acc.unidentified_fear_count;
    } else if (is_item_card(cid) && acc.unidentified_item_count > 0) {
      --acc.unidentified_item_count;
    } else if (is_artifact_card(cid) && acc.unidentified_artifact_count > 0) {
      --acc.unidentified_artifact_count;
    }
  }
}

void remove_card_from_cohorts(std::vector<DeckCohort>& cohorts, int cid) {
  for (auto& c : cohorts) {
    auto it = std::find(c.known_cards.begin(), c.known_cards.end(), static_cast<std::int8_t>(cid));
    if (it != c.known_cards.end()) {
      c.known_cards.erase(it);
    }
  }
}

void refresh_hand_priors(ArnakBeliefMemory& mem) {
  for (int obs = 0; obs < kNumPlayers; ++obs) {
    const int opp = 1 - obs;
    const auto& opp_acc = mem.players[at(opp)];
    const auto& obs_acc = mem.players[at(obs)];
    mem.hand_priors[at(obs)].fill(0.0f);

    int known_hand_cnt = 0;
    int opp_owned_cnt = 0;
    for (int c = 0; c < kNumCardInstances; ++c) {
      if (opp_acc.hand_known[at(c)] != 0) ++known_hand_cnt;
      if (opp_acc.owned_known[at(c)] != 0) ++opp_owned_cnt;
    }
    const float rem_slots = std::max(1.0f, static_cast<float>(5 - known_hand_cnt));

    std::array<bool, kNumCardInstances> in_exact_deck{};
    for (const auto& coh : mem.deck_cohorts[at(opp)]) {
      if (coh.exact_known) {
        for (std::int8_t cid : coh.known_cards) {
          if (valid_card(cid)) in_exact_deck[at(cid)] = true;
        }
      }
    }

    int opp_cand_cnt = 0;
    for (int c = 0; c < kNumCardInstances; ++c) {
      if (opp_acc.hand_known[at(c)] == 0 && opp_acc.owned_known[at(c)] != 0 &&
          !in_exact_deck[at(c)]) {
        ++opp_cand_cnt;
      }
    }
    const float opp_owned_p =
        (opp_cand_cnt > 0) ? std::min(0.95f, rem_slots / static_cast<float>(opp_cand_cnt)) : 0.0f;

    for (int c = 0; c < kNumCardInstances; ++c) {
      if (is_player_basic(c, obs) || obs_acc.owned_known[at(c)] != 0) {
        mem.hand_priors[at(obs)][at(c)] = 0.0f;
      } else if (opp_acc.hand_known[at(c)] != 0) {
        mem.hand_priors[at(obs)][at(c)] = 1.0f;
      } else if (opp_acc.owned_known[at(c)] != 0 && !in_exact_deck[at(c)]) {
        mem.hand_priors[at(obs)][at(c)] = opp_owned_p;
      } else if (is_fear_card(c) && opp_acc.unidentified_fear_count > 0) {
        mem.hand_priors[at(obs)][at(c)] =
            std::min(0.5f, static_cast<float>(opp_acc.unidentified_fear_count) / 15.0f);
      } else if (is_item_card(c) && opp_acc.unidentified_item_count > 0) {
        mem.hand_priors[at(obs)][at(c)] =
            std::min(0.5f, static_cast<float>(opp_acc.unidentified_item_count) / 35.0f);
      } else if (is_artifact_card(c) && opp_acc.unidentified_artifact_count > 0) {
        mem.hand_priors[at(obs)][at(c)] =
            std::min(0.5f, static_cast<float>(opp_acc.unidentified_artifact_count) / 34.0f);
      } else if (is_player_basic(c, opp) && opp_owned_cnt == 0) {
        mem.hand_priors[at(obs)][at(c)] = 0.5f;
      }
    }
  }
}

void init_memory_from_masked_state(ArnakBeliefMemory& mem, const ArnakStateData& d,
                                   int perspective) {
  mem = ArnakBeliefMemory{};
  mem.observer = (perspective >= 0 && perspective < kNumPlayers) ? perspective : 0;

  std::array<bool, kNumCardInstances> in_exile{};
  for (int i = 0; i < d.exile_count && i < kNumCardInstances; ++i) {
    if (valid_card(d.exile_cards[i])) in_exile[at(d.exile_cards[i])] = true;
  }

  for (int p = 0; p < kNumPlayers; ++p) {
    auto& acc = mem.players[at(p)];
    for (int i = 0; i < d.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
      if (valid_card(d.play_area[p][i])) acc.owned_known[at(d.play_area[p][i])] = 1;
    }
    if (d.step_count == 0 && d.round == 0) {
      const int basic_first = (p == 0) ? kP0BasicInstFirst : kP1BasicInstFirst;
      const int fear_first = (p == 0) ? 8 : 10;
      for (int i = 0; i < 4; ++i) acc.owned_known[at(basic_first + i)] = 1;
      for (int i = 0; i < 2; ++i) acc.owned_known[at(fear_first + i)] = 1;
    } else {
      const int basic_first = (p == 0) ? kP0BasicInstFirst : kP1BasicInstFirst;
      for (int i = 0; i < 4; ++i) {
        const int c = basic_first + i;
        if (!in_exile[at(c)]) acc.owned_known[at(c)] = 1;
      }
    }
    if (d.deck_count[p] > 0) {
      DeckCohort coh;
      coh.kind = DeckCohortKind::kInitialOrUnknown;
      coh.remaining_slots = d.deck_count[p];
      coh.exact_known = false;
      mem.deck_cohorts[at(p)].push_back(std::move(coh));
    }
  }
  refresh_hand_priors(mem);
}

void compute_card_effect_tags(int design_id, float* out_tags) {
  // 12 tags: [0]=draw, [1]=exile, [2]=research_disc, [3]=site_act, [4]=dig_disc,
  // [5]=overcome_guard, [6]=assistant, [7]=gain_coin_comp, [8]=gain_tab,
  // [9]=gain_arr_jew, [10]=gain_fear, [11]=discard_cost
  switch (design_id) {
    case 0: case 1: case 7: case 9: case 14: case 21: case 26: case 27: case 30:
      out_tags[7] = 1.0f;
      break;
    case 2: case 3:
      out_tags[7] = 1.0f;
      break;
    case 5:
      out_tags[8] = 1.0f;
      out_tags[9] = 1.0f;
      break;
    case 6: case 11: case 16:
      out_tags[7] = 1.0f;
      break;
    case 8:
      out_tags[9] = 1.0f;
      break;
    case 10: case 15: case 41:
      out_tags[4] = 1.0f;
      out_tags[7] = 1.0f;
      break;
    case 12: case 24: case 29: case 34: case 46: case 48: case 53: case 61: case 74:
      out_tags[3] = 1.0f;
      break;
    case 13: case 23: case 39: case 42: case 56: case 62: case 63: case 68:
      out_tags[7] = 1.0f;
      break;
    case 17: case 65:
      out_tags[8] = 1.0f;
      break;
    case 18:
      out_tags[8] = 1.0f;
      out_tags[1] = 1.0f;
      break;
    case 19: case 28: case 66:
      out_tags[7] = 1.0f;
      out_tags[1] = 1.0f;
      break;
    case 20:
      out_tags[9] = 1.0f;
      out_tags[11] = 1.0f;
      break;
    case 22: case 31: case 35: case 40: case 72: case 79:
      out_tags[0] = 1.0f;
      out_tags[7] = 1.0f;
      break;
    case 25:
      out_tags[0] = 1.0f;
      out_tags[11] = 1.0f;
      break;
    case 32: case 33:
      out_tags[0] = 1.0f;
      out_tags[4] = 1.0f;
      break;
    case 36:
      out_tags[1] = 1.0f;
      out_tags[7] = 1.0f;
      out_tags[8] = 1.0f;
      break;
    case 37: case 43: case 49:
      out_tags[5] = 1.0f;
      break;
    case 38:
      out_tags[0] = 1.0f;
      out_tags[1] = 1.0f;
      out_tags[11] = 1.0f;
      break;
    case 44: case 52: case 64:
      out_tags[2] = 1.0f;
      break;
    case 45: case 50:
      out_tags[3] = 1.0f;
      break;
    case 47:
      out_tags[3] = 1.0f;
      break;
    case 51:
      out_tags[9] = 1.0f;
      out_tags[10] = 1.0f;
      break;
    case 54:
      out_tags[1] = 1.0f;
      out_tags[3] = 1.0f;
      break;
    case 55:
      out_tags[1] = 1.0f;
      out_tags[9] = 1.0f;
      break;
    case 57: case 58: case 70: case 75:
      out_tags[6] = 1.0f;
      break;
    case 59:
      out_tags[6] = 1.0f;
      out_tags[11] = 1.0f;
      break;
    case 60:
      out_tags[8] = 1.0f;
      out_tags[10] = 1.0f;
      break;
    case 67:
      out_tags[0] = 1.0f;
      out_tags[1] = 1.0f;
      break;
    case 71:
      out_tags[9] = 1.0f;
      out_tags[10] = 1.0f;
      break;
    case 73:
      out_tags[9] = 1.0f;
      break;
    case 76:
      out_tags[7] = 1.0f;
      out_tags[10] = 1.0f;
      break;
    case 77: case 78:
      out_tags[0] = 1.0f;
      break;
    default:
      break;
  }
}

void collect_visible_cards(const ArnakStateData& d, int observer,
                           std::array<bool, kNumCardInstances>& used) {
  used.fill(false);
  for (int i = 0; i < kMarketRowSize; ++i) {
    if (valid_card(d.card_row[i])) used[at(d.card_row[i])] = true;
  }
  if (d.sub_phase == kSelectMarketCard &&
      (d.pending_mode == kMarketFishingRod || d.pending_mode == kMarketPrecisionCompass) &&
      valid_card(d.pending_target)) {
    used[at(d.pending_target)] = true;
  }
  for (int i = 0; i < d.exile_count && i < kNumCardInstances; ++i) {
    if (valid_card(d.exile_cards[i])) used[at(d.exile_cards[i])] = true;
  }
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < d.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
      if (valid_card(d.play_area[p][i])) used[at(d.play_area[p][i])] = true;
    }
  }
  if (observer >= 0 && observer < kNumPlayers) {
    for (int i = 0; i < d.hand_count[observer] && i < kMaxHandSize; ++i) {
      if (valid_card(d.hand[observer][i])) used[at(d.hand[observer][i])] = true;
    }
    for (int i = 0; i < kMaxPendingPrivate; ++i) {
      if (valid_card(d.pending_private_cards[observer][i])) {
        used[at(d.pending_private_cards[observer][i])] = true;
      }
    }
  }
}

}  // namespace

std::vector<PublicEvent> extract_arnak_public_events(const IGameState& state_before,
                                                     ActionId action,
                                                     const IGameState& state_after,
                                                     int perspective_player) {
  const auto& db = checked_cast<const ArnakState>(state_before).data();
  const auto& da = checked_cast<const ArnakState>(state_after).data();
  const int p = db.current_player;
  std::vector<PublicEvent> out;

  auto emit_ev = [&](ArnakEventKind kind, int pl, int a = 0, int b = 0, int c = 0) {
    ArnakEventRecord rec{kind, pl, a, b, c};
    out.push_back(to_public_event(rec, perspective_player));
  };
  auto emit_custom = [&](const char* name, AnyMap payload) {
    out.emplace_back(name, std::move(payload));
  };
  auto emit_gain_play = [&](int pl, int cid) {
    AnyMap m;
    m["player"] = pl;
    m["cid"] = cid;
    emit_custom("arnak_gain_play", std::move(m));
  };
  auto emit_play_area_snapshot_added = [&](int pl, const std::array<bool, kNumCardInstances>& skip) {
    std::array<bool, kNumCardInstances> before_pa{};
    for (int i = 0; i < db.play_area_count[pl] && i < kMaxPlayAreaSize; ++i) {
      if (valid_card(db.play_area[pl][i])) before_pa[at(db.play_area[pl][i])] = true;
    }
    for (int i = 0; i < da.play_area_count[pl] && i < kMaxPlayAreaSize; ++i) {
      const int cid = da.play_area[pl][i];
      if (valid_card(cid) && !before_pa[at(cid)] && !skip[at(cid)]) {
        emit_gain_play(pl, cid);
      }
    }
  };

  std::array<std::array<bool, kNumCardInstances>, kNumPlayers> handled_play_added{};
  bool draw_handled_in_turn = false;
  std::uint8_t travel_signals = 0;

  if (db.sub_phase == kPayTravel) {
    if (action == kActPayCoinsForPlane) {
      travel_signals = kSignalPlane | kSignalPaidCoinsForPlane;
    } else if (const int cid = decode_card_secondary(action); cid >= 0) {
      travel_signals = travel_vec_to_signals(rules_internal::card_travel_value(db, p, cid), false);
    } else if (const int aid = decode_assistant_secondary(action); aid >= 0 && aid < kNumAssistants) {
      const int slot = rules_internal::find_owned_assistant_slot(db, p, aid);
      if (slot >= 0) {
        const auto& spec = assistants()[at(aid)];
        const auto& side = (db.player_assistant_gold[p][slot] != 0) ? spec.gold : spec.silver;
        travel_signals = travel_vec_to_signals(side.travel_alt, false);
      }
    } else if (const int gid = decode_guardian_boon(action); gid >= 0 && gid < kNumGuardians) {
      travel_signals = guardian_boon_travel_signal(guardians()[at(gid)].boon);
    }
  }

  auto emit_step_meta = [&]() {
    AnyMap m;
    m["actor"] = p;
    m["round"] = static_cast<int>(db.round);
    m["step"] = static_cast<int>(da.step_count);
    m["travel_signals"] = static_cast<int>(travel_signals);
    emit_custom("arnak_step_meta", std::move(m));
  };
  emit_step_meta();

  auto check_site_tile_bottom_for_artifact = [&](int cid, int compass_spent) {
    if (!valid_card(cid)) return;
    const int did = card_instance_spec(cid).design_id;
    if (did == 45 && db.l2_site_deck_count > 0 &&
        db.resources[p][static_cast<int>(Resource::kCompass)] - compass_spent >= 1 &&
        da.resources[p][static_cast<int>(Resource::kCompass)] <=
            db.resources[p][static_cast<int>(Resource::kCompass)] - compass_spent - 1) {
      const int tid = da.l2_site_deck[da.l2_site_deck_count - 1];
      if (tid >= 0) emit_ev(kEvSiteTileToBottom, -1, 2, tid);
    } else if (did == 50 && db.l1_site_deck_count > 0) {
      const int tid = da.l1_site_deck[da.l1_site_deck_count - 1];
      if (tid >= 0) emit_ev(kEvSiteTileToBottom, -1, 1, tid);
    }
  };

  auto emit_draw_for_design = [&](int pl, int design_id, int drawn) {
    if (drawn <= 0) return;
    if (da.sub_phase == kEarringKeep && da.current_player == pl) {
      AnyMap m;
      m["player"] = pl;
      m["from_bottom"] = (design_id == 78) ? 1 : 0;
      m["count"] = drawn;
      emit_custom("arnak_draw_earring", std::move(m));
    } else {
      const bool from_bot = (design_id == 35 || design_id == 78);
      emit_ev(from_bot ? kEvDrawBottom : kEvDrawTop, pl, drawn);
    }
  };

  switch (static_cast<SubPhase>(db.sub_phase)) {
    case kTurnAction: {
      if (action == kActPassRound) {
        emit_ev(kEvActionSummary, p, kCatPassRound, 0, 0);
      } else if (decode_card_primary(action) >= 0 || decode_card_secondary(action) >= 0) {
        const bool is_pass_alt = (decode_card_secondary(action) >= 0);
        const int cid = is_pass_alt ? decode_card_secondary(action) : decode_card_primary(action);
        if (valid_card(cid)) {
          const auto& spec = card_instance_spec(cid);
          if (spec.exiles_self_on_play) {
            emit_ev(kEvCardExiled, p, cid, 1);
          } else {
            emit_ev(kEvCardPlayed, p, cid);
            handled_play_added[at(p)][at(cid)] = true;
          }
          emit_ev(kEvActionSummary, p, kCatPlayCard, cid, is_pass_alt ? 1 : 0);
          if (is_pass_alt) {
            emit_ev(kEvActionSummary, p, kCatPassRound, 0, 0);
          } else {
            check_site_tile_bottom_for_artifact(cid, 0);
            if (da.round == db.round) {
              const int drawn = db.deck_count[p] - da.deck_count[p];
              if (drawn > 0) {
                emit_draw_for_design(p, spec.design_id, drawn);
                draw_handled_in_turn = true;
              }
            }
          }
        }
      } else if (const int slot = decode_market_slot(action); slot >= 0 && slot < kMarketRowSize) {
        const int cid = db.card_row[slot];
        emit_ev(kEvActionSummary, p, kCatBuyMarket, cid, slot);
        if (valid_card(cid)) {
          if (rules_internal::is_artifact_market_slot(db, slot)) {
            emit_gain_play(p, cid);
            handled_play_added[at(p)][at(cid)] = true;
            const auto& spec = card_instance_spec(cid);
            check_site_tile_bottom_for_artifact(cid, spec.buy_cost);
            if (da.round == db.round) {
              const int drawn = db.deck_count[p] - da.deck_count[p];
              if (drawn > 0) {
                emit_draw_for_design(p, spec.design_id, drawn);
                draw_handled_in_turn = true;
              }
            }
          } else {
            emit_ev(kEvItemToDeckBottom, p, cid);
          }
        }
      } else if (const int site = decode_site_primary(action); site >= 0) {
        emit_ev(kEvActionSummary, p,
                db.site_discovered[site] != 0 ? kCatDigSite : kCatDiscoverSite, site, 0);
      } else if (const int gsite = decode_site_secondary(action); gsite >= 0) {
        emit_ev(kEvActionSummary, p, kCatOvercomeGuardian, gsite, db.site_guardian[gsite]);
      } else if (const int mn = decode_research_mag(action); mn >= 0) {
        emit_ev(kEvActionSummary, p, kCatResearchMag, mn, db.mag_node[p]);
      } else if (const int nn = decode_research_note(action); nn >= 0) {
        emit_ev(kEvActionSummary, p, kCatResearchNote, nn, db.note_node[p]);
      } else if (const int st = decode_temple_tile(action); st >= 0) {
        emit_ev(kEvActionSummary, p, kCatBuyTempleTile, st, 0);
      } else if (decode_assistant_primary(action) >= 0 || decode_assistant_secondary(action) >= 0) {
        const bool sec = (decode_assistant_secondary(action) >= 0);
        const int aid = sec ? decode_assistant_secondary(action) : decode_assistant_primary(action);
        emit_ev(kEvActionSummary, p, kCatUseAssistant, aid, sec ? 1 : 0);
      } else if (const int gid = decode_guardian_boon(action); gid >= 0) {
        emit_ev(kEvActionSummary, p, kCatGuardianBoon, gid, 0);
      } else if (const int eff = decode_place_idol_slot(action); eff >= 0) {
        emit_ev(kEvActionSummary, p, kCatPlaceIdol, eff, 0);
      }
      break;
    }
    case kPayTravel:
    case kDiscardCard: {
      if (const int cid = decode_card_secondary(action); valid_card(cid)) {
        emit_ev(kEvCardPlayed, p, cid);
        handled_play_added[at(p)][at(cid)] = true;
      }
      break;
    }
    case kExileCard: {
      if (const int cid = decode_card_secondary(action); valid_card(cid)) {
        const int from_hand = rules_internal::hand_contains(db, p, cid) ? 1 : 0;
        emit_ev(kEvCardExiled, p, cid, from_hand);
      }
      break;
    }
    case kSelectMarketCard: {
      if (const int slot = decode_market_slot(action); slot >= 0 && slot < kMarketSlotsWithDeckTop) {
        const int cid = (slot < kMarketRowSize) ? db.card_row[slot] : db.pending_target;
        if (valid_card(cid)) {
          if (rules_internal::is_artifact_market_slot(db, slot)) {
            emit_gain_play(p, cid);
            handled_play_added[at(p)][at(cid)] = true;
            const int cost = (db.pending_mode == kMarketFreeArtifact)
                                 ? 0
                                 : std::max(0, static_cast<int>(card_instance_spec(cid).buy_cost) -
                                                   std::max<int>(0, db.pending_discount));
            check_site_tile_bottom_for_artifact(cid, cost);
            if (da.round == db.round) {
              const int drawn = db.deck_count[p] - da.deck_count[p];
              if (drawn > 0) {
                emit_draw_for_design(p, card_instance_spec(cid).design_id, drawn);
                draw_handled_in_turn = true;
              }
            }
          } else if (db.pending_mode == kMarketAirdrop) {
            emit_ev(kEvCardToHandPublic, p, cid);
          } else if (db.pending_mode == kMarketMonkeyMedallion) {
            emit_ev(kEvCardToDeckTop, p, cid, 1);
          } else {
            emit_ev(kEvItemToDeckBottom, p, cid);
          }
        }
      }
      break;
    }
    case kSelectExiledItem: {
      if (const int cid = decode_card_primary(action); valid_card(cid)) {
        emit_ev(kEvItemToDeckBottom, p, cid);
      }
      break;
    }
    case kSelectResearchBonus: {
      if (db.pending_source == -2) {
        if (const int mn = decode_research_mag(action); mn >= 0) {
          emit_ev(kEvActionSummary, p, kCatResearchMag, mn, db.mag_node[p]);
        } else if (const int nn = decode_research_note(action); nn >= 0) {
          emit_ev(kEvActionSummary, p, kCatResearchNote, nn, db.note_node[p]);
        } else if (const int st = decode_temple_tile(action); st >= 0) {
          emit_ev(kEvActionSummary, p, kCatBuyTempleTile, st, 0);
        }
      }
      break;
    }
    case kSelectSite: {
      if (db.pending_mode == kPendNone) {
        if (const int site = decode_site_primary(action); site >= 0) {
          emit_ev(kEvActionSummary, p,
                  db.site_discovered[site] != 0 ? kCatDigSite : kCatDiscoverSite, site, 0);
        }
      }
      break;
    }
    case kEarringKeep: {
      for (int i = db.play_area_count[p]; i < da.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
        const int cid = da.play_area[p][i];
        if (valid_card(cid)) {
          emit_ev(kEvCardPlayed, p, cid);
          handled_play_added[at(p)][at(cid)] = true;
        }
      }
      break;
    }
    case kEarringTop: {
      if (da.deck_count[p] > db.deck_count[p]) {
        const int cid = decode_card_secondary(action);
        emit_ev(kEvCardToDeckTop, p, cid, 0);
      }
      for (int i = db.play_area_count[p]; i < da.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
        const int cid = da.play_area[p][i];
        if (valid_card(cid)) {
          emit_ev(kEvCardPlayed, p, cid);
          handled_play_added[at(p)][at(cid)] = true;
        }
      }
      break;
    }
    case kRoundEndKeep: {
      if (da.sub_phase == kRoundEndKeep && da.current_player == p) {
        for (int i = db.play_area_count[p]; i < da.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
          const int cid = da.play_area[p][i];
          if (valid_card(cid)) {
            emit_gain_play(p, cid);
            handled_play_added[at(p)][at(cid)] = true;
          }
        }
      }
      break;
    }
    default:
      break;
  }

  // Site discovery tracking for L1/L2 site bottom queues
  for (int site = kL1SiteFirst; site < kNumBoardSites; ++site) {
    if (da.site_discovered[site] != 0 && db.site_discovered[site] == 0) {
      const int tier = board_site_slots()[at(site)].tier;
      AnyMap m;
      m["tier"] = tier;
      m["after_count"] = static_cast<int>(tier == 1 ? da.l1_site_deck_count : da.l2_site_deck_count);
      emit_custom("arnak_site_discover", std::move(m));
    }
  }

  // Any newly revealed cards in play_area (e.g. Fears gained mid-round, Step 1 guardian Fears when
  // entering kRoundEndKeep, or Round V end)
  if (da.round == db.round) {
    for (int q = 0; q < kNumPlayers; ++q) {
      const bool q_shuffled_this_step =
          (db.sub_phase != kRoundEndKeep && da.sub_phase == kRoundEndKeep && da.pending_flags > 0 &&
           q == db.first_player) ||
          (db.sub_phase == kRoundEndKeep && q == p &&
           (da.sub_phase != kRoundEndKeep || da.current_player != p));
      if (!q_shuffled_this_step) {
        emit_play_area_snapshot_added(q, handled_play_added[at(q)]);
      }
    }
  }

  // Generic mid-round draws not already emitted in kTurnAction
  if (!draw_handled_in_turn && da.round == db.round && db.sub_phase != kEarringTop &&
      db.sub_phase != kRoundEndKeep && da.sub_phase != kRoundEndKeep) {
    for (int q = 0; q < kNumPlayers; ++q) {
      if (da.deck_count[q] < db.deck_count[q]) {
        const int drawn = db.deck_count[q] - da.deck_count[q];
        if (da.sub_phase == kEarringKeep && da.current_player == q) {
          emit_draw_for_design(q, da.pending_target, drawn);
        } else {
          emit_ev(kEvDrawTop, q, drawn);
        }
      }
    }
  }

  auto emit_shuffle_known = [&](int pl, const std::vector<int>& cards) {
    AnyMap m;
    m["player"] = pl;
    m["cards"] = cards;
    emit_custom("arnak_shuffle_known", std::move(m));
  };

  // Round-end shuffle & new-round draws (Rounds 0..3; Round 4 ends game without shuffling)
  if (db.round < kNumRounds - 1) {
    if (db.sub_phase == kRoundEndKeep) {
      const bool p_finished = (da.sub_phase != kRoundEndKeep || da.current_player != p);
      int kept0 = 0;
      if (p_finished) {
        const int disc_now = (action != kActConfirmOrSkip && db.hand_count[p] == 1) ? 1 : 0;
        kept0 = std::max(0, static_cast<int>(db.hand_count[p]) - disc_now);
        const int disc0 = static_cast<int>(db.pending_count) + disc_now;
        const int prior0 = std::max(0, static_cast<int>(db.play_area_count[p]) -
                                           static_cast<int>(db.pending_count));
        std::vector<int> pa0;
        pa0.reserve(static_cast<std::size_t>(db.play_area_count[p]));
        for (int i = 0; i < db.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
          if (valid_card(db.play_area[p][i])) pa0.push_back(db.play_area[p][i]);
        }
        emit_shuffle_known(p, pa0);
        emit_ev(kEvRoundEndShuffleToBottom, p, kept0, disc0, prior0);
        if (db.pending_flags == 0 && da.round > db.round) {
          const int p2 = 1 - p;
          std::vector<int> pa2;
          pa2.reserve(static_cast<std::size_t>(db.play_area_count[p2]));
          for (int i = 0; i < db.play_area_count[p2] && i < kMaxPlayAreaSize; ++i) {
            if (valid_card(db.play_area[p2][i])) pa2.push_back(db.play_area[p2][i]);
          }
          emit_shuffle_known(p2, pa2);
          emit_ev(kEvRoundEndShuffleToBottom, p2, 0, 0, static_cast<int>(db.play_area_count[p2]));
        }
      }
      if (da.round > db.round) {
        for (int s = 0; s < kNumPlayers; ++s) {
          const int q = (s == 0) ? da.first_player : (1 - da.first_player);
          const int kept_q = (q == p) ? kept0 : static_cast<int>(db.hand_count[q]);
          const int drawn_q = static_cast<int>(da.hand_count[q]) - kept_q;
          if (drawn_q > 0) emit_ev(kEvDrawTop, q, drawn_q);
        }
      }
    } else if (da.sub_phase == kRoundEndKeep || da.round > db.round) {
      for (int step = 0; step < kNumPlayers; ++step) {
        const int q = (step == 0) ? db.first_player : (1 - db.first_player);
        const bool q_shuffled =
            (da.round > db.round) ||
            (da.sub_phase == kRoundEndKeep && static_cast<int>(da.pending_flags) > step);
        if (!q_shuffled) continue;
        const int pass_alt_cid =
            (q == p && db.sub_phase == kTurnAction) ? decode_card_secondary(action) : -1;
        const int pass_alt_added =
            (valid_card(pass_alt_cid) && !card_instance_spec(pass_alt_cid).exiles_self_on_play)
                ? 1
                : 0;
        const int prior_play = static_cast<int>(db.play_area_count[q]) + pass_alt_added;
        const int total_shuffled = (static_cast<int>(da.hand_count[q]) +
                                    static_cast<int>(da.deck_count[q])) -
                                   static_cast<int>(db.deck_count[q]);
        const int dark_fears = std::max(0, total_shuffled - prior_play);
        if (dark_fears > 0) {
          AnyMap m;
          m["player"] = q;
          m["count"] = dark_fears;
          emit_custom("arnak_gain_fear_dark", std::move(m));
        }
        std::vector<int> pa_q;
        pa_q.reserve(static_cast<std::size_t>(prior_play));
        for (int i = 0; i < db.play_area_count[q] && i < kMaxPlayAreaSize; ++i) {
          if (valid_card(db.play_area[q][i])) pa_q.push_back(db.play_area[q][i]);
        }
        if (pass_alt_added > 0) pa_q.push_back(pass_alt_cid);
        emit_shuffle_known(q, pa_q);
        emit_ev(kEvRoundEndShuffleToBottom, q, 0, 0, prior_play);
      }
      if (da.round > db.round) {
        for (int s = 0; s < kNumPlayers; ++s) {
          const int q = (s == 0) ? da.first_player : (1 - da.first_player);
          const int drawn_q = static_cast<int>(da.hand_count[q]);
          if (drawn_q > 0) emit_ev(kEvDrawTop, q, drawn_q);
        }
      }
    }
  }

  return out;
}

std::array<int, kNumCardInstances> compute_unseen_card_pool(const ArnakState& state, int observer,
                                                            const ArnakBeliefMemory* mem) {
  std::array<int, kNumCardInstances> pool{};
  pool.fill(1);
  if (observer < 0 || observer >= kNumPlayers) return pool;

  const auto& d = state.data();
  std::array<bool, kNumCardInstances> used{};
  collect_visible_cards(d, observer, used);

  for (int c = 0; c < kNumCardInstances; ++c) {
    if (used[at(c)] || is_player_basic(c, observer)) {
      pool[at(c)] = 0;
    } else if (mem != nullptr && mem->players[at(observer)].owned_known[at(c)] != 0) {
      pool[at(c)] = 0;
    }
  }
  return pool;
}

void ArnakBeliefTracker::init(IGameState& state, int perspective, const AnyMap& payload) {
  auto& d = checked_cast<ArnakState>(state).mutable_data();
  if (perspective >= 0 && perspective < kNumPlayers) {
    const auto it_h = payload.find("own_hand");
    if (it_h != payload.end()) {
      const auto hv = any_int_list(it_h->second, "own_hand");
      const int n = std::min<int>(static_cast<int>(hv.size()), kMaxHandSize);
      std::fill_n(d.hand[perspective], kMaxHandSize, kEmptyCard);
      for (int i = 0; i < n; ++i) d.hand[perspective][i] = static_cast<std::int8_t>(hv[at(i)]);
      d.hand_count[perspective] = static_cast<std::int8_t>(n);
      for (int i = 0; i < kMaxHandSize; ++i) {
        rules_internal::arnak_viz_reveal_slot_to(state, "hand", {perspective, i}, perspective);
      }
    }
    auto load_priv = [&](const char* key, const char* field, std::int8_t* dst) {
      const auto it = payload.find(key);
      if (it == payload.end()) return;
      const auto pv = any_int_list(it->second, key);
      const int n = std::min<int>(static_cast<int>(pv.size()), kMaxPendingPrivate);
      for (int i = 0; i < kMaxPendingPrivate; ++i) {
        dst[i] = (i < n) ? static_cast<std::int8_t>(pv[at(i)]) : static_cast<std::int8_t>(-1);
        rules_internal::arnak_viz_reveal_slot_to(state, field, {perspective, i}, perspective);
      }
    };
    load_priv("own_pending_cards", "pending_private_cards", d.pending_private_cards[perspective]);
    load_priv("own_pending_assistants", "pending_private_assistants",
              d.pending_private_assistants[perspective]);
    load_priv("own_pending_bonuses", "pending_private_bonuses",
              d.pending_private_bonuses[perspective]);
  }

  root_samples_.reset();
  samples_observer_ = -1;
  samples_state_hash_ = 0;

  const auto it_ok = payload.find("owned_known_flat");
  if (it_ok == payload.end()) {
    init_memory_from_masked_state(mem_, d, perspective);
    return;
  }

  mem_ = ArnakBeliefMemory{};
  mem_.observer = (perspective >= 0 && perspective < kNumPlayers) ? perspective : 0;

  const auto ok_flat = any_int_list(it_ok->second, "owned_known_flat");
  if (static_cast<int>(ok_flat.size()) == kNumPlayers * kNumCardInstances) {
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int c = 0; c < kNumCardInstances; ++c) {
        mem_.players[at(p)].owned_known[at(c)] =
            static_cast<std::int8_t>(ok_flat[at(p * kNumCardInstances + c)]);
      }
    }
  }
  const auto it_hk = payload.find("hand_known_flat");
  if (it_hk != payload.end()) {
    const auto hk_flat = any_int_list(it_hk->second, "hand_known_flat");
    if (static_cast<int>(hk_flat.size()) == kNumPlayers * kNumCardInstances) {
      for (int p = 0; p < kNumPlayers; ++p) {
        for (int c = 0; c < kNumCardInstances; ++c) {
          mem_.players[at(p)].hand_known[at(c)] =
              static_cast<std::int8_t>(hk_flat[at(p * kNumCardInstances + c)]);
        }
      }
    }
  }
  const auto it_uc = payload.find("unidentified_counts");
  if (it_uc != payload.end()) {
    const auto uc = any_int_list(it_uc->second, "unidentified_counts");
    if (uc.size() == 8) {
      for (int p = 0; p < kNumPlayers; ++p) {
        mem_.players[at(p)].unidentified_fear_count = static_cast<std::int8_t>(uc[at(p * 4 + 0)]);
        mem_.players[at(p)].unidentified_item_count = static_cast<std::int8_t>(uc[at(p * 4 + 1)]);
        mem_.players[at(p)].unidentified_artifact_count =
            static_cast<std::int8_t>(uc[at(p * 4 + 2)]);
        mem_.players[at(p)].last_kept_hand_count = static_cast<std::int8_t>(uc[at(p * 4 + 3)]);
      }
    }
  }
  const std::array<const char*, 2> ckeys{"cohorts_0", "cohorts_1"};
  for (int p = 0; p < kNumPlayers; ++p) {
    const auto it_c = payload.find(ckeys[at(p)]);
    if (it_c == payload.end()) continue;
    const auto vec = any_int_list(it_c->second, ckeys[at(p)]);
    std::size_t idx = 0;
    while (idx + 3 < vec.size()) {
      DeckCohort coh;
      coh.kind = static_cast<DeckCohortKind>(vec[idx++]);
      coh.remaining_slots = static_cast<std::int16_t>(vec[idx++]);
      coh.exact_known = (vec[idx++] != 0);
      const int ksz = std::max(0, vec[idx++]);
      for (int k = 0; k < ksz && idx < vec.size(); ++k) {
        coh.known_cards.push_back(static_cast<std::int8_t>(vec[idx++]));
      }
      mem_.deck_cohorts[at(p)].push_back(std::move(coh));
    }
  }
  if (const auto it = payload.find("known_l1_site_bottom"); it != payload.end()) {
    for (int v : any_int_list(it->second, "known_l1_site_bottom")) {
      mem_.known_l1_site_bottom.push_back(static_cast<std::int8_t>(v));
    }
  }
  if (const auto it = payload.find("known_l2_site_bottom"); it != payload.end()) {
    for (int v : any_int_list(it->second, "known_l2_site_bottom")) {
      mem_.known_l2_site_bottom.push_back(static_cast<std::int8_t>(v));
    }
  }
  if (const auto it = payload.find("recent_actions_flat"); it != payload.end()) {
    const auto flat = any_int_list(it->second, "recent_actions_flat");
    const std::size_t n = flat.size() / 7;
    const std::size_t start =
        (n > static_cast<std::size_t>(kMaxRecentPublicActions))
            ? (n - static_cast<std::size_t>(kMaxRecentPublicActions))
            : 0;
    for (std::size_t i = start; i < n; ++i) {
      PublicActionRecord rec;
      rec.actor = static_cast<std::int8_t>(flat[i * 7 + 0]);
      rec.round = static_cast<std::int8_t>(flat[i * 7 + 1]);
      rec.category = static_cast<std::int8_t>(flat[i * 7 + 2]);
      rec.target_id = static_cast<std::int8_t>(flat[i * 7 + 3]);
      rec.aux_id = static_cast<std::int8_t>(flat[i * 7 + 4]);
      rec.travel_signals = static_cast<std::uint8_t>(flat[i * 7 + 5]);
      rec.step = static_cast<std::int16_t>(flat[i * 7 + 6]);
      mem_.recent_public_actions.push_back(rec);
    }
  }
  refresh_hand_priors(mem_);
}

AnyMap ArnakBeliefTracker::pack_init_payload(const IGameState& gt_state, int perspective) const {
  AnyMap out;
  const auto& d = checked_cast<const ArnakState>(gt_state).data();
  if (perspective >= 0 && perspective < kNumPlayers) {
    std::vector<int> own_hand;
    for (int i = 0; i < d.hand_count[perspective] && i < kMaxHandSize; ++i) {
      own_hand.push_back(static_cast<int>(d.hand[perspective][i]));
    }
    out["own_hand"] = std::any(std::move(own_hand));

    auto pack_priv = [&](const std::int8_t* src) {
      std::vector<int> v(kMaxPendingPrivate, -1);
      for (int i = 0; i < kMaxPendingPrivate; ++i) v[at(i)] = static_cast<int>(src[i]);
      return v;
    };
    out["own_pending_cards"] = std::any(pack_priv(d.pending_private_cards[perspective]));
    out["own_pending_assistants"] = std::any(pack_priv(d.pending_private_assistants[perspective]));
    out["own_pending_bonuses"] = std::any(pack_priv(d.pending_private_bonuses[perspective]));
  }

  ArnakBeliefMemory snap = mem_;
  if (d.step_count == 0 && d.round == 0) {
    init_memory_from_masked_state(snap, d, perspective);
  }

  std::vector<int> ok_flat(kNumPlayers * kNumCardInstances, 0);
  std::vector<int> hk_flat(kNumPlayers * kNumCardInstances, 0);
  std::vector<int> uc(8, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int c = 0; c < kNumCardInstances; ++c) {
      ok_flat[at(p * kNumCardInstances + c)] = static_cast<int>(snap.players[at(p)].owned_known[at(c)]);
      hk_flat[at(p * kNumCardInstances + c)] = static_cast<int>(snap.players[at(p)].hand_known[at(c)]);
    }
    uc[at(p * 4 + 0)] = static_cast<int>(snap.players[at(p)].unidentified_fear_count);
    uc[at(p * 4 + 1)] = static_cast<int>(snap.players[at(p)].unidentified_item_count);
    uc[at(p * 4 + 2)] = static_cast<int>(snap.players[at(p)].unidentified_artifact_count);
    uc[at(p * 4 + 3)] = static_cast<int>(snap.players[at(p)].last_kept_hand_count);
  }
  out["owned_known_flat"] = std::any(std::move(ok_flat));
  out["hand_known_flat"] = std::any(std::move(hk_flat));
  out["unidentified_counts"] = std::any(std::move(uc));

  const std::array<const char*, 2> ckeys{"cohorts_0", "cohorts_1"};
  for (int p = 0; p < kNumPlayers; ++p) {
    std::vector<int> vec;
    for (const auto& coh : snap.deck_cohorts[at(p)]) {
      vec.push_back(static_cast<int>(coh.kind));
      vec.push_back(static_cast<int>(coh.remaining_slots));
      vec.push_back(coh.exact_known ? 1 : 0);
      vec.push_back(static_cast<int>(coh.known_cards.size()));
      for (std::int8_t cid : coh.known_cards) vec.push_back(static_cast<int>(cid));
    }
    out[ckeys[at(p)]] = std::any(std::move(vec));
  }

  std::vector<int> l1b, l2b;
  for (std::int8_t v : snap.known_l1_site_bottom) l1b.push_back(static_cast<int>(v));
  for (std::int8_t v : snap.known_l2_site_bottom) l2b.push_back(static_cast<int>(v));
  out["known_l1_site_bottom"] = std::any(std::move(l1b));
  out["known_l2_site_bottom"] = std::any(std::move(l2b));

  std::vector<int> re_flat;
  re_flat.reserve(snap.recent_public_actions.size() * 7);
  for (const auto& rec : snap.recent_public_actions) {
    re_flat.push_back(static_cast<int>(rec.actor));
    re_flat.push_back(static_cast<int>(rec.round));
    re_flat.push_back(static_cast<int>(rec.category));
    re_flat.push_back(static_cast<int>(rec.target_id));
    re_flat.push_back(static_cast<int>(rec.aux_id));
    re_flat.push_back(static_cast<int>(rec.travel_signals));
    re_flat.push_back(static_cast<int>(rec.step));
  }
  out["recent_actions_flat"] = std::any(std::move(re_flat));
  return out;
}

void ArnakBeliefTracker::observe_public_event(int /*actor*/, ActionId /*action*/,
                                              const std::vector<PublicEvent>& events) {
  int step_round = mem_.recent_public_actions.empty()
                       ? 0
                       : static_cast<int>(mem_.recent_public_actions.back().round);
  int step_num = mem_.recent_public_actions.empty()
                     ? 1
                     : static_cast<int>(mem_.recent_public_actions.back().step) + 1;
  std::array<std::vector<std::int8_t>, kNumPlayers> pending_shuffle_known{};
  std::array<bool, kNumPlayers> has_shuffle_known{};

  for (const auto& [name, payload] : events) {
    if (name == "arnak_step_meta") {
      step_round = get_int(payload, "round", step_round);
      step_num = get_int(payload, "step", step_num);
      const int meta_actor = get_int(payload, "actor", -1);
      const std::uint8_t tsig = static_cast<std::uint8_t>(get_int(payload, "travel_signals", 0));
      if (tsig != 0 && !mem_.recent_public_actions.empty() &&
          mem_.recent_public_actions.back().actor == meta_actor) {
        mem_.recent_public_actions.back().travel_signals |= tsig;
      }
      continue;
    }
    if (name == "arnak_site_discover") {
      const int tier = get_int(payload, "tier", 0);
      const int after_cnt = get_int(payload, "after_count", 0);
      if (tier == 1) sync_site_bottom_limit(mem_.known_l1_site_bottom, after_cnt);
      else if (tier == 2) sync_site_bottom_limit(mem_.known_l2_site_bottom, after_cnt);
      continue;
    }
    if (name == "arnak_gain_play") {
      const int p = get_int(payload, "player", -1);
      const int cid = get_int(payload, "cid", -1);
      if (p >= 0 && p < kNumPlayers && valid_card(cid)) {
        mark_card_owned(mem_.players[at(p)], cid);
        mem_.players[at(p)].hand_known[at(cid)] = 0;
        remove_card_from_cohorts(mem_.deck_cohorts[at(p)], cid);
      }
      continue;
    }
    if (name == "arnak_gain_fear_dark") {
      const int p = get_int(payload, "player", -1);
      const int cnt = get_int(payload, "count", 0);
      if (p >= 0 && p < kNumPlayers && cnt > 0) {
        mem_.players[at(p)].unidentified_fear_count =
            static_cast<std::int8_t>(mem_.players[at(p)].unidentified_fear_count + cnt);
      }
      continue;
    }
    if (name == "arnak_draw_earring") {
      const int p = get_int(payload, "player", -1);
      const int from_bot = get_int(payload, "from_bottom", 0);
      const int cnt = get_int(payload, "count", 0);
      if (p >= 0 && p < kNumPlayers && cnt > 0) {
        if (from_bot != 0) consume_cohorts_back(mem_, p, cnt, false);
        else consume_cohorts_front(mem_, p, cnt, false);
      }
      continue;
    }
    if (name == "arnak_shuffle_known") {
      const int p = get_int(payload, "player", -1);
      const auto it = payload.find("cards");
      if (p >= 0 && p < kNumPlayers && it != payload.end()) {
        for (int cid : any_int_list(it->second, "cards")) {
          if (valid_card(cid)) pending_shuffle_known[at(p)].push_back(static_cast<std::int8_t>(cid));
        }
        has_shuffle_known[at(p)] = true;
      }
      continue;
    }
    if (name != "arnak_ev") continue;

    const int kind = get_int(payload, "kind", kEvNone);
    const int p = get_int(payload, "player", -1);
    const int a = get_int(payload, "a", 0);
    const int b = get_int(payload, "b", 0);
    const int c = get_int(payload, "c", 0);

    switch (kind) {
      case kEvDrawTop:
        if (p >= 0 && p < kNumPlayers && a > 0) consume_cohorts_front(mem_, p, a, true);
        break;
      case kEvDrawBottom:
        if (p >= 0 && p < kNumPlayers && a > 0) consume_cohorts_back(mem_, p, a, true);
        break;
      case kEvItemToDeckBottom:
        if (p >= 0 && p < kNumPlayers && valid_card(a)) {
          mark_card_owned(mem_.players[at(p)], a);
          mem_.players[at(p)].hand_known[at(a)] = 0;
          DeckCohort coh;
          coh.kind = DeckCohortKind::kBoughtBottomItem;
          coh.remaining_slots = 1;
          coh.exact_known = true;
          coh.known_cards = {static_cast<std::int8_t>(a)};
          push_cohort_bottom(mem_.deck_cohorts[at(p)], std::move(coh));
        }
        break;
      case kEvCardToDeckTop:
        if (p >= 0 && p < kNumPlayers) {
          DeckCohort coh;
          coh.kind = DeckCohortKind::kPlacedTopCard;
          coh.remaining_slots = 1;
          if (b != 0 && valid_card(a)) {
            mark_card_owned(mem_.players[at(p)], a);
            mem_.players[at(p)].hand_known[at(a)] = 0;
            coh.exact_known = true;
            coh.known_cards = {static_cast<std::int8_t>(a)};
          } else {
            coh.exact_known = false;
          }
          push_cohort_top(mem_.deck_cohorts[at(p)], std::move(coh));
        }
        break;
      case kEvCardToHandPublic:
        if (p >= 0 && p < kNumPlayers && valid_card(a)) {
          mark_card_owned(mem_.players[at(p)], a);
          mem_.players[at(p)].hand_known[at(a)] = 1;
        }
        break;
      case kEvCardPlayed:
        if (p >= 0 && p < kNumPlayers && valid_card(a)) {
          mark_card_owned(mem_.players[at(p)], a);
          mem_.players[at(p)].hand_known[at(a)] = 0;
          remove_card_from_cohorts(mem_.deck_cohorts[at(p)], a);
        }
        break;
      case kEvCardExiled:
        if (p >= 0 && p < kNumPlayers && valid_card(a)) {
          mem_.players[at(p)].owned_known[at(a)] = 0;
          mem_.players[at(p)].hand_known[at(a)] = 0;
          remove_card_from_cohorts(mem_.deck_cohorts[at(p)], a);
        }
        break;
      case kEvRoundEndShuffleToBottom:
        if (p >= 0 && p < kNumPlayers) {
          auto& acc = mem_.players[at(p)];
          acc.last_kept_hand_count = static_cast<std::int8_t>(std::max(0, a));
          if (a <= 0) acc.hand_known.fill(0);
          // Total shuffled cards = b (discarded_from_hand) + c (prior_play), which already equals
          // play_area_count + disc_now when in kRoundEndKeep, or prior_play when auto-shuffling.
          int shuf_slots = std::max(0, b) + std::max(0, c);
          if (has_shuffle_known[at(p)]) {
            shuf_slots = std::max(shuf_slots, static_cast<int>(pending_shuffle_known[at(p)].size()));
          }
          // Include any unidentified fears gained in Step 1 if dark fears were emitted
          for (const auto& [n2, p2] : events) {
            if (n2 == "arnak_gain_fear_dark" && get_int(p2, "player", -1) == p) {
              shuf_slots += std::max(0, get_int(p2, "count", 0));
            }
          }
          if (shuf_slots > 0) {
            DeckCohort coh;
            coh.kind = DeckCohortKind::kRoundEndShuffled;
            coh.remaining_slots = static_cast<std::int16_t>(shuf_slots);
            if (has_shuffle_known[at(p)]) {
              coh.known_cards = pending_shuffle_known[at(p)];
              for (std::int8_t cid : coh.known_cards) {
                if (valid_card(cid)) {
                  mark_card_owned(acc, cid);
                  acc.hand_known[at(cid)] = 0;
                }
              }
              coh.exact_known = (static_cast<int>(coh.known_cards.size()) == shuf_slots);
            } else {
              coh.exact_known = false;
            }
            push_cohort_bottom(mem_.deck_cohorts[at(p)], std::move(coh));
          }
        }
        break;
      case kEvSiteTileToBottom: {
        auto& q = (a == 2) ? mem_.known_l2_site_bottom : mem_.known_l1_site_bottom;
        const std::int8_t tid = static_cast<std::int8_t>(b);
        q.erase(std::remove(q.begin(), q.end(), tid), q.end());
        q.push_back(tid);
        break;
      }
      case kEvActionSummary: {
        PublicActionRecord rec;
        rec.actor = static_cast<std::int8_t>(p);
        rec.round = static_cast<std::int8_t>(step_round);
        rec.category = static_cast<std::int8_t>(a);
        rec.target_id = static_cast<std::int8_t>(b);
        rec.aux_id = static_cast<std::int8_t>(c);
        rec.travel_signals = 0;
        rec.step = static_cast<std::int16_t>(step_num);
        push_recent_action(mem_, rec);
        break;
      }
      default:
        break;
    }
  }

  refresh_hand_priors(mem_);
  root_samples_.reset();
  samples_observer_ = -1;
  samples_state_hash_ = 0;
}

AnyMap ArnakBeliefTracker::serialize() const {
  AnyMap m;
  std::vector<int> ok_flat(kNumPlayers * kNumCardInstances, 0);
  std::vector<int> hk_flat(kNumPlayers * kNumCardInstances, 0);
  std::vector<int> uc(8, 0);
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int c = 0; c < kNumCardInstances; ++c) {
      ok_flat[at(p * kNumCardInstances + c)] = static_cast<int>(mem_.players[at(p)].owned_known[at(c)]);
      hk_flat[at(p * kNumCardInstances + c)] = static_cast<int>(mem_.players[at(p)].hand_known[at(c)]);
    }
    uc[at(p * 4 + 0)] = static_cast<int>(mem_.players[at(p)].unidentified_fear_count);
    uc[at(p * 4 + 1)] = static_cast<int>(mem_.players[at(p)].unidentified_item_count);
    uc[at(p * 4 + 2)] = static_cast<int>(mem_.players[at(p)].unidentified_artifact_count);
    uc[at(p * 4 + 3)] = static_cast<int>(mem_.players[at(p)].last_kept_hand_count);
  }
  m["owned_known_flat"] = std::any(std::move(ok_flat));
  m["hand_known_flat"] = std::any(std::move(hk_flat));
  m["unidentified_counts"] = std::any(std::move(uc));

  const std::array<const char*, 2> ckeys{"cohorts_0", "cohorts_1"};
  for (int p = 0; p < kNumPlayers; ++p) {
    std::vector<int> vec;
    for (const auto& coh : mem_.deck_cohorts[at(p)]) {
      vec.push_back(static_cast<int>(coh.kind));
      vec.push_back(static_cast<int>(coh.remaining_slots));
      vec.push_back(coh.exact_known ? 1 : 0);
      vec.push_back(static_cast<int>(coh.known_cards.size()));
      for (std::int8_t cid : coh.known_cards) vec.push_back(static_cast<int>(cid));
    }
    m[ckeys[at(p)]] = std::any(std::move(vec));
  }

  std::vector<int> l1b, l2b;
  for (std::int8_t v : mem_.known_l1_site_bottom) l1b.push_back(static_cast<int>(v));
  for (std::int8_t v : mem_.known_l2_site_bottom) l2b.push_back(static_cast<int>(v));
  m["known_l1_site_bottom"] = std::any(std::move(l1b));
  m["known_l2_site_bottom"] = std::any(std::move(l2b));

  std::vector<int> re_flat;
  re_flat.reserve(mem_.recent_public_actions.size() * 7);
  for (const auto& rec : mem_.recent_public_actions) {
    re_flat.push_back(static_cast<int>(rec.actor));
    re_flat.push_back(static_cast<int>(rec.round));
    re_flat.push_back(static_cast<int>(rec.category));
    re_flat.push_back(static_cast<int>(rec.target_id));
    re_flat.push_back(static_cast<int>(rec.aux_id));
    re_flat.push_back(static_cast<int>(rec.travel_signals));
    re_flat.push_back(static_cast<int>(rec.step));
  }
  m["recent_actions_flat"] = std::any(std::move(re_flat));
  return m;
}

float ArnakBeliefTracker::card_in_opp_hand_prior(int observer, int card_inst) const noexcept {
  if (observer < 0 || observer >= kNumPlayers || !valid_card(card_inst)) return 0.0f;
  return mem_.hand_priors[at(observer)][at(card_inst)];
}

std::vector<std::int8_t> ArnakBeliefTracker::known_deck_bottom_cards(int player) const {
  std::vector<std::int8_t> out;
  if (player < 0 || player >= kNumPlayers) return out;
  const auto& cohorts = mem_.deck_cohorts[at(player)];
  for (auto it = cohorts.rbegin(); it != cohorts.rend(); ++it) {
    if (it->kind == DeckCohortKind::kBoughtBottomItem || it->exact_known) {
      for (std::int8_t cid : it->known_cards) out.push_back(cid);
    } else {
      break;
    }
  }
  return out;
}

std::vector<std::int8_t> ArnakBeliefTracker::known_deck_top_cards(int player) const {
  std::vector<std::int8_t> out;
  if (player < 0 || player >= kNumPlayers) return out;
  const auto& cohorts = mem_.deck_cohorts[at(player)];
  for (const auto& coh : cohorts) {
    if (coh.kind == DeckCohortKind::kPlacedTopCard && coh.exact_known) {
      for (std::int8_t cid : coh.known_cards) out.push_back(cid);
    } else {
      break;
    }
  }
  return out;
}

void ArnakBeliefTracker::prepare_for_root(const IGameState& root_state, int root_player,
                                          const IBeliefFeatureExtractor* extractor,
                                          const IBeliefEvaluator* evaluator) {
  root_samples_.reset();
  samples_observer_ = -1;
  samples_state_hash_ = 0;
  if (!extractor || !evaluator || root_player < 0 || root_player >= kNumPlayers) return;

  const BeliefSequenceLayout layout = extractor->sequence_layout();
  if (layout.classes != kBeliefCardClasses || layout.segments != kBeliefSegments) {
    throw std::logic_error("arnak tracker: unexpected belief sequence layout");
  }

  const auto& st = checked_cast<const ArnakState>(root_state);
  if (st.is_terminal()) return;
  const auto& d = st.data();
  const int opp = 1 - root_player;
  const int need = static_cast<int>(d.hand_count[opp]);
  if (need <= 0) return;

  const auto raw_pool = compute_unseen_card_pool(st, root_player, &mem_);
  std::array<bool, kNumCardInstances> used{};
  collect_visible_cards(d, root_player, used);
  int unseen_fears = 0, unseen_items = 0, unseen_arts = 0;
  for (int c = 0; c < kNumCardInstances; ++c) {
    if (used[at(c)]) continue;
    if (is_fear_card(c)) ++unseen_fears;
    else if (is_item_card(c)) ++unseen_items;
    else if (is_artifact_card(c)) ++unseen_arts;
  }
  const bool rod_top_in_deck =
      (d.sub_phase == kSelectMarketCard && d.pending_mode == kMarketFishingRod &&
       valid_card(d.pending_target) && d.item_deck_count > 0);
  const bool comp_top_in_deck =
      (d.sub_phase == kSelectMarketCard && d.pending_mode == kMarketPrecisionCompass &&
       valid_card(d.pending_target) && d.artifact_deck_count > 0);
  const int eff_item_deck =
      std::max(0, static_cast<int>(d.item_deck_count) - (rod_top_in_deck ? 1 : 0));
  const int eff_art_deck =
      std::max(0, static_cast<int>(d.artifact_deck_count) - (comp_top_in_deck ? 1 : 0));
  const int held_fears = unseen_fears - static_cast<int>(d.fear_deck_count);
  const int held_items = unseen_items - eff_item_deck;
  const int held_arts = unseen_arts - eff_art_deck;

  belief_sequence::Problem problem;
  problem.pool.assign(at(kNumCardInstances), 0);
  int total_pool = 0;
  for (int c = 0; c < kNumCardInstances; ++c) {
    if (raw_pool[at(c)] == 0) continue;
    if (is_fear_card(c) && held_fears <= 0) continue;
    if (is_item_card(c) && held_items <= 0) continue;
    if (is_artifact_card(c) && held_arts <= 0) continue;
    problem.pool[at(c)] = 1;
    ++total_pool;
  }
  if (need > total_pool) {
    problem.pool.assign(raw_pool.begin(), raw_pool.end());
    total_pool = std::accumulate(problem.pool.begin(), problem.pool.end(), 0);
  }
  if (need > total_pool) return;
  problem.sizes = {need};

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this, &features)) {
    throw std::logic_error("arnak tracker: belief feature size mismatch");
  }

  const StateHash64 hash = root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(static_cast<std::uint64_t>(hash) ^ 0x41524E414B424C46ULL);
  root_samples_ = std::make_shared<const SampleBatch>(
      belief_sequence::sample(layout, problem, features, *evaluator, kBeliefSamples, rng));
  samples_observer_ = root_player;
  samples_state_hash_ = hash;
}


namespace {

void fill_player_deck_with_cohorts(std::int8_t* dst, int deck_count,
                                   const std::vector<DeckCohort>& cohorts,
                                   std::vector<int>& pool_cards, std::mt19937_64& rng) {
  std::fill_n(dst, kMaxPlayerDeckSize, kEmptyCard);
  if (deck_count <= 0) return;

  std::vector<int> slots(at(deck_count), -1);
  std::array<bool, kNumCardInstances> in_pool{};
  for (int c : pool_cards) {
    if (valid_card(c)) in_pool[at(c)] = true;
  }

  auto take_from_pool = [&](int cid) -> bool {
    if (!valid_card(cid) || !in_pool[at(cid)]) return false;
    auto it = std::find(pool_cards.begin(), pool_cards.end(), cid);
    if (it == pool_cards.end()) return false;
    pool_cards.erase(it);
    in_pool[at(cid)] = false;
    return true;
  };

  // Place top-known cohorts from front (index 0 forward)
  int front_pos = 0;
  for (const auto& coh : cohorts) {
    if (coh.kind == DeckCohortKind::kPlacedTopCard && coh.exact_known) {
      for (std::int8_t cid : coh.known_cards) {
        if (front_pos < deck_count && take_from_pool(static_cast<int>(cid))) {
          slots[at(front_pos++)] = static_cast<int>(cid);
        }
      }
    } else {
      break;
    }
  }

  // Place bottom-known cohorts from back (index deck_count - 1 backward)
  int back_pos = deck_count;
  for (auto it = cohorts.rbegin(); it != cohorts.rend(); ++it) {
    if (it->kind == DeckCohortKind::kBoughtBottomItem || it->exact_known) {
      const int sz = static_cast<int>(it->known_cards.size());
      if (sz <= 0 || back_pos - sz < front_pos) break;
      std::vector<int> chunk;
      chunk.reserve(at(sz));
      for (std::int8_t cid : it->known_cards) {
        if (take_from_pool(static_cast<int>(cid))) chunk.push_back(static_cast<int>(cid));
      }
      if (it->kind == DeckCohortKind::kRoundEndShuffled && chunk.size() > 1) {
        std::shuffle(chunk.begin(), chunk.end(), rng);
      }
      const int start = back_pos - static_cast<int>(chunk.size());
      for (int i = 0; i < static_cast<int>(chunk.size()); ++i) {
        slots[at(start + i)] = chunk[at(i)];
      }
      back_pos = start;
    } else {
      break;
    }
  }

  std::shuffle(pool_cards.begin(), pool_cards.end(), rng);
  std::size_t p_idx = 0;
  for (int i = 0; i < deck_count; ++i) {
    if (slots[at(i)] < 0 && p_idx < pool_cards.size()) {
      slots[at(i)] = pool_cards[p_idx++];
    }
    dst[i] = static_cast<std::int8_t>(slots[at(i)]);
  }
  pool_cards.erase(pool_cards.begin(), pool_cards.begin() + static_cast<std::ptrdiff_t>(p_idx));
}

}  // namespace

void ArnakBeliefTracker::randomize_unseen(IGameState& state, int observer,
                                          std::mt19937_64& rng) const {
  auto& st = checked_cast<ArnakState>(state);
  if (observer < 0 || observer >= kNumPlayers) return;
  auto& d = st.mutable_data();
  const int opp = 1 - observer;

  // ---- 1. 102 physical card instances bijection ----
  int pending_opp_cards = 0;
  if (d.current_player == opp) {
    if (d.sub_phase == kEarringKeep) {
      pending_opp_cards = std::clamp<int>(d.pending_count, 0, kMaxPendingPrivate);
    } else if (d.sub_phase == kEarringTop) {
      pending_opp_cards = std::clamp<int>(d.pending_count - 1, 0, kMaxPendingPrivate);
    }
  }

  std::array<bool, kNumCardInstances> used{};
  collect_visible_cards(d, observer, used);

  const bool rod_top_in_deck =
      (d.sub_phase == kSelectMarketCard && d.pending_mode == kMarketFishingRod &&
       valid_card(d.pending_target) && d.item_deck_count > 0);
  const bool comp_top_in_deck =
      (d.sub_phase == kSelectMarketCard && d.pending_mode == kMarketPrecisionCompass &&
       valid_card(d.pending_target) && d.artifact_deck_count > 0);
  const int eff_item_deck =
      std::max(0, static_cast<int>(d.item_deck_count) - (rod_top_in_deck ? 1 : 0));
  const int eff_art_deck =
      std::max(0, static_cast<int>(d.artifact_deck_count) - (comp_top_in_deck ? 1 : 0));
  const int eff_fear_deck = std::max(0, static_cast<int>(d.fear_deck_count));

  std::vector<int> rem_obs_basics, rem_opp_basics, rem_fears, rem_items, rem_arts;
  for (int c = 0; c < kNumCardInstances; ++c) {
    if (used[at(c)]) continue;
    if (is_player_basic(c, observer)) rem_obs_basics.push_back(c);
    else if (is_player_basic(c, opp)) rem_opp_basics.push_back(c);
    else if (is_fear_card(c)) rem_fears.push_back(c);
    else if (is_item_card(c)) rem_items.push_back(c);
    else if (is_artifact_card(c)) rem_arts.push_back(c);
  }

  const int need_hand = std::clamp<int>(d.hand_count[opp], 0, kMaxHandSize);
  std::vector<int> chosen_hand;
  chosen_hand.reserve(at(need_hand));

  auto check_hand_feasible = [&](const std::vector<int>& cand) -> bool {
    if (static_cast<int>(cand.size()) != need_hand) return false;
    int cf = 0, ci = 0, ca = 0, cb = 0;
    std::array<bool, kNumCardInstances> seen{};
    for (int c : cand) {
      if (!valid_card(c) || used[at(c)] || seen[at(c)] || is_player_basic(c, observer)) {
        return false;
      }
      seen[at(c)] = true;
      if (is_player_basic(c, opp)) ++cb;
      else if (is_fear_card(c)) ++cf;
      else if (is_item_card(c)) ++ci;
      else if (is_artifact_card(c)) ++ca;
    }
    if (static_cast<int>(rem_fears.size()) - cf < eff_fear_deck) return false;
    if (static_cast<int>(rem_items.size()) - ci < eff_item_deck) return false;
    if (static_cast<int>(rem_arts.size()) - ca < eff_art_deck) return false;
    if (static_cast<int>(rem_opp_basics.size()) - cb >
        pending_opp_cards + static_cast<int>(d.deck_count[opp])) {
      return false;
    }
    return true;
  };

  bool used_root_sample = false;
  if (need_hand > 0 && root_samples_ && !root_samples_->empty() &&
      samples_observer_ == observer &&
      samples_state_hash_ == st.state_hash_for_perspective(observer)) {
    const std::size_t n_samp = root_samples_->size();
    const std::size_t start = static_cast<std::size_t>(rng() % n_samp);
    for (std::size_t k = 0; k < n_samp; ++k) {
      const auto& samp = (*root_samples_)[(start + k) % n_samp][0];
      if (check_hand_feasible(samp)) {
        chosen_hand = samp;
        used_root_sample = true;
        break;
      }
    }
  }

  std::array<bool, kNumCardInstances> placed_in_hand{};
  if (used_root_sample) {
    for (int c : chosen_hand) placed_in_hand[at(c)] = true;
  } else if (need_hand > 0) {
    int cap_f = std::max(0, static_cast<int>(rem_fears.size()) - eff_fear_deck);
    int cap_i = std::max(0, static_cast<int>(rem_items.size()) - eff_item_deck);
    int cap_a = std::max(0, static_cast<int>(rem_arts.size()) - eff_art_deck);
    int cap_b = static_cast<int>(rem_opp_basics.size());
    const int min_b = std::max(0, static_cast<int>(rem_opp_basics.size()) -
                                      (pending_opp_cards + static_cast<int>(d.deck_count[opp])));

    auto can_take = [&](int c) -> bool {
      if (!valid_card(c) || used[at(c)] || placed_in_hand[at(c)] || is_player_basic(c, observer)) {
        return false;
      }
      if (is_player_basic(c, opp)) return cap_b > 0;
      if (is_fear_card(c)) return cap_f > 0;
      if (is_item_card(c)) return cap_i > 0;
      if (is_artifact_card(c)) return cap_a > 0;
      return false;
    };
    auto take_card = [&](int c) {
      chosen_hand.push_back(c);
      placed_in_hand[at(c)] = true;
      if (is_player_basic(c, opp)) --cap_b;
      else if (is_fear_card(c)) --cap_f;
      else if (is_item_card(c)) --cap_i;
      else if (is_artifact_card(c)) --cap_a;
    };

    if (min_b > 0) {
      std::vector<int> b_cands = rem_opp_basics;
      std::shuffle(b_cands.begin(), b_cands.end(), rng);
      std::stable_sort(b_cands.begin(), b_cands.end(), [&](int a, int b) {
        return mem_.players[at(opp)].hand_known[at(a)] > mem_.players[at(opp)].hand_known[at(b)];
      });
      for (int i = 0; i < min_b && static_cast<int>(chosen_hand.size()) < need_hand; ++i) {
        if (can_take(b_cands[at(i)])) take_card(b_cands[at(i)]);
      }
    }

    for (int c = 0; c < kNumCardInstances && static_cast<int>(chosen_hand.size()) < need_hand; ++c) {
      if (mem_.players[at(opp)].hand_known[at(c)] != 0 && can_take(c)) {
        take_card(c);
      }
    }

    while (static_cast<int>(chosen_hand.size()) < need_hand) {
      std::vector<int> cands;
      std::vector<double> weights;
      for (int c = 0; c < kNumCardInstances; ++c) {
        if (!can_take(c)) continue;
        cands.push_back(c);
        double w = std::max(1e-3, static_cast<double>(mem_.hand_priors[at(observer)][at(c)]));
        if (mem_.players[at(observer)].owned_known[at(c)] != 0) w *= 1e-3;
        weights.push_back(w);
      }
      if (cands.empty()) break;
      std::discrete_distribution<std::size_t> dist(weights.begin(), weights.end());
      take_card(cands[dist(rng)]);
    }
  }

  std::sort(chosen_hand.begin(), chosen_hand.end());
  std::fill_n(d.hand[opp], kMaxHandSize, kEmptyCard);
  for (int i = 0; i < static_cast<int>(chosen_hand.size()); ++i) {
    d.hand[opp][i] = static_cast<std::int8_t>(chosen_hand[at(i)]);
  }

  auto filter_unplaced = [&](std::vector<int>& vec) {
    vec.erase(std::remove_if(vec.begin(), vec.end(),
                             [&](int c) { return placed_in_hand[at(c)]; }),
              vec.end());
  };
  filter_unplaced(rem_opp_basics);
  filter_unplaced(rem_fears);
  filter_unplaced(rem_items);
  filter_unplaced(rem_arts);

  auto split_deck_and_held = [&](std::vector<int>& vec, int deck_need, std::int8_t* dst_deck,
                                 int start_idx, int total_arr_len, std::vector<int>& out_held) {
    std::shuffle(vec.begin(), vec.end(), rng);
    std::stable_partition(vec.begin(), vec.end(), [&](int c) {
      return mem_.players[0].owned_known[at(c)] == 0 && mem_.players[1].owned_known[at(c)] == 0;
    });
    const int take = std::min<int>(deck_need, static_cast<int>(vec.size()));
    std::vector<int> deck_cards(vec.begin(), vec.begin() + take);
    std::shuffle(deck_cards.begin(), deck_cards.end(), rng);
    for (int i = start_idx; i < total_arr_len; ++i) dst_deck[i] = kEmptyCard;
    for (int i = 0; i < take; ++i) {
      dst_deck[start_idx + i] = static_cast<std::int8_t>(deck_cards[at(i)]);
    }
    for (int i = take; i < static_cast<int>(vec.size()); ++i) out_held.push_back(vec[at(i)]);
  };

  std::vector<int> held_fia;
  split_deck_and_held(rem_fears, eff_fear_deck, d.fear_deck, 0, kNumFearCards, held_fia);
  if (rod_top_in_deck) d.item_deck[0] = d.pending_target;
  split_deck_and_held(rem_items, eff_item_deck, d.item_deck, rod_top_in_deck ? 1 : 0, kNumItems,
                      held_fia);
  if (comp_top_in_deck) d.artifact_deck[0] = d.pending_target;
  split_deck_and_held(rem_arts, eff_art_deck, d.artifact_deck, comp_top_in_deck ? 1 : 0,
                      kNumArtifacts, held_fia);

  const int need_obs_fia =
      std::max(0, static_cast<int>(d.deck_count[observer]) - static_cast<int>(rem_obs_basics.size()));
  const int need_opp_fia =
      std::max(0, pending_opp_cards + static_cast<int>(d.deck_count[opp]) -
                      static_cast<int>(rem_opp_basics.size()));

  std::shuffle(held_fia.begin(), held_fia.end(), rng);
  std::vector<int> obs_pool = rem_obs_basics;
  std::vector<int> opp_pool = rem_opp_basics;
  int obs_fia_have = 0;
  int opp_fia_have = 0;
  std::vector<int> neutral_fia;
  for (int c : held_fia) {
    const bool ok_obs = (mem_.players[at(observer)].owned_known[at(c)] != 0);
    const bool ok_opp = (mem_.players[at(opp)].owned_known[at(c)] != 0);
    if (ok_obs && !ok_opp && obs_fia_have < need_obs_fia) {
      obs_pool.push_back(c);
      ++obs_fia_have;
    } else if (ok_opp && !ok_obs && opp_fia_have < need_opp_fia) {
      opp_pool.push_back(c);
      ++opp_fia_have;
    } else {
      neutral_fia.push_back(c);
    }
  }
  for (int c : neutral_fia) {
    if (obs_fia_have < need_obs_fia) {
      obs_pool.push_back(c);
      ++obs_fia_have;
    } else {
      opp_pool.push_back(c);
      ++opp_fia_have;
    }
  }

  fill_player_deck_with_cohorts(d.deck[observer], d.deck_count[observer],
                                mem_.deck_cohorts[at(observer)], obs_pool, rng);

  std::fill_n(d.pending_private_cards[opp], kMaxPendingPrivate, kEmptyCard);
  if (pending_opp_cards > 0) {
    std::shuffle(opp_pool.begin(), opp_pool.end(), rng);
    const int pcnt = std::min<int>(pending_opp_cards, static_cast<int>(opp_pool.size()));
    for (int i = 0; i < pcnt; ++i) {
      d.pending_private_cards[opp][i] = static_cast<std::int8_t>(opp_pool[at(i)]);
    }
    opp_pool.erase(opp_pool.begin(), opp_pool.begin() + pcnt);
  }
  fill_player_deck_with_cohorts(d.deck[opp], d.deck_count[opp], mem_.deck_cohorts[at(opp)],
                                opp_pool, rng);

  // ---- 2. 16 Idols (site_facedown_idol) ----
  {
    const auto all_idols = initial_idol_pool();
    std::array<int, kNumIdolBonusKinds> rem_idol_cnt{};
    for (IdolBonus b : all_idols) ++rem_idol_cnt[at(static_cast<int>(b))];
    for (int s = 0; s < kNumBoardSites; ++s) {
      if (d.site_faceup_idol[s] >= 0 && d.site_faceup_idol[s] < kNumIdolBonusKinds) {
        if (rem_idol_cnt[at(d.site_faceup_idol[s])] > 0) --rem_idol_cnt[at(d.site_faceup_idol[s])];
      }
    }
    std::vector<int> idol_bag;
    for (int b = 0; b < kNumIdolBonusKinds; ++b) {
      for (int k = 0; k < rem_idol_cnt[at(b)]; ++k) idol_bag.push_back(b);
    }
    std::shuffle(idol_bag.begin(), idol_bag.end(), rng);
    std::size_t idx = 0;
    for (int s = 0; s < kNumBoardSites; ++s) {
      if (d.site_has_facedown_idol[s] != 0 && idx < idol_bag.size()) {
        d.site_facedown_idol[s] = static_cast<std::int8_t>(idol_bag[idx++]);
      } else {
        d.site_facedown_idol[s] = -1;
      }
    }
  }

  // ---- 3. 15 Guardians (guardian_deck) ----
  {
    std::array<bool, kNumGuardians> g_used{};
    for (int s = 0; s < kNumBoardSites; ++s) {
      if (d.site_guardian[s] >= 0 && d.site_guardian[s] < kNumGuardians) {
        g_used[at(d.site_guardian[s])] = true;
      }
    }
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int i = 0; i < d.player_guardian_count[p] && i < kNumGuardians; ++i) {
        const int gid = d.player_guardians[p][i];
        if (gid >= 0 && gid < kNumGuardians) g_used[at(gid)] = true;
      }
    }
    std::vector<int> g_rem;
    for (int g = 0; g < kNumGuardians; ++g) {
      if (!g_used[at(g)]) g_rem.push_back(g);
    }
    std::shuffle(g_rem.begin(), g_rem.end(), rng);
    std::fill_n(d.guardian_deck, kNumGuardians, static_cast<std::int8_t>(-1));
    const int gcnt = std::min<int>(d.guardian_deck_count, static_cast<int>(g_rem.size()));
    for (int i = 0; i < gcnt; ++i) d.guardian_deck[i] = static_cast<std::int8_t>(g_rem[at(i)]);
  }

  // ---- 4. 12 Assistants (supply_assistant_under & snake_rescue_under) ----
  {
    std::array<bool, kNumAssistants> a_used{};
    for (int p = 0; p < kNumPlayers; ++p) {
      for (int i = 0; i < d.player_assistant_count[p] && i < kMaxOwnedAssistants; ++i) {
        const int aid = d.player_assistants[p][i];
        if (aid >= 0 && aid < kNumAssistants) a_used[at(aid)] = true;
      }
    }
    for (int s = 0; s < kSupplyAssistants2P; ++s) {
      if (d.supply_assistant_top[s] >= 0 && d.supply_assistant_top[s] < kNumAssistants) {
        a_used[at(d.supply_assistant_top[s])] = true;
      }
    }
    if (d.snake_rescue_top >= 0 && d.snake_rescue_top < kNumAssistants) {
      a_used[at(d.snake_rescue_top)] = true;
    }

    const bool obs_sees_rescue =
        (d.sub_phase == kSelectAssistant && d.pending_mode == kAsstSnakeRescue &&
         d.current_player == observer);
    std::fill_n(d.snake_rescue_under, 3, static_cast<std::int8_t>(-1));
    const int rescue_under_cnt = std::max(0, static_cast<int>(d.snake_rescue_count) - 1);
    if (obs_sees_rescue) {
      for (int u = 0; u < rescue_under_cnt && u < 3; ++u) {
        const int aid = d.pending_private_assistants[observer][1 + u];
        d.snake_rescue_under[u] = static_cast<std::int8_t>(aid);
        if (aid >= 0 && aid < kNumAssistants) a_used[at(aid)] = true;
      }
    }

    std::vector<int> a_rem;
    for (int a = 0; a < kNumAssistants; ++a) {
      if (!a_used[at(a)]) a_rem.push_back(a);
    }
    std::shuffle(a_rem.begin(), a_rem.end(), rng);
    std::size_t a_idx = 0;
    if (!obs_sees_rescue) {
      for (int u = 0; u < rescue_under_cnt && u < 3 && a_idx < a_rem.size(); ++u) {
        d.snake_rescue_under[u] = static_cast<std::int8_t>(a_rem[a_idx++]);
      }
    }
    if (d.sub_phase == kSelectAssistant && d.pending_mode == kAsstSnakeRescue &&
        d.current_player == opp) {
      std::fill_n(d.pending_private_assistants[opp], kMaxPendingPrivate,
                  static_cast<std::int8_t>(-1));
      if (d.snake_rescue_count > 0) {
        d.pending_private_assistants[opp][0] = d.snake_rescue_top;
        for (int u = 0; u < rescue_under_cnt && u < 3; ++u) {
          d.pending_private_assistants[opp][1 + u] = d.snake_rescue_under[u];
        }
      }
    }

    std::memset(d.supply_assistant_under, -1, sizeof(d.supply_assistant_under));
    for (int s = 0; s < kSupplyAssistants2P; ++s) {
      const int ucnt = std::max(0, static_cast<int>(d.supply_assistant_count[s]) - 1);
      for (int u = 0; u < ucnt && u < kMaxUnderAssistants && a_idx < a_rem.size(); ++u) {
        d.supply_assistant_under[s][u] = static_cast<std::int8_t>(a_rem[a_idx++]);
      }
    }
  }

  // ---- 5. 18 Research Bonus Tiles (lost_temple_bonus_stack) ----
  {
    const bool obs_sees_lt =
        (d.sub_phase == kSelectResearchBonus && d.pending_source == -1 &&
         d.current_player == observer);
    std::fill_n(d.lost_temple_bonus_stack, kMaxLostTempleBonuses, static_cast<std::int8_t>(-1));
    const int lt_cnt = std::clamp<int>(d.lost_temple_bonus_count, 0, kMaxLostTempleBonuses);
    if (obs_sees_lt) {
      for (int i = 0; i < lt_cnt; ++i) {
        d.lost_temple_bonus_stack[i] = d.pending_private_bonuses[observer][i];
      }
    } else {
      const auto all_bonuses = initial_research_bonus_pool();
      std::array<int, kNumResearchBonusKinds> rem_b_cnt{};
      for (ResearchBonus b : all_bonuses) ++rem_b_cnt[at(static_cast<int>(b))];
      for (int n = 0; n < kMaxResearchNodes; ++n) {
        for (int k = 0; k < d.node_bonus_count[n] && k < kMaxNodeBonuses; ++k) {
          const int b = d.node_bonus_tiles[n][k];
          if (b >= 0 && b < kNumResearchBonusKinds && rem_b_cnt[at(b)] > 0) {
            --rem_b_cnt[at(b)];
          }
        }
      }
      std::vector<int> b_bag;
      for (int b = 0; b < kNumResearchBonusKinds; ++b) {
        for (int k = 0; k < rem_b_cnt[at(b)]; ++k) b_bag.push_back(b);
      }
      std::shuffle(b_bag.begin(), b_bag.end(), rng);
      for (int i = 0; i < lt_cnt && i < static_cast<int>(b_bag.size()); ++i) {
        d.lost_temple_bonus_stack[i] = static_cast<std::int8_t>(b_bag[at(i)]);
      }
    }
    if (d.sub_phase == kSelectResearchBonus && d.pending_source == -1 &&
        d.current_player == opp) {
      std::fill_n(d.pending_private_bonuses[opp], kMaxPendingPrivate,
                  static_cast<std::int8_t>(-1));
      for (int i = 0; i < lt_cnt; ++i) {
        d.pending_private_bonuses[opp][i] = d.lost_temple_bonus_stack[i];
      }
    }
  }

  // ---- 6. 10 L1 Site Tiles & 6 L2 Site Tiles ----
  auto fill_site_deck = [&](int first_site, int last_site_excl, int total_tiles,
                            const std::vector<std::int8_t>& known_bottom, std::int8_t* dst,
                            int deck_cnt) {
    std::vector<bool> used_t(at(total_tiles), false);
    for (int s = first_site; s < last_site_excl; ++s) {
      if (d.site_discovered[s] != 0 && d.site_tile[s] >= 0 && d.site_tile[s] < total_tiles) {
        used_t[at(d.site_tile[s])] = true;
      }
    }
    std::vector<int> bot_tiles;
    for (std::int8_t tid : known_bottom) {
      if (tid >= 0 && tid < total_tiles && !used_t[at(tid)]) {
        used_t[at(tid)] = true;
        bot_tiles.push_back(static_cast<int>(tid));
      }
    }
    std::vector<int> rem_tiles;
    for (int t = 0; t < total_tiles; ++t) {
      if (!used_t[at(t)]) rem_tiles.push_back(t);
    }
    std::shuffle(rem_tiles.begin(), rem_tiles.end(), rng);
    std::fill_n(dst, total_tiles, static_cast<std::int8_t>(-1));
    const int n = std::clamp<int>(deck_cnt, 0, total_tiles);
    const int bot_keep = std::min<int>(static_cast<int>(bot_tiles.size()), n);
    const int front_cnt = n - bot_keep;
    for (int i = 0; i < front_cnt && i < static_cast<int>(rem_tiles.size()); ++i) {
      dst[i] = static_cast<std::int8_t>(rem_tiles[at(i)]);
    }
    const int bot_start_src = static_cast<int>(bot_tiles.size()) - bot_keep;
    for (int i = 0; i < bot_keep; ++i) {
      dst[front_cnt + i] = static_cast<std::int8_t>(bot_tiles[at(bot_start_src + i)]);
    }
  };
  fill_site_deck(kL1SiteFirst, kL2SiteFirst, kNumL1SiteTiles, mem_.known_l1_site_bottom,
                 d.l1_site_deck, d.l1_site_deck_count);
  fill_site_deck(kL2SiteFirst, kNumBoardSites, kNumL2SiteTiles, mem_.known_l2_site_bottom,
                 d.l2_site_deck, d.l2_site_deck_count);
}

// ---- ArnakBeliefFeatureExtractor (128 x 64 = 8192 floats, zero truth leakage) ------------------
void ArnakBeliefFeatureExtractor::extract(const IGameState& masked_state, int perspective_player,
                                          const IBeliefTracker* tracker,
                                          std::vector<float>* out) const {
  const auto& st = checked_cast<const ArnakState>(masked_state);
  const auto& d = st.data();
  const int obs = (perspective_player >= 0 && perspective_player < kNumPlayers) ? perspective_player : 0;
  const int opp = 1 - obs;

  ArnakBeliefMemory fallback_mem;
  const ArnakBeliefMemory* mem_ptr = nullptr;
  if (const auto* tr = dynamic_cast<const ArnakBeliefTracker*>(tracker)) {
    mem_ptr = &tr->memory();
  } else {
    init_memory_from_masked_state(fallback_mem, d, obs);
    mem_ptr = &fallback_mem;
  }
  const ArnakBeliefMemory& mem = *mem_ptr;

  out->assign(at(kBeliefFeatureDim), 0.0f);

  std::array<int, kNumCardInstances> market_slot_of{};
  market_slot_of.fill(-1);
  for (int s = 0; s < kMarketRowSize; ++s) {
    if (valid_card(d.card_row[s])) market_slot_of[at(d.card_row[s])] = s;
  }
  const bool pend_mkt =
      (d.sub_phase == kSelectMarketCard &&
       (d.pending_mode == kMarketFishingRod || d.pending_mode == kMarketPrecisionCompass) &&
       valid_card(d.pending_target));
  std::array<bool, kNumCardInstances> in_exile{};
  for (int i = 0; i < d.exile_count && i < kNumCardInstances; ++i) {
    if (valid_card(d.exile_cards[i])) in_exile[at(d.exile_cards[i])] = true;
  }
  std::array<bool, kNumCardInstances> in_obs_hand{};
  for (int i = 0; i < d.hand_count[obs] && i < kMaxHandSize; ++i) {
    if (valid_card(d.hand[obs][i])) in_obs_hand[at(d.hand[obs][i])] = true;
  }
  for (int i = 0; i < kMaxPendingPrivate; ++i) {
    if (valid_card(d.pending_private_cards[obs][i])) {
      in_obs_hand[at(d.pending_private_cards[obs][i])] = true;
    }
  }
  std::array<std::array<bool, kNumCardInstances>, kNumPlayers> in_play{};
  for (int p = 0; p < kNumPlayers; ++p) {
    for (int i = 0; i < d.play_area_count[p] && i < kMaxPlayAreaSize; ++i) {
      if (valid_card(d.play_area[p][i])) in_play[at(p)][at(d.play_area[p][i])] = true;
    }
  }

  std::array<bool, kNumCardInstances> in_opp_exact{};
  std::array<float, kNumCardInstances> opp_depth_norm{};
  const int opp_deck_len = std::max(1, static_cast<int>(d.deck_count[opp]));
  int cum_depth = 0;
  for (const auto& coh : mem.deck_cohorts[at(opp)]) {
    const float depth_f =
        std::clamp(static_cast<float>(cum_depth) / static_cast<float>(opp_deck_len), 0.0f, 1.0f);
    if (coh.exact_known) {
      for (std::int8_t cid : coh.known_cards) {
        if (valid_card(cid)) {
          in_opp_exact[at(cid)] = true;
          opp_depth_norm[at(cid)] = depth_f;
        }
      }
    }
    cum_depth += std::max<int>(0, coh.remaining_slots);
  }

  const auto pool = compute_unseen_card_pool(st, obs, &mem);
  std::array<bool, kNumCardInstances> used{};
  collect_visible_cards(d, obs, used);
  int unseen_fears = 0, unseen_items = 0, unseen_arts = 0;
  for (int c = 0; c < kNumCardInstances; ++c) {
    if (used[at(c)]) continue;
    if (is_fear_card(c)) ++unseen_fears;
    else if (is_item_card(c)) ++unseen_items;
    else if (is_artifact_card(c)) ++unseen_arts;
  }
  const int eff_item_deck = std::max(
      0, static_cast<int>(d.item_deck_count) -
             ((d.sub_phase == kSelectMarketCard && d.pending_mode == kMarketFishingRod &&
               valid_card(d.pending_target))
                  ? 1
                  : 0));
  const int eff_art_deck = std::max(
      0, static_cast<int>(d.artifact_deck_count) -
             ((d.sub_phase == kSelectMarketCard && d.pending_mode == kMarketPrecisionCompass &&
               valid_card(d.pending_target))
                  ? 1
                  : 0));
  const int held_fears = std::max(0, unseen_fears - static_cast<int>(d.fear_deck_count));
  const int held_items = std::max(0, unseen_items - eff_item_deck);
  const int held_arts = std::max(0, unseen_arts - eff_art_deck);

  // Tokens 0..101: physical card instances
  for (int c = 0; c < kBeliefCardTokens; ++c) {
    float* tok = out->data() + static_cast<std::size_t>(c) * kBeliefTokenDim;
    const int did = static_cast<int>(instance_to_design(c));
    const auto& spec = card_design(did);
    tok[static_cast<int>(spec.kind)] = 1.0f;
    tok[4] = static_cast<float>(spec.buy_cost) / 10.0f;
    tok[5] = static_cast<float>(spec.vp) / 3.0f;
    for (int t = 0; t < kNumTravelIcons; ++t) tok[6 + t] = static_cast<float>(spec.travel[at(t)]);
    tok[10] = spec.has_free_effect ? 1.0f : 0.0f;
    tok[11] = spec.has_main_effect ? 1.0f : 0.0f;
    tok[12] = spec.has_pass_alt_effect ? 1.0f : 0.0f;
    tok[13] = spec.exiles_self_on_play ? 1.0f : 0.0f;
    compute_card_effect_tags(did, tok + 14);

    const bool in_mkt = (market_slot_of[at(c)] >= 0) || (pend_mkt && d.pending_target == c);
    tok[26] = in_mkt ? 1.0f : 0.0f;
    tok[27] = in_exile[at(c)] ? 1.0f : 0.0f;
    tok[28] = in_obs_hand[at(c)] ? 1.0f : 0.0f;
    tok[29] = in_play[at(obs)][at(c)] ? 1.0f : 0.0f;
    tok[30] = in_play[at(opp)][at(c)] ? 1.0f : 0.0f;
    tok[31] = (is_player_basic(c, obs) || mem.players[at(obs)].owned_known[at(c)] != 0) ? 1.0f : 0.0f;
    tok[32] = (is_player_basic(c, opp) || mem.players[at(opp)].owned_known[at(c)] != 0) ? 1.0f : 0.0f;
    tok[33] = (mem.players[at(opp)].hand_known[at(c)] != 0) ? 1.0f : 0.0f;
    tok[34] = (pool[at(c)] != 0) ? 1.0f : 0.0f;
    tok[35] = in_opp_exact[at(c)] ? 1.0f : 0.0f;
    tok[36] = opp_depth_norm[at(c)];
    tok[37] = mem.hand_priors[at(obs)][at(c)];
    tok[38] = is_player_basic(c, obs) ? 1.0f : 0.0f;
    tok[39] = is_player_basic(c, opp) ? 1.0f : 0.0f;
    tok[40] = (market_slot_of[at(c)] >= 0) ? static_cast<float>(market_slot_of[at(c)] + 1) / 6.0f : 0.0f;
    tok[41] = static_cast<float>(did) / 80.0f;
    tok[42] = static_cast<float>(c) / static_cast<float>(kNumCardInstances);
  }

  // Tokens 102..103: 2 player accounting tokens (obs, opp)
  for (int p_rel = 0; p_rel < kNumPlayers; ++p_rel) {
    const int p = (p_rel == 0) ? obs : opp;
    float* tok = out->data() + static_cast<std::size_t>(kBeliefCardTokens + p_rel) * kBeliefTokenDim;
    const auto& acc = mem.players[at(p)];
    int ok_cnt = 0, hk_cnt = 0;
    for (int c = 0; c < kNumCardInstances; ++c) {
      if (acc.owned_known[at(c)] != 0) ++ok_cnt;
      if (acc.hand_known[at(c)] != 0) ++hk_cnt;
    }
    tok[0] = (p_rel == 0) ? 1.0f : 0.0f;
    tok[1] = (d.current_player == p) ? 1.0f : 0.0f;
    tok[2] = (d.first_player == p) ? 1.0f : 0.0f;
    tok[3] = (d.passed[p] != 0) ? 1.0f : 0.0f;
    tok[4] = static_cast<float>(d.hand_count[p]) / 12.0f;
    tok[5] = static_cast<float>(d.deck_count[p]) / 20.0f;
    tok[6] = static_cast<float>(d.play_area_count[p]) / 20.0f;
    for (int r = 0; r < kNumResources; ++r) {
      tok[7 + r] = static_cast<float>(d.resources[p][r]) / 10.0f;
    }
    tok[12] = static_cast<float>(d.free_archaeologists[p]) / 2.0f;
    tok[13] = static_cast<float>(d.supply_idols[p]) / 4.0f;
    tok[14] = static_cast<float>(d.idol_slots_used[p]) / 4.0f;
    tok[15] = static_cast<float>(d.fear_tiles[p]) / 5.0f;
    tok[16] = static_cast<float>(d.mag_node[p]) / 17.0f;
    tok[17] = static_cast<float>(d.note_node[p]) / 17.0f;
    tok[18] = static_cast<float>(d.player_assistant_count[p]) / 4.0f;
    tok[19] = static_cast<float>(d.player_guardian_count[p]) / 6.0f;
    tok[20] = static_cast<float>(acc.unidentified_fear_count) / 10.0f;
    tok[21] = static_cast<float>(acc.unidentified_item_count) / 10.0f;
    tok[22] = static_cast<float>(acc.unidentified_artifact_count) / 10.0f;
    tok[23] = static_cast<float>(acc.last_kept_hand_count) / 10.0f;
    tok[24] = static_cast<float>(ok_cnt) / 30.0f;
    tok[25] = static_cast<float>(hk_cnt) / 10.0f;
    tok[26] = static_cast<float>(mem.deck_cohorts[at(p)].size()) / 10.0f;
    tok[27] = static_cast<float>(d.round) / 4.0f;
    tok[28] = (d.temple_id != 0) ? 1.0f : 0.0f;
    tok[29] = static_cast<float>(d.sub_phase) / 14.0f;
    tok[30] = (d.main_action_done != 0) ? 1.0f : 0.0f;
    tok[31] = static_cast<float>(d.moon_staff_split) / 5.0f;
    tok[32] = static_cast<float>(d.item_deck_count) / 35.0f;
    tok[33] = static_cast<float>(d.artifact_deck_count) / 35.0f;
    tok[34] = static_cast<float>(d.fear_deck_count) / 19.0f;
    tok[35] = static_cast<float>(d.exile_count) / 20.0f;
    tok[36] = static_cast<float>(d.step_count) / 150.0f;
    tok[37] = static_cast<float>(held_fears) / 10.0f;
    tok[38] = static_cast<float>(held_items) / 20.0f;
    tok[39] = static_cast<float>(held_arts) / 20.0f;
  }

  // Tokens 104..111: 4 top cohorts for opp + 4 top cohorts for obs
  auto encode_cohorts = [&](int p, int tok_base, bool is_obs) {
    const auto& cohorts = mem.deck_cohorts[at(p)];
    int depth_before = 0;
    for (int i = 0; i < 4; ++i) {
      if (i >= static_cast<int>(cohorts.size())) break;
      const auto& coh = cohorts[at(i)];
      float* tok = out->data() + static_cast<std::size_t>(tok_base + i) * kBeliefTokenDim;
      tok[0] = 1.0f;
      tok[1 + (static_cast<int>(coh.kind) & 3)] = 1.0f;
      tok[5] = static_cast<float>(coh.remaining_slots) / 20.0f;
      tok[6] = coh.exact_known ? 1.0f : 0.0f;
      tok[7] = static_cast<float>(coh.known_cards.size()) / 20.0f;
      tok[8] = static_cast<float>(depth_before) / 20.0f;
      for (std::int8_t cid : coh.known_cards) {
        if (!valid_card(cid)) continue;
        const auto& spec = card_instance_spec(cid);
        tok[9 + static_cast<int>(spec.kind)] += 0.1f;
        for (int t = 0; t < kNumTravelIcons; ++t) {
          tok[13 + t] += 0.1f * static_cast<float>(spec.travel[at(t)]);
        }
      }
      tok[17] = is_obs ? 1.0f : 0.0f;
      depth_before += std::max<int>(0, coh.remaining_slots);
    }
  };
  encode_cohorts(opp, kBeliefCardTokens + 2, false);
  encode_cohorts(obs, kBeliefCardTokens + 6, true);

  // Token 112: Public supply & site bottom summary
  {
    float* tok = out->data() + static_cast<std::size_t>(kBeliefCardTokens + 10) * kBeliefTokenDim;
    tok[0] = static_cast<float>(d.l1_site_deck_count) / 10.0f;
    tok[1] = static_cast<float>(d.l2_site_deck_count) / 6.0f;
    tok[2] = static_cast<float>(d.guardian_deck_count) / 15.0f;
    tok[3] = static_cast<float>(mem.known_l1_site_bottom.size()) / 10.0f;
    tok[4] = static_cast<float>(mem.known_l2_site_bottom.size()) / 6.0f;
    tok[5] = static_cast<float>(d.lost_temple_bonus_count) / 4.0f;
    tok[6] = static_cast<float>(d.snake_rescue_count) / 2.0f;
    tok[7] = static_cast<float>(d.pending_mode) / 100.0f;
    tok[8] = static_cast<float>(d.pending_target) / 102.0f;
    tok[9] = static_cast<float>(d.pending_count) / 10.0f;
  }

  // Tokens 113..127: 15 recent public actions
  for (int i = 0; i < kMaxRecentPublicActions; ++i) {
    if (i >= static_cast<int>(mem.recent_public_actions.size())) break;
    const auto& rec = mem.recent_public_actions[at(i)];
    float* tok = out->data() + static_cast<std::size_t>(kBeliefCardTokens + 11 + i) * kBeliefTokenDim;
    tok[0] = 1.0f;
    tok[1] = (rec.actor == obs) ? 1.0f : -1.0f;
    tok[2] = static_cast<float>(rec.round) / 4.0f;
    if (rec.category >= 1 && rec.category <= 12) tok[3 + (rec.category - 1)] = 1.0f;
    tok[15] = static_cast<float>(rec.target_id) / 102.0f;
    tok[16] = static_cast<float>(rec.aux_id) / 80.0f;
    for (int b = 0; b < 5; ++b) tok[17 + b] = ((rec.travel_signals >> b) & 1U) ? 1.0f : 0.0f;
    tok[22] = static_cast<float>(rec.step) / 150.0f;
    tok[23] = static_cast<float>(i) / 14.0f;
  }
}

// ---- ArnakBeliefLabelExtractor -----------------------------------------------------------------
void ArnakBeliefLabelExtractor::extract(const IGameState& truth_state, int observer,
                                        std::vector<std::vector<int>>* out_hand_counts,
                                        std::vector<int>* out_remaining,
                                        std::vector<int>* out_alive) const {
  const auto& st = checked_cast<const ArnakState>(truth_state);
  const auto& d = st.data();
  const int obs = (observer >= 0 && observer < kNumPlayers) ? observer : 0;
  const int opp = 1 - obs;

  out_hand_counts->assign(at(kBeliefSegments), std::vector<int>(at(kBeliefCardClasses), 0));
  for (int i = 0; i < d.hand_count[opp] && i < kMaxHandSize; ++i) {
    const int cid = d.hand[opp][i];
    if (valid_card(cid)) (*out_hand_counts)[0][at(cid)] = 1;
  }

  const auto pool = compute_unseen_card_pool(st, obs, nullptr);
  out_remaining->assign(pool.begin(), pool.end());

  const bool alive = (d.hand_count[opp] > 0 && d.game_over == 0);
  out_alive->assign(at(kBeliefSegments), alive ? 1 : 0);
}

}  // namespace board_ai::arnak
