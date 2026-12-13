#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../engine/core/game_registry.h"
#include "../../engine/core/heuristic.h"
#include "../../engine/core/snapshot_io.h"
#include "../../heuristic/random_heuristic.h"
#include "coup_belief.h"
#include "coup_state.h"
#include "coup_rules.h"
#include "coup_net_adapter.h"

namespace {

using board_ai::AnyMap;
using board_ai::ActionId;
using board_ai::IGameState;
using board_ai::PublicEvent;
using board_ai::PublicEventTrace;

static const char* const kCharNames[5] = {
    "Duke", "Assassin", "Captain", "Ambassador", "Contessa"};

template <int NPlayers>
AnyMap serialize_coup(const IGameState& state) {
  using namespace board_ai::coup;
  const auto& s = board_ai::checked_cast<CoupState<NPlayers>>(state);
  const auto& d = s.data;

  AnyMap m;
  m["current_player"] = std::any(state.current_player());
  m["is_terminal"] = std::any(state.is_terminal());
  m["winner"] = std::any(state.winner());
  m["num_players"] = std::any(NPlayers);
  m["ply"] = std::any(d.ply);
  m["stage"] = std::any(static_cast<int>(d.stage));
  m["active_player"] = std::any(d.active_player);
  m["declared_action"] = std::any(static_cast<int>(d.declared_action));
  m["action_target"] = std::any(d.action_target);
  m["blocker"] = std::any(d.blocker);
  m["challenger"] = std::any(d.challenger);
  m["claimed_character"] = std::any(static_cast<int>(d.claimed_character));
  m["block_character"] = std::any(static_cast<int>(d.block_character));
  m["deck_size"] = std::any(static_cast<int>(d.deck_size));

  // Exchange-drawn cards (Ambassador). Only exposed during the two
  // exchange-return stages; outside those stages the field is
  // default-zero and should not be confused with an actual drawn Duke.
  // -1 means "slot already emptied during Return1". Frontend renders
  // these as extra cards in the active player's hand during the return
  // stages so the player sees 2 hand + 2 drawn = 4 cards and can click
  // one to return.
  std::vector<int> exchange_drawn;
  if (d.stage == CoupStage::kExchangeReturn1 ||
      d.stage == CoupStage::kExchangeReturn2) {
    exchange_drawn.reserve(2);
    for (int i = 0; i < 2; ++i) {
      exchange_drawn.push_back(static_cast<int>(d.exchange_drawn[i]));
    }
  }
  m["exchange_drawn"] = std::any(exchange_drawn);

  std::vector<AnyMap> players;
  for (int p = 0; p < NPlayers; ++p) {
    AnyMap pm;
    pm["alive"] = std::any(static_cast<bool>(d.alive[p]));
    pm["coins"] = std::any(d.coins[p]);

    std::vector<AnyMap> influences;
    for (int sl = 0; sl < 2; ++sl) {
      AnyMap inf;
      inf["character"] = std::any(static_cast<int>(d.influence[p][sl]));
      inf["character_name"] = std::any(std::string(
          d.influence[p][sl] >= 0 && d.influence[p][sl] < 5
              ? kCharNames[d.influence[p][sl]] : ""));
      inf["revealed"] = std::any(static_cast<bool>(d.revealed[p][sl]));
      influences.push_back(std::move(inf));
    }
    pm["influences"] = std::any(influences);

    // Seat p's certain knowledge of the court deck (CoupData::deck_known)
    // — like deck_count below, exposed for conservation checks in tests;
    // the AI path reads it through the masked state only.
    std::vector<int> deck_known;
    for (int c = 0; c < kCharacterCount; ++c) {
      deck_known.push_back(static_cast<int>(d.deck_known[p][c]));
    }
    pm["deck_known"] = std::any(deck_known);
    std::vector<int> deck_known_taint;
    for (int q = 0; q < NPlayers; ++q) {
      for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
        deck_known_taint.push_back(
            static_cast<int>(d.deck_known_taint[p][q][sl]));
      }
    }
    pm["deck_known_taint"] = std::any(deck_known_taint);

    players.push_back(std::move(pm));
  }
  m["players"] = std::any(players);

  // Court deck composition per character. Hidden from every player in
  // normal play; exposed here for card-conservation invariants in tests.
  std::vector<int> deck_count;
  for (int c = 0; c < kCharacterCount; ++c) {
    deck_count.push_back(static_cast<int>(d.deck_count[c]));
  }
  m["deck_count"] = std::any(deck_count);

  return m;
}

AnyMap describe_coup(ActionId action) {
  using namespace board_ai::coup;
  AnyMap m;
  m["action_id"] = std::any(static_cast<int>(action));

  if (action == kIncomeAction) {
    m["type"] = std::any(std::string("income"));
  } else if (action == kForeignAidAction) {
    m["type"] = std::any(std::string("foreign_aid"));
  } else if (action >= kCoupOffset && action < kCoupOffset + kCoupCount) {
    m["type"] = std::any(std::string("coup"));
    m["target"] = std::any(action - kCoupOffset);
  } else if (action == kTaxAction) {
    m["type"] = std::any(std::string("tax"));
    m["claimed"] = std::any(std::string("Duke"));
  } else if (action >= kAssassinateOffset && action < kAssassinateOffset + kAssassinateCount) {
    m["type"] = std::any(std::string("assassinate"));
    m["target"] = std::any(action - kAssassinateOffset);
    m["claimed"] = std::any(std::string("Assassin"));
  } else if (action >= kStealOffset && action < kStealOffset + kStealCount) {
    m["type"] = std::any(std::string("steal"));
    m["target"] = std::any(action - kStealOffset);
    m["claimed"] = std::any(std::string("Captain"));
  } else if (action == kExchangeAction) {
    m["type"] = std::any(std::string("exchange"));
    m["claimed"] = std::any(std::string("Ambassador"));
  } else if (action == kChallengeAction) {
    m["type"] = std::any(std::string("challenge"));
  } else if (action == kAllowAction) {
    m["type"] = std::any(std::string("allow"));
  } else if (action == kBlockDukeAction) {
    m["type"] = std::any(std::string("block"));
    m["claimed"] = std::any(std::string("Duke"));
  } else if (action == kBlockContessaAction) {
    m["type"] = std::any(std::string("block"));
    m["claimed"] = std::any(std::string("Contessa"));
  } else if (action == kBlockAmbassadorAction) {
    m["type"] = std::any(std::string("block"));
    m["claimed"] = std::any(std::string("Ambassador"));
  } else if (action == kBlockCaptainAction) {
    m["type"] = std::any(std::string("block"));
    m["claimed"] = std::any(std::string("Captain"));
  } else if (action == kAllowNoBlockAction) {
    m["type"] = std::any(std::string("allow_no_block"));
  } else if (action == kRevealSlot0 || action == kRevealSlot1) {
    m["type"] = std::any(std::string("reveal"));
    m["slot"] = std::any(action == kRevealSlot0 ? 0 : 1);
  } else if (action == kLoseSlot0 || action == kLoseSlot1) {
    m["type"] = std::any(std::string("lose_influence"));
    m["slot"] = std::any(action == kLoseSlot0 ? 0 : 1);
  } else if (action >= kReturnDuke && action <= kReturnContessa) {
    m["type"] = std::any(std::string("return_card"));
    int char_id = action - kReturnDuke;
    m["character"] = std::any(char_id);
    m["character_name"] = std::any(std::string(
        char_id >= 0 && char_id < 5 ? kCharNames[char_id] : ""));
  } else if (action == kHiddenReturnAction) {
    // What observers receive for an exchange return
    // (CoupRules::public_action): the character stays private.
    m["type"] = std::any(std::string("return_card"));
    m["hidden"] = std::any(true);
  }

  return m;
}

namespace coup_events {

// Public-event action_type codes (shared with CoupBeliefTracker):
//   0 Income, 1 Foreign Aid, 2 Coup, 3 Tax, 4 Assassinate, 5 Steal,
//   6 Exchange, -1 not a declarable action.
int action_type_code(ActionId action) {
  using namespace board_ai::coup;
  if (action == kIncomeAction) return 0;
  if (action == kForeignAidAction) return 1;
  if (action >= kCoupOffset && action < kCoupOffset + kCoupCount) return 2;
  if (action == kTaxAction) return 3;
  if (action >= kAssassinateOffset &&
      action < kAssassinateOffset + kAssassinateCount) return 4;
  if (action >= kStealOffset && action < kStealOffset + kStealCount) return 5;
  if (action == kExchangeAction) return 6;
  return -1;
}

int action_target_of(ActionId action) {
  using namespace board_ai::coup;
  if (action >= kCoupOffset && action < kCoupOffset + kCoupCount)
    return action - kCoupOffset;
  if (action >= kAssassinateOffset &&
      action < kAssassinateOffset + kAssassinateCount)
    return action - kAssassinateOffset;
  if (action >= kStealOffset && action < kStealOffset + kStealCount)
    return action - kStealOffset;
  return -1;
}

int action_claimed_role(ActionId action) {
  using namespace board_ai::coup;
  if (action == kTaxAction) return kDuke;
  if (action >= kAssassinateOffset &&
      action < kAssassinateOffset + kAssassinateCount) return kAssassin;
  if (action >= kStealOffset && action < kStealOffset + kStealCount)
    return kCaptain;
  if (action == kExchangeAction) return kAmbassador;
  return -1;
}

int block_role_of(ActionId action) {
  using namespace board_ai::coup;
  if (action == kBlockDukeAction) return kDuke;
  if (action == kBlockContessaAction) return kContessa;
  if (action == kBlockAmbassadorAction) return kAmbassador;
  if (action == kBlockCaptainAction) return kCaptain;
  return -1;
}

// Events-only extractor — diffs (before, after) and emits a typed event
// stream that CoupBeliefTracker consumes. Public-state replication on the
// wire is handled by the framework's `viz::serialize_public_snapshot`; we
// never serialize a snapshot here. The sim path consumes only this events
// vector, keeping sim_tracker in sync with descent.
//
// Every payload is pure public ints (no truth leak): hidden `influence`
// is read ONLY for slots whose `after.revealed` flag is set.
//   card_revealed           { player, slot, role }
//   action_declared         { actor, action_type, target, claimed_role,
//                             actor_coins, actor_lives }
//   challenge_declared      { challenger, claimer, role, is_block }
//   claim_resolved_truthful { claimer, role }
//   claim_refuted           { claimer, role, revealed_role }
//   claim_unchallenged      { claimer, role }
//   block_declared          { blocker, actor, role, action_type,
//                             blocker_lives }
//   block_passed            { passer, actor, action_type, passer_lives,
//                             passer_coins }
//   block_resolved_truthful { blocker, role }
//   block_refuted           { blocker, role, revealed_role }
//   block_unchallenged      { blocker, role }
//   exchange_complete       { player }
template <int NPlayers>
std::vector<board_ai::PublicEvent> extract_events_only(
    const IGameState& before,
    ActionId action,
    const IGameState& after,
    int /*perspective*/) {
  using namespace board_ai::coup;
  const auto& sb = board_ai::checked_cast<CoupState<NPlayers>>(before);
  const auto& sa = board_ai::checked_cast<CoupState<NPlayers>>(after);
  const auto& db = sb.data;
  const auto& da = sa.data;
  std::vector<board_ai::PublicEvent> events;

  auto lives_before = [&](int p) {
    if (p < 0 || p >= NPlayers) return 0;
    int n = 0;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (!db.revealed[p][sl]) ++n;
    }
    return n;
  };
  auto coins_before = [&](int p) {
    return (p >= 0 && p < NPlayers) ? db.coins[p] : 0;
  };
  // Role of the card `p` turned face up in this step (-1 if none). Reads
  // influence only where after.revealed is set (public).
  auto newly_revealed_role = [&](int p) {
    if (p < 0 || p >= NPlayers) return -1;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (!db.revealed[p][sl] && da.revealed[p][sl]) {
        return static_cast<int>(da.influence[p][sl]);
      }
    }
    return -1;
  };
  auto lost_a_card = [&](int p) {
    if (p < 0 || p >= NPlayers) return false;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (!db.revealed[p][sl] && da.revealed[p][sl]) return true;
    }
    return false;
  };

  // 1. card_revealed: any (p, slot) whose `revealed` flipped false→true.
  for (int p = 0; p < NPlayers; ++p) {
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (!db.revealed[p][sl] && da.revealed[p][sl]) {
        AnyMap payload;
        payload["player"] = std::any(p);
        payload["slot"] = std::any(sl);
        payload["role"] = std::any(static_cast<int>(da.influence[p][sl]));
        events.emplace_back("card_revealed", std::move(payload));
      }
    }
  }

  switch (db.stage) {
    // 2. action_declared (+ claim_unchallenged when nobody can challenge).
    case CoupStage::kDeclareAction: {
      const int type = action_type_code(action);
      if (type < 0) break;
      const int actor = db.active_player;
      const int role = action_claimed_role(action);
      AnyMap payload;
      payload["actor"] = std::any(actor);
      payload["action_type"] = std::any(type);
      payload["target"] = std::any(action_target_of(action));
      payload["claimed_role"] = std::any(role);
      payload["actor_coins"] = std::any(coins_before(actor));
      payload["actor_lives"] = std::any(lives_before(actor));
      events.emplace_back("action_declared", std::move(payload));
      if (role >= 0 && da.stage != CoupStage::kChallengeAction) {
        AnyMap u;
        u["claimer"] = std::any(actor);
        u["role"] = std::any(role);
        events.emplace_back("claim_unchallenged", std::move(u));
      }
      break;
    }

    // 3. challenge_declared (action claim) / claim_unchallenged.
    case CoupStage::kChallengeAction: {
      if (action == kChallengeAction) {
        AnyMap payload;
        payload["challenger"] = std::any(db.current_player);
        payload["claimer"] = std::any(db.active_player);
        payload["role"] = std::any(static_cast<int>(db.claimed_character));
        payload["is_block"] = std::any(0);
        events.emplace_back("challenge_declared", std::move(payload));
      } else if (da.stage != CoupStage::kChallengeAction &&
                 da.stage != CoupStage::kResolveChallengeAction &&
                 db.claimed_character >= 0) {
        AnyMap payload;
        payload["claimer"] = std::any(db.active_player);
        payload["role"] = std::any(static_cast<int>(db.claimed_character));
        events.emplace_back("claim_unchallenged", std::move(payload));
      }
      break;
    }

    // 4. claim_resolved_truthful / claim_refuted. Every action in this
    //    stage resolves the challenge (even when the game ends on it).
    case CoupStage::kResolveChallengeAction: {
      if (db.claimed_character < 0) break;
      const int claimer = db.active_player;
      AnyMap payload;
      payload["claimer"] = std::any(claimer);
      payload["role"] = std::any(static_cast<int>(db.claimed_character));
      if (lost_a_card(claimer)) {
        payload["revealed_role"] = std::any(newly_revealed_role(claimer));
        events.emplace_back("claim_refuted", std::move(payload));
      } else {
        events.emplace_back("claim_resolved_truthful", std::move(payload));
      }
      break;
    }

    // 5. block_declared (+ block_unchallenged when nobody can challenge)
    //    / block_passed.
    case CoupStage::kCounterAction: {
      const int actor = db.active_player;
      const int type = action_type_code(db.declared_action);
      if (action == kAllowNoBlockAction) {
        const int passer = db.current_player;
        AnyMap payload;
        payload["passer"] = std::any(passer);
        payload["actor"] = std::any(actor);
        payload["action_type"] = std::any(type);
        payload["passer_lives"] = std::any(lives_before(passer));
        payload["passer_coins"] = std::any(coins_before(passer));
        events.emplace_back("block_passed", std::move(payload));
        break;
      }
      const int role = block_role_of(action);
      if (role < 0) break;
      const int blocker = db.current_player;
      AnyMap payload;
      payload["blocker"] = std::any(blocker);
      payload["actor"] = std::any(actor);
      payload["role"] = std::any(role);
      payload["action_type"] = std::any(type);
      payload["blocker_lives"] = std::any(lives_before(blocker));
      events.emplace_back("block_declared", std::move(payload));
      if (da.stage != CoupStage::kChallengeCounter) {
        AnyMap u;
        u["blocker"] = std::any(blocker);
        u["role"] = std::any(role);
        events.emplace_back("block_unchallenged", std::move(u));
      }
      break;
    }

    // 6. challenge_declared (block claim) / block_unchallenged.
    case CoupStage::kChallengeCounter: {
      if (action == kChallengeAction) {
        AnyMap payload;
        payload["challenger"] = std::any(db.current_player);
        payload["claimer"] = std::any(db.blocker);
        payload["role"] = std::any(static_cast<int>(db.block_character));
        payload["is_block"] = std::any(1);
        events.emplace_back("challenge_declared", std::move(payload));
      } else if (da.stage != CoupStage::kChallengeCounter &&
                 da.stage != CoupStage::kResolveChallengeCounter &&
                 db.block_character >= 0) {
        AnyMap payload;
        payload["blocker"] = std::any(db.blocker);
        payload["role"] = std::any(static_cast<int>(db.block_character));
        events.emplace_back("block_unchallenged", std::move(payload));
      }
      break;
    }

    // 7. block_resolved_truthful / block_refuted.
    case CoupStage::kResolveChallengeCounter: {
      if (db.block_character < 0) break;
      const int blocker = db.blocker;
      AnyMap payload;
      payload["blocker"] = std::any(blocker);
      payload["role"] = std::any(static_cast<int>(db.block_character));
      if (lost_a_card(blocker)) {
        payload["revealed_role"] = std::any(newly_revealed_role(blocker));
        events.emplace_back("block_refuted", std::move(payload));
      } else {
        events.emplace_back("block_resolved_truthful", std::move(payload));
      }
      break;
    }

    // 8. exchange_complete: every action in kExchangeReturn2 finishes the
    //    exchange.
    case CoupStage::kExchangeReturn2: {
      AnyMap payload;
      payload["player"] = std::any(db.active_player);
      events.emplace_back("exchange_complete", std::move(payload));
      break;
    }

    default:
      break;
  }

  return events;
}

}  // namespace coup_events

template <int NPlayers>
class CoupRuleHeuristic final : public board_ai::IHeuristic {
 public:
  explicit CoupRuleHeuristic(std::string instance_name = "rule")
      : name_(std::move(instance_name)) {}

  std::string name() const override { return name_; }

  board_ai::HeuristicResult pick(board_ai::IGameState& masked_state,
                                 const board_ai::IBeliefTracker* tracker,
                                 const board_ai::IGameRules& rules,
                                 std::uint64_t /*rng_seed*/) const override {
    using namespace board_ai::coup;
    board_ai::HeuristicResult out;
    out.actions = rules.legal_actions(masked_state);
    out.scores.assign(out.actions.size(), 0.0);
    if (out.actions.empty()) return out;

    const auto& s = board_ai::checked_cast<CoupState<NPlayers>>(masked_state);
    const auto& d = s.data;
    const int me = masked_state.current_player();
    const auto* bt = dynamic_cast<const CoupBeliefTracker<NPlayers>*>(tracker);

    std::array<int, kCharacterCount> public_dead{}, own_live{}, ex_drawn{};
    std::array<int, NPlayers> live_cnt{};
    int tainted_opp = 0;
    bool opp_can_assassinate = false;
    for (int p = 0; p < NPlayers; ++p) {
      if (p != me && d.alive[p] && d.coins[p] >= kAssassinateCost) {
        opp_can_assassinate = true;
      }
      for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
        if (d.revealed[p][sl]) {
          const int r = static_cast<int>(d.influence[p][sl]);
          if (r >= 0 && r < kCharacterCount) ++public_dead[r];
        } else {
          ++live_cnt[p];
          if (p == me) {
            const int r = static_cast<int>(d.influence[p][sl]);
            if (r >= 0 && r < kCharacterCount) ++own_live[r];
          } else if (d.deck_known_taint[me][p][sl] > 0) {
            ++tainted_opp;
          }
        }
      }
    }
    const bool in_own_exchange =
        (d.stage == CoupStage::kExchangeReturn1 ||
         d.stage == CoupStage::kExchangeReturn2) &&
        d.active_player == me;
    if (in_own_exchange) {
      for (int i = 0; i < kExchangeDrawSlots; ++i) {
        const int r = static_cast<int>(d.exchange_drawn[i]);
        if (r >= 0 && r < kCharacterCount) ++ex_drawn[r];
      }
    }
    std::array<int, kCharacterCount> max_opp_possible{};
    for (int r = 0; r < kCharacterCount; ++r) {
      const int raw_dk = std::max(0, static_cast<int>(d.deck_known[me][r]));
      const int guar_deck = std::max(0, raw_dk - tainted_opp);
      const int accounted = public_dead[r] + own_live[r] + ex_drawn[r] + guar_deck;
      max_opp_possible[r] = std::max(0, kCardsPerCharacter - accounted);
    }

    auto role_value = [&](int r) -> double {
      switch (r) {
        case kDuke: return 5.0;
        case kCaptain: return 4.8;
        case kAssassin: return d.coins[me] >= 2 ? 4.4 : 3.4;
        case kContessa: return opp_can_assassinate ? 4.2 : 1.5;
        case kAmbassador: return 2.5;
        default: return 0.0;
      }
    };

    int best_t = -1;
    int best_threat = -1;
    int steal_t = -1;
    int best_steal = -1;
    for (int p = 0; p < NPlayers; ++p) {
      if (p == me || !d.alive[p]) continue;
      const int threat = live_cnt[p] * 100 + d.coins[p];
      if (threat > best_threat) { best_threat = threat; best_t = p; }
      if (d.coins[p] > 0) {
        const int sv = std::min(2, d.coins[p]) * 1000 + threat;
        if (sv > best_steal) { best_steal = sv; steal_t = p; }
      }
    }

    for (std::size_t idx = 0; idx < out.actions.size(); ++idx) {
      const ActionId a = out.actions[idx];
      double sc = 1.0;
      switch (d.stage) {
        case CoupStage::kResolveChallengeAction:
        case CoupStage::kResolveChallengeCounter: {
          const int sl = (a == kRevealSlot0) ? 0 : 1;
          const int r = static_cast<int>(d.influence[me][sl]);
          const int need = (d.stage == CoupStage::kResolveChallengeAction)
              ? static_cast<int>(d.claimed_character)
              : static_cast<int>(d.block_character);
          if (r == need) {
            sc = 100.0;
          } else {
            sc = 10.0 - role_value(r) + (r >= 0 && own_live[r] > 1 ? 3.0 : 0.0);
          }
          break;
        }
        case CoupStage::kChooseLoseInfluence:
        case CoupStage::kChooseLoseInfluenceCounter:
        case CoupStage::kLoseInfluenceFromAction: {
          const int sl = (a == kLoseSlot0) ? 0 : 1;
          const int r = static_cast<int>(d.influence[me][sl]);
          sc = 10.0 - role_value(r) + (r >= 0 && own_live[r] > 1 ? 3.0 : 0.0);
          const bool action_is_assassinate =
              d.declared_action >= kAssassinateOffset &&
              d.declared_action < kAssassinateOffset + kAssassinateCount;
          if (d.stage == CoupStage::kChooseLoseInfluence &&
              action_is_assassinate && d.action_target == me &&
              r == kContessa && own_live[kContessa] == 1) {
            // Preserve sole Contessa for the immediate ST_SECOND_CHANCE block.
            sc -= 100.0;
          }
          break;
        }
        case CoupStage::kExchangeReturn1:
        case CoupStage::kExchangeReturn2: {
          const int r = static_cast<int>(a - kReturnDuke);
          const int cnt = (r >= 0 && r < kCharacterCount)
              ? (own_live[r] + ex_drawn[r]) : 0;
          sc = 10.0 - role_value(r) + (cnt > 1 ? 4.0 : 0.0);
          break;
        }
        case CoupStage::kChallengeAction:
        case CoupStage::kChallengeCounter: {
          const bool is_act = (d.stage == CoupStage::kChallengeAction);
          const int claimer = is_act ? d.active_player : d.blocker;
          const int role = is_act ? static_cast<int>(d.claimed_character)
                                  : static_cast<int>(d.block_character);
          const bool zero_poss =
              (role >= 0 && role < kCharacterCount && max_opp_possible[role] == 0);
          bool caught = false, pigeonhole = false;
          if (bt && claimer >= 0 && claimer < NPlayers) {
            if (role >= 0 && role < kCharacterCount) {
              caught = bt->post_caught_bluffs(claimer, role) > 0;
            }
            int distinct = 0;
            for (int r = 0; r < kCharacterCount; ++r) {
              if (bt->post_action_claims(claimer, r) +
                      bt->post_block_claims(claimer, r) > 0) {
                ++distinct;
              }
            }
            pigeonhole = distinct > live_cnt[claimer];
          }
          const bool double_kill =
              is_act && d.declared_action == kAssassinateOffset + me &&
              live_cnt[me] == 2 && own_live[kContessa] == 0;
          const bool one_life_assn =
              is_act && d.declared_action == kAssassinateOffset + me &&
              live_cnt[me] == 1 && own_live[kContessa] == 0;
          const bool should_chall =
              zero_poss || caught || (!double_kill && !one_life_assn && pigeonhole);
          sc = (a == kChallengeAction) ? (should_chall ? 10.0 : 1.0)
                                       : (should_chall ? 1.0 : 10.0);
          break;
        }
        case CoupStage::kCounterAction: {
          if (d.declared_action == kForeignAidAction) {
            sc = (a == kBlockDukeAction)
                ? (own_live[kDuke] > 0 ? 10.0 : 1.0) : 5.0;
          } else if (d.declared_action >= kAssassinateOffset &&
                     d.declared_action < kAssassinateOffset + kAssassinateCount) {
            const bool blk = own_live[kContessa] > 0 ||
                (live_cnt[me] == 1 && public_dead[kContessa] < kCardsPerCharacter);
            sc = (a == kBlockContessaAction) ? (blk ? 10.0 : 1.0) : 5.0;
          } else {
            if (a == kBlockCaptainAction && own_live[kCaptain] > 0) sc = 10.0;
            else if (a == kBlockAmbassadorAction && own_live[kAmbassador] > 0) sc = 9.5;
            else if (a == kAllowNoBlockAction) sc = 5.0;
          }
          break;
        }
        case CoupStage::kDeclareAction: {
          const bool has_dup = std::any_of(own_live.begin(), own_live.end(),
                                           [](int x) { return x > 1; });
          bool opp_duke_claim = false;
          if (bt && max_opp_possible[kDuke] > 0) {
            for (int p = 0; p < NPlayers; ++p) {
              if (p != me && d.alive[p] &&
                  (bt->post_action_claims(p, kDuke) +
                   bt->post_block_claims(p, kDuke)) > 0) {
                opp_duke_claim = true;
              }
            }
          }
          if (a >= kCoupOffset && a < kCoupOffset + kCoupCount) {
            sc = ((a - kCoupOffset) == best_t) ? 90.0 : 50.0;
          } else if (a >= kAssassinateOffset && a < kAssassinateOffset + kAssassinateCount) {
            const int t = a - kAssassinateOffset;
            if (own_live[kAssassin] > 0) sc = (t == best_t) ? 80.0 : 45.0;
          } else if (a >= kStealOffset && a < kStealOffset + kStealCount) {
            const int t = a - kStealOffset;
            if (own_live[kCaptain] > 0) {
              if (t == steal_t) sc = (d.coins[t] >= 2) ? 78.0 : 55.0;
              else sc = 40.0;
            }
          } else if (a == kTaxAction) {
            if (own_live[kDuke] > 0) sc = (NPlayers > 2 ? 79.0 : 72.0);
          } else if (a == kExchangeAction) {
            if (own_live[kAmbassador] > 0) {
              const bool weak = (own_live[kDuke] == 0 && own_live[kCaptain] == 0 &&
                                 own_live[kAssassin] == 0);
              sc = (has_dup || weak) ? 60.0 : 25.0;
            }
          } else if (a == kForeignAidAction) {
            sc = opp_duke_claim ? 20.0 : 45.0;
          } else if (a == kIncomeAction) {
            sc = 35.0;
          }
          break;
        }
      }
      out.scores[idx] = sc;
    }
    return out;
  }

 private:
  std::string name_;
};

template <int NPlayers>
board_ai::GameBundle make_coup(const std::string& game_id, std::uint64_t seed) {
  using namespace board_ai::coup;
  board_ai::GameBundle b;
  b.game_id = game_id;
  auto s = std::make_unique<CoupState<NPlayers>>();
  s->reset_with_seed(seed);
  b.state = std::move(s);
  b.rules = std::make_unique<CoupRules<NPlayers>>();
  b.value_model = std::make_unique<board_ai::DefaultStateValueModel>();
  b.encoder = std::make_unique<CoupFeatureEncoder<NPlayers>>();
  b.belief_tracker = std::make_unique<CoupBeliefTracker<NPlayers>>();
  b.belief_feature_extractor =
      std::make_unique<CoupBeliefFeatureExtractor<NPlayers>>();
  b.belief_label_extractor =
      std::make_unique<CoupBeliefLabelExtractor<NPlayers>>();
  b.state_serializer = serialize_coup<NPlayers>;
  b.action_descriptor = describe_coup;
  b.heuristics.register_named(
      "rule", std::make_unique<CoupRuleHeuristic<NPlayers>>("rule"));
  b.heuristics.register_named(
      "rule_v1", std::make_unique<CoupRuleHeuristic<NPlayers>>("rule_v1"));
  b.heuristics.register_named(
      "random", std::make_unique<board_ai::heuristic::RandomHeuristic>("random"));
  b.install_event_protocol(
      coup_events::extract_events_only<NPlayers>,
      []() -> const board_ai::viz::VisibilitySchema& {
        return CoupState<NPlayers>::schema();
      });

  b.adjudicator = [](const board_ai::IGameState&) -> int { return -1; };

  // Per-step training stats. Three opening-Duke probabilities help spot
  // when the network learns coup's central bluff dynamic vs. drifts:
  //   opening_duke_rate           — P(seat0 plays Tax on ply 0)
  //   opening_duke_real_rate      — P(seat0 actually held Duke | played Tax)
  //                                  read from initial_state truth
  //   opening_duke_challenged_rate — P(seat1 challenges | seat0 played Tax)
  // The two conditional rates emit `nan` (silently, by skipping the key) on
  // steps where no episode satisfied the condition; pipeline averages over
  // present values only, so the headline metric stays meaningful.
  b.episode_stats_extractor = [](
      const board_ai::IGameState& /*final_state*/,
      const board_ai::IGameState& initial_state,
      const std::vector<board_ai::SelfplaySampleView>& samples)
      -> std::map<std::string, double> {
    using namespace board_ai::coup;
    std::map<std::string, double> out;
    if (samples.size() < 1) return out;
    const auto& init = board_ai::checked_cast<CoupState<NPlayers>>(initial_state);
    // Opening rate: did seat 0 play Tax (= claim Duke) on ply 0?
    const auto& s0 = samples[0];
    const bool opened_duke = (s0.ply == 0 && s0.player == 0 &&
                              s0.action_id == kTaxAction);
    out["opening_duke_rate"] = opened_duke ? 1.0 : 0.0;
    if (opened_duke) {
      // Conditional: did seat 0's initial hand actually contain Duke?
      bool has_duke = false;
      for (int sl = 0; sl < 2; ++sl) {
        if (init.data.influence[0][sl] == kDuke) {
          has_duke = true;
          break;
        }
      }
      out["opening_duke_real_rate"] = has_duke ? 1.0 : 0.0;
      // Conditional: did seat 1 challenge on ply 1?
      if (samples.size() >= 2) {
        const auto& s1 = samples[1];
        const bool challenged = (s1.ply == 1 && s1.player == 1 &&
                                 s1.action_id == kChallengeAction);
        out["opening_duke_challenged_rate"] = challenged ? 1.0 : 0.0;
      }
    }
    return out;
  };

  return b;
}

board_ai::GameRegistrar reg_coup("coup", [](std::uint64_t seed) {
  return make_coup<2>("coup", seed);
});
board_ai::GameRegistrar reg_coup_2p("coup_2p", [](std::uint64_t seed) {
  return make_coup<2>("coup_2p", seed);
});
board_ai::GameRegistrar reg_coup_3p("coup_3p", [](std::uint64_t seed) {
  return make_coup<3>("coup_3p", seed);
});
board_ai::GameRegistrar reg_coup_4p("coup_4p", [](std::uint64_t seed) {
  return make_coup<4>("coup_4p", seed);
});

}  // namespace
