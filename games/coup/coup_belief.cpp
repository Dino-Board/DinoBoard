#include "coup_belief.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>

#include "../../engine/core/belief_sequence.h"
#include "../../engine/core/viz_runtime.h"

namespace board_ai::coup {

namespace {

int belief_action_to_type(ActionId a) {
  if (a == kIncomeAction) return 0;
  if (a == kForeignAidAction) return 1;
  if (a >= kCoupOffset && a < kCoupOffset + kCoupCount) return 2;
  if (a == kTaxAction) return 3;
  if (a >= kAssassinateOffset && a < kAssassinateOffset + kAssassinateCount) {
    return 4;
  }
  if (a >= kStealOffset && a < kStealOffset + kStealCount) return 5;
  if (a == kExchangeAction) return 6;
  return -1;
}

struct TwoCardTable {
  std::array<std::array<int, kCharacterCount>, 15> need{};
  TwoCardTable() {
    int m = 0;
    for (int a = 0; a < kCharacterCount; ++a) {
      for (int b = a; b < kCharacterCount; ++b) {
        ++need[m][a];
        ++need[m][b];
        ++m;
      }
    }
  }
};

[[maybe_unused]] const TwoCardTable& two_card_table() {
  static const TwoCardTable t{};
  return t;
}

template <int NPlayers>
int influence_count(const CoupData<NPlayers>& d, int p) {
  int n = 0;
  if (!d.revealed[p][0]) ++n;
  if (!d.revealed[p][1]) ++n;
  return n;
}

template <int NPlayers>
struct OpponentPoolInfo {
  std::array<int, kCharacterCount> public_revealed{};
  std::array<int, kCharacterCount> observer_unrevealed{};
  std::array<int, kCharacterCount> observer_exchange_drawn{};
  std::array<int, kCharacterCount> accounted{};
  std::array<int, kCharacterCount> raw_unseen{};
  std::array<int, kCharacterCount> raw_deck_known{};
  std::array<int, kCharacterCount> guaranteed_in_deck{};
  std::array<int, kCharacterCount> m_pool{};
  int tainted_opp_slots = 0;
};

// Computes the observer's opponent-eligible unseen card pool without querying
// viz_. Works identically on a perspective-masked state and on ground truth:
//   - revealed[p][sl] is public; revealed influence[p][sl] is public.
//   - influence[observer][sl] is owner-visible.
//   - exchange_drawn[i] is visible to observer iff observer == active_player
//     during kExchangeReturn1/2 (and >= 0 when live).
//   - deck_known[observer] and deck_known_taint[observer] are owner-visible.
template <int NPlayers>
OpponentPoolInfo<NPlayers> compute_opponent_eligible_pool(
    const CoupData<NPlayers>& d, int observer) {
  OpponentPoolInfo<NPlayers> info{};
  if (observer < 0 || observer >= NPlayers) return info;

  for (int p = 0; p < NPlayers; ++p) {
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (d.revealed[p][sl]) {
        const int role = static_cast<int>(d.influence[p][sl]);
        if (role >= 0 && role < kCharacterCount) {
          ++info.public_revealed[static_cast<std::size_t>(role)];
        }
      }
    }
  }
  for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
    if (!d.revealed[observer][sl]) {
      const int role = static_cast<int>(d.influence[observer][sl]);
      if (role >= 0 && role < kCharacterCount) {
        ++info.observer_unrevealed[static_cast<std::size_t>(role)];
      }
    }
  }
  if ((d.stage == CoupStage::kExchangeReturn1 ||
       d.stage == CoupStage::kExchangeReturn2) &&
      d.active_player == observer) {
    for (int i = 0; i < kExchangeDrawSlots; ++i) {
      const int role = static_cast<int>(d.exchange_drawn[i]);
      if (role >= 0 && role < kCharacterCount) {
        ++info.observer_exchange_drawn[static_cast<std::size_t>(role)];
      }
    }
  }
  for (int q = 0; q < NPlayers; ++q) {
    if (q == observer) continue;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (!d.revealed[q][sl] && d.deck_known_taint[observer][q][sl] != 0) {
        ++info.tainted_opp_slots;
      }
    }
  }
  for (int r = 0; r < kCharacterCount; ++r) {
    const auto ri = static_cast<std::size_t>(r);
    info.accounted[ri] = info.public_revealed[ri] +
                         info.observer_unrevealed[ri] +
                         info.observer_exchange_drawn[ri];
    info.raw_unseen[ri] = std::max(0, kCardsPerCharacter - info.accounted[ri]);
    info.raw_deck_known[ri] =
        std::max(0, static_cast<int>(d.deck_known[observer][ri]));
    info.guaranteed_in_deck[ri] =
        std::max(0, info.raw_deck_known[ri] - info.tainted_opp_slots);
    info.m_pool[ri] = std::max(
        0, kCardsPerCharacter - info.accounted[ri] - info.guaranteed_in_deck[ri]);
  }
  return info;
}

}  // namespace

// ---------------------------------------------------------------------------
// CoupBeliefTracker V2 memory (spec §2.2)
// ---------------------------------------------------------------------------

namespace {

const char* const kRoleCounterNames[] = {
    "action_claims", "block_claims", "caught_bluffs", "challenges"};
const char* const kScalarCounterNames[] = {
    "desperation_contessa", "passed_block_fa", "passed_block_steal",
    "passed_block_assassinate", "income_taken"};

// Public-event action_type codes (match coup_register.cpp).
constexpr int kEvtTypeIncome = 0;
constexpr int kEvtTypeForeignAid = 1;
constexpr int kEvtTypeAssassinate = 4;
constexpr int kEvtTypeSteal = 5;

// Scalar read accepting the shapes a payload may carry after a Python
// round trip (int / bool / int64).
bool any_to_int(const std::any& v, int* out) {
  if (v.type() == typeid(int)) { *out = std::any_cast<int>(v); return true; }
  if (v.type() == typeid(bool)) { *out = std::any_cast<bool>(v) ? 1 : 0; return true; }
  if (v.type() == typeid(long)) { *out = static_cast<int>(std::any_cast<long>(v)); return true; }
  if (v.type() == typeid(long long)) { *out = static_cast<int>(std::any_cast<long long>(v)); return true; }
  if (v.type() == typeid(std::int8_t)) { *out = std::any_cast<std::int8_t>(v); return true; }
  return false;
}

int payload_int(const AnyMap& m, const char* key, int dflt) {
  auto it = m.find(key);
  if (it == m.end()) return dflt;
  int v = dflt;
  return any_to_int(it->second, &v) ? v : dflt;
}

bool payload_has(const AnyMap& m, const char* key) {
  return m.find(key) != m.end();
}

}  // namespace

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::reset_memory() {
  for (auto& k : role_counters_)
    for (auto& layer : k)
      for (auto& row : layer) row.fill(0);
  for (auto& k : scalar_counters_)
    for (auto& layer : k) layer.fill(0);
  reshuffle_epoch_.fill(0);
  last_reshuffle_kind_.fill(ReshuffleKind::kNone);
  last_revealed_role_.fill(-1);
  exchange_complete_counts_.fill(0);
  history_.fill(CoupHistoryEntry{});
  history_head_ = 0;
  history_count_ = 0;
  pending_claimer_ = -1;
  pending_claim_role_ = -1;
  pending_challenged_ = false;
  pending_is_block_ = false;
  pending_challenger_ = -1;
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
}

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::promote_post_to_pre(int player) {
  if (!valid_player(player)) return;
  for (auto& k : role_counters_) {
    for (int r = 0; r < kCharacterCount; ++r) {
      k[0][player][r] += k[1][player][r];
      k[1][player][r] = 0;
    }
  }
  for (auto& k : scalar_counters_) {
    k[0][player] += k[1][player];
    k[1][player] = 0;
  }
}

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::on_reshuffle(int player, ReshuffleKind kind,
                                               int revealed_role) {
  if (!valid_player(player)) return;
  promote_post_to_pre(player);
  ++reshuffle_epoch_[player];
  last_reshuffle_kind_[player] = kind;
  last_revealed_role_[player] = static_cast<std::int8_t>(
      kind == ReshuffleKind::kRevealTruthful ? revealed_role : -1);
}

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::clear_pending() {
  pending_claimer_ = -1;
  pending_claim_role_ = -1;
  pending_challenged_ = false;
  pending_is_block_ = false;
  pending_challenger_ = -1;
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
}

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::push_history(const CoupHistoryEntry& e) {
  if (history_count_ < kMaxHistoryEvents) {
    history_[static_cast<std::size_t>(
        (history_head_ + history_count_) % kMaxHistoryEvents)] = e;
    ++history_count_;
  } else {
    history_[static_cast<std::size_t>(history_head_)] = e;
    history_head_ = (history_head_ + 1) % kMaxHistoryEvents;
  }
}

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::init(
    IGameState& state, int perspective, const AnyMap& payload) {
  // Two-step bootstrap: `viz::apply_public_snapshot` already wrote the
  // public projection + the perspective's own viz=1 slots. The payload
  // (from pack_init_payload) authoritatively restores (a) the
  // perspective-private slots and (b) the tracker memory, so a session
  // bootstrapped mid-game matches one that streamed every event.
  perspective_player_ = perspective;
  reset_memory();

  auto* s = dynamic_cast<CoupState<NPlayers>*>(&state);
  if (s && valid_player(perspective)) {
    auto& d = s->data;
    if (payload_has(payload, "own_influence")) {
      const auto v = any_int_list(payload.at("own_influence"), "own_influence");
      if (static_cast<int>(v.size()) == kInfluencePerPlayer) {
        for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
          if (v[sl] >= 0 && v[sl] < kCharacterCount) {
            d.influence[perspective][sl] = static_cast<CharId>(v[sl]);
          }
        }
      }
    }
    if (payload_has(payload, "own_exchange_drawn")) {
      const auto v =
          any_int_list(payload.at("own_exchange_drawn"), "own_exchange_drawn");
      if (static_cast<int>(v.size()) == kExchangeDrawSlots) {
        // Rules are the sole viz writer (I1): the walker's snapshot already
        // applied the perspective's viz slice, so only fill the VALUE of a
        // slot that is visible to the perspective there.
        const auto& ev = viz::viz_get(state, "exchange_drawn");
        const int n_viewers = ev.viewer_count();
        for (int i = 0; i < kExchangeDrawSlots; ++i) {
          if (v[i] < 0 || v[i] >= kCharacterCount) continue;
          if (perspective >= n_viewers) continue;
          const std::size_t off =
              viz::flat_offset_data_only(ev.shape, std::vector<int>{i}) +
              static_cast<std::size_t>(perspective);
          if (off < ev.data.size() && ev.data[off] != 0) {
            d.exchange_drawn[i] = static_cast<CharId>(v[i]);
          }
        }
      }
    }
    if (payload_has(payload, "own_deck_known")) {
      const auto v = any_int_list(payload.at("own_deck_known"), "own_deck_known");
      if (static_cast<int>(v.size()) == kCharacterCount) {
        for (int c = 0; c < kCharacterCount; ++c) {
          d.deck_known[perspective][c] = static_cast<std::int8_t>(v[c]);
        }
      }
    }
    if (payload_has(payload, "own_deck_known_taint")) {
      const auto v = any_int_list(payload.at("own_deck_known_taint"),
                                  "own_deck_known_taint");
      if (static_cast<int>(v.size()) == NPlayers * kInfluencePerPlayer) {
        for (int q = 0; q < NPlayers; ++q) {
          for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
            d.deck_known_taint[perspective][q][sl] =
                static_cast<std::int8_t>(v[q * kInfluencePerPlayer + sl]);
          }
        }
      }
    }
  }

  // ---- Tracker memory restore (only when the payload carries it) ----
  auto load_flat = [&](const std::string& key, int expect,
                       std::vector<int>* out) -> bool {
    auto it = payload.find(key);
    if (it == payload.end()) return false;
    *out = any_int_list(it->second, key.c_str());
    return static_cast<int>(out->size()) == expect;
  };
  std::vector<int> flat;
  for (int k = 0; k < kRoleCounterCount; ++k) {
    for (int layer = 0; layer < 2; ++layer) {
      const std::string key =
          std::string(layer == 0 ? "pre_" : "post_") + kRoleCounterNames[k];
      if (!load_flat(key, NPlayers * kCharacterCount, &flat)) continue;
      for (int p = 0; p < NPlayers; ++p)
        for (int r = 0; r < kCharacterCount; ++r)
          role_counters_[k][layer][p][r] = flat[p * kCharacterCount + r];
    }
  }
  for (int k = 0; k < kScalarCounterCount; ++k) {
    for (int layer = 0; layer < 2; ++layer) {
      const std::string key =
          std::string(layer == 0 ? "pre_" : "post_") + kScalarCounterNames[k];
      if (!load_flat(key, NPlayers, &flat)) continue;
      for (int p = 0; p < NPlayers; ++p) scalar_counters_[k][layer][p] = flat[p];
    }
  }
  if (load_flat("reshuffle_epoch", NPlayers, &flat)) {
    for (int p = 0; p < NPlayers; ++p) reshuffle_epoch_[p] = flat[p];
  }
  if (load_flat("last_reshuffle_kind", NPlayers, &flat)) {
    for (int p = 0; p < NPlayers; ++p)
      last_reshuffle_kind_[p] = static_cast<ReshuffleKind>(flat[p]);
  }
  if (load_flat("last_revealed_role", NPlayers, &flat)) {
    for (int p = 0; p < NPlayers; ++p)
      last_revealed_role_[p] = static_cast<std::int8_t>(flat[p]);
  }
  if (load_flat("exchange_complete_counts", NPlayers, &flat)) {
    for (int p = 0; p < NPlayers; ++p) exchange_complete_counts_[p] = flat[p];
  }
  {
    auto it = payload.find("history_flat");
    if (it != payload.end()) {
      flat = any_int_list(it->second, "history_flat");
      const int n = static_cast<int>(flat.size()) / kCoupHistoryEntryInts;
      if (static_cast<int>(flat.size()) == n * kCoupHistoryEntryInts &&
          n <= kMaxHistoryEvents) {
        for (int i = 0; i < n; ++i) {
          const int* f = flat.data() + i * kCoupHistoryEntryInts;
          CoupHistoryEntry e;
          e.kind = static_cast<std::int8_t>(f[0]);
          e.actor = static_cast<std::int8_t>(f[1]);
          e.target = static_cast<std::int8_t>(f[2]);
          e.role = static_cast<std::int8_t>(f[3]);
          e.action_type = static_cast<std::int8_t>(f[4]);
          e.coins = static_cast<std::int8_t>(f[5]);
          e.lives = static_cast<std::int8_t>(f[6]);
          e.flag = static_cast<std::int8_t>(f[7]);
          e.epoch = static_cast<std::int16_t>(f[8]);
          push_history(e);
        }
      }
    }
  }
  pending_claimer_ = payload_int(payload, "pending_claimer", -1);
  pending_claim_role_ = payload_int(payload, "pending_claim_role", -1);
  pending_challenged_ = payload_int(payload, "pending_challenged", 0) != 0;
  pending_is_block_ = payload_int(payload, "pending_is_block", 0) != 0;
  pending_challenger_ = payload_int(payload, "pending_challenger", -1);
}

template <int NPlayers>
AnyMap CoupBeliefTracker<NPlayers>::pack_init_payload(
    const IGameState& gt_state, int perspective) const {
  // Tracker memory (everything serialize() emits) + the perspective's
  // private slots: own influence, own visible exchange draws, own
  // deck_known / deck_known_taint. Callable at any ply (mid-game BGA
  // bootstrap): a fresh session applying this payload holds the same
  // memory as one that streamed the whole game.
  AnyMap out = serialize();
  const auto* s = dynamic_cast<const CoupState<NPlayers>*>(&gt_state);
  if (!s || !valid_player(perspective)) return out;
  const auto& d = s->data;
  std::vector<int> own_inf(kInfluencePerPlayer, -1);
  for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
    own_inf[sl] = static_cast<int>(d.influence[perspective][sl]);
  }
  out["own_influence"] = std::any(std::move(own_inf));
  std::vector<int> own_drawn(kExchangeDrawSlots, -1);
  const auto& dv = viz::viz_get(gt_state, "exchange_drawn");
  const int n_viewers = dv.viewer_count();
  if (perspective < n_viewers) {
    for (int i = 0; i < kExchangeDrawSlots; ++i) {
      const std::size_t off =
          viz::flat_offset_data_only(dv.shape, std::vector<int>{i}) +
          static_cast<std::size_t>(perspective);
      if (off < dv.data.size() && dv.data[off] != 0 &&
          d.exchange_drawn[i] >= 0) {
        own_drawn[i] = static_cast<int>(d.exchange_drawn[i]);
      }
    }
  }
  out["own_exchange_drawn"] = std::any(std::move(own_drawn));
  std::vector<int> dk(kCharacterCount, 0);
  for (int c = 0; c < kCharacterCount; ++c) {
    dk[c] = static_cast<int>(d.deck_known[perspective][c]);
  }
  out["own_deck_known"] = std::any(std::move(dk));
  std::vector<int> taint(NPlayers * kInfluencePerPlayer, 0);
  for (int q = 0; q < NPlayers; ++q) {
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      taint[q * kInfluencePerPlayer + sl] =
          static_cast<int>(d.deck_known_taint[perspective][q][sl]);
    }
  }
  out["own_deck_known_taint"] = std::any(std::move(taint));
  return out;
}

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::observe_public_event(
    int /*actor*/,
    ActionId /*action*/,
    const std::vector<PublicEvent>& events) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;
  // Purely event-driven: every memory update comes from the typed public
  // events emitted by coup_events::extract_events_only.
  for (const auto& evt : events) {
    const std::string& name = evt.first;
    const AnyMap& m = evt.second;
    auto role_ok = [](int r) { return r >= 0 && r < kCharacterCount; };

    if (name == "action_declared") {
      const int a = payload_int(m, "actor", -1);
      if (!valid_player(a)) continue;
      const int type = payload_int(m, "action_type", -1);
      const int role = payload_int(m, "claimed_role", -1);
      if (role_ok(role)) {
        ++role_counters_[kRcActionClaims][1][a][role];
        pending_claimer_ = a;
        pending_claim_role_ = role;
        pending_challenged_ = false;
        pending_is_block_ = false;
        pending_challenger_ = -1;
      }
      if (type == kEvtTypeIncome) ++scalar_counters_[kScIncomeTaken][1][a];
      CoupHistoryEntry e;
      e.kind = static_cast<std::int8_t>(CoupHistoryKind::kActionDeclared);
      e.actor = static_cast<std::int8_t>(a);
      e.target = static_cast<std::int8_t>(payload_int(m, "target", -1));
      e.role = static_cast<std::int8_t>(role_ok(role) ? role : -1);
      e.action_type = static_cast<std::int8_t>(type);
      e.coins = static_cast<std::int8_t>(
          std::min(127, payload_int(m, "actor_coins", 0)));
      e.lives = static_cast<std::int8_t>(payload_int(m, "actor_lives", 0));
      e.epoch = static_cast<std::int16_t>(reshuffle_epoch_[a]);
      push_history(e);
    } else if (name == "challenge_declared") {
      const int ch = payload_int(m, "challenger", -1);
      const int role = payload_int(m, "role", -1);
      if (valid_player(ch) && role_ok(role)) {
        ++role_counters_[kRcChallenges][1][ch][role];
      }
      pending_challenged_ = true;
      pending_challenger_ = ch;
    } else if (name == "claim_resolved_truthful" ||
               name == "block_resolved_truthful") {
      const bool is_block = (name == "block_resolved_truthful");
      const int c = payload_int(m, is_block ? "blocker" : "claimer", -1);
      const int role = payload_int(m, "role", -1);
      if (valid_player(c) && role_ok(role)) {
        CoupHistoryEntry e;
        e.kind = static_cast<std::int8_t>(CoupHistoryKind::kChallengeTruthful);
        e.actor = static_cast<std::int8_t>(c);
        e.target = static_cast<std::int8_t>(pending_challenger_);
        e.role = static_cast<std::int8_t>(role);
        e.flag = is_block ? 1 : 0;
        on_reshuffle(c, ReshuffleKind::kRevealTruthful, role);
        e.epoch = static_cast<std::int16_t>(reshuffle_epoch_[c]);
        push_history(e);
      }
      clear_pending();
    } else if (name == "claim_refuted" || name == "block_refuted") {
      const bool is_block = (name == "block_refuted");
      const int c = payload_int(m, is_block ? "blocker" : "claimer", -1);
      const int role = payload_int(m, "role", -1);
      if (valid_player(c) && role_ok(role)) {
        ++role_counters_[kRcCaughtBluffs][1][c][role];
        CoupHistoryEntry e;
        e.kind =
            static_cast<std::int8_t>(CoupHistoryKind::kChallengeCaughtBluff);
        e.actor = static_cast<std::int8_t>(c);
        e.target = static_cast<std::int8_t>(pending_challenger_);
        e.role = static_cast<std::int8_t>(role);
        e.flag = is_block ? 1 : 0;
        e.epoch = static_cast<std::int16_t>(reshuffle_epoch_[c]);
        push_history(e);
      }
      clear_pending();
    } else if (name == "claim_unchallenged" || name == "block_unchallenged") {
      clear_pending();
    } else if (name == "block_declared") {
      const int b = payload_int(m, "blocker", -1);
      const int role = payload_int(m, "role", -1);
      if (!valid_player(b) || !role_ok(role)) continue;
      const int lives = payload_int(m, "blocker_lives", 0);
      ++role_counters_[kRcBlockClaims][1][b][role];
      if (role == kContessa && lives == 1) {
        ++scalar_counters_[kScDesperationContessa][1][b];
      }
      pending_claimer_ = b;
      pending_claim_role_ = role;
      pending_challenged_ = false;
      pending_is_block_ = true;
      pending_challenger_ = -1;
      CoupHistoryEntry e;
      e.kind = static_cast<std::int8_t>(CoupHistoryKind::kBlockDeclared);
      e.actor = static_cast<std::int8_t>(b);
      e.target = static_cast<std::int8_t>(payload_int(m, "actor", -1));
      e.role = static_cast<std::int8_t>(role);
      e.action_type = static_cast<std::int8_t>(payload_int(m, "action_type", -1));
      e.lives = static_cast<std::int8_t>(lives);
      e.epoch = static_cast<std::int16_t>(reshuffle_epoch_[b]);
      push_history(e);
    } else if (name == "block_passed") {
      const int p = payload_int(m, "passer", -1);
      if (!valid_player(p)) continue;
      const int type = payload_int(m, "action_type", -1);
      const int lives = payload_int(m, "passer_lives", 0);
      const int coins = payload_int(m, "passer_coins", 0);
      if (type == kEvtTypeForeignAid) {
        ++scalar_counters_[kScPassedBlockFa][1][p];
      } else if (type == kEvtTypeSteal && coins > 0) {
        ++scalar_counters_[kScPassedBlockSteal][1][p];
      } else if (type == kEvtTypeAssassinate && lives == 2) {
        ++scalar_counters_[kScPassedBlockAssassinate][1][p];
      }
      CoupHistoryEntry e;
      e.kind = static_cast<std::int8_t>(CoupHistoryKind::kBlockPassed);
      e.actor = static_cast<std::int8_t>(p);
      e.target = static_cast<std::int8_t>(payload_int(m, "actor", -1));
      e.action_type = static_cast<std::int8_t>(type);
      e.coins = static_cast<std::int8_t>(std::min(127, coins));
      e.lives = static_cast<std::int8_t>(lives);
      e.epoch = static_cast<std::int16_t>(reshuffle_epoch_[p]);
      push_history(e);
    } else if (name == "exchange_complete") {
      const int p = payload_int(m, "player", -1);
      if (!valid_player(p)) continue;
      on_reshuffle(p, ReshuffleKind::kExchange, -1);
      exchange_complete_counts_[p] += 1;
      CoupHistoryEntry e;
      e.kind = static_cast<std::int8_t>(CoupHistoryKind::kExchangeCompleted);
      e.actor = static_cast<std::int8_t>(p);
      e.epoch = static_cast<std::int16_t>(reshuffle_epoch_[p]);
      push_history(e);
    } else if (name == "card_revealed") {
      const int p = payload_int(m, "player", -1);
      if (!valid_player(p)) continue;
      CoupHistoryEntry e;
      e.kind = static_cast<std::int8_t>(CoupHistoryKind::kInfluenceLost);
      e.actor = static_cast<std::int8_t>(p);
      e.role = static_cast<std::int8_t>(payload_int(m, "role", -1));
      e.flag = static_cast<std::int8_t>(payload_int(m, "slot", 0));
      e.epoch = static_cast<std::int16_t>(reshuffle_epoch_[p]);
      push_history(e);
    }
  }
}

// randomize_unseen: viz-driven determinization. Reads which slots the
// observer can legitimately see from `state.viz_` (rules are sole viz
// writer), consumes those slots from the pool of remaining role counts,
// and weighted-samples the rest into viz=0 slots.
//
// Slot inventory:
//   - influence[p][s] (owner_only_first_axis): observer sees iff
//       viz["influence"][p, s, observer] == 1. Base owner_only_first_axis
//       gives viz[p, *, p] = 1 for the owner. Rules call reveal_slot on
//       lose-influence and on successful challenge → viz[p, s, *] = 1.
//   - exchange_drawn[i] (all_hidden base): observer sees iff
//       viz["exchange_drawn"][i, observer] == 1. Rules call
//       reveal_slot_to(active_player) during exchange.
//   - deck_count[c] (all_hidden): never visible. The pool's residual
//       distribution is written here; deck_size scalar is public and
//       preserved.
template <int NPlayers>
void CoupBeliefTracker<NPlayers>::randomize_unseen(
    IGameState& state, int observer, std::mt19937_64& rng) const {
  auto* s = dynamic_cast<CoupState<NPlayers>*>(&state);
  if (!s) return;
  auto& d = s->data;
  if (observer < 0 || observer >= NPlayers) return;

  const StateHash64 cur_hash = state.state_hash_for_perspective(observer);
  const auto& influence_viz = viz::viz_get(state, "influence");
  const auto& exchange_viz = viz::viz_get(state, "exchange_drawn");
  const int n_viewers = influence_viz.viewer_count();
  if (observer >= n_viewers) return;

  auto influence_visible = [&](int p, int sl) -> bool {
    const std::size_t base = viz::flat_offset_data_only(
        influence_viz.shape, std::vector<int>{p, sl});
    return influence_viz.data[base + static_cast<std::size_t>(observer)] != 0;
  };
  auto exchange_visible = [&](int i) -> bool {
    const std::size_t base = viz::flat_offset_data_only(
        exchange_viz.shape, std::vector<int>{i});
    return exchange_viz.data[base + static_cast<std::size_t>(observer)] != 0;
  };

  // ------------------------------------------------------------------
  // Step 1: compute `remaining[role]` — copies of each role still
  // unaccounted for from the observer's perspective. Visible influence
  // and visible exchange_drawn slots consume from the pool; everything
  // else (including the entire deck and any opp's hidden slots) must
  // come out of the residual.
  // ------------------------------------------------------------------
  std::array<int, kCharacterCount> remaining{};
  for (int c = 0; c < kCharacterCount; ++c) {
    remaining[static_cast<size_t>(c)] = kCardsPerCharacter;
  }
  auto consume = [&](CharId card) {
    if (card >= 0 && card < kCharacterCount &&
        remaining[static_cast<size_t>(card)] > 0) {
      remaining[static_cast<size_t>(card)]--;
    }
  };

  for (int p = 0; p < NPlayers; ++p) {
    for (int sl = 0; sl < 2; ++sl) {
      if (influence_visible(p, sl)) consume(d.influence[p][sl]);
    }
  }
  // Exchange in-flight count comes from the public fields `stage` +
  // `exchange_held_count` rather than from `d.exchange_drawn[i]` itself.
  // Per DEC-003, viz=0 slots hold semantically-undefined bytes (stale
  // values left over from prior ply's apply_public_snapshot). Reading
  // `d.exchange_drawn[i] >= 0` on a viz=0 slot to decide if it's
  // "occupied" violates the contract: e.g. after kExchangeReturn1
  // sets the truth slot to -1 and resets viz, the session's stored
  // value (e.g. 0 = Duke from the prior ply) makes the slot look
  // occupied to the next sim's randomize_unseen — pool inconsistent.
  const bool exchange_active =
      (d.stage == CoupStage::kExchangeReturn1 ||
       d.stage == CoupStage::kExchangeReturn2);
  int drawn_in_flight = 0;
  if (exchange_active && d.active_player >= 0 && d.active_player < NPlayers) {
    drawn_in_flight =
        static_cast<int>(d.exchange_held_count) -
        influence_count(d, d.active_player);
    if (drawn_in_flight < 0) drawn_in_flight = 0;
    if (drawn_in_flight > kExchangeDrawSlots) {
      drawn_in_flight = kExchangeDrawSlots;
    }
  }
  int visible_drawn_count = 0;
  for (int i = 0; i < kExchangeDrawSlots; ++i) {
    if (exchange_active && exchange_visible(i) && d.exchange_drawn[i] >= 0) {
      consume(d.exchange_drawn[i]);
      ++visible_drawn_count;
    }
  }

  // ------------------------------------------------------------------
  // Step 2: enumerate hidden slots, grouped by owner.
  //   - For each opponent: the (≤ 2) viz=0 influence slots they hold +
  //     any in-flight exchange-drawn slot owned by an active opponent.
  //   - For the active player: their own in-flight exchange-drawn
  //     slots when they're the observer's opponent (covered above) or
  //     simply ignored when they're the observer themselves (observer-
  //     owned exchange slots are viz=1 to observer, won't be hidden).
  //   - Deck residual (deck_size copies, content unordered).
  // ------------------------------------------------------------------
  constexpr int kXBase = 100;
  struct OwnerSlots {
    int owner;
    std::vector<int> slot_idx;  // 0/1 for influence, kXBase+i for exchange
  };
  std::array<OwnerSlots, NPlayers> per_owner{};
  for (int p = 0; p < NPlayers; ++p) per_owner[p].owner = p;
  for (int p = 0; p < NPlayers; ++p) {
    for (int sl = 0; sl < 2; ++sl) {
      if (!influence_visible(p, sl)) {
        per_owner[p].slot_idx.push_back(sl);
      }
    }
  }
  // A drawn slot the observer cannot see holds an undefined value on a
  // session state (e.g. the observer's own slot emptied by Return1 still
  // carries the returned character). Reset it to the rules' "empty"
  // marker; slots that do hold a hidden in-flight card are refilled below.
  for (int i = 0; i < kExchangeDrawSlots; ++i) {
    if (!exchange_visible(i)) d.exchange_drawn[i] = -1;
  }
  if (exchange_active && drawn_in_flight > visible_drawn_count) {
    int hidden_to_assign = drawn_in_flight - visible_drawn_count;
    const int active = d.active_player;
    if (active >= 0 && active < NPlayers) {
      // Rules treat a slot as occupied iff the exchanging player sees it
      // (exchange_slot_live), so the hidden cards must go to exactly those
      // slots. That column of `exchange_drawn` is not synced to other
      // seats (VizSync::kReceiverOnly), which is fine: another seat's
      // exchange is never in flight at a search root — only on a truth
      // clone, where the column is exact.
      for (int i = 0; i < kExchangeDrawSlots && hidden_to_assign > 0; ++i) {
        const std::size_t base = viz::flat_offset_data_only(
            exchange_viz.shape, std::vector<int>{i});
        const bool live_for_active =
            exchange_viz.data[base + static_cast<std::size_t>(active)] != 0;
        if (!exchange_visible(i) && live_for_active) {
          per_owner[active].slot_idx.push_back(kXBase + i);
          --hidden_to_assign;
        }
      }
    }
    if (hidden_to_assign != 0) {
      throw std::logic_error(
          "CoupBeliefTracker::randomize_unseen: another seat's exchange is "
          "in flight but its drawn slots are not marked visible to it "
          "(observer=" + std::to_string(observer) + ")");
    }
  }

  // Total hidden slots (excluding deck) — used for the pool sanity check.
  int hidden_owner_slots = 0;
  for (int p = 0; p < NPlayers; ++p) {
    hidden_owner_slots += static_cast<int>(per_owner[p].slot_idx.size());
  }
  const int deck_size = static_cast<int>(d.deck_size);
  const int total_hidden_slots = hidden_owner_slots + deck_size;

  const int total_remaining =
      std::accumulate(remaining.begin(), remaining.end(), 0);
  if (total_remaining != total_hidden_slots) {
    throw std::logic_error(
        "CoupBeliefTracker::randomize_unseen: pool inconsistency "
        "(remaining=" + std::to_string(total_remaining) +
        ", hidden_slots=" + std::to_string(total_hidden_slots) +
        ", observer=" + std::to_string(observer) + ")");
  }

  // Observer's own hidden slots cannot exist — observer's influence is
  // viz=1 to themselves by construction.
  if (!per_owner[observer].slot_idx.empty()) {
    throw std::logic_error(
        "CoupBeliefTracker::randomize_unseen: hidden slot owned by "
        "observer (viz mis-tagged) — observer=" +
        std::to_string(observer));
  }

  // ------------------------------------------------------------------
  // Step 3: fill viz=0 slots from `remaining`.
  //
  // - Belief-net path (pi_valid_ && pi_observer_==observer): per-opp
  //   multiset categorical, branch selected by alive count
  //   (alive=2 → 15-way two-card, alive=1 → 5-way single), with
  //   feasibility mask `need[m][R] ≤ remaining[R]`. Belief is per-opp,
  //   not per-slot, so opps are processed independently.
  //
  // - Fallback (no belief net): just shuffle `remaining` over every
  //   hidden slot uniformly without replacement. No per-opp aggregation,
  //   no priors, no signals_ — every viz=0 slot draws from the same
  //   residual pool with weight = remaining[R].
  // ------------------------------------------------------------------
  const bool use_belief_net =
      samples_ && !samples_->empty() &&
      samples_observer_ == observer &&
      samples_state_ == cur_hash;
  auto opp_index = [observer](int p) {
    return (p - observer - 1 + NPlayers) % NPlayers;
  };

  auto write_owner_slots = [&](int owner,
                               const std::array<int, kCharacterCount>& fills) {
    int next_role = 0;
    int remaining_copies = fills[next_role];
    for (int slot_idx : per_owner[owner].slot_idx) {
      while (remaining_copies == 0 && next_role + 1 < kCharacterCount) {
        ++next_role;
        remaining_copies = fills[next_role];
      }
      const CharId picked = static_cast<CharId>(next_role);
      --remaining_copies;
      if (slot_idx >= kXBase) {
        d.exchange_drawn[slot_idx - kXBase] = picked;
      } else {
        d.influence[owner][slot_idx] = picked;
      }
    }
  };

  // ------------------------------------------------------------------
  // Observer's certain knowledge of the court deck (CoupData::deck_known):
  // `known[c]` copies of c lie in the deck or in one of the `tainted`
  // slots. Every produced world must honor it — otherwise an opponent
  // gets dealt a card the observer itself put back into the deck. The
  // other seats' knowledge rows are hidden from the observer: clear them.
  // ------------------------------------------------------------------
  std::array<int, kCharacterCount> known{};
  int known_total = 0;
  for (int c = 0; c < kCharacterCount; ++c) {
    known[c] = std::max(0, static_cast<int>(d.deck_known[observer][c]));
    known_total += known[c];
  }
  std::vector<std::pair<int, int>> tainted;
  for (int q = 0; q < NPlayers; ++q) {
    if (q == observer) continue;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (d.deck_known_taint[observer][q][sl] > 0) tainted.emplace_back(q, sl);
    }
    d.deck_known[q].fill(0);
    for (auto& row : d.deck_known_taint[q]) row.fill(0);
  }

  // One complete draw of all hidden owner slots plus the deck residual
  // from the same pool. With `pin_known_in_deck` the known cards are
  // placed in the deck first (exact when no slot is tainted: they are
  // specific cards that never left the deck). (Body keeps the pre-existing
  // indentation of steps 3 and 4.)
  const std::array<int, kCharacterCount> pool = remaining;
  std::array<int, kCharacterCount> deck_fill{};
  auto sample_world = [&](bool pin_known_in_deck) {
  remaining = pool;
  deck_fill.fill(0);
  int deck_remaining = deck_size;
  if (pin_known_in_deck) {
    for (int c = 0; c < kCharacterCount; ++c) {
      if (known[c] > remaining[c]) {
        throw std::logic_error(
            "CoupBeliefTracker::randomize_unseen: deck_known exceeds the "
            "unseen pool (observer=" + std::to_string(observer) + ")");
      }
      remaining[c] -= known[c];
      deck_fill[c] = known[c];
    }
    if (known_total > deck_size) {
      throw std::logic_error(
          "CoupBeliefTracker::randomize_unseen: deck_known exceeds deck_size");
    }
    deck_remaining -= known_total;
  }

  if (use_belief_net) {
    std::uniform_int_distribution<std::size_t> sdist(0, samples_->size() - 1);
    const auto& joint = (*samples_)[sdist(rng)];

    for (int p = 0; p < NPlayers; ++p) {
      if (p == observer) continue;
      const int n_unknown = static_cast<int>(per_owner[p].slot_idx.size());
      if (n_unknown == 0) continue;

      const int oi = opp_index(p);
      std::array<int, kCharacterCount> fills{};
      int filled = 0;
      if (oi >= 0 && oi < static_cast<int>(joint.size())) {
        for (int cid : joint[static_cast<size_t>(oi)]) {
          if (filled >= n_unknown) break;
          const int r = cid / kCardsPerCharacter;
          if (r >= 0 && r < kCharacterCount &&
              remaining[static_cast<size_t>(r)] -
                  fills[static_cast<size_t>(r)] > 0) {
            ++fills[static_cast<size_t>(r)];
            ++filled;
          }
        }
      }
      for (int s_idx = filled; s_idx < n_unknown; ++s_idx) {
        int total = 0;
        for (int r = 0; r < kCharacterCount; ++r) {
          total += remaining[r] - fills[r];
        }
        if (total <= 0) {
          throw std::logic_error(
              "CoupBeliefTracker::randomize_unseen: pool exhausted "
              "during belief-net sample (owner=" + std::to_string(p) + ")");
        }
        std::uniform_int_distribution<int> dist(0, total - 1);
        int u = dist(rng);
        int picked = 0;
        for (int r = 0; r < kCharacterCount; ++r) {
          const int avail = remaining[r] - fills[r];
          if (u < avail) { picked = r; break; }
          u -= avail;
        }
        fills[picked] += 1;
      }

      for (int r = 0; r < kCharacterCount; ++r) remaining[r] -= fills[r];
      write_owner_slots(p, fills);
    }
  } else {
    // No belief net → shuffle remaining over every hidden owner slot
    // uniformly without replacement. Per-opp aggregation is irrelevant
    // here; we just need per-slot draws.
    for (int p = 0; p < NPlayers; ++p) {
      if (p == observer) continue;
      std::array<int, kCharacterCount> fills{};
      for (int s = 0, n = static_cast<int>(per_owner[p].slot_idx.size());
           s < n; ++s) {
        int total = 0;
        for (int r = 0; r < kCharacterCount; ++r) total += remaining[r] - fills[r];
        if (total <= 0) {
          throw std::logic_error(
              "CoupBeliefTracker::randomize_unseen: pool exhausted "
              "during fallback shuffle (owner=" + std::to_string(p) + ")");
        }
        std::uniform_int_distribution<int> dist(0, total - 1);
        int u = dist(rng);
        int picked = 0;
        for (int r = 0; r < kCharacterCount; ++r) {
          const int avail = remaining[r] - fills[r];
          if (u < avail) { picked = r; break; }
          u -= avail;
        }
        fills[picked] += 1;
      }
      for (int r = 0; r < kCharacterCount; ++r) remaining[r] -= fills[r];
      write_owner_slots(p, fills);
    }
  }

  // ------------------------------------------------------------------
  // Step 4: deck residual — uniform-without-replacement from `remaining`.
  // We don't need per-position identity; deck is a multiset slot. Just
  // dump the residual into deck_count.
  // ------------------------------------------------------------------
  while (deck_remaining > 0) {
    int total = 0;
    for (int r = 0; r < kCharacterCount; ++r) total += remaining[r];
    if (total <= 0) {
      throw std::logic_error(
          "CoupBeliefTracker::randomize_unseen: deck residual underflow");
    }
    std::uniform_int_distribution<int> dist(0, total - 1);
    int u = dist(rng);
    int picked = 0;
    for (int r = 0; r < kCharacterCount; ++r) {
      if (u < remaining[r]) { picked = r; break; }
      u -= remaining[r];
    }
    --remaining[picked];
    ++deck_fill[picked];
    --deck_remaining;
  }
  };  // sample_world

  auto honors_known = [&]() {
    std::array<int, kCharacterCount> have = deck_fill;
    for (const auto& [q, sl] : tainted) {
      const int c = d.influence[q][sl];
      if (c >= 0 && c < kCharacterCount) ++have[c];
    }
    // Cards another seat has drawn for an exchange still in flight came
    // straight from the deck (never a search root; truth clones only).
    if (exchange_active && d.active_player != observer) {
      for (int slot_idx : per_owner[d.active_player].slot_idx) {
        if (slot_idx < kXBase) continue;
        const int c = d.exchange_drawn[slot_idx - kXBase];
        if (c >= 0 && c < kCharacterCount) ++have[c];
      }
    }
    for (int c = 0; c < kCharacterCount; ++c) {
      if (known[c] > have[c]) return false;
    }
    return true;
  };

  if (known_total == 0) {
    sample_world(false);
  } else if (tainted.empty()) {
    sample_world(true);
  } else {
    // A known card may have moved into a tainted slot: sample freely and
    // keep the first world that honors the claim. If none turns up, pin
    // the known cards in the deck — always a consistent world.
    constexpr int kMaxRejections = 64;
    bool ok = false;
    for (int attempt = 0; attempt < kMaxRejections && !ok; ++attempt) {
      sample_world(false);
      ok = honors_known();
    }
    if (!ok) {
      if (known_total <= deck_size) {
        sample_world(true);
      } else {
        // known_total > deck_size can happen when !tainted.empty() under the
        // deck_known ⊆ court_deck ⊎ tainted_slots invariant. Pin deck_size
        // known cards in the deck and spill the remainder into tainted slots.
        remaining = pool;
        deck_fill.fill(0);
        for (int c = 0; c < kCharacterCount; ++c) {
          if (known[c] > remaining[c]) {
            throw std::logic_error(
                "CoupBeliefTracker::randomize_unseen: deck_known exceeds the "
                "unseen pool (observer=" + std::to_string(observer) + ")");
          }
        }
        std::vector<int> known_cards;
        known_cards.reserve(static_cast<std::size_t>(known_total));
        for (int c = 0; c < kCharacterCount; ++c) {
          for (int k = 0; k < known[c]; ++k) known_cards.push_back(c);
        }
        std::shuffle(known_cards.begin(), known_cards.end(), rng);

        std::vector<std::pair<int, int>> avail_tainted;
        for (const auto& [q, sl] : tainted) {
          if (q != observer && !influence_visible(q, sl)) {
            avail_tainted.emplace_back(q, sl);
          }
        }
        std::shuffle(avail_tainted.begin(), avail_tainted.end(), rng);

        std::array<std::array<bool, kInfluencePerPlayer>, NPlayers> slot_pinned{};
        std::array<bool, kExchangeDrawSlots> ex_pinned{};
        std::size_t k_idx = 0;
        for (int i = 0; i < deck_size && k_idx < known_cards.size();
             ++i, ++k_idx) {
          const int c = known_cards[k_idx];
          --remaining[c];
          ++deck_fill[c];
        }
        for (const auto& [q, sl] : avail_tainted) {
          if (k_idx >= known_cards.size()) break;
          const int c = known_cards[k_idx++];
          --remaining[c];
          d.influence[q][sl] = static_cast<CharId>(c);
          slot_pinned[q][sl] = true;
        }
        if (k_idx < known_cards.size() && exchange_active &&
            d.active_player != observer && d.active_player >= 0 &&
            d.active_player < NPlayers) {
          for (int slot_idx : per_owner[d.active_player].slot_idx) {
            if (slot_idx >= kXBase && k_idx < known_cards.size()) {
              const int xi = slot_idx - kXBase;
              const int c = known_cards[k_idx++];
              --remaining[c];
              d.exchange_drawn[xi] = static_cast<CharId>(c);
              ex_pinned[xi] = true;
            }
          }
        }
        for (int p = 0; p < NPlayers; ++p) {
          if (p == observer) continue;
          for (int slot_idx : per_owner[p].slot_idx) {
            if (slot_idx >= kXBase) {
              if (ex_pinned[slot_idx - kXBase]) continue;
            } else {
              if (slot_pinned[p][slot_idx]) continue;
            }
            int total = 0;
            for (int r = 0; r < kCharacterCount; ++r) total += remaining[r];
            if (total <= 0) {
              throw std::logic_error(
                  "CoupBeliefTracker::randomize_unseen: pool exhausted in "
                  "tainted overflow fallback (owner=" +
                  std::to_string(p) + ")");
            }
            std::uniform_int_distribution<int> dist(0, total - 1);
            int u = dist(rng);
            int picked = 0;
            for (int r = 0; r < kCharacterCount; ++r) {
              if (u < remaining[r]) {
                picked = r;
                break;
              }
              u -= remaining[r];
            }
            --remaining[picked];
            if (slot_idx >= kXBase) {
              d.exchange_drawn[slot_idx - kXBase] = static_cast<CharId>(picked);
            } else {
              d.influence[p][slot_idx] = static_cast<CharId>(picked);
            }
          }
        }
      }
    }
  }

  for (int c = 0; c < kCharacterCount; ++c) {
    d.deck_count[static_cast<size_t>(c)] =
        static_cast<std::int8_t>(deck_fill[static_cast<size_t>(c)]);
  }
}

template <int NPlayers>
void CoupBeliefTracker<NPlayers>::prepare_for_root(
    const IGameState& root_state,
    int root_player,
    const IBeliefFeatureExtractor* extractor,
    const IBeliefEvaluator* evaluator) {
  samples_.reset();
  samples_observer_ = -1;
  samples_state_ = 0;

  if (!extractor || !evaluator) return;
  if (root_player < 0 || root_player >= NPlayers) return;
  if (NPlayers <= 1) return;

  const auto* s = dynamic_cast<const CoupState<NPlayers>*>(&root_state);
  if (!s) return;

  std::vector<float> features;
  if (!extractor->extract_from_state(root_state, root_player, this,
                                     &features)) {
    return;
  }

  const auto pool_info = compute_opponent_eligible_pool(s->data, root_player);
  belief_sequence::Problem problem;
  problem.pool.assign(kTotalCards, 0);
  int total_pool = 0;
  for (int r = 0; r < kCharacterCount; ++r) {
    const int m = std::clamp(pool_info.m_pool[static_cast<size_t>(r)],
                             0, kCardsPerCharacter);
    for (int c = 0; c < m; ++c) {
      problem.pool[static_cast<size_t>(r * kCardsPerCharacter + c)] = 1;
    }
    total_pool += m;
  }
  problem.sizes.assign(NPlayers - 1, 0);
  int total_sizes = 0;
  for (int i = 0; i < NPlayers - 1; ++i) {
    const int opp = (root_player + 1 + i) % NPlayers;
    const int sz = influence_count(s->data, opp);
    problem.sizes[static_cast<size_t>(i)] = sz;
    total_sizes += sz;
  }
  if (total_sizes <= 0 || total_pool < total_sizes) return;

  const StateHash64 cur_hash =
      root_state.state_hash_for_perspective(root_player);
  std::mt19937_64 rng(
      cur_hash ^ (static_cast<std::uint64_t>(root_player + 1) *
                  0x9e3779b97f4a7c15ULL));
  auto sampled = belief_sequence::sample(
      extractor->sequence_layout(), problem, features, *evaluator,
      kBeliefSampleBatch, rng);
  if (sampled.empty()) return;

  samples_ =
      std::make_shared<const std::vector<std::vector<std::vector<int>>>>(
          std::move(sampled));
  samples_observer_ = root_player;
  samples_state_ = cur_hash;
}

template <int NPlayers>
AnyMap CoupBeliefTracker<NPlayers>::serialize() const {
  // Canonical, perspective-agnostic dump. Also the tracker-memory half of
  // pack_init_payload (init restores from the V2 keys).
  AnyMap out;
  auto flat_roles = [&](auto&& get) {
    std::vector<int> flat;
    flat.reserve(static_cast<size_t>(NPlayers * kCharacterCount));
    for (int p = 0; p < NPlayers; ++p)
      for (int c = 0; c < kCharacterCount; ++c) flat.push_back(get(p, c));
    return flat;
  };
  auto per_player = [&](auto&& get) {
    std::vector<int> v;
    v.reserve(NPlayers);
    for (int p = 0; p < NPlayers; ++p) v.push_back(get(p));
    return v;
  };
  // Back-compat (V1) keys.
  out["pre_claim_counts"] =
      flat_roles([&](int p, int c) { return pre_claim_count(p, c); });
  out["post_claim_counts"] =
      flat_roles([&](int p, int c) { return post_claim_count(p, c); });
  out["pre_challenge_initiated"] =
      flat_roles([&](int p, int c) { return pre_challenges(p, c); });
  out["post_challenge_initiated"] =
      flat_roles([&](int p, int c) { return post_challenges(p, c); });
  out["last_reshuffle_kind"] = per_player(
      [&](int p) { return static_cast<int>(last_reshuffle_kind_[p]); });
  out["last_revealed_role"] = per_player(
      [&](int p) { return static_cast<int>(last_revealed_role_[p]); });
  out["exchange_complete_counts"] =
      per_player([&](int p) { return exchange_complete_counts_[p]; });
  out["pending_claimer"] = pending_claimer_;
  out["pending_claim_role"] = pending_claim_role_;
  out["pending_challenged"] = pending_challenged_;
  // V2 keys.
  for (int k = 0; k < kRoleCounterCount; ++k) {
    for (int layer = 0; layer < 2; ++layer) {
      out[std::string(layer == 0 ? "pre_" : "post_") + kRoleCounterNames[k]] =
          flat_roles([&](int p, int c) { return role_counters_[k][layer][p][c]; });
    }
  }
  for (int k = 0; k < kScalarCounterCount; ++k) {
    for (int layer = 0; layer < 2; ++layer) {
      out[std::string(layer == 0 ? "pre_" : "post_") + kScalarCounterNames[k]] =
          per_player([&](int p) { return scalar_counters_[k][layer][p]; });
    }
  }
  out["reshuffle_epoch"] = per_player([&](int p) { return reshuffle_epoch_[p]; });
  out["pending_is_block"] = pending_is_block_;
  out["pending_challenger"] = pending_challenger_;
  std::vector<int> hist;
  hist.reserve(static_cast<size_t>(history_count_ * kCoupHistoryEntryInts));
  for (int i = 0; i < history_count_; ++i) {
    const auto& e = history_entry(i);
    hist.push_back(e.kind);
    hist.push_back(e.actor);
    hist.push_back(e.target);
    hist.push_back(e.role);
    hist.push_back(e.action_type);
    hist.push_back(e.coins);
    hist.push_back(e.lives);
    hist.push_back(e.flag);
    hist.push_back(e.epoch);
  }
  out["history_flat"] = std::move(hist);
  return out;
}

// CoupBeliefFeatureExtractor — V2 Autoregressive Belief Features (spec §2.4).
//
// Reads the perspective-masked state + CoupBeliefTracker and emits an
// 8-multiple-aligned flat feature vector of size 216 + 88 * (NPlayers - 1)
// (304 / 392 / 480). All inputs are public derivations or observer-visible
// fields; viz=0 slots arrive as kPlaceholderInt8 (never compared).
template <int NPlayers>
void CoupBeliefFeatureExtractor<NPlayers>::extract(
    const IGameState& masked_state,
    int perspective_player,
    const IBeliefTracker* tracker,
    std::vector<float>* out) const {
  const auto* s = dynamic_cast<const CoupState<NPlayers>*>(&masked_state);
  if (!s || !out || perspective_player < 0 ||
      perspective_player >= NPlayers) {
    return;
  }
  const auto& d = s->data;
  const auto* bt =
      dynamic_cast<const CoupBeliefTracker<NPlayers>*>(tracker);
  out->clear();
  out->reserve(static_cast<size_t>(kFeatureDim));

  const auto pool_info =
      compute_opponent_eligible_pool(d, perspective_player);
  int alive_opps = 0;
  int total_opp_hidden_cards = 0;
  int max_opp_lives = 0;
  for (int p = 0; p < NPlayers; ++p) {
    if (p == perspective_player) continue;
    if (d.alive[p]) ++alive_opps;
    const int lv = influence_count(d, p);
    total_opp_hidden_cards += lv;
    if (lv > max_opp_lives) max_opp_lives = lv;
  }
  const int my_lives = influence_count(d, perspective_player);
  const int alive_players = alive_opps + (d.alive[perspective_player] ? 1 : 0);

  // --- Global block (56) ---
  for (int r = 0; r < kCharacterCount; ++r) {
    out->push_back(static_cast<float>(pool_info.raw_unseen[r]) / 3.0f);
  }
  for (int r = 0; r < kCharacterCount; ++r) {
    out->push_back(static_cast<float>(pool_info.guaranteed_in_deck[r]) / 3.0f);
  }
  for (int r = 0; r < kCharacterCount; ++r) {
    out->push_back(static_cast<float>(pool_info.raw_deck_known[r]) / 3.0f);
  }
  for (int r = 0; r < kCharacterCount; ++r) {
    const int max_possible =
        std::min(pool_info.m_pool[r], total_opp_hidden_cards);
    out->push_back(static_cast<float>(max_possible) / 3.0f);
  }
  for (int r = 0; r < kCharacterCount; ++r) {
    const bool zero =
        (pool_info.m_pool[r] == 0 || total_opp_hidden_cards == 0);
    out->push_back(zero ? 1.0f : 0.0f);
  }
  out->push_back(static_cast<float>(std::max(0, static_cast<int>(d.deck_size))) /
                 11.0f);
  out->push_back(std::min(
      1.5f, static_cast<float>(std::max(0, static_cast<int>(d.ply))) / 250.0f));
  const float denom_opps = static_cast<float>(std::max(1, NPlayers - 1));
  out->push_back(static_cast<float>(alive_opps) / denom_opps);
  out->push_back(static_cast<float>(total_opp_hidden_cards) /
                 (2.0f * denom_opps));
  out->push_back(static_cast<float>(pool_info.tainted_opp_slots) /
                 (2.0f * denom_opps));
  out->push_back(alive_opps == 1 ? 1.0f : 0.0f);
  out->push_back(
      (alive_players == 3 && my_lives == 1 && max_opp_lives == 1) ? 1.0f : 0.0f);

  const int stage_int = static_cast<int>(d.stage);
  for (int st = 0; st < kStageCount; ++st) {
    out->push_back(stage_int == st ? 1.0f : 0.0f);
  }
  const int decl_type = belief_action_to_type(d.declared_action);
  for (int at = 0; at < 7; ++at) {
    out->push_back(decl_type == at ? 1.0f : 0.0f);
  }
  int pending_role = (bt && bt->pending_claim_role() >= 0)
                         ? bt->pending_claim_role()
                         : -1;
  bool pending_is_block =
      (bt && bt->pending_claim_role() >= 0) ? bt->pending_is_block() : false;
  if (pending_role < 0) {
    if (d.block_character >= 0) {
      pending_role = static_cast<int>(d.block_character);
      pending_is_block = true;
    } else if (d.claimed_character >= 0) {
      pending_role = static_cast<int>(d.claimed_character);
      pending_is_block = false;
    }
  }
  for (int r = 0; r < kCharacterCount; ++r) {
    out->push_back(pending_role == r ? 1.0f : 0.0f);
  }
  out->push_back(pending_is_block ? 1.0f : 0.0f);

  // --- Per-opponent block (88 * (NPlayers - 1)) ---
  int pool_total = 0;
  for (int r = 0; r < kCharacterCount; ++r) {
    pool_total += pool_info.m_pool[r];
  }
  auto clamp_norm = [](int x, float scale) -> float {
    if (x <= 0) return 0.0f;
    return std::min(1.0f, static_cast<float>(x) / scale);
  };

  for (int i = 0; i < NPlayers - 1; ++i) {
    const int opp = (perspective_player + 1 + i) % NPlayers;
    const int opp_lives = influence_count(d, opp);
    const int opp_coins = static_cast<int>(d.coins[opp]);

    // Identity & state (16)
    out->push_back(d.alive[opp] ? 1.0f : 0.0f);
    for (int lv = 0; lv < 3; ++lv) {
      out->push_back(opp_lives == lv ? 1.0f : 0.0f);
    }
    out->push_back(clamp_norm(opp_coins, 12.0f));
    out->push_back(opp_coins >= 2 ? 1.0f : 0.0f);
    out->push_back(opp_coins >= 3 ? 1.0f : 0.0f);
    out->push_back(opp_coins >= 7 ? 1.0f : 0.0f);
    out->push_back(opp_coins >= 10 ? 1.0f : 0.0f);
    int opp_tainted = 0;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (!d.revealed[opp][sl] &&
          d.deck_known_taint[perspective_player][opp][sl] > 0) {
        ++opp_tainted;
      }
    }
    out->push_back(static_cast<float>(opp_tainted) / 2.0f);
    out->push_back(
        clamp_norm(bt ? bt->exchange_complete_count(opp) : 0, 4.0f));
    std::array<int, kCharacterCount> dead_roles{};
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (d.revealed[opp][sl]) {
        const int r = static_cast<int>(d.influence[opp][sl]);
        if (r >= 0 && r < kCharacterCount) ++dead_roles[r];
      }
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(static_cast<float>(dead_roles[r]) / 2.0f);
    }

    // Analytical hypergeometric priors p_holds_ge1[5] + p_holds_2[5] (10)
    std::array<float, kCharacterCount> p_ge1{};
    std::array<float, kCharacterCount> p_2{};
    if (opp_lives == 1 && pool_total >= 1) {
      for (int r = 0; r < kCharacterCount; ++r) {
        p_ge1[r] = std::clamp(
            static_cast<float>(pool_info.m_pool[r]) /
                static_cast<float>(pool_total),
            0.0f, 1.0f);
      }
    } else if (opp_lives >= 2 && pool_total >= 2) {
      const float denom =
          static_cast<float>(pool_total * (pool_total - 1));
      for (int r = 0; r < kCharacterCount; ++r) {
        const int m = pool_info.m_pool[r];
        const int rem = pool_total - m;
        if (m >= 2) {
          p_2[r] = static_cast<float>(m * (m - 1)) / denom;
        }
        const float p_none =
            (rem >= 2) ? (static_cast<float>(rem * (rem - 1)) / denom) : 0.0f;
        p_ge1[r] = std::clamp(1.0f - p_none, 0.0f, 1.0f);
      }
    }
    for (int r = 0; r < kCharacterCount; ++r) out->push_back(p_ge1[r]);
    for (int r = 0; r < kCharacterCount; ++r) out->push_back(p_2[r]);

    // Post-reshuffle behavioral counters (21)
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(
          clamp_norm(bt ? bt->post_action_claims(opp, r) : 0, 4.0f));
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(
          clamp_norm(bt ? bt->post_block_claims(opp, r) : 0, 4.0f));
    }
    out->push_back(
        clamp_norm(bt ? bt->post_desperation_contessa(opp) : 0, 2.0f));
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(
          clamp_norm(bt ? bt->post_caught_bluffs(opp, r) : 0, 2.0f));
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(clamp_norm(bt ? bt->post_challenges(opp, r) : 0, 4.0f));
    }

    // Post-reshuffle negative tells (4)
    out->push_back(clamp_norm(bt ? bt->post_passed_block_fa(opp) : 0, 4.0f));
    out->push_back(clamp_norm(bt ? bt->post_passed_block_steal(opp) : 0, 4.0f));
    out->push_back(
        clamp_norm(bt ? bt->post_passed_block_assassinate(opp) : 0, 2.0f));
    out->push_back(clamp_norm(bt ? bt->post_income_taken(opp) : 0, 4.0f));

    // Contradiction summary (2)
    int distinct_post_claims = 0;
    if (bt) {
      for (int r = 0; r < kCharacterCount; ++r) {
        if (bt->post_action_claims(opp, r) + bt->post_block_claims(opp, r) > 0) {
          ++distinct_post_claims;
        }
      }
    }
    out->push_back(static_cast<float>(distinct_post_claims) / 5.0f);
    out->push_back(distinct_post_claims > opp_lives ? 1.0f : 0.0f);

    // Pre-reshuffle & reshuffle state (26)
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(clamp_norm(bt ? bt->pre_claim_count(opp, r) : 0, 4.0f));
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(clamp_norm(bt ? bt->pre_caught_bluffs(opp, r) : 0, 2.0f));
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(clamp_norm(bt ? bt->pre_challenges(opp, r) : 0, 4.0f));
    }
    out->push_back(clamp_norm(bt ? bt->pre_passed_block_fa(opp) : 0, 4.0f));
    out->push_back(clamp_norm(bt ? bt->pre_passed_block_steal(opp) : 0, 4.0f));
    out->push_back(
        clamp_norm(bt ? bt->pre_passed_block_assassinate(opp) : 0, 2.0f));
    const int rkind =
        bt ? static_cast<int>(bt->last_reshuffle_kind(opp)) : 0;
    for (int k = 0; k < 3; ++k) {
      out->push_back(rkind == k ? 1.0f : 0.0f);
    }
    const int rev_role = bt ? bt->last_revealed_role(opp) : -1;
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back(rev_role == r ? 1.0f : 0.0f);
    }

    // Active claim indicator (1)
    out->push_back((bt && bt->pending_claimer() == opp) ? 1.0f : 0.0f);

    // Turn & polling context (8)
    out->push_back(d.active_player == opp ? 1.0f : 0.0f);
    out->push_back(d.action_target == opp ? 1.0f : 0.0f);
    out->push_back(d.blocker == opp ? 1.0f : 0.0f);
    out->push_back(d.challenger == opp ? 1.0f : 0.0f);
    out->push_back(d.current_player == opp ? 1.0f : 0.0f);
    const bool is_polling =
        d.stage == CoupStage::kChallengeAction ||
        d.stage == CoupStage::kChallengeCounter ||
        (d.stage == CoupStage::kCounterAction && decl_type == 1);
    bool already_passed_poll = false;
    bool yet_to_poll = false;
    if (is_polling && d.alive[opp]) {
      const int poll_origin = (d.stage == CoupStage::kChallengeCounter)
                                  ? d.blocker
                                  : d.active_player;
      if (poll_origin >= 0 && poll_origin < NPlayers && opp != poll_origin) {
        int pos = 0;
        for (int k = 1; k < NPlayers; ++k) {
          const int q = (poll_origin + k) % NPlayers;
          if (q == opp) break;
          if (d.alive[q]) ++pos;
        }
        already_passed_poll = (pos < d.challenge_check_index);
        yet_to_poll = (pos > d.challenge_check_index);
      }
    }
    out->push_back(already_passed_poll ? 1.0f : 0.0f);
    out->push_back(yet_to_poll ? 1.0f : 0.0f);
    int opp_steps = 0;
    if (d.alive[opp] && d.active_player >= 0 && d.active_player < NPlayers &&
        opp != d.active_player) {
      opp_steps = 1;
      for (int k = 1; k < NPlayers; ++k) {
        const int q = (d.active_player + k) % NPlayers;
        if (q == opp) break;
        if (d.alive[q]) ++opp_steps;
      }
    }
    out->push_back(static_cast<float>(opp_steps) / 3.0f);
  }

  // --- Reverse-chronological history chain (5 * 32 = 160) ---
  const int hist_n = bt ? bt->history_size() : 0;
  for (int slot = 0; slot < CoupBeliefTracker<NPlayers>::kMaxHistoryEvents;
       ++slot) {
    CoupHistoryEntry e{};
    if (bt && slot < hist_n) {
      e = bt->history_entry(hist_n - 1 - slot);
    }
    for (int k = 0; k < kCoupHistoryKindCount; ++k) {
      out->push_back(static_cast<int>(e.kind) == k ? 1.0f : 0.0f);
    }
    const int actor_rel =
        (e.kind != 0 && e.actor >= 0 && e.actor < NPlayers)
            ? ((e.actor - perspective_player + NPlayers) % NPlayers)
            : -1;
    for (int p = 0; p < 4; ++p) {
      out->push_back(actor_rel == p ? 1.0f : 0.0f);
    }
    const int target_rel =
        (e.kind != 0 && e.target >= 0 && e.target < NPlayers)
            ? ((e.target - perspective_player + NPlayers) % NPlayers)
            : -1;
    for (int p = 0; p < 4; ++p) {
      out->push_back(target_rel == p ? 1.0f : 0.0f);
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      out->push_back((e.kind != 0 && e.role == r) ? 1.0f : 0.0f);
    }
    out->push_back(clamp_norm(e.coins, 12.0f));
    out->push_back(clamp_norm(e.lives, 2.0f));
    const bool same_epoch =
        (bt && e.kind != 0 && e.actor >= 0 && e.actor < NPlayers &&
         e.epoch == bt->reshuffle_epoch(e.actor));
    out->push_back(same_epoch ? 1.0f : 0.0f);
    for (int at = 0; at < 7; ++at) {
      out->push_back((e.kind != 0 && e.action_type == at) ? 1.0f : 0.0f);
    }
    out->push_back((e.kind != 0 && e.flag != 0) ? 1.0f : 0.0f);
  }
}

// CoupBeliefLabelExtractor — V2 Autoregressive 15-card labels (spec §2.3).
//
// Reads truth CoupState and emits the per-observer label tuple over 15
// physical cards (cid = 3 * role + copy). Uses compute_opponent_eligible_pool
// for deck_known-aware remaining mask and deterministically permutes copy
// indices per role so copy-index assignments carry zero bias (b_gain == 0
// under uniform prior).
template <int NPlayers>
void CoupBeliefLabelExtractor<NPlayers>::extract(
    const IGameState& truth_state,
    int observer,
    std::vector<std::vector<int>>* out_hand_counts,
    std::vector<int>* out_remaining,
    std::vector<int>* out_alive) const {
  const auto& s = board_ai::checked_cast<CoupState<NPlayers>>(truth_state);
  const auto& d = s.data;

  out_hand_counts->assign(NPlayers - 1, std::vector<int>(kTotalCards, 0));
  out_remaining->assign(kTotalCards, 0);
  out_alive->assign(NPlayers - 1, 0);

  const auto pool_info = compute_opponent_eligible_pool(d, observer);
  for (int r = 0; r < kCharacterCount; ++r) {
    const int m = std::clamp(pool_info.m_pool[static_cast<size_t>(r)],
                             0, kCardsPerCharacter);
    for (int k = 0; k < m; ++k) {
      (*out_remaining)[static_cast<size_t>(r * kCardsPerCharacter + k)] = 1;
    }
  }

  // Count each opponent's unrevealed role counts and alive influence count.
  std::array<std::array<int, kCharacterCount>, NPlayers - 1> opp_role_counts{};
  for (int i = 0; i < NPlayers - 1; ++i) {
    const int opp = (observer + 1 + i) % NPlayers;
    int alive_slots = 0;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (!d.revealed[opp][sl]) {
        ++alive_slots;
        const int role = static_cast<int>(d.influence[opp][sl]);
        if (role >= 0 && role < kCharacterCount) {
          ++opp_role_counts[static_cast<size_t>(i)][static_cast<size_t>(role)];
        }
      }
    }
    (*out_alive)[static_cast<size_t>(i)] = alive_slots;
  }

  // Deterministically permute eligible copy indices per role to eliminate
  // copy-index symmetry bias.
  const std::uint64_t base_seed =
      truth_state.state_hash() ^
      (static_cast<std::uint64_t>(observer) * 0x9e3779b97f4a7c15ULL);
  for (int r = 0; r < kCharacterCount; ++r) {
    const int m = std::clamp(pool_info.m_pool[static_cast<size_t>(r)],
                             0, kCardsPerCharacter);
    if (m <= 0) continue;
    std::array<int, kCardsPerCharacter> copies{};
    for (int k = 0; k < m; ++k) copies[k] = r * kCardsPerCharacter + k;
    std::mt19937_64 perm_rng(
        base_seed ^ (static_cast<std::uint64_t>(r) * 0xbf58476d1ce4e5b9ULL));
    std::shuffle(copies.begin(), copies.begin() + m, perm_rng);
    int cursor = 0;
    for (int i = 0; i < NPlayers - 1; ++i) {
      const int cnt = opp_role_counts[static_cast<size_t>(i)][static_cast<size_t>(r)];
      for (int c = 0; c < cnt && cursor < m; ++c) {
        (*out_hand_counts)[static_cast<size_t>(i)]
                          [static_cast<size_t>(copies[cursor++])] = 1;
      }
    }
  }
}

template class CoupBeliefTracker<2>;
template class CoupBeliefTracker<3>;
template class CoupBeliefTracker<4>;
template class CoupBeliefFeatureExtractor<2>;
template class CoupBeliefFeatureExtractor<3>;
template class CoupBeliefFeatureExtractor<4>;
template class CoupBeliefLabelExtractor<2>;
template class CoupBeliefLabelExtractor<3>;
template class CoupBeliefLabelExtractor<4>;

}  // namespace board_ai::coup
