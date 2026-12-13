#include "coup_net_adapter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace board_ai::coup {
namespace {

int block_action_for_role(int role) {
  switch (role) {
    case kDuke: return kBlockDukeAction;
    case kContessa: return kBlockContessaAction;
    case kAmbassador: return kBlockAmbassadorAction;
    case kCaptain: return kBlockCaptainAction;
    default: return -1;
  }
}

int action_to_type(ActionId a) {
  if (a == kIncomeAction) return 0;
  if (a == kForeignAidAction) return 1;
  if (a >= kCoupOffset && a < kCoupOffset + kCoupCount) return 2;
  if (a == kTaxAction) return 3;
  if (a >= kAssassinateOffset && a < kAssassinateOffset + kAssassinateCount) return 4;
  if (a >= kStealOffset && a < kStealOffset + kStealCount) return 5;
  if (a == kExchangeAction) return 6;
  return -1;
}

float n_choose_k(int n, int k) {
  if (k < 0 || k > n) return 0.0f;
  if (k == 0 || k == n) return 1.0f;
  k = std::min(k, n - k);
  double res = 1.0;
  for (int i = 1; i <= k; ++i) {
    res = res * static_cast<double>(n - k + i) / static_cast<double>(i);
  }
  return static_cast<float>(res);
}

float hypergeom_ge1(int pool_total, int pool_c, int draw_k) {
  if (pool_c <= 0 || draw_k <= 0 || pool_total <= 0) return 0.0f;
  if (pool_c >= pool_total || draw_k > pool_total - pool_c) return 1.0f;
  const float total_ways = n_choose_k(pool_total, draw_k);
  if (total_ways <= 0.0f) return 0.0f;
  const float zero_ways = n_choose_k(pool_total - pool_c, draw_k);
  return std::clamp(1.0f - zero_ways / total_ways, 0.0f, 1.0f);
}

struct TokenWriter {
  std::vector<float>* out = nullptr;
  int base = 0;
  int cursor = 0;

  void begin(int entity_id, int anchor_id, int token_type, int rel_key) {
    base = static_cast<int>(out->size());
    out->resize(static_cast<std::size_t>(base + 80), 0.0f);
    (*out)[base + 0] = 1.0f;
    (*out)[base + 1] = static_cast<float>(entity_id);
    (*out)[base + 2] = static_cast<float>(anchor_id);
    (*out)[base + 3] = static_cast<float>(token_type);
    (*out)[base + 74] = static_cast<float>(rel_key);
    cursor = base + 4;
  }

  void push(float v) {
    if (cursor < base + 74) (*out)[cursor++] = v;
  }

  void push_flag(bool b) { push(b ? 1.0f : 0.0f); }

  void push_oh(int idx, int n) {
    for (int i = 0; i < n; ++i) push(i == idx ? 1.0f : 0.0f);
  }

  void set_links(int l0, int l1 = 0, int l2 = 0, int l3 = 0, int l4 = 0) {
    (*out)[base + 75] = static_cast<float>(l0);
    (*out)[base + 76] = static_cast<float>(l1);
    (*out)[base + 77] = static_cast<float>(l2);
    (*out)[base + 78] = static_cast<float>(l3);
    (*out)[base + 79] = static_cast<float>(l4);
  }
};

void push_role_capabilities(TokenWriter& w, int role, int active_claim_role) {
  w.push_flag(role == kDuke);
  w.push_flag(role == kAssassin);
  w.push_flag(role == kCaptain);
  w.push_flag(role == kAmbassador);
  w.push_flag(role == kContessa);
  w.push_flag(role == kCaptain || role == kAmbassador);
  w.push_flag(role >= 0 && role == active_claim_role);
}

template <int NPlayers>
struct EncoderCtx {
  const CoupData<NPlayers>& d;
  int persp = 0;
  const CoupBeliefTracker<NPlayers>* bt = nullptr;

  std::array<int, NPlayers> live{};
  std::array<int, kCharacterCount> public_dead{};
  std::array<int, kCharacterCount> own_live{};
  std::array<int, kCharacterCount> ex_drawn{};
  std::array<int, kCharacterCount> ex_pool{};
  std::array<int, kCharacterCount> raw_deck_known{};
  std::array<int, kCharacterCount> guaranteed_deck{};
  std::array<int, kCharacterCount> max_opp_possible{};
  std::array<int, NPlayers> tainted_slots{};
  std::array<int, NPlayers> distinct_post{};
  std::array<bool, NPlayers> pigeonhole{};
  std::array<std::array<int, kCharacterCount>, NPlayers> dead_roles{};

  int alive_count = 0;
  int total_live = 0;
  int opp_hidden_total = 0;
  int pool_total = 0;
  int tainted_opp_total = 0;
  int max_coins = 0;
  int max_live = 0;
  int sole_live_leader = -1;
  int pending_claimer = -1;
  int pending_role = -1;
  bool is_own_exchange = false;

  int rel_seat(int abs_p) const {
    if (abs_p < 0 || abs_p >= NPlayers) return -1;
    return (abs_p - persp + NPlayers) % NPlayers;
  }

  int rel_player_key(int abs_p) const {
    const int rs = rel_seat(abs_p);
    return rs >= 0 ? (6 + rs) : 0;
  }

  int rel_role_key(int role) const {
    return (role >= 0 && role < kCharacterCount) ? (1 + role) : 0;
  }
};

template <int NPlayers>
EncoderCtx<NPlayers> build_context(const CoupData<NPlayers>& d, int persp,
                                   const CoupBeliefTracker<NPlayers>* bt) {
  EncoderCtx<NPlayers> c{d, persp, bt};
  c.is_own_exchange =
      (d.stage == CoupStage::kExchangeReturn1 ||
       d.stage == CoupStage::kExchangeReturn2) &&
      d.active_player == persp;

  for (int p = 0; p < NPlayers; ++p) {
    if (d.alive[p]) ++c.alive_count;
    for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
      if (d.revealed[p][sl]) {
        const int r = static_cast<int>(d.influence[p][sl]);
        if (r >= 0 && r < kCharacterCount) {
          ++c.public_dead[r];
          ++c.dead_roles[p][r];
        }
      } else {
        ++c.live[p];
        if (p == persp) {
          const int r = static_cast<int>(d.influence[p][sl]);
          if (r >= 0 && r < kCharacterCount) ++c.own_live[r];
        } else {
          ++c.opp_hidden_total;
        }
      }
      if (p != persp && !d.revealed[p][sl] &&
          d.deck_known_taint[persp][p][sl] > 0) {
        ++c.tainted_slots[p];
        ++c.tainted_opp_total;
      }
    }
    c.total_live += c.live[p];
    if (d.alive[p]) {
      c.max_coins = std::max(c.max_coins, d.coins[p]);
      if (c.live[p] > c.max_live) {
        c.max_live = c.live[p];
        c.sole_live_leader = p;
      } else if (c.live[p] == c.max_live) {
        c.sole_live_leader = -1;
      }
    }
  }

  if (c.is_own_exchange) {
    for (int i = 0; i < kExchangeDrawSlots; ++i) {
      const int r = static_cast<int>(d.exchange_drawn[i]);
      if (r >= 0 && r < kCharacterCount) ++c.ex_drawn[r];
    }
  }
  for (int r = 0; r < kCharacterCount; ++r) {
    c.ex_pool[r] = c.own_live[r] + c.ex_drawn[r];
    const int accounted = c.public_dead[r] + c.ex_pool[r];
    c.raw_deck_known[r] =
        std::max(0, static_cast<int>(d.deck_known[persp][r]));
    c.guaranteed_deck[r] =
        std::max(0, c.raw_deck_known[r] - c.tainted_opp_total);
    c.max_opp_possible[r] =
        std::max(0, kCardsPerCharacter - accounted - c.guaranteed_deck[r]);
    c.pool_total += c.max_opp_possible[r];
  }

  if (bt) {
    c.pending_claimer = bt->pending_claimer();
    c.pending_role = bt->pending_claim_role();
    for (int p = 0; p < NPlayers; ++p) {
      for (int r = 0; r < kCharacterCount; ++r) {
        if (bt->post_action_claims(p, r) + bt->post_block_claims(p, r) > 0) {
          ++c.distinct_post[p];
        }
      }
      c.pigeonhole[p] = c.distinct_post[p] > c.live[p];
    }
  }
  if (c.pending_role < 0) {
    c.pending_role = d.block_character >= 0 ? static_cast<int>(d.block_character)
                                            : static_cast<int>(d.claimed_character);
  }
  if (c.pending_claimer < 0 && c.pending_role >= 0) {
    c.pending_claimer = d.block_character >= 0 ? d.blocker : d.active_player;
  }
  return c;
}

}  // namespace

template <int NPlayers>
CoupFeatureEncoder<NPlayers>::CoupFeatureEncoder() {
  layout_.variable_tokens = true;
  layout_.token_positions = false;
  layout_.token_dim = kTokenDim;
  layout_.num_token_types = kNumTokenTypes;
  layout_.num_entity_ids = kNumEntityIds;
  layout_.num_anchor_ids = kNumAnchorIds;
  layout_.num_pointer_heads = kNumPointerHeads;
  layout_.relation_key_column = kRelKeyCol;
  layout_.relation_link_column = kRelLinkCol;
  layout_.relation_link_count = kRelLinkCount;
  layout_.relation_max_id = kRelMaxId;
  layout_.graph_sparse_mask = false;
  layout_.action_token.assign(kActionSpace, -1);
  layout_.action_head.assign(kActionSpace, -1);
  layout_.anchor_action.assign(kNumAnchorIds * kNumPointerHeads, -1);

  for (int abs_seat = 0; abs_seat < 4; ++abs_seat) {
    const int base = abs_seat * kNumPointerHeads;
    layout_.anchor_action[base + 0] = kCoupOffset + abs_seat;
    layout_.anchor_action[base + 1] = kAssassinateOffset + abs_seat;
    layout_.anchor_action[base + 2] = kStealOffset + abs_seat;
  }
  for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
    const int base = (4 + sl) * kNumPointerHeads;
    layout_.anchor_action[base + 3] = (sl == 0 ? kRevealSlot0 : kRevealSlot1);
    layout_.anchor_action[base + 4] = (sl == 0 ? kLoseSlot0 : kLoseSlot1);
  }
  for (int role = 0; role < kCharacterCount; ++role) {
    const int base = (6 + role) * kNumPointerHeads;
    layout_.anchor_action[base + 5] = kReturnDuke + role;
    layout_.anchor_action[base + 6] = block_action_for_role(role);
  }
}

namespace {

template <int NPlayers>
void emit_global_token(const EncoderCtx<NPlayers>& c, std::vector<float>* out) {
  const auto& d = c.d;
  TokenWriter w{out};
  w.begin(1, 0, CoupFeatureEncoder<NPlayers>::kTokGlobal, 0);

  w.push_oh(static_cast<int>(d.stage), kStageCount);
  const int act_type = action_to_type(d.declared_action);
  w.push_oh(act_type, 7);
  w.push_oh(static_cast<int>(d.claimed_character), kCharacterCount);
  w.push_oh(static_cast<int>(d.block_character), kCharacterCount);

  w.push(static_cast<float>(std::max<int>(0, d.deck_size)) / 11.0f);
  w.push(std::min(1.5f, static_cast<float>(std::max(0, d.ply)) / 250.0f));
  w.push(static_cast<float>(c.alive_count) / static_cast<float>(NPlayers));
  w.push(static_cast<float>(c.total_live) / static_cast<float>(2 * NPlayers));

  w.push_flag(NPlayers == 2);
  w.push_flag(NPlayers == 3);
  w.push_flag(NPlayers == 4);
  w.push_flag(c.alive_count == 2);
  w.push_flag(c.alive_count == 3 && c.total_live == 3);

  const bool target_is_persp = (d.action_target == c.persp);
  const int persp_lives = c.live[c.persp];
  w.push_flag(d.stage == CoupStage::kChallengeAction && act_type == 4 &&
              target_is_persp && persp_lives == 2);
  w.push_flag(d.stage == CoupStage::kCounterAction && act_type == 4 &&
              target_is_persp && persp_lives == 2);
  w.push_flag(d.stage == CoupStage::kCounterAction && act_type == 4 &&
              target_is_persp && persp_lives == 1);

  bool claim_impossible = false;
  if (c.pending_claimer >= 0 && c.pending_role >= 0 &&
      c.pending_role < kCharacterCount) {
    claim_impossible = (c.pending_claimer == c.persp)
                           ? (c.own_live[c.pending_role] == 0)
                           : (c.max_opp_possible[c.pending_role] == 0);
  }
  w.push_flag(claim_impossible);
  w.push_flag(c.bt && c.pending_claimer >= 0 && c.pending_role >= 0 &&
              c.bt->post_caught_bluffs(c.pending_claimer, c.pending_role) > 0);
  w.push_flag(c.pending_claimer >= 0 && c.pending_claimer < NPlayers &&
              c.pigeonhole[c.pending_claimer]);

  int distinct_ex = 0;
  for (int r = 0; r < kCharacterCount; ++r) {
    if (c.ex_pool[r] > 0) ++distinct_ex;
  }
  w.push_flag(c.is_own_exchange);
  w.push(c.is_own_exchange ? static_cast<float>(d.exchange_held_count) / 4.0f
                           : 0.0f);
  w.push(c.is_own_exchange ? static_cast<float>(distinct_ex) / 5.0f : 0.0f);

  w.push_flag(d.stage == CoupStage::kChooseLoseInfluence &&
              d.current_player == c.persp && act_type == 4 &&
              target_is_persp && persp_lives == 2 &&
              c.own_live[kContessa] == 1);

  const bool is_polling =
      d.stage == CoupStage::kChallengeAction ||
      d.stage == CoupStage::kChallengeCounter ||
      (d.stage == CoupStage::kCounterAction && act_type == 1);
  int total_pollers = 0;
  if (is_polling) {
    const int poll_origin = (d.stage == CoupStage::kChallengeCounter)
                                ? d.blocker
                                : d.active_player;
    for (int p = 0; p < NPlayers; ++p) {
      if (p != poll_origin && d.alive[p]) ++total_pollers;
    }
  }
  const int check_idx = is_polling ? std::max(0, d.challenge_check_index) : 0;
  const int remaining_pollers =
      (is_polling && total_pollers > 0)
          ? std::max(0, total_pollers - 1 - check_idx)
          : 0;
  w.push(is_polling ? static_cast<float>(check_idx) / 3.0f : 0.0f);
  w.push(is_polling ? static_cast<float>(remaining_pollers) / 3.0f : 0.0f);
  w.push_flag(is_polling && total_pollers > 0 && remaining_pollers == 0);

  w.set_links(c.rel_player_key(d.active_player),
              c.rel_player_key(d.action_target),
              c.rel_role_key(c.pending_role),
              c.rel_player_key(d.challenger),
              c.rel_player_key(d.blocker));
}

template <int NPlayers>
void emit_role_tokens(const EncoderCtx<NPlayers>& c, std::vector<float>* out) {
  const auto& d = c.d;
  const int claimer_lives =
      (c.pending_claimer >= 0 && c.pending_claimer < NPlayers)
          ? c.live[c.pending_claimer]
          : 0;
  for (int r = 0; r < kCharacterCount; ++r) {
    TokenWriter w{out};
    w.begin(2 + r, 7 + r, CoupFeatureEncoder<NPlayers>::kTokRolePool,
            c.rel_role_key(r));
    w.push_oh(r, kCharacterCount);
    push_role_capabilities(w, r, c.pending_role);

    w.push(static_cast<float>(c.public_dead[r]) / 3.0f);
    w.push_oh(std::min(c.public_dead[r], 3), 4);
    w.push(static_cast<float>(c.own_live[r]) / 2.0f);
    w.push_oh(std::min(c.own_live[r], 2), 3);

    w.push(static_cast<float>(c.ex_drawn[r]) / 2.0f);
    w.push(static_cast<float>(c.ex_pool[r]) / 4.0f);
    w.push(static_cast<float>(c.guaranteed_deck[r]) / 3.0f);
    w.push(static_cast<float>(c.raw_deck_known[r]) / 3.0f);

    w.push(static_cast<float>(c.max_opp_possible[r]) / 3.0f);
    w.push_oh(std::min(c.max_opp_possible[r], 3), 4);

    w.push(hypergeom_ge1(c.pool_total, c.max_opp_possible[r],
                         c.opp_hidden_total));
    const float p_claimer =
        (c.pending_claimer >= 0 && c.pending_claimer != c.persp)
            ? hypergeom_ge1(c.pool_total, c.max_opp_possible[r], claimer_lives)
            : 0.0f;
    w.push(p_claimer);

    int opp_claims = 0;
    int opp_caught = 0;
    bool self_claimed = false;
    if (c.bt) {
      for (int p = 0; p < NPlayers; ++p) {
        const int cl =
            c.bt->post_action_claims(p, r) + c.bt->post_block_claims(p, r);
        if (p == c.persp) {
          self_claimed = cl > 0;
        } else {
          opp_claims += cl;
          opp_caught += c.bt->post_caught_bluffs(p, r);
        }
      }
    }
    w.push_flag(opp_claims > 0);
    w.push(std::min(1.0f, static_cast<float>(opp_claims) / 4.0f));
    w.push(std::min(1.0f, static_cast<float>(opp_caught) / 3.0f));
    w.push_flag(self_claimed);

    const int claimer_for_r =
        (c.pending_role == r) ? c.rel_player_key(c.pending_claimer) : 0;
    w.set_links(claimer_for_r, c.rel_player_key(d.active_player),
                c.rel_player_key(d.action_target), 0, 0);
  }
}

template <int NPlayers>
void emit_player_tokens(const EncoderCtx<NPlayers>& c,
                        std::vector<float>* out) {
  const auto& d = c.d;
  for (int pi = 0; pi < NPlayers; ++pi) {
    const int p = (c.persp + pi) % NPlayers;
    TokenWriter w{out};
    w.begin(pi == 0 ? 7 : 8, 1 + p, CoupFeatureEncoder<NPlayers>::kTokPlayer,
            c.rel_player_key(p));

    w.push_oh(pi, 4);
    w.push_flag(d.alive[p]);
    w.push_oh(c.live[p], 3);

    const int coins = std::max(0, d.coins[p]);
    w.push(static_cast<float>(coins) / 12.0f);
    w.push_flag(coins == 0);
    w.push_flag(coins >= 2);
    w.push_flag(coins >= kAssassinateCost);
    w.push_flag(coins >= kCoupCost);
    w.push_flag(coins >= kForceCoupThreshold);

    const int need = std::max(0, kCoupCost - coins);
    w.push(static_cast<float>((need + 2) / 3) / 3.0f);
    w.push(static_cast<float>(need) / 7.0f);
    w.push(0.5f * (static_cast<float>(c.live[p]) / 2.0f) +
           0.5f * std::min(1.0f, static_cast<float>(coins) / 10.0f));

    w.push_flag(c.sole_live_leader == p);
    w.push_flag(d.alive[p] && coins == c.max_coins && c.max_coins > 0);
    int steps = 0;
    if (d.alive[p] && d.active_player >= 0 && d.active_player < NPlayers &&
        p != d.active_player) {
      steps = 1;
      for (int k = 1; k < NPlayers; ++k) {
        const int q = (d.active_player + k) % NPlayers;
        if (q == p) break;
        if (d.alive[q]) ++steps;
      }
    }
    w.push(static_cast<float>(steps) / 3.0f);

    w.push_flag(d.current_player == p);
    w.push_flag(d.active_player == p);
    w.push_flag(d.action_target == p);
    w.push_flag(d.blocker == p);
    w.push_flag(d.challenger == p);

    w.push(static_cast<float>(c.tainted_slots[p]) / 2.0f);
    w.push(c.bt ? std::min(1.0f,
                           static_cast<float>(c.bt->exchange_complete_count(p)) /
                               4.0f)
                : 0.0f);
    w.push(static_cast<float>(c.distinct_post[p]) / 5.0f);
    w.push_flag(c.pigeonhole[p]);

    for (int r = 0; r < kCharacterCount; ++r) {
      w.push(c.bt ? std::min(1.0f,
                             static_cast<float>(c.bt->post_action_claims(p, r)) /
                                 4.0f)
                  : 0.0f);
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      w.push(c.bt ? std::min(1.0f,
                             static_cast<float>(c.bt->post_block_claims(p, r)) /
                                 4.0f)
                  : 0.0f);
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      w.push(c.bt ? std::min(1.0f,
                             static_cast<float>(c.bt->post_caught_bluffs(p, r)) /
                                 2.0f)
                  : 0.0f);
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      w.push(c.bt ? std::min(1.0f,
                             static_cast<float>(c.bt->post_challenges(p, r)) /
                                 4.0f)
                  : 0.0f);
    }
    w.push(c.bt ? std::min(1.0f,
                           static_cast<float>(c.bt->post_passed_block_fa(p)) /
                               4.0f)
                : 0.0f);
    w.push(c.bt ? std::min(1.0f,
                           static_cast<float>(c.bt->post_passed_block_steal(p)) /
                               4.0f)
                : 0.0f);
    w.push(c.bt ? std::min(1.0f,
                           static_cast<float>(
                               c.bt->post_passed_block_assassinate(p)) /
                               2.0f)
                : 0.0f);
    for (int r = 0; r < kCharacterCount; ++r) {
      w.push(c.bt ? std::min(1.0f,
                             static_cast<float>(c.bt->pre_claim_count(p, r)) /
                                 4.0f)
                  : 0.0f);
    }
    for (int r = 0; r < kCharacterCount; ++r) {
      w.push(static_cast<float>(c.dead_roles[p][r]) / 2.0f);
    }
    const int rk = c.bt ? static_cast<int>(c.bt->last_reshuffle_kind(p)) : 0;
    w.push_oh(rk, 3);
    const int last_rev = c.bt ? c.bt->last_revealed_role(p) : -1;
    w.push_oh(last_rev, kCharacterCount);

    int next_alive = -1;
    for (int k = 1; k < NPlayers; ++k) {
      const int q = (p + k) % NPlayers;
      if (d.alive[q]) {
        next_alive = q;
        break;
      }
    }
    const int claim_link = (c.pending_claimer == p) ? c.pending_role : -1;
    w.set_links(c.rel_player_key(next_alive), c.rel_player_key(d.action_target),
                c.rel_role_key(claim_link), c.rel_role_key(last_rev), 0);
  }
}

template <int NPlayers>
void emit_slot_tokens(const EncoderCtx<NPlayers>& c, std::vector<float>* out) {
  const auto& d = c.d;
  const int act_type = action_to_type(d.declared_action);
  const int card0 = static_cast<int>(d.influence[c.persp][0]);
  const int card1 = static_cast<int>(d.influence[c.persp][1]);
  const bool both_live = !d.revealed[c.persp][0] && !d.revealed[c.persp][1];
  const bool dup_live = both_live && card0 >= 0 && card0 == card1;

  for (int sl = 0; sl < kInfluencePerPlayer; ++sl) {
    const bool rev = d.revealed[c.persp][sl];
    const int card = static_cast<int>(d.influence[c.persp][sl]);
    const bool valid_card = card >= 0 && card < kCharacterCount;

    TokenWriter w{out};
    w.begin(9, 5 + sl, CoupFeatureEncoder<NPlayers>::kTokMySlot, 0);
    w.push_flag(rev);
    w.push_flag(!rev);
    w.push_oh(valid_card ? card : -1, kCharacterCount);
    w.push_flag(!rev && dup_live);
    w.push_flag(!rev && valid_card && c.pending_claimer == c.persp &&
                c.pending_role == card);
    w.push(valid_card ? static_cast<float>(c.public_dead[card]) / 3.0f : 0.0f);
    w.push(valid_card ? static_cast<float>(c.guaranteed_deck[card]) / 3.0f
                      : 0.0f);
    w.push_flag(c.bt && valid_card &&
                (c.bt->post_action_claims(c.persp, card) +
                 c.bt->post_block_claims(c.persp, card)) > 0);

    bool util_now = false;
    if (!rev && valid_card) {
      if (d.stage == CoupStage::kDeclareAction && d.current_player == c.persp) {
        util_now = (card == kDuke || card == kAssassin || card == kCaptain ||
                    card == kAmbassador);
      } else if (d.stage == CoupStage::kCounterAction &&
                 d.current_player == c.persp) {
        util_now = (act_type == 1 && card == kDuke) ||
                   (act_type == 4 && card == kContessa) ||
                   (act_type == 5 && (card == kCaptain || card == kAmbassador));
      } else if ((d.stage == CoupStage::kChallengeAction ||
                  d.stage == CoupStage::kChallengeCounter) &&
                 c.pending_claimer == c.persp) {
        util_now = (card == c.pending_role);
      } else if (d.stage == CoupStage::kChooseLoseInfluence &&
                 d.current_player == c.persp && act_type == 4 &&
                 d.action_target == c.persp && card == kContessa) {
        util_now = true;
      } else if (c.is_own_exchange) {
        util_now = true;
      }
    }
    w.push_flag(util_now);
    push_role_capabilities(w, valid_card ? card : -1, c.pending_role);
    const bool must_keep_contessa =
        !rev && valid_card && card == kContessa &&
        d.stage == CoupStage::kChooseLoseInfluence &&
        d.current_player == c.persp && act_type == 4 &&
        d.action_target == c.persp && c.own_live[kContessa] == 1;
    w.push_flag(must_keep_contessa);

    w.set_links(6, valid_card ? c.rel_role_key(card) : 0, 0, 0, 0);
  }
}

template <int NPlayers>
void emit_history_tokens(const EncoderCtx<NPlayers>& c,
                         std::vector<float>* out) {
  if (!c.bt) return;
  const int n_hist = c.bt->history_size();
  for (int k = 0; k < n_hist; ++k) {
    const CoupHistoryEntry& e = c.bt->history_entry(n_hist - 1 - k);
    TokenWriter w{out};
    w.begin(10, 0, CoupFeatureEncoder<NPlayers>::kTokHistory, 0);
    w.push_oh(k, CoupBeliefTracker<NPlayers>::kMaxHistoryEvents);
    w.push(static_cast<float>(k) / 4.0f);
    w.push_oh(static_cast<int>(e.kind), kCoupHistoryKindCount);
    w.push_oh(c.rel_seat(e.actor), 4);
    w.push_oh(c.rel_seat(e.target), 4);
    w.push_oh(static_cast<int>(e.role), kCharacterCount);
    w.push(static_cast<float>(e.coins) / 12.0f);
    w.push(static_cast<float>(e.lives) / 2.0f);
    const bool same_epoch = e.actor >= 0 && e.actor < NPlayers &&
                            e.epoch == c.bt->reshuffle_epoch(e.actor);
    w.push_flag(same_epoch);
    w.push_oh(e.kind != 0 ? static_cast<int>(e.action_type) : -1, 7);
    w.push_flag(e.kind != 0 && e.flag != 0);

    w.set_links(c.rel_player_key(e.actor), c.rel_player_key(e.target),
                c.rel_role_key(e.role), 0, 0);
  }
}

}  // namespace

template <int NPlayers>
void CoupFeatureEncoder<NPlayers>::encode_features(
    const IGameState& masked_state,
    int perspective_player,
    const IBeliefTracker* tracker,
    std::vector<float>* out) const {
  out->clear();
  const auto& cs = static_cast<const CoupState<NPlayers>&>(masked_state);
  const auto* bt = dynamic_cast<const CoupBeliefTracker<NPlayers>*>(tracker);
  const int persp = (perspective_player >= 0 && perspective_player < NPlayers)
                        ? perspective_player
                        : 0;
  const auto ctx = build_context<NPlayers>(cs.data, persp, bt);

  emit_global_token(ctx, out);
  emit_role_tokens(ctx, out);
  emit_player_tokens(ctx, out);
  emit_slot_tokens(ctx, out);
  emit_history_tokens(ctx, out);
}

template class CoupFeatureEncoder<2>;
template class CoupFeatureEncoder<3>;
template class CoupFeatureEncoder<4>;

}  // namespace board_ai::coup
