#include "arknova_greedy_heuristic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../../../engine/core/belief_tracker.h"
#include "../arknova_actions.h"
#include "../arknova_internal.h"
#include "../arknova_state.h"

namespace board_ai::arknova {

namespace {

constexpr double kUpgradeWeight[kNumActions] = {1.2, 0.85, 1.0, 1.1, 0.7};  // ActionCard order
constexpr double kSlotWeight[kNumActions] = {1.2, 1.0, 0.7, 1.1, 0.6};
constexpr int kBreaksPerGame = 7;
constexpr int kMoneyWorking = 25;  // priced in full: enough for an animal and its enclosure
constexpr int kMoneySpare = 25;    // priced low; a larger hoard adds nothing
constexpr int kProjectStrength = 5;
constexpr int kPlacementsPerBuilding = 3;
constexpr std::size_t kFollowWidth = 15;
constexpr int kPassiveLimit = 80;
constexpr int kTrackStart = -14;

class SearchChance final : public Chance {
 public:
  explicit SearchChance(std::mt19937_64& rng) : rng_(rng) {}
  void shuffle(std::vector<CardIdx>& cards) override {
    for (int i = static_cast<int>(cards.size()) - 1; i > 0; --i) {
      std::swap(cards[i], cards[std::uniform_int_distribution<int>(0, i)(rng_)]);
    }
  }
  CardIdx pick(const std::vector<CardIdx>& candidates) override {
    if (candidates.empty()) throw std::logic_error("arknova greedy: pick from no candidates");
    return candidates[std::uniform_int_distribution<std::size_t>(0, candidates.size() - 1)(rng_)];
  }

 private:
  std::mt19937_64& rng_;
};

// ---- valuation ------------------------------------------------------------------------

int track_value(const Player& pl) { return pl.appeal + 100 - target_appeal(pl.conservation); }

double progress(const State& s) {
  double best = -std::numeric_limits<double>::infinity();
  for (const Player& pl : s.players) {
    best = std::max(best, static_cast<double>(track_value(pl) - kTrackStart) / (100 - kTrackStart));
  }
  return std::clamp(best, 0.0, 1.0);
}

// (appeal, conservation) the player's sponsors and final scoring cards would score right now.
std::pair<int, int> endgame_points(const State& s, int p) {
  State copy = s;
  const Player& pl = s.players[p];
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    if (has_endgame(pl.zoo_cards[i])) endgame_effect(copy, pl.zoo_cards[i], p);
  }
  if (!s.final_card_discarded && pl.n_final > 1) {
    int best_app = 0;
    int best_con = 0;
    bool any = false;
    for (int i = 0; i < pl.n_final; ++i) {
      if (!has_endgame(pl.final_cards[i])) continue;
      State fc = s;
      endgame_effect(fc, pl.final_cards[i], p);
      int d_app = fc.players[p].appeal - pl.appeal;
      int d_con = fc.players[p].conservation - pl.conservation;
      if (!any || std::tie(d_con, d_app) > std::tie(best_con, best_app)) {
        best_app = d_app;
        best_con = d_con;
        any = true;
      }
    }
    copy.players[p].appeal += best_app;
    copy.players[p].conservation += best_con;
  } else {
    for (int i = 0; i < pl.n_final; ++i) {
      if (has_endgame(pl.final_cards[i])) endgame_effect(copy, pl.final_cards[i], p);
    }
  }
  return {copy.players[p].appeal - pl.appeal, copy.players[p].conservation - pl.conservation};
}

double sponsor_lasting(CardIdx c, const GreedyWeights& w) {
  return card(c).lasting_effect ? w.sponsor_level * card(c).level : 0.0;
}

struct PlayGain {
  double gain;
  int cost;
  bool playable;
};

double draft_card_value(int card_id, bool legacy_eval = false) {
  // card_id = action * 4 + (variant - 1): 0..3 Animals 1..4, 4..7 Build 1..4, 8..11 Cards 1..4,
  // 12..15 Association 1..4, 16..19 Sponsors 1..4.
  static constexpr double kTier[20] = {
      // Animals 1..4
      2.6, 1.5, 3.0, 2.3,
      // Build 1..4 (Build 1 pavilion extra is weak; Build 4 rock/water cover is solid)
      1.7, 2.3, 3.4, 2.1,
      // Cards 1..4
      2.8, 1.9, 2.7, 3.2,
      // Association 1..4
      1.7, 3.1, 2.5, 2.0,
      // Sponsors 1..4
      2.2, 2.9, 2.4, 1.8,
  };
  static constexpr double kLegacyTier[20] = {
      2.6, 1.5, 3.0, 2.3,
      2.4, 2.3, 3.4, 1.8,
      2.8, 1.9, 2.7, 3.2,
      1.7, 3.1, 2.5, 2.0,
      2.2, 2.9, 2.4, 1.8,
  };
  if (card_id < 0 || card_id >= 20) return 0.0;
  return legacy_eval ? kLegacyTier[card_id] : kTier[card_id];
}

double draft_option_value(const Player& pl, const Option& o, bool legacy_eval = false) {
  if (o.head == Head::draft) {
    if (o.n >= 2) {
      return draft_card_value(o.a[0], legacy_eval) + (o.a[1] >= 0 ? draft_card_value(o.a[1], legacy_eval) : 0.0);
    }
    int cid = o.a[0];
    int act = cid / 4;
    double v = draft_card_value(cid, legacy_eval);
    // Avoid picking a duplicate action type to maximize round-2 keep flexibility.
    for (int i = 0; i < 3; ++i) {
      if (pl.draft_kept[i] >= 0 && pl.draft_kept[i] / 4 == act) v -= 1.2;
    }
    return v;
  }
  return 0.0;
}

int count_reef_dwellers(const Player& pl) {
  int n = 0;
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    ReefKind r = card(pl.zoo_cards[i]).reef;
    if (r != ReefKind::kReefNone && r != ReefKind::kReefHelpful) ++n;
  }
  return n;
}

PlayGain play_gain(const State& s, int p, CardIdx c, double left, const GreedyWeights& w) {
  const Player& pl = s.players[p];
  const CardDef& d = card(c);
  double printed = d.appeal + w.conservation * d.conservation + w.reputation * d.reputation;
  if (d.type == CardType::kAnimal) {
    int cost = animal_cost(pl, c);
    if (housings(pl, c).empty()) {
      if (d.enc_standard > 0) {
        cost += kBuildCostPerSpace * d.enc_standard;
      } else if (d.n_special > 0 && (!w.legacy_eval || d.special[0].kind == SpecialKind::kAquarium)) {
        int sp = std::max<int>(1, d.special[0].size);
        if (!w.legacy_eval) {
          if (d.special[0].kind == SpecialKind::kAquarium) sp = std::max<int>(2, sp);
          else if (d.special[0].kind == SpecialKind::kPettingZoo) sp = std::max<int>(3, sp);
        }
        cost += kBuildCostPerSpace * sp;
      }
    }
    double ab_bonus = d.n_abilities ? 1.0 : 0.0;
    if (d.reef != ReefKind::kReefNone) {
      int reefs = count_reef_dwellers(pl);
      ab_bonus += 1.5 * ((d.reef != ReefKind::kReefHelpful ? 1 : 0) + reefs);
    }
    bool playable = false;
    if (w.legacy_eval) {
      int unmet = unmet_requirements(pl, c);
      playable = unmet == 0 || (pl.camouflage_left > 0 && unmet <= pl.camouflage_left);
    } else {
      playable = sr::requirements_ok(s, p, c);
    }
    double gain = printed + ab_bonus - cost * w.money;
    return {gain, cost, playable};
  }
  if (d.type == CardType::kSponsor) {
    bool playable = w.legacy_eval ? (unmet_requirements(pl, c) == 0) : sr::requirements_ok(s, p, c);
    return {printed + sponsor_lasting(c, w) * left + 1.0, 0, playable};
  }
  return {1.5, 0, false};
}

double hand_value(const State& s, int p, double left, const GreedyWeights& w) {
  const Player& pl = s.players[p];
  std::vector<PlayGain> rated;
  for (CardIdx c : pl.hand_cards()) rated.push_back(play_gain(s, p, c, left, w));
  std::stable_sort(rated.begin(), rated.end(), [](const PlayGain& a, const PlayGain& b) {
    return std::tie(a.playable, a.gain) > std::tie(b.playable, b.gain);
  });
  double value = 0.0;
  int limit = std::min<int>(pl.hand_limit(), static_cast<int>(rated.size()));  // the rest is discarded
  for (int i = 0; i < limit; ++i) {
    value += rated[i].playable && rated[i].gain > 0 ? std::min(3.0, w.hold * rated[i].gain) + 0.3 : 0.4;
  }
  return value;
}

double diminishing(double first, int count, double decay) {
  double v = 0.0;
  for (int i = 0; i < count; ++i) v += first * std::pow(decay, i);
  return v;
}

bool houses_standard(const Player& pl, CardIdx c, int building) {
  for (const Housing& h : housings(pl, c)) {
    if (h.building == building && h.spaces == 0) return true;
  }
  return false;
}

// ---- option handling --------------------------------------------------------------------

double placement_score(const Zoo& zoo, CellMask cells, bool enclosure, bool prefer_water = false) {
  double score = 0.0;
  for (CellMask m = cells; m; m &= m - 1) {
    const int c = __builtin_ctzll(m);
    if (zoo.cell(c).bonus != kPBNone) score += 2.0;
    for (int n : map_cell(c).nbr) {
      if (n < 0) continue;
      if (zoo.cell_owner[n] != kNoBuilding) {
        score += 0.15;  // keep the zoo compact
      } else if (enclosure && zoo.cell(n).terrain != Terrain::kPlain) {
        score += (prefer_water && zoo.cell(n).terrain == Terrain::kWater) ? 0.55 : 0.3;
      }
    }
  }
  return score;
}

int card_strength(const State& s, int owner, int action) {
  int penalty = has_token(s, owner, action, TokenKind::kConstriction) ? kConstrictionPenalty : 0;
  return s.players[owner].strength(action) - penalty;
}

// Indices of `options` worth searching: a few good spots per building, and each action card
// with no X-token, one, or exactly enough to reach strength 5.
std::vector<int> shortlist(const State& s, const std::vector<Option>& options, bool legacy_eval = false) {
  const Frame& f = s.top();
  std::vector<int> out;
  if (f.kind == FrameKind::act_build || f.kind == FrameKind::free_build || f.kind == FrameKind::sponsor_building ||
      f.kind == FrameKind::ab_recon_place || f.kind == FrameKind::act_build_extra ||
      f.kind == FrameKind::ab_increase_size) {
    const Zoo& zoo = s.players[f.player].zoo;
    std::vector<std::tuple<int, int, int>> keys;
    std::map<std::tuple<int, int, int>, std::vector<int>> groups;
    std::vector<int> rest;
    for (int i = 0; i < static_cast<int>(options.size()); ++i) {
      const Option& o = options[i];
      bool placement = o.head == Head::build || o.head == Head::engineer || o.head == Head::place ||
                       o.head == Head::build_extra || o.head == Head::enlarge;
      if (!placement || !o.cells) {
        rest.push_back(i);
        continue;
      }
      auto key = o.head == Head::enlarge
                     ? std::make_tuple(static_cast<int>(o.head), int{o.a[0]}, -1)
                     : o.n >= 2 ? std::make_tuple(static_cast<int>(o.head), int{o.a[0]}, int{o.a[1]})
                                : std::make_tuple(static_cast<int>(o.head), -1, -1);
      if (!groups.count(key)) keys.push_back(key);
      groups[key].push_back(i);
    }
    for (const auto& key : keys) {
      std::vector<int>& g = groups[key];
      int kind_i = std::get<1>(key);
      bool is_spec = !legacy_eval && kind_i >= 0 && kind_i < static_cast<int>(BuildingKind::kNumKinds) &&
                     is_special(static_cast<BuildingKind>(kind_i));
      bool prefer_water = is_spec && is_aquarium_kind(static_cast<BuildingKind>(kind_i));
      bool enclosure = kind_i == static_cast<int>(BuildingKind::kEnclosure) || is_spec ||
                       std::get<0>(key) == static_cast<int>(Head::enlarge);
      std::vector<double> score(options.size());
      for (int i : g) score[i] = placement_score(zoo, options[i].cells, enclosure, prefer_water);
      std::stable_sort(g.begin(), g.end(), [&](int a, int b) { return score[a] > score[b]; });
      out.insert(out.end(), g.begin(), g.begin() + std::min<std::size_t>(g.size(), kPlacementsPerBuilding));
    }
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
  }
  if (f.kind == FrameKind::act_animals && options.size() > 24) {
    std::map<std::pair<int, int>, int> split_seen;
    for (int i = 0; i < static_cast<int>(options.size()); ++i) {
      const Option& o = options[i];
      if (o.head == Head::play_split || o.head == Head::play_display_split) {
        if (++split_seen[{static_cast<int>(o.head), int{o.a[0]}}] > 2) continue;
      }
      out.push_back(i);
    }
    return out;
  }
  bool turn = f.kind == FrameKind::turn || f.kind == FrameKind::extra_action;
  int owner = f.kind == FrameKind::extra_action ? f.d[fd::extra_owner] : f.player;
  for (int i = 0; i < static_cast<int>(options.size()); ++i) {
    const Option& o = options[i];
    if (turn && o.head == Head::act && o.a[1] > 1 && card_strength(s, owner, o.a[0]) + o.a[1] != kProjectStrength) {
      continue;
    }
    out.push_back(i);
  }
  return out;
}

const Option& passive_option(const std::vector<Option>& options) {
  for (const Option& o : options) {
    if (o.head == Head::done || o.head == Head::skip || o.head == Head::no) return o;
  }
  return options.front();
}

void finish_passively(State& s, Chance& ch) {
  for (int limit = kPassiveLimit; !s.over && s.top().kind != FrameKind::turn && limit; --limit) {
    step(s, passive_option(legal_options(s)), ch);
  }
}

double value_after(const State& s, const Option& o, int p, int depth, const GreedyWeights& w, Chance& ch) {
  State clone = s;
  step(clone, o, ch);
  bool same_turn_bonus = (o.head == Head::gray_tile || o.head == Head::hand_boost || o.head == Head::unstore) &&
                         !clone.over && clone.top().kind == FrameKind::turn && clone.top().player == p;
  if (depth && !clone.over && clone.top().player == p && (clone.top().kind != FrameKind::turn || same_turn_bonus)) {
    std::vector<Option> follow = legal_options(clone);
    std::vector<int> keep = shortlist(clone, follow, w.legacy_eval);
    if (same_turn_bonus) {
      keep.erase(std::remove_if(keep.begin(), keep.end(),
                                [&](int i) {
                                  Head h = follow[i].head;
                                  return h == Head::gray_tile || h == Head::hand_boost || h == Head::unstore;
                                }),
                 keep.end());
    }
    if (keep.size() > kFollowWidth) keep.resize(kFollowWidth);
    if (keep.size() > 1) {
      double best = -std::numeric_limits<double>::infinity();
      for (int i : keep) best = std::max(best, value_after(clone, follow[i], p, depth - 1, w, ch));
      return best;
    }
  }
  finish_passively(clone, ch);
  return greedy_evaluate(clone, p, w);
}

double keep_value(const State& s, int p, const Option& o, const GreedyWeights& w) {
  double v = 0.0;
  for (int i = 0; i < o.n; ++i) {
    PlayGain g = play_gain(s, p, o.a[i], 1.0, w);
    v += std::max(0.0, g.gain) * (g.playable ? 1.0 : 0.3);
  }
  return v;
}

}  // namespace

double greedy_evaluate(const State& s, int p, const GreedyWeights& w) {
  const Player& pl = s.players[p];
  double left = 1.0 - progress(s);
  double value = track_value(pl);
  auto [appeal, conservation] = endgame_points(s, p);
  value += (appeal + w.conservation * conservation) * (1.0 - 0.5 * left);
  value += (appeal_income(pl.appeal) * w.income + pl.zoo.kiosk_income() * w.kiosk_income) * kBreaksPerGame * left;

  value += hand_value(s, p, left, w) + w.money * std::min<int>(pl.money, kMoneyWorking);
  value += w.spare_money * std::min(std::max(pl.money - kMoneyWorking, 0), kMoneySpare);

  value += pl.xtokens * w.xtoken;
  value += (w.reputation * std::min(pl.reputation - 1, 8) + w.reputation_high * std::max(pl.reputation - 9, 0)) * left;
  double upgraded = 0.0;
  for (int a = 0; a < kNumActions; ++a) {
    if (pl.is_upgraded(a)) upgraded += kUpgradeWeight[a];
  }
  value += upgraded * (w.upgrade * left + 0.5);
  value += (diminishing(w.worker, pl.workers - 1, w.decay) + diminishing(w.partner, pl.n_partner_zoos, w.decay) +
            diminishing(w.university, pl.n_universities, w.decay)) *
           left;
  double slots = 0.0;
  for (int i = 0; i < kNumActions; ++i) slots += kSlotWeight[pl.slots[i]] * i;
  value += slots * w.slot;
  double lasting = 0.0;
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    if (is_sponsor(pl.zoo_cards[i])) lasting += sponsor_lasting(pl.zoo_cards[i], w);
  }
  value += lasting * left;

  if (w.legacy_eval) {
    std::vector<CardIdx> playable_animals;
    for (CardIdx c : pl.hand_cards()) {
      if (is_animal(c) && unmet_requirements(pl, c) == 0) playable_animals.push_back(c);
    }
    for (int b = 0; b < pl.zoo.n_buildings; ++b) {
      const Building& bd = pl.zoo.buildings[b];
      if (bd.kind == BuildingKind::kEnclosure && !bd.occupied) {
        bool fits = std::any_of(playable_animals.begin(), playable_animals.end(),
                                [&](CardIdx c) { return houses_standard(pl, c, b); });
        double share = fits ? 1.0 : w.idle_enclosure;
        value += kBuildCostPerSpace * bd.size * w.money * share + (fits ? 0.3 : 0.0);
      } else if (is_special(bd.kind) || (bd.kind == BuildingKind::kUnique && bd.name == card_by_id(279))) {
        double share = w.idle_enclosure;
        if (s.marine_worlds && (is_aquarium(bd.kind) || bd.name == card_by_id(279)) && bd.size > bd.used) {
          bool has_sea = std::any_of(playable_animals.begin(), playable_animals.end(),
                                     [](CardIdx c) { return card(c).tags[kIcon_sea_animal] > 0; });
          if (has_sea) share = 0.85;
        }
        value += kBuildCostPerSpace * (bd.size - bd.used) * w.money * share;
      }
    }
  } else {
    bool has_ignore3 = s.marine_worlds && ((pl.gray_tiles & (1u << kGrayIgnore3)) != 0);
    std::vector<CardIdx> playable_animals;
    for (CardIdx c : pl.hand_cards()) {
      if (!is_animal(c)) continue;
      if (sr::requirements_ok(s, p, c) || (has_ignore3 && unmet_requirements(s, p, c) <= 3)) {
        playable_animals.push_back(c);
      }
    }
    auto animal_req_spaces = [](CardIdx c) {
      const CardDef& d = card(c);
      if (d.enc_standard > 0) return static_cast<int>(d.enc_standard);
      if (d.n_special > 0) {
        if (d.special[0].kind == SpecialKind::kAquarium) return d.special[0].size >= 3 ? 5 : 2;
        if (d.special[0].kind == SpecialKind::kPettingZoo) return 3;
        return std::max<int>(1, static_cast<int>(d.special[0].size));
      }
      return 1;
    };
    std::stable_sort(playable_animals.begin(), playable_animals.end(), [&](CardIdx a, CardIdx b) {
      return animal_req_spaces(a) > animal_req_spaces(b);
    });

    const int nb = pl.zoo.n_buildings;
    std::vector<bool> std_claimed(nb, false);
    std::vector<int> spec_rem(nb, 0);
    std::vector<int> backed_spaces(nb, 0);
    std::vector<int> fits_count(nb, 0);
    for (int b = 0; b < nb; ++b) {
      const Building& bd = pl.zoo.buildings[b];
      if (is_special(bd.kind) || is_aquarium(bd)) {
        spec_rem[b] = std::max<int>(0, effective_capacity(pl, bd) - bd.used);
      }
    }

    for (CardIdx c : playable_animals) {
      const CardDef& d = card(c);
      std::vector<Housing> hs = housings(pl, c);
      // If a flock animal can already join an occupied herbivore enclosure, it needs no empty enclosure.
      bool can_flock_now = std::any_of(hs.begin(), hs.end(), [&](const Housing& h) {
        return h.n_split == 0 && h.spaces == 0 && h.building >= 0 && h.building < nb &&
               pl.zoo.buildings[h.building].occupied;
      });
      if (can_flock_now) continue;

      int best_h = -1;
      int best_slack = std::numeric_limits<int>::max();
      for (int hi = 0; hi < static_cast<int>(hs.size()); ++hi) {
        const Housing& h = hs[hi];
        if (h.n_split >= 2) {
          bool ok = true;
          int slack = 0;
          for (int k = 0; k < h.n_split; ++k) {
            int sb = h.split_b[k];
            if (sb < 0 || sb >= nb || spec_rem[sb] < h.split_u[k]) {
              ok = false;
              break;
            }
            slack += spec_rem[sb] - h.split_u[k];
          }
          if (ok && slack + 10 < best_slack) {
            best_slack = slack + 10;
            best_h = hi;
          }
          continue;
        }
        int b = h.building;
        if (b < 0 || b >= nb) continue;
        const Building& bd = pl.zoo.buildings[b];
        if (bd.kind == BuildingKind::kEnclosure && h.spaces == 0) {
          if (bd.occupied || std_claimed[b]) continue;
          int req = std::max<int>(1, static_cast<int>(d.enc_standard));
          int slack = std::max<int>(0, effective_capacity(pl, bd) - req);
          if (slack < best_slack) {
            best_slack = slack;
            best_h = hi;
          }
        } else if (is_special(bd.kind) || is_aquarium(bd)) {
          if (effective_capacity(pl, bd) <= bd.used || spec_rem[b] < h.spaces) continue;
          int slack = d.enc_standard < 0 ? 0 : std::max<int>(0, h.spaces);
          if (slack < best_slack) {
            best_slack = slack;
            best_h = hi;
          }
        }
      }
      if (best_h < 0) continue;
      const Housing& chosen = hs[best_h];
      if (chosen.n_split >= 2) {
        for (int k = 0; k < chosen.n_split; ++k) {
          int sb = chosen.split_b[k];
          const Building& bd = pl.zoo.buildings[sb];
          int u = chosen.split_u[k];
          int credit = (bd.used == 0 && backed_spaces[sb] == 0) ? std::max<int>(2, u) : u;
          backed_spaces[sb] = std::min<int>(effective_capacity(pl, bd) - bd.used, backed_spaces[sb] + credit);
          spec_rem[sb] -= u;
          if (k == 0) ++fits_count[sb];
        }
      } else {
        int b = chosen.building;
        const Building& bd = pl.zoo.buildings[b];
        if (bd.kind == BuildingKind::kEnclosure && chosen.spaces == 0) {
          std_claimed[b] = true;
          int req = std::max<int>(1, static_cast<int>(d.enc_standard));
          // Allow +1 slack without penalty (for bonus/terrain reach); discount larger oversize.
          backed_spaces[b] = std::min<int>(effective_capacity(pl, bd), req + 1);
          fits_count[b] = 1;
        } else {
          int credit = chosen.spaces;
          if (d.enc_standard > 0) {
            credit = d.enc_standard;
          } else if (is_aquarium(bd)) {
            credit = (bd.used == 0 && backed_spaces[b] == 0) ? (chosen.spaces >= 3 ? 5 : 2) : chosen.spaces;
          } else if (bd.kind == BuildingKind::kPettingZoo) {
            credit = (bd.used == 0 && backed_spaces[b] == 0) ? 3 : chosen.spaces;
          }
          backed_spaces[b] = std::min<int>(effective_capacity(pl, bd) - bd.used, backed_spaces[b] + credit);
          spec_rem[b] -= chosen.spaces;
          ++fits_count[b];
        }
      }
    }

    for (int b = 0; b < nb; ++b) {
      const Building& bd = pl.zoo.buildings[b];
      const int cap = effective_capacity(pl, bd);
      if (bd.kind == BuildingKind::kEnclosure && !bd.occupied) {
        int backed = backed_spaces[b];
        int idle = std::max<int>(0, cap - backed);
        value += kBuildCostPerSpace * w.money * (backed + idle * w.idle_enclosure) + (fits_count[b] ? 0.3 : 0.0);
      } else if ((is_special(bd.kind) || is_aquarium(bd)) && cap > bd.used) {
        int rem = cap - bd.used;
        int backed = std::min<int>(rem, backed_spaces[b]);
        int idle = rem - backed;
        value += kBuildCostPerSpace * w.money * (backed + idle * w.idle_enclosure) +
                 0.3 * std::min<int>(fits_count[b], 2);
      }
    }

    int pavilions = pl.zoo.count(BuildingKind::kPavilion);
    if (pavilions > 0) {
      int animals_played = pl.n_rescued;
      for (int i = 0; i < pl.n_zoo_cards; ++i) {
        if (is_animal(pl.zoo_cards[i])) ++animals_played;
      }
      double pav_pen = 0.0;
      for (int i = 0; i < pavilions; ++i) {
        // Pavilions #1-#2 are normal Build II / bonus filler; #3+ clog the map and burn tempo.
        double step_pen = i == 0 ? w.pavilion_penalty
                                 : (i == 1 ? w.pavilion_penalty + 0.25
                                           : w.pavilion_penalty + 0.35 + w.pavilion_penalty_step * (i - 1));
        pav_pen += std::min(w.pavilion_penalty_cap, step_pen);
      }
      if (pavilions > animals_played + 2) {
        pav_pen += 0.65 * (pavilions - animals_played - 2);
      } else if (animals_played == 0 && pavilions >= 2) {
        pav_pen += 0.65 * (pavilions - 1);
      }
      value -= pav_pen * left;
    }
  }

  if (s.marine_worlds) {
    // Reef Dweller compounding engine bonus
    int reefs = count_reef_dwellers(pl);
    if (reefs > 0) value += 0.7 * reefs * (reefs + 1) * 0.5 * left;
    // Unspent gray one-time bonus tiles (and active pre-turn flags)
    if (pl.gray_tiles & (1u << kGraySponsor)) value += 2.2;
    if ((pl.gray_tiles & (1u << kGrayIgnore3)) || (s.current == p && s.ignore3_active)) value += 2.5;
    if (pl.gray_tiles & (1u << kGrayExtraShift)) value += 2.4;
    if ((pl.gray_tiles & (1u << kGrayWildIcon)) || (s.current == p && s.wild_icon_active)) value += 3.0;
    if (pl.hand_plus1) value += 1.6 * left;
    if (pl.has_new_university()) value += 0.8 * left;
    if (s.rep_bonus_tile >= 0 && pl.reputation >= 12) value += 0.5 * (pl.reputation - 11);
  }

  if (s.end_by == p || (s.end_by < 0 && pl.victory_points() >= 0)) {
    int best_other = std::numeric_limits<int>::min();
    for (int q = 0; q < kPlayers; ++q) {
      if (q != p) best_other = std::max(best_other, s.players[q].victory_points());
    }
    value += pl.victory_points() >= best_other ? 3 : -4;  // only end the game when ahead
  }
  return value;
}

namespace {

// bot.GreedyBot.choose's valuation of each option (-inf for options it does not search).
std::vector<double> greedy_values(const State& s, int p, const std::vector<Option>& options, const GreedyWeights& w,
                                  std::mt19937_64& rng) {
  std::vector<double> value(options.size(), -std::numeric_limits<double>::infinity());
  const Frame& f = s.top();
  if (f.kind == FrameKind::setup_keep) {
    for (std::size_t i = 0; i < options.size(); ++i) value[i] = keep_value(s, p, options[i], w);
    return value;
  }
  if (f.kind == FrameKind::setup_draft) {
    for (std::size_t i = 0; i < options.size(); ++i) value[i] = draft_option_value(s.players[p], options[i], w.legacy_eval);
    return value;
  }
  SearchChance chance(rng);
  std::uniform_real_distribution<double> jitter(0.0, 0.01);
  int depth = f.kind == FrameKind::turn || f.kind == FrameKind::extra_action ? 2 : 1;
  std::vector<int> keep = shortlist(s, options, w.legacy_eval);
  if (keep.empty()) throw std::logic_error("arknova greedy: shortlist dropped every option");
  for (int i : keep) value[i] = value_after(s, options[i], p, depth, w, chance) + jitter(rng);
  return value;
}

// ---- LookaheadBot ---------------------------------------------------------------------

// bot._one_of_each groups options by their Python key minus a trailing int or cell tuple.
std::string kind_key(const State& s, const Option& o) {
  std::string key = option_to_json(s, o);
  std::size_t last_comma = std::string::npos;
  int depth = 0, elements = 1;
  bool in_string = false;
  for (std::size_t i = 0; i < key.size(); ++i) {
    char c = key[i];
    if (in_string) {
      if (c == '\\') ++i;
      else if (c == '"') in_string = false;
    } else if (c == '"') {
      in_string = true;
    } else if (c == '[') {
      ++depth;
    } else if (c == ']') {
      --depth;
    } else if (c == ',' && depth == 1) {
      last_comma = i;
      ++elements;
    }
  }
  if (elements < 2) return key;
  char first = key[last_comma + 1];
  bool drop = first == '[' || first == '-' || (first >= '0' && first <= '9');
  return drop ? key.substr(0, last_comma) + "]" : key;
}

// _turn_options as indices into `options`: each action card at base strength, boosted to strength
// 5 with X-tokens when it has them (one X-token also when that is the only way to use the card),
// one X-token action. All of them when the filter keeps none.
std::vector<int> turn_option_indices(const State& s, const std::vector<Option>& options) {
  const Frame& f = s.top();
  int owner = f.kind == FrameKind::extra_action ? f.d[fd::extra_owner] : f.player;
  std::vector<bool> usable(kNumActions, false);
  for (const Option& o : options) {
    if (o.head == Head::act && o.a[1] == 0) usable[o.a[0]] = true;
  }
  std::vector<int> kept;
  bool x_taken = false;
  for (int i = 0; i < static_cast<int>(options.size()); ++i) {
    const Option& o = options[i];
    if (o.head == Head::act) {
      int spent = o.a[1];
      bool reaches_five = spent && card_strength(s, owner, o.a[0]) + spent == kProjectStrength;
      if (spent == 0 || reaches_five || (spent == 1 && !usable[o.a[0]])) kept.push_back(i);
    } else if (o.head == Head::xtoken) {
      if (!x_taken) kept.push_back(i);
      x_taken = true;
    } else {
      kept.push_back(i);
    }
  }
  if (kept.empty()) {
    for (int i = 0; i < static_cast<int>(options.size()); ++i) kept.push_back(i);
  }
  return kept;
}

class Lookahead {
 public:
  Lookahead(const LookaheadConfig& cfg, const GreedyWeights& w, Chance& ch) : cfg_(cfg), w_(w), ch_(ch) {}

  // Value of each candidate: the best final beam line starting with it (-inf for candidates the
  // filter or the beam dropped). At a turn decision the filter is _turn_options; at a later step
  // of the mover's own turn it is the shortlist, and the line first completes the current turn.
  std::vector<double> plan_candidates(const State& base, int p, const std::vector<Option>& candidates) {
    FrameKind k = base.top().kind;
    std::vector<int> kept = k == FrameKind::turn || k == FrameKind::extra_action
                                ? turn_option_indices(base, candidates)
                                : shortlist(base, candidates, w_.legacy_eval);
    if (kept.empty()) throw std::logic_error("arknova lookahead: no candidate survived the filter");
    std::vector<Option> roots;
    for (int i : kept) roots.push_back(candidates[i]);
    std::vector<double> best = plan(base, p, roots);
    std::vector<double> out(candidates.size(), -std::numeric_limits<double>::infinity());
    for (std::size_t r = 0; r < kept.size(); ++r) out[kept[r]] = best[r];
    return out;
  }

 private:
  // Best final beam value per root option (-inf for roots the beam dropped).
  std::vector<double> plan(const State& base, int p, const std::vector<Option>& roots) {
    struct Line {
      double value;
      long long order;
      State s;
      int root;
    };
    auto by_value = [](const Line& a, const Line& b) {
      return a.value != b.value ? a.value > b.value : a.order < b.order;
    };
    auto prune_beam = [&](std::vector<Line>& lines) {
      std::stable_sort(lines.begin(), lines.end(), by_value);
      if (static_cast<int>(lines.size()) <= cfg_.width) return;
      const int cap = cfg_.max_per_root < 0
                          ? cfg_.width
                          : (cfg_.max_per_root > 0 ? cfg_.max_per_root : std::max(2, cfg_.width - 2));
      if (cap >= cfg_.width || roots.size() < 2) {
        lines.resize(cfg_.width);
        return;
      }
      std::vector<int> counts(roots.size(), 0);
      std::vector<Line> kept;
      std::vector<Line> overflow;
      kept.reserve(cfg_.width);
      overflow.reserve(cfg_.width);
      for (Line& line : lines) {
        if (static_cast<int>(kept.size()) < cfg_.width && counts[line.root] < cap) {
          ++counts[line.root];
          kept.push_back(std::move(line));
        } else if (static_cast<int>(overflow.size()) < cfg_.width) {
          overflow.push_back(std::move(line));
        }
      }
      for (std::size_t i = 0; i < overflow.size() && static_cast<int>(kept.size()) < cfg_.width; ++i) {
        kept.push_back(std::move(overflow[i]));
      }
      std::stable_sort(kept.begin(), kept.end(), by_value);
      lines = std::move(kept);
    };
    std::vector<Line> beam;
    {
      State start = base;
      auto lines = turns_from(start, p, &roots);
      for (std::size_t i = 0; i < lines.size(); ++i) {
        beam.push_back({greedy_evaluate(lines[i].first, p, w_), static_cast<long long>(i), std::move(lines[i].first),
                        lines[i].second});
      }
    }
    prune_beam(beam);
    for (int d = 1; d < cfg_.depth; ++d) {
      std::vector<Line> reached;
      for (Line& line : beam) {
        if (line.s.over || line.s.stack_n <= 0 || line.s.top().kind != FrameKind::turn ||
            (line.s.end_by >= 0 && (line.s.end_by == p || line.s.final_turns <= 0))) {
          reached.push_back(std::move(line));
          continue;
        }
        if (line.s.top().player != p) {  // opponents are passive in the search
          line.s.stack[line.s.stack_n - 1].player = static_cast<std::int8_t>(p);
          line.s.current = static_cast<std::int8_t>(p);
          line.s.players[p].hand_boost = kBoostFree;
        }
        auto lines = turns_from(line.s, p, nullptr);
        for (std::size_t j = 0; j < lines.size(); ++j) {
          reached.push_back({greedy_evaluate(lines[j].first, p, w_), line.order * 1000 + static_cast<long long>(j),
                             std::move(lines[j].first), line.root});
        }
      }
      prune_beam(reached);
      beam = std::move(reached);
    }
    std::vector<double> best(roots.size(), -std::numeric_limits<double>::infinity());
    for (const Line& line : beam) best[line.root] = std::max(best[line.root], line.value);
    return best;
  }

  std::vector<Option> turn_options(State& s) {
    std::vector<Option> options = legal_options(s);
    std::vector<Option> kept;
    for (int i : turn_option_indices(s, options)) kept.push_back(options[i]);
    return kept;
  }

  // _one_of_each: the best option of each kind, the `variants` best kinds.
  std::vector<Option> one_of_each(const State& s, int p, const std::vector<Option>& options) {
    std::vector<std::string> order;
    std::map<std::string, std::vector<int>> groups;
    for (int i = 0; i < static_cast<int>(options.size()); ++i) {
      std::string k = kind_key(s, options[i]);
      auto [it, fresh] = groups.try_emplace(k);
      if (fresh) order.push_back(k);
      it->second.push_back(i);
    }
    std::vector<std::pair<double, int>> scored;
    for (const std::string& k : order) {
      const std::vector<int>& g = groups[k];
      double best = -std::numeric_limits<double>::infinity();
      int best_i = -1;
      for (std::size_t j = 0; j < std::min<std::size_t>(g.size(), 6); ++j) {
        double v = value_after(s, options[g[j]], p, 0, w_, ch_);
        if (best_i < 0 || v > best) best = v, best_i = g[j];
      }
      scored.push_back({best, best_i});
    }
    std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Option> out;
    for (std::size_t i = 0; i < scored.size() && static_cast<int>(i) < cfg_.variants; ++i) {
      out.push_back(options[scored[i].second]);
    }
    return out;
  }

  // _finish_turn: p's later steps by the best of `follow` shortlisted options, others passive.
  void finish_turn(State& s, int p) {
    for (int limit = kPassiveLimit; !s.over && s.top().kind != FrameKind::turn && limit; --limit) {
      std::vector<Option> options = legal_options(s);
      if (s.top().player == p && options.size() > 1) {
        std::vector<int> keep = shortlist(s, options, w_.legacy_eval);
        if (keep.empty()) throw std::logic_error("arknova lookahead: shortlist dropped every option");
        if (static_cast<int>(keep.size()) > cfg_.follow) keep.resize(cfg_.follow);
        int best_i = -1;
        double best = 0.0;
        for (int i : keep) {
          double v = value_after(s, options[i], p, 0, w_, ch_);
          if (best_i < 0 || v > best) best = v, best_i = i;
        }
        step(s, options[best_i], ch_);
      } else {
        step(s, passive_option(options), ch_);
      }
    }
  }

  // _turns_from: ways to play p's whole turn, as (position after it, index of its first option
  // in `roots`). With `roots` null the first options are _turn_options and the index is unused.
  std::vector<std::pair<State, int>> turns_from(State& s, int p, const std::vector<Option>* roots) {
    std::vector<Option> firsts = roots ? *roots : turn_options(s);
    std::vector<std::pair<State, int>> lines;
    for (int r = 0; r < static_cast<int>(firsts.size()); ++r) {
      State first = s;
      step(first, firsts[r], ch_);
      std::vector<State> branches;
      bool same_turn_bonus = (firsts[r].head == Head::gray_tile || firsts[r].head == Head::hand_boost ||
                              firsts[r].head == Head::unstore) &&
                             !first.over && first.top().kind == FrameKind::turn && first.top().player == p;
      if (same_turn_bonus) {
        std::vector<Option> nexts = turn_options(first);
        for (const Option& x : nexts) {
          if (x.head == Head::gray_tile || x.head == Head::hand_boost || x.head == Head::unstore) continue;
          branches.push_back(first);
          step(branches.back(), x, ch_);
        }
      } else if (!first.over && first.top().kind != FrameKind::turn && first.top().player == p) {
        std::vector<Option> all = legal_options(first);
        std::vector<int> keep = shortlist(first, all, w_.legacy_eval);
        if (keep.size() > 1) {
          std::vector<Option> follow;
          for (int i : keep) follow.push_back(all[i]);
          for (const Option& x : one_of_each(first, p, follow)) {
            branches.push_back(first);
            step(branches.back(), x, ch_);
          }
        }
      }
      if (branches.empty()) branches.push_back(std::move(first));
      for (State& b : branches) {
        finish_turn(b, p);
        lines.emplace_back(std::move(b), r);
      }
    }
    return lines;
  }

  const LookaheadConfig& cfg_;
  const GreedyWeights& w_;
  Chance& ch_;
};

// ---- Monte Carlo rollouts -----------------------------------------------------------------

constexpr int kRolloutLimit = 5000;  // decisions in one rollout
constexpr double kWinBonus = 5.0;

double outcome(const State& s, int p, const GreedyWeights& w) {
  const int o = 1 - p;
  if (s.over) {
    const int d = s.scores[p] - s.scores[o];
    return d + (d > 0 ? kWinBonus : d < 0 ? -kWinBonus : 0.0);
  }
  return greedy_evaluate(s, p, w) - greedy_evaluate(s, o, w);
}

// Plays `first` for p, then everyone's decisions by greedy until p's turn after `replies` opponent
// turns, or to the end once the game end is triggered.
double rollout(State& s, const Option& first, int p, int replies, const GreedyWeights& w, std::mt19937_64& rng) {
  SearchChance chance(rng);
  step(s, first, chance);
  int turns_left = 2 * replies - 1;
  for (int n = 0; !s.over; ++n) {
    if (n == kRolloutLimit) throw std::logic_error("arknova monte carlo: rollout exceeded the decision limit");
    if (s.top().kind == FrameKind::turn && s.end_by < 0) {
      if (turns_left == 0) break;
      --turns_left;
    }
    std::vector<Option> options = legal_options(s);
    if (options.size() == 1) {
      step(s, options.front(), chance);
      continue;
    }
    std::vector<double> v = greedy_values(s, s.top().player, options, w, rng);
    step(s, options[std::max_element(v.begin(), v.end()) - v.begin()], chance);
  }
  return outcome(s, p, w);
}

// Rollout mean plus prior_weight times the beam value of the best options the beam kept; the rest
// keep -inf. The beam's values unchanged when it kept fewer than two.
std::vector<double> rollout_values(const State& s, const IGameState& masked_state, const IBeliefTracker& tracker,
                                   int p, const std::vector<Option>& options, const std::vector<double>& beam,
                                   const MonteCarloConfig& cfg, const GreedyWeights& w, std::mt19937_64& rng,
                                   std::chrono::steady_clock::time_point started) {
  std::vector<int> order;
  for (int i = 0; i < static_cast<int>(options.size()); ++i) {
    if (std::isfinite(beam[i])) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return beam[a] > beam[b]; });
  if (static_cast<int>(order.size()) > cfg.candidates) order.resize(cfg.candidates);
  if (order.size() < 2) return beam;

  (void)s;
  const auto& masked = checked_cast<const ArknovaState>(masked_state);
  const State& ms = masked.synced_core();
  std::vector<std::string> keys;
  for (int i : order) keys.push_back(option_to_json(ms, options[i]));
  std::vector<double> total(order.size(), 0.0);
  std::vector<int> counts(order.size(), 0);
  int done = 0;
  for (; done < cfg.rollouts; ++done) {
    if (done && cfg.seconds > 0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() >= cfg.seconds) {
      break;
    }
    const std::uint64_t seed = rng();
    std::mt19937_64 world_rng(seed);
    auto world_ptr = masked_state.clone_state();
    tracker.randomize_unseen(*world_ptr, p, world_rng);
    const State& world = checked_cast<ArknovaState>(*world_ptr).synced_core();
    State probe = world;
    std::map<std::string, Option> legal;
    for (const Option& o : legal_options(probe)) legal.emplace(option_to_json(world, o), o);
    for (std::size_t c = 0; c < order.size(); ++c) {
      auto it = legal.find(keys[c]);
      if (it == legal.end()) {
        total[c] += greedy_evaluate(world, p, w);
      } else {
        State line = world;
        std::mt19937_64 line_rng(seed);
        total[c] += rollout(line, it->second, p, cfg.replies, w, line_rng);
      }
      ++counts[c];
    }
  }
  std::vector<double> out(options.size(), -std::numeric_limits<double>::infinity());
  for (std::size_t c = 0; c < order.size(); ++c) {
    out[order[c]] = (counts[c] > 0 ? total[c] / counts[c] : 0.0) + cfg.prior_weight * beam[order[c]];
  }
  return out;
}

// Samples one world for the mover, values the options under the current atom prefix with
// `values(state, mover, options, rng)`, and scores each legal atom by its best option.
template <class Values>
HeuristicResult score_atoms(IGameState& masked_state, const IBeliefTracker* tracker, const IGameRules& rules,
                            std::uint64_t rng_seed, const char* who, Values values) {
  if (!tracker) throw std::logic_error(std::string(who) + ": needs the belief tracker to sample a world");
  std::mt19937_64 rng(rng_seed);
  auto world_ptr = masked_state.clone_state();
  auto& world = checked_cast<ArknovaState>(*world_ptr);
  const int p = world.current_player();
  tracker->randomize_unseen(world, p, rng);

  const auto& masked = checked_cast<const ArknovaState>(masked_state);
  const State& ms = masked.synced_core();
  const bool search_pet = ms.stack_n > 0 && ms.top().kind == FrameKind::ab_search_pet;

  HeuristicResult out;
  out.actions = rules.legal_actions(search_pet ? masked_state : world);
  if (out.actions.empty()) throw std::logic_error(std::string(who) + ": no legal actions");
  out.scores.assign(out.actions.size(), 0.0);
  if (out.actions.size() == 1) return out;

  const ArknovaState& opt_state = search_pet ? masked : world;
  Decision d = current_decision(opt_state);
  const std::size_t k = opt_state.prefix.size();
  std::vector<Option> options;
  std::vector<ActionId> next_atom;
  for (std::size_t i = 0; i < d.options.size(); ++i) {
    if (d.atoms[i].size() > k && atom_prefix_matches(d.atoms[i], opt_state.prefix)) {
      options.push_back(d.options[i]);
      next_atom.push_back(d.atoms[i][k]);
    }
  }
  std::vector<double> value = values(world.synced_core(), p, options, rng);

  double lowest = std::numeric_limits<double>::infinity();
  for (double v : value) {
    if (std::isfinite(v)) lowest = std::min(lowest, v);
  }
  if (!std::isfinite(lowest)) throw std::logic_error(std::string(who) + ": no option was valued");
  for (std::size_t j = 0; j < out.actions.size(); ++j) {
    double best = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < options.size(); ++i) {
      if (next_atom[i] == out.actions[j]) best = std::max(best, value[i]);
    }
    out.scores[j] = std::isfinite(best) ? best : lowest - 1.0;
  }
  return out;
}

}  // namespace

HeuristicResult ArknovaGreedyHeuristic::pick(IGameState& masked_state, const IBeliefTracker* tracker,
                                             const IGameRules& rules, std::uint64_t rng_seed) const {
  return score_atoms(masked_state, tracker, rules, rng_seed, "arknova greedy",
                     [this](const State& s, int p, const std::vector<Option>& options, std::mt19937_64& rng) {
                       return greedy_values(s, p, options, w_, rng);
                     });
}

HeuristicResult ArknovaLookaheadHeuristic::pick(IGameState& masked_state, const IBeliefTracker* tracker,
                                                const IGameRules& rules, std::uint64_t rng_seed) const {
  return score_atoms(masked_state, tracker, rules, rng_seed, "arknova lookahead",
                     [this](const State& s, int p, const std::vector<Option>& options, std::mt19937_64& rng) {
                       const Frame& f = s.top();
                       bool own_turn = f.kind == FrameKind::turn || (s.current == p && f.player == p);
                       if (f.kind == FrameKind::setup_keep || f.kind == FrameKind::setup_draft || !own_turn) {
                         return greedy_values(s, p, options, w_, rng);
                       }
                       SearchChance chance(rng);
                       return Lookahead(cfg_, w_, chance).plan_candidates(s, p, options);
                     });
}

HeuristicResult ArknovaMonteCarloHeuristic::pick(IGameState& masked_state, const IBeliefTracker* tracker,
                                                 const IGameRules& rules, std::uint64_t rng_seed) const {
  const auto started = std::chrono::steady_clock::now();
  return score_atoms(masked_state, tracker, rules, rng_seed, "arknova monte carlo",
                     [&](const State& s, int p, const std::vector<Option>& options, std::mt19937_64& rng) {
                       const Frame& f = s.top();
                       bool own_turn = f.kind == FrameKind::turn || (s.current == p && f.player == p);
                       if (f.kind == FrameKind::setup_keep || f.kind == FrameKind::setup_draft || !own_turn) {
                         return greedy_values(s, p, options, w_, rng);
                       }
                       SearchChance chance(rng);
                       std::vector<double> beam = Lookahead(cfg_.beam, w_, chance).plan_candidates(s, p, options);
                       return rollout_values(s, masked_state, *tracker, p, options, beam, cfg_, w_, rng, started);
                     });
}

}  // namespace board_ai::arknova
