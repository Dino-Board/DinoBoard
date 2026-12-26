// Association action: reputation, partner zoos, universities, conservation projects and
// donations (ark-nova-ai arknova/actions/association.py).
//
// Side I performs one task. Side II performs several tasks of different types whose values sum to
// at most the strength, then may donate once.

#include <algorithm>

#include "arknova_internal.h"

namespace board_ai::arknova {

int workers_needed(const Player& pl, int task) {
  int out = pl.workers_out[task];
  int need = out == 0 ? 1 : out == 1 ? 2 : -1;
  if (need < 0) return -1;
  return pl.active_workers() >= need ? need : -1;
}

namespace {

// ---- projects ---------------------------------------------------------------------

int project_count(const Player& pl, ProjIcon icon) {
  IconCounts have = icons(pl);
  if (icon == ProjIcon::kPIconAllAnimals) {
    int n = 0;
    for (int k = 0; k < kNumAnimalCategories; ++k) n += have[k] > 0;
    if (pl.marine_worlds && have[kIcon_sea_animal] > 0) ++n;
    return n;
  }
  if (icon == ProjIcon::kPIconAllContinents) {
    int n = 0;
    for (int k = 0; k < kNumContinents; ++k) n += have[kContinentIcon0 + k] > 0;
    return n;
  }
  if (icon == ProjIcon::kPIconAnimalSize2 || icon == ProjIcon::kPIconAnimalSize4) {
    int n = 0;
    for (int i = 0; i < pl.n_zoo_cards; ++i) {
      CardIdx c = pl.zoo_cards[i];
      if (!is_animal(c)) continue;
      int size = card(c).size;
      n += icon == ProjIcon::kPIconAnimalSize2 ? size <= 2 : size >= 4;
    }
    return n;
  }
  return have[project_icon(icon)];
}

bool breed_ok(const Player& pl, ProjIcon icon) {
  Icon want = project_icon(icon);
  for (int i = 0; i < pl.n_zoo_cards; ++i) {
    CardIdx c = pl.zoo_cards[i];
    if (!is_animal(c) || !card(c).tags[want]) continue;
    for (int k = 0; k < kNumContinents; ++k) {
      if ((card(c).continents >> k & 1) && pl.has_partner_zoo(k)) return true;
    }
  }
  return false;
}

struct Extra {
  int kind;
  CardIdx card;
};

std::vector<Extra> slot_extras(const State& s, int p, CardIdx project, int slot_index) {
  const Player& pl = s.players[p];
  const CardDef& pj = card(project);
  std::vector<Extra> out;
  switch (pj.proj_category) {
    case ProjCategory::kProjRelease:
      for (CardIdx a : sr::releasable(pl, project, slot_index)) out.push_back({kExtraRelease, a});
      return out;
    case ProjCategory::kProjBreed:
      if (breed_ok(pl, pj.proj_icon)) out.push_back({kExtraNone, kNoCard});
      return out;
    case ProjCategory::kProjBase:
    case ProjCategory::kProjNormal:
    case ProjCategory::kProjPlan: {
      int req = mw::effective_project_slot_req(s, project, slot_index);
      if (req < 0) return out;
      int count = project_count(pl, pj.proj_icon);
      if (pj.proj_category == ProjCategory::kProjBase && s.wild_icon_active) ++count;
      if (count >= req) {
        out.push_back({kExtraNone, kNoCard});
        return out;
      }
      if (pj.proj_category == ProjCategory::kProjBase && count + 1 >= req) {
        for (CardIdx b : sr::breeding_cards(pl)) out.push_back({kExtraToken, b});
      }
      return out;
    }
    default:
      return out;
  }
}

struct SupportChoice {
  int position;
  int token;
  Extra extra;
};

std::vector<SupportChoice> support_choices(const State& s, int p, CardIdx project) {
  const Player& pl = s.players[p];
  const ProjectTokens* taken = s.tokens_of(project);
  const CardDef& pj = card(project);
  std::vector<SupportChoice> out;
  if (pj.proj_category == ProjCategory::kNone) return out;
  bool mine = false;
  if (taken) {
    for (int k = 0; k < 3; ++k) mine |= taken->slot[k] == p;
  }
  if (mine && !(pj.proj_category == ProjCategory::kProjRelease && sr::multi_support_release(pl))) return out;
  for (int k = 0; k < pj.n_slots; ++k) {
    if (taken && taken->slot[k] != -1) continue;
    for (const Extra& e : slot_extras(s, p, project, k)) {
      for (int t = 0; t < kNumMapTokens; ++t) {
        if (pl.tokens[t]) out.push_back({k + 1, t, e});
      }
    }
  }
  return out;
}

Option support_key(Head h, int ref, const SupportChoice& c) {
  Option o = opt(h, ref, c.position, c.token);
  o.n = 5;
  o.a[3] = static_cast<std::int16_t>(c.extra.kind);
  o.a[4] = c.extra.card;
  return o;
}

void project_options(const State& s, int p, bool side2, std::vector<Option>& out) {
  const Player& pl = s.players[p];
  std::vector<CardIdx> in_play(s.base_projects, s.base_projects + s.n_base_projects);
  in_play.insert(in_play.end(), s.projects, s.projects + s.n_projects);
  for (CardIdx pid : in_play) {
    Head h = card(pid).proj_category == ProjCategory::kProjRelease ? Head::release : Head::support;
    for (const SupportChoice& c : support_choices(s, p, pid)) out.push_back(support_key(h, pid, c));
  }
  for (CardIdx cid : pl.hand_cards()) {
    if (!is_project(cid)) continue;
    Head h = card(cid).proj_category == ProjCategory::kProjRelease ? Head::play_release : Head::play_project;
    for (const SupportChoice& c : support_choices(s, p, cid)) out.push_back(support_key(h, cid, c));
  }
  if (side2) {
    for (int index : cards_in_range(s, p)) {
      CardIdx cid = s.display[index];
      if (!is_project(cid) || pl.money < index + 1) continue;
      Head h = card(cid).proj_category == ProjCategory::kProjRelease ? Head::play_release_display : Head::play_project_display;
      for (const SupportChoice& c : support_choices(s, p, cid)) out.push_back(support_key(h, index, c));
    }
  }
}

// ---- tasks ------------------------------------------------------------------------

// Returns total workers needed for `task` at `remaining` strength, or -1 if impossible.
// On MW Association 2 Side II, extra workers may reduce the task value by 2 each.
int task_workers_required(const State& s, int p, int task, int remaining, bool side2, int* cost_out = nullptr) {
  const Player& pl = s.players[p];
  int base_w = workers_needed(pl, task);
  if (base_w < 0) return -1;
  int val = sr::task_value(pl, task);
  int extra_w = 0;
  if (val > remaining) {
    if (!(s.marine_worlds && side2 && action_variant(s, p, kAssociation) == 2)) return -1;
    extra_w = (val - remaining + 1) / 2;
    if (base_w + extra_w > pl.active_workers()) return -1;
  }
  if (cost_out) *cost_out = std::max(0, val - 2 * extra_w);
  return base_w + extra_w;
}

void task_options(const State& s, int p, int remaining, int used, bool side2, std::vector<Option>& out) {
  const Player& pl = s.players[p];
  const int var = s.marine_worlds ? action_variant(s, p, kAssociation) : 0;
  for (int task = 0; task < kNumTasks; ++task) {
    if ((used >> task & 1) || task_workers_required(s, p, task, remaining, side2) < 0) continue;
    if (task == kTaskReputation) {
      // Capped at 9 without Cards II, the task would gain nothing (BGA does not offer it then).
      if (!g_upstream_rules && pl.reputation >= kReputationCapWithoutCardsII && !pl.is_upgraded(kCards)) continue;
      out.push_back(opt(Head::reputation));
    } else if (task == kTaskPartnerZoo) {
      for (int c = 0; c < kNumContinents; ++c) {
        if (can_take_partner_zoo(s, p, c, true)) out.push_back(opt(Head::partner_zoo, c));
      }
    } else if (task == kTaskUniversity) {
      for (int u = 0; u < kNumUniversities; ++u) {
        if (can_take_university(s, p, u, true)) out.push_back(opt(Head::university, u));
      }
    } else {
      project_options(s, p, side2, out);
      // MW Association 2 Side I: may hire an association worker on the Conservation project task.
      if (var == 2 && !side2 && pl.workers < kMaxWorkers) {
        out.push_back(opt(Head::hire_worker));
      }
    }
  }
}

int task_of(Head h) {
  switch (h) {
    case Head::reputation: return kTaskReputation;
    case Head::partner_zoo: return kTaskPartnerZoo;
    case Head::university: return kTaskUniversity;
    case Head::support: case Head::play_project: case Head::play_project_display:
    case Head::release: case Head::play_release: case Head::play_release_display:
    case Head::hire_worker:
      return kTaskProject;
    default: engine_error("act_association: not a task");
  }
}

int donation_cost(const State& s, int p, bool assoc_action = true) {
  int base = s.donations < kNumDonationCosts ? kDonationCosts[s.donations] : kDonationFinalCost;
  if (s.marine_worlds) {
    const Player& pl = s.players[p];
    if (sr::has(pl, 273)) base -= icons(pl)[kIcon_science];
    if (assoc_action && action_variant(s, p, kAssociation) == 3 && is_upgraded(s, p, kAssociation)) {
      base -= pl.xtokens;
    }
  }
  return std::max(0, base);
}

bool can_donate(const State& s, int p, const Frame& f) {
  return f.d[fd::assoc_side2] && f.d[fd::assoc_used] && !f.d[fd::assoc_donated] &&
         s.players[p].money >= donation_cost(s, p, f.d[fd::assoc_strength] > 0);
}

bool can_assoc4_draw(const State& s, int p, const Frame& f) {
  return s.marine_worlds && f.d[fd::assoc_side2] && f.d[fd::assoc_strength] > 0 && f.d[fd::assoc_used] &&
         !f.d[fd::assoc_donated] && action_variant(s, p, kAssociation) == 4;
}

bool anything_possible(const State& s, int p, const Frame& f) {
  std::vector<Option> opts;
  task_options(s, p, f.d[fd::assoc_remaining], f.d[fd::assoc_used], f.d[fd::assoc_side2], opts);
  if (!opts.empty() || can_donate(s, p, f) || can_assoc4_draw(s, p, f)) return true;
  if (s.marine_worlds && !s.wild_icon_active && f.d[fd::assoc_remaining] >= 5 &&
      (s.players[p].gray_tiles & (1u << kGrayWildIcon))) {
    State tmp = s;
    tmp.wild_icon_active = true;
    task_options(tmp, p, f.d[fd::assoc_remaining], f.d[fd::assoc_used], f.d[fd::assoc_side2], opts);
    return !opts.empty();
  }
  return false;
}

bool association_feasible(State& s, int p, int strength) {
  const bool upg = is_upgraded(s, p, kAssociation);
  if (s.marine_worlds && action_variant(s, p, kAssociation) == 4 && !upg && strength >= 5) return true;
  std::vector<Option> opts;
  task_options(s, p, strength, 0, upg, opts);
  if (!opts.empty()) return true;
  if (s.marine_worlds && !s.wild_icon_active && strength >= 5 && (s.players[p].gray_tiles & (1u << kGrayWildIcon))) {
    s.wild_icon_active = true;
    task_options(s, p, strength, 0, upg, opts);
    s.wild_icon_active = false;
    return !opts.empty();
  }
  return false;
}

void association_start(State& s, int p, int strength) {
  int fi = push(s, FrameKind::act_association, p);
  Frame& f = frame(s, fi);
  f.d[fd::assoc_strength] = static_cast<std::int16_t>(strength);
  f.d[fd::assoc_remaining] = static_cast<std::int16_t>(strength);
  f.d[fd::assoc_used] = 0;
  f.d[fd::assoc_donated] = 0;
  f.d[fd::assoc_side2] = is_upgraded(s, p, kAssociation);
}

void association_options(State& s, int fi, std::vector<Option>& out) {
  const Frame& f = frame(s, fi);
  int p = f.player;
  task_options(s, p, f.d[fd::assoc_remaining], f.d[fd::assoc_used], f.d[fd::assoc_side2], out);
  if (s.marine_worlds && !f.d[fd::assoc_side2] && f.d[fd::assoc_used] == 0 && f.d[fd::assoc_strength] >= 5 &&
      action_variant(s, p, kAssociation) == 4) {
    out.push_back(opt(Head::assoc_det));
  }
  if (can_donate(s, p, f)) out.push_back(opt(Head::donate));
  if (can_assoc4_draw(s, p, f)) out.push_back(opt(Head::assoc_draw));
  if (f.d[fd::assoc_used] || out.empty()) out.push_back(opt(Head::done));
}

void put_project_in_play(State& s, CardIdx project) {
  std::copy_backward(s.projects, s.projects + s.n_projects, s.projects + s.n_projects + 1);
  s.projects[0] = project;
  ++s.n_projects;
  ProjectTokens& t = s.project_tokens[s.n_project_tokens++];
  t = ProjectTokens{};
  t.project = project;
  while (s.n_projects > kProjectsAboveBoard) {
    CardIdx gone = s.projects[--s.n_projects];
    for (int i = 0; i < s.n_project_tokens; ++i) {
      if (s.project_tokens[i].project != gone) continue;
      for (int j = i + 1; j < s.n_project_tokens; ++j) s.project_tokens[j - 1] = s.project_tokens[j];
      --s.n_project_tokens;
      break;
    }
    push_discard(s, gone, kDiscardVisPublic);
  }
}

// The task's immediate part (paying, taking the card) happens here; the returned closure-like
// struct holds what happens after the frame bookkeeping, as in Python's _task_effects.
struct TaskEffects {
  Head head = Head::reputation;
  int arg = 0;
  bool played = false;
  CardIdx project = kNoCard;
  int position = 0, token = 0;
  CardIdx release = kNoCard;
};

TaskEffects task_effects(State& s, int p, const Option& o) {
  TaskEffects e;
  e.head = o.head;
  if (o.head == Head::reputation || o.head == Head::hire_worker) return e;
  if (o.head == Head::partner_zoo || o.head == Head::university) {
    e.arg = o.a[0];
    return e;
  }
  Player& pl = s.players[p];
  e.played = o.head == Head::play_project || o.head == Head::play_release || o.head == Head::play_project_display ||
             o.head == Head::play_release_display;
  if (o.head == Head::support || o.head == Head::release) {
    e.project = o.a[0];
  } else if (o.head == Head::play_project || o.head == Head::play_release) {
    e.project = o.a[0];
    remove_from_hand(s, p, e.project);
    put_project_in_play(s, e.project);
  } else {
    pl.money -= o.a[0] + 1;
    e.project = take_from_display(s, o.a[0]);
    put_project_in_play(s, e.project);
  }
  e.position = o.a[1];
  e.token = o.a[2];
  if (o.a[3] == kExtraToken) {
    sr::spend_breeding_token(pl, o.a[4]);
  } else if (o.a[3] == kExtraRelease) {
    e.release = o.a[4];
  }
  // Consume MW wild-icon gray tile if supporting a base project needed it.
  if (s.wild_icon_active && card(e.project).proj_category == ProjCategory::kProjBase) {
    int req = mw::effective_project_slot_req(s, e.project, e.position - 1);
    if (project_count(pl, card(e.project).proj_icon) < req) s.wild_icon_active = false;
  }
  return e;
}

void run_task_effects(State& s, int p, const TaskEffects& e, Chance& ch) {
  if (e.head == Head::reputation) {
    gain(s, p, EffectKind::kEffReputation, kTaskReputationGain);
    return;
  }
  if (e.head == Head::hire_worker) {
    gain(s, p, EffectKind::kEffWorker, 1);
    ++s.players[p].workers_out[kTaskProject];  // new worker joins the worker on this task until break
    return;
  }
  if (e.head == Head::partner_zoo) {
    take_partner_zoo(s, p, e.arg, ch, true);
    return;
  }
  if (e.head == Head::university) {
    take_university(s, p, e.arg, ch, true);
    return;
  }
  const CardDef& pj = card(e.project);
  if (e.played) {
    if (pj.proj_category == ProjCategory::kProjPlan) {
      mw::resolve_plan_play_bonus(s, p, e.project, ch);
    } else {
      for (int i = 0; i < pj.n_play_bonus; ++i) gain(s, p, pj.play_bonus[i]);
    }
  }
  if (e.release != kNoCard) release_animal(s, p, e.release);
  ProjectTokens* t = s.tokens_of(e.project);
  if (!t) engine_error("project not in play");
  t->slot[e.position - 1] = static_cast<std::int8_t>(p);
  const int token_from = s.stack_n;
  take_map_token(s, p, e.token);
  const ProjectSlot& slot = pj.slots[e.position - 1];
  for (int i = 0; i < slot.n_rewards; ++i) {
    EffectKind k = slot.rewards[i].reward == Reward::kRewardConservation ? EffectKind::kEffConservation : EffectKind::kEffReputation;
    gain(s, p, k, slot.rewards[i].amount);
  }
  if (pj.proj_category == ProjCategory::kProjPlan) {
    const int slot_bonus_from = s.stack_n;
    mw::resolve_plan_slot_bonus(s, p, e.project, e.position - 1, ch);
    // BGA resolves conservation rewards & map tokens before Management Plan slot abilities (e.g. P134 Hunter).
    if (!g_upstream_rules && slot_bonus_from > token_from && s.stack_n > slot_bonus_from) {
      std::rotate(s.stack + token_from, s.stack + slot_bonus_from, s.stack + s.stack_n);
    }
  }
  if (pj.proj_category == ProjCategory::kProjRelease) sr::release_bonus(s, p);
}

void association_apply(State& s, int fi, const Option& o, Chance& ch) {
  Frame& f = frame(s, fi);
  int p = f.player;
  std::uint16_t uid = f.uid;
  Player& pl = s.players[p];
  if (o.head == Head::done) {
    pop(s, fi);
    return;
  }
  if (o.head == Head::assoc_det) {
    pop(s, fi);
    offer_extra_action(s, p, (1u << kNumActions) - 1, -1, false);
    return;
  }
  bool side2 = f.d[fd::assoc_side2];
  TaskEffects effects;
  bool donate = o.head == Head::donate;
  bool assoc_draw = o.head == Head::assoc_draw;
  bool a3_excess = false;
  if (donate) {
    pl.money -= donation_cost(s, p, f.d[fd::assoc_strength] > 0);
    ++s.donations;
    ++pl.donations_made;
    f.d[fd::assoc_donated] = 1;
  } else if (assoc_draw) {
    f.d[fd::assoc_donated] = 1;
  } else {
    int task = task_of(o.head);
    int cost = 0;
    int need_w = task_workers_required(s, p, task, f.d[fd::assoc_remaining], side2, &cost);
    if (need_w < 0) engine_error("act_association: insufficient workers/strength");
    pl.workers_out[task] += need_w;
    f.d[fd::assoc_remaining] -= cost;
    f.d[fd::assoc_used] |= 1 << task;
    if (s.marine_worlds && !side2 && action_variant(s, p, kAssociation) == 3 && f.d[fd::assoc_remaining] > 0) {
      a3_excess = true;
    }
    effects = task_effects(s, p, o);
  }
  auto run = [&] {
    if (donate) {
      gain(s, p, EffectKind::kEffConservation, 1);
    } else if (assoc_draw) {
      gain(s, p, EffectKind::kEffCard, 1);
    } else {
      run_task_effects(s, p, effects, ch);
      if (a3_excess) gain(s, p, EffectKind::kEffXtoken, 1);
    }
  };
  if (!side2) {
    pop(s, find_frame(s, uid));
    run();
    return;
  }
  run();
  int cur = find_frame(s, uid);
  if (cur >= 0 && cur == s.stack_n - 1 && !anything_possible(s, p, frame(s, cur))) pop(s, cur);
}

}  // namespace

int project_icon_count(const Player& pl, ProjIcon icon) { return project_count(pl, icon); }

int next_donation_cost(const State& s) {
  const bool pub_only = s.stack_n > 0 && s.top().kind == FrameKind::act_association &&
                        s.top().d[fd::assoc_strength] == 0;
  return donation_cost(s, s.current, !pub_only);
}

int project_strength_needed(const Player& pl) { return sr::task_value(pl, kTaskProject); }

std::array<bool, 3> supportable_levels(const State& s, int p, CardIdx project) {
  std::array<bool, 3> levels{};
  for (const SupportChoice& c : support_choices(s, p, project)) levels[c.position - 1] = true;
  return levels;
}

std::array<int, 3> support_appeal_lost(const State& s, int p, CardIdx project) {
  std::array<int, 3> lost{-1, -1, -1};
  const int appeal = s.players[p].appeal;
  for (const SupportChoice& c : support_choices(s, p, project)) {
    const int n = c.extra.kind == kExtraRelease ? std::min<int>(appeal, card(c.extra.card).appeal) : 0;
    int& at = lost[c.position - 1];
    if (at < 0 || n < at) at = n;
  }
  return lost;
}

bool association_action_open(const State& s, int fi) {
  const Frame& f = frame(s, fi);
  return anything_possible(s, f.player, f);
}

void register_association_action() {
  register_action(kAssociation, association_feasible, association_start);
  register_choice(FrameKind::act_association, association_options, association_apply);
}

}  // namespace board_ai::arknova
