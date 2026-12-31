"""Belief network training steps across all supported belief target families."""
from __future__ import annotations

import random
from collections import deque
from typing import Any

import numpy as np
import torch

from .model import BELIEF_SEQUENCE_LOSS


# Two-card multiset enumeration — must match
# `coup_net_adapter.cpp::TwoCardTable` exactly. m=0..14 with the canonical
# (R_a, R_b) order R_a ≤ R_b in role-id space (D=0..Con=4).
_BELIEF_BRANCH2_BASE = 0
_BELIEF_BRANCH2_SIZE = 15
_BELIEF_BRANCH1_BASE = 15
_BELIEF_BRANCH1_SIZE = 5


def _build_two_card_id_table(K_role: int) -> list[list[int]]:
    """id[a][b] = id[b][a] = multiset index for (a,b)."""
    table = [[0] * K_role for _ in range(K_role)]
    m = 0
    for a in range(K_role):
        for b in range(a, K_role):
            table[a][b] = m
            table[b][a] = m
            m += 1
    return table


def _hand_counts_to_multiset_id(
    hand_row: list[int], K_role: int, two_card_id: list[list[int]]
) -> tuple[int, int]:
    """Map a per-role count row into (alive, multiset_id) ∈
    ({0,1,2}, branch index). For alive=2 the id is a 0..14 two-card id;
    for alive=1 the id is the role itself (0..4); alive=0/≥3 → (alive,-1).
    """
    alive = sum(hand_row)
    if alive == 1:
        for r in range(K_role):
            if hand_row[r] == 1:
                return 1, r
        return 1, -1
    if alive == 2:
        roles = []
        for r in range(K_role):
            for _ in range(hand_row[r]):
                roles.append(r)
        if len(roles) != 2:
            return 2, -1
        return 2, two_card_id[roles[0]][roles[1]]
    return alive, -1


def _belief_feature_batch(batch: list, device) -> torch.Tensor:
    """Belief buffer rows hold features as a list (legacy) or an ndarray (compact)."""
    return torch.from_numpy(np.stack([np.asarray(s[0], dtype=np.float32) for s in batch])).to(device)


def _train_belief_step_coup_two_branch(
    net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    *,
    num_players: int,
    K: int,
    batch_size: int,
    batches_per_step: int,
    grad_clip: float,
) -> float:
    """Coup-specific belief training (BELIEF_NETWORK.md §6/§7).

    The belief net emits, per opp, a length-20 logit vector — `[0..14]`
    over two-card multisets and `[15..19]` over single roles. Targets are
    one-hot multiset ids: alive=2 → 15-way head; alive=1 → 5-way head;
    alive=0 / alive≥3 rows are skipped (alive=0 = opp eliminated, no
    belief to learn; alive≥3 = mid-Exchange bookkeeping not covered by
    either head). Loss is plain CE on the selected branch.

    `K` here is the per-opp output width (`output_logit_count() / (N-1)`)
    and must equal 20; the underlying role count is fixed at 5 (Coup).
    """
    if not buffer or net is None:
        return float("nan")
    n_opp = num_players - 1
    expected_K = _BELIEF_BRANCH2_SIZE + _BELIEF_BRANCH1_SIZE  # 20
    if n_opp <= 0 or K != expected_K:
        return float("nan")
    K_role = _BELIEF_BRANCH1_SIZE  # 5
    two_card_id = _build_two_card_id_table(K_role)

    device = next(net.parameters()).device
    buf = list(buffer)
    n = len(buf)
    net.train()
    total = 0.0
    log_softmax = torch.nn.functional.log_softmax
    for _ in range(batches_per_step):
        # feats + (target_id, target_branch) built for ONLY the sampled
        # minibatch (was: all n rows + an n×n_opp Python target loop every
        # step). target_id[b,i] = one-hot index inside the chosen branch (or
        # -1); target_branch[b,i] = 2/1/0 alive count for branch selection.
        # alive>=3 (mid-Exchange) rows fall through to the else and are skipped.
        idx = torch.randint(n, (min(batch_size, n),)).tolist()
        batch = [buf[i] for i in idx]
        B = len(batch)
        f = _belief_feature_batch(batch, device)
        tid_rows = []
        tbr_rows = []
        for s in batch:
            hand = s[1]
            alive = s[3]
            ids = []
            brs = []
            for oi in range(n_opp):
                row = hand[oi]
                a = alive[oi] if oi < len(alive) else 0
                if a == 2 or (a == 0 and sum(row) == 2):
                    a_eff, mid = _hand_counts_to_multiset_id(row, K_role,
                                                             two_card_id)
                    brs.append(a_eff)
                    ids.append(mid)
                elif a == 1:
                    _, mid = _hand_counts_to_multiset_id(row, K_role, two_card_id)
                    brs.append(1)
                    ids.append(mid)
                else:
                    brs.append(a)
                    ids.append(-1)
            tid_rows.append(ids)
            tbr_rows.append(brs)
        tid = torch.tensor(tid_rows, dtype=torch.long, device=device)   # [B, n_opp]
        tbr = torch.tensor(tbr_rows, dtype=torch.long, device=device)   # [B, n_opp]
        logits = net(f).view(B, n_opp, K)   # [B, n_opp, 20]

        # Branch 2 (two-card multiset) — alive == 2 rows.
        b2_logits = logits[..., _BELIEF_BRANCH2_BASE:
                                  _BELIEF_BRANCH2_BASE + _BELIEF_BRANCH2_SIZE]
        b2_log_pi = log_softmax(b2_logits, dim=-1)
        # Branch 1 (single-card) — alive == 1 rows.
        b1_logits = logits[..., _BELIEF_BRANCH1_BASE:
                                  _BELIEF_BRANCH1_BASE + _BELIEF_BRANCH1_SIZE]
        b1_log_pi = log_softmax(b1_logits, dim=-1)

        valid2 = (tbr == 2) & (tid >= 0)
        valid1 = (tbr == 1) & (tid >= 0)

        nll2 = torch.zeros((), dtype=b2_log_pi.dtype, device=device)
        nll1 = torch.zeros((), dtype=b1_log_pi.dtype, device=device)
        # gather indexes every position regardless of mask; clamp per-branch
        # to that branch's range so non-target rows (which we mask out
        # afterward) can't trigger out-of-bounds. b2 size=15, b1 size=5.
        if valid2.any():
            sel = tid.clamp(min=0, max=_BELIEF_BRANCH2_SIZE - 1).unsqueeze(-1)
            picked = b2_log_pi.gather(-1, sel).squeeze(-1)
            nll2 = -(picked[valid2]).sum()
        if valid1.any():
            sel = tid.clamp(min=0, max=_BELIEF_BRANCH1_SIZE - 1).unsqueeze(-1)
            picked = b1_log_pi.gather(-1, sel).squeeze(-1)
            nll1 = -(picked[valid1]).sum()

        n_valid = (valid2.sum() + valid1.sum()).clamp_min(1).float()
        loss = (nll2 + nll1) / n_valid

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        optimizer.step()
        total += float(loss.item())
    net.eval()
    return total / max(1, batches_per_step)


def _train_belief_step_flat_onehot(
    net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    *,
    num_players: int,
    K: int,
    batch_size: int,
    batches_per_step: int,
    grad_clip: float,
) -> float:
    """Flat per-opp categorical CE — one head per opp, K classes,
    target is the one-hot index inside `hand_counts[opp]`.

    Generic fallback for any belief whose target_extractor emits a single
    one-hot row of length K per opponent and whose net output factors as
    `[B, n_opp, K]`. No alive/branch logic — every buffer row contributes
    to the loss. (Liar's Dice uses the per-face variant below; Coup uses
    its own two-branch trainer.)
    """
    if not buffer or net is None:
        return float("nan")
    n_opp = num_players - 1
    if n_opp <= 0 or K <= 0:
        return float("nan")

    device = next(net.parameters()).device
    buf = list(buffer)
    n = len(buf)
    net.train()
    total = 0.0
    log_softmax = torch.nn.functional.log_softmax
    for _ in range(batches_per_step):
        # feats + one-hot target index built for ONLY the sampled minibatch
        # (was: all n rows + an n×n_opp Python target loop every step). Rows
        # whose row sum != 1 (corrupt one-hot) map to target id -1 (skipped).
        idx = torch.randint(n, (min(batch_size, n),)).tolist()
        batch = [buf[i] for i in idx]
        B = len(batch)
        f = _belief_feature_batch(batch, device)
        tid_rows = []
        for s in batch:
            rows = s[1]
            opp_ids = []
            for oi in range(n_opp):
                row = rows[oi] if oi < len(rows) else None
                hot = -1
                if row is not None and len(row) == K:
                    ones = 0
                    for j, v in enumerate(row):
                        if v == 1:
                            hot = j
                            ones += 1
                        elif v != 0:
                            ones = -1
                            break
                    if not (ones == 1 and 0 <= hot < K):
                        hot = -1
                opp_ids.append(hot)
            tid_rows.append(opp_ids)
        tid = torch.tensor(tid_rows, dtype=torch.long, device=device)  # [B, n_opp]
        logits = net(f).view(B, n_opp, K)   # [B, n_opp, K]
        log_pi = log_softmax(logits, dim=-1)

        valid = tid >= 0
        if not valid.any():
            continue
        sel = tid.clamp_min(0).unsqueeze(-1)
        picked = log_pi.gather(-1, sel).squeeze(-1)        # [B, n_opp]
        nll = -(picked[valid]).sum()
        n_valid = valid.sum().clamp_min(1).float()
        loss = nll / n_valid

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        optimizer.step()
        total += float(loss.item())
    net.eval()
    return total / max(1, batches_per_step)


_BELIEF_LIARSDICE_FACES = 6
_BELIEF_LIARSDICE_COUNT_BINS = 6  # n_f ∈ [0, kDicePerPlayer=5]
_BELIEF_LIARSDICE_K = (
    _BELIEF_LIARSDICE_FACES * _BELIEF_LIARSDICE_COUNT_BINS  # 36
)


def _train_belief_step_per_face_onehot(
    net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    *,
    num_players: int,
    K: int,
    batch_size: int,
    batches_per_step: int,
    grad_clip: float,
) -> float:
    """Per-face CE × 6 — Liar's Dice 36-dim per-opp head.

    Per-opp logits factor as 6 faces × 6 count bins. Target row is a flat
    length-36 vector, 6 concatenated 6-way one-hots (slot f * 6 + n_f =
    1). For each (batch, opp, face) we run an independent 6-way CE. Rows
    whose any face fails the one-hot check are skipped via target_id ==
    -1 on that face.
    """
    if not buffer or net is None:
        return float("nan")
    n_opp = num_players - 1
    F = _BELIEF_LIARSDICE_FACES
    C = _BELIEF_LIARSDICE_COUNT_BINS
    if n_opp <= 0 or K != F * C:
        return float("nan")

    device = next(net.parameters()).device
    buf = list(buffer)
    n = len(buf)
    net.train()
    total = 0.0
    log_softmax = torch.nn.functional.log_softmax
    for _ in range(batches_per_step):
        # feats + per-face target index built for ONLY the sampled minibatch
        # (was: all n rows + an n×n_opp×F Python target loop every step).
        # target_id[b, o, f] ∈ [0, C) or -1 (skip that face).
        idx = torch.randint(n, (min(batch_size, n),)).tolist()
        batch = [buf[i] for i in idx]
        B = len(batch)
        f = _belief_feature_batch(batch, device)
        tid_rows = []
        for s in batch:
            rows = s[1]
            opp_faces = []
            for oi in range(n_opp):
                row = rows[oi] if oi < len(rows) else None
                faces = [-1] * F
                if row is not None and len(row) == K:
                    for fi in range(F):
                        hot = -1
                        ones = 0
                        base = fi * C
                        ok = True
                        for cj in range(C):
                            v = row[base + cj]
                            if v == 1:
                                hot = cj
                                ones += 1
                            elif v != 0:
                                ok = False
                                break
                        if ok and ones == 1 and 0 <= hot < C:
                            faces[fi] = hot
                opp_faces.append(faces)
            tid_rows.append(opp_faces)
        tid = torch.tensor(tid_rows, dtype=torch.long, device=device)  # [B, n_opp, F]
        logits = net(f).view(B, n_opp, F, C)          # [B, n_opp, F, C]
        log_pi = log_softmax(logits, dim=-1)

        valid = tid >= 0                              # [B, n_opp, F]
        if not valid.any():
            continue
        sel = tid.clamp_min(0).unsqueeze(-1)
        picked = log_pi.gather(-1, sel).squeeze(-1)   # [B, n_opp, F]
        nll = -(picked[valid]).sum()
        n_valid = valid.sum().clamp_min(1).float()
        loss = nll / n_valid

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        optimizer.step()
        total += float(loss.item())
    net.eval()
    return total / max(1, batches_per_step)


def _train_belief_step_bce_multihot(
    net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    *,
    num_players: int,
    K: int,
    batch_size: int,
    batches_per_step: int,
    grad_clip: float,
) -> float:
    """Per-opp BCE-with-logits — multi-hot independent-bernoulli target.

    Each opp row is a length-K {0,1} vector, target = "opp holds card c".
    Cards are independent (no softmax constraint), so each of K logits is
    fed through sigmoid + BCE against its own bit. No row-validity skip
    since every multi-hot is admissible (including the empty row at
    end-of-game). 6 nimmt! uses K=104.
    """
    if not buffer or net is None:
        return float("nan")
    n_opp = num_players - 1
    if n_opp <= 0 or K <= 0:
        return float("nan")

    device = next(net.parameters()).device
    buf = list(buffer)
    n = len(buf)
    net.train()
    total = 0.0
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    for _ in range(batches_per_step):
        # Build feats + multi-hot target for ONLY the sampled minibatch. Was:
        # tensorize all n rows + an n×n_opp×K Python target loop (with per-cell
        # GPU writes) every step, so belief train time grew with buffer fill.
        idx = torch.randint(n, (min(batch_size, n),)).tolist()
        batch = [buf[i] for i in idx]
        B = len(batch)
        f = _belief_feature_batch(batch, device)
        tgt_np = np.zeros((B, n_opp, K), dtype=np.float32)
        for b, s in enumerate(batch):
            rows = s[1]
            for oi in range(min(n_opp, len(rows))):
                row = np.asarray(rows[oi])
                if row.shape == (K,):
                    tgt_np[b, oi] = row == 1
        tgt = torch.from_numpy(tgt_np).to(device)
        logits = net(f).view(B, n_opp, K)
        loss = bce(logits, tgt, reduction="mean")

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        optimizer.step()
        total += float(loss.item())
    net.eval()
    return total / max(1, batches_per_step)


def _train_belief_step_sequence(
    net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    *,
    layout: dict,
    batch_size: int,
    batches_per_step: int,
    grad_clip: float,
) -> tuple[float, float]:
    """Autoregressive belief (engine/core/belief_sequence.h): every hidden
    element of every sampled position is one row — the net reads the position
    features and the prefix written so far, its logits are added to the uniform
    deal's log-probabilities of the next element, and the loss is the
    cross-entropy against the element the true hand has there. The rows come
    from the engine, which also samples with them.

    Returns (loss, uniform): the net's and the uniform deal's nats per hidden
    element. Their difference is what the net knows beyond the rules.
    """
    import dinoboard_engine

    if not buffer:
        return float("nan"), float("nan")
    classes, segments = layout["classes"], layout["segments"]
    class_groups = layout.get("class_groups") or []
    device = next(net.parameters()).device
    buf = list(buffer)
    n = len(buf)
    net.train()
    total = 0.0
    total_uniform = 0.0
    done = 0
    for _ in range(batches_per_step):
        idx = torch.randint(n, (min(batch_size, n),)).tolist()
        batch = [buf[i] for i in idx]
        pool = np.stack([np.asarray(s[2], dtype=np.int32) for s in batch])
        hands = np.stack([np.asarray(s[1], dtype=np.int32) for s in batch])
        rows = dinoboard_engine.belief_sequence_training_rows(
            classes, segments, pool, hands, class_groups=class_groups
        )
        total_rows = int(rows["target"].shape[0])
        if total_rows == 0:
            continue  # nothing hidden in any sampled position
        optimizer.zero_grad()
        loss_val = 0.0
        unif_val = 0.0
        row_chunk = 1024
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        for s0 in range(0, total_rows, row_chunk):
            s1 = min(s0 + row_chunk, total_rows)
            w = (s1 - s0) / total_rows
            u_np, inv_np = np.unique(rows["position"][s0:s1], return_inverse=True)
            f_c = _belief_feature_batch([batch[int(i)] for i in u_np], device)
            pos_c = torch.from_numpy(inv_np.astype(np.int64, copy=False)).to(device)
            pre_c = torch.from_numpy(rows["prefix"][s0:s1]).to(device)
            pri_c = torch.from_numpy(rows["log_prior"][s0:s1]).to(device)
            tgt_c = torch.from_numpy(rows["target"][s0:s1]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits_c = net(f_c, pre_c, pos_c)
            ce_c = torch.nn.functional.cross_entropy(logits_c.float() + pri_c, tgt_c)
            (ce_c * w).backward()
            loss_val += float(ce_c.item()) * w
            unif_val += float(-pri_c.gather(1, tgt_c.unsqueeze(1)).mean().item()) * w
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
        optimizer.step()
        total += loss_val
        total_uniform += unif_val
        done += 1
    net.eval()
    if done == 0:
        return float("nan"), float("nan")
    return total / done, total_uniform / done


def _train_belief_step(
    net: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    *,
    num_players: int,
    K: int,
    batch_size: int,
    batches_per_step: int,
    grad_clip: float,
    loss: str = "ce",
) -> float:
    """Dispatch belief training by `loss` (from belief.json::training.loss).

    The belief target's shape is a per-game design choice (see each game's
    `<game>_net_adapter.cpp::BeliefLabelExtractor`). This entry picks the
    matching trainer:
      - loss == "bce" → BCE-with-logits multi-hot (Ark Nova; independent
        per-card bernoulli — cards don't compete, opp holds many at once)
      - loss == "ce" + K == 20 → coup two-branch (15 two-card + 5 single)
      - loss == "ce" + K == 36 → liar's dice per-face CE × 6
      - loss == "ce" otherwise → flat one-hot CE
    """
    if loss == "bce":
        return _train_belief_step_bce_multihot(
            net, optimizer, buffer,
            num_players=num_players, K=K,
            batch_size=batch_size, batches_per_step=batches_per_step,
            grad_clip=grad_clip,
        )
    coup_K = _BELIEF_BRANCH2_SIZE + _BELIEF_BRANCH1_SIZE  # 20
    if K == coup_K:
        return _train_belief_step_coup_two_branch(
            net, optimizer, buffer,
            num_players=num_players, K=K,
            batch_size=batch_size, batches_per_step=batches_per_step,
            grad_clip=grad_clip,
        )
    if K == _BELIEF_LIARSDICE_K:
        return _train_belief_step_per_face_onehot(
            net, optimizer, buffer,
            num_players=num_players, K=K,
            batch_size=batch_size, batches_per_step=batches_per_step,
            grad_clip=grad_clip,
        )
    return _train_belief_step_flat_onehot(
        net, optimizer, buffer,
        num_players=num_players, K=K,
        batch_size=batch_size, batches_per_step=batches_per_step,
        grad_clip=grad_clip,
    )
