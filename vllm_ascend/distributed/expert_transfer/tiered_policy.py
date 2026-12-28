# SPDX-License-Identifier: Apache-2.0
"""Rank-local cache decisions. Predictions never change logical routing."""

from __future__ import annotations

import json
import os
from collections import Counter, deque
from itertools import combinations
from pathlib import Path

import numpy as np


class TieredPolicy:
    def __init__(self, experts: int, slots: int, prior=None, profile=False):
        self.recent = np.zeros(experts)
        self.history = deque(maxlen=12)
        self.overflow = 0
        self.short = np.zeros(experts)
        self.long = np.zeros(experts)
        self.counts = np.zeros(experts, dtype=np.int64)
        self.edges = Counter()
        self.profile = profile
        self.steps = self.demand = self.misses = self.issued = self.useful = 0
        self.pending = set()
        self.last = set()
        self.transitions = {}
        if prior is not None:
            freq = np.asarray(prior["counts"], dtype=np.float64)
            if freq.shape != (experts,) or not np.isfinite(freq).all() or np.any(freq < 0):
                raise ValueError("invalid expert frequency prior")
            self.long[:] = freq / max(1.0, freq.max())
            for a, b, count in prior["edges"]:
                if not (0 <= a < b < experts and count >= 0):
                    raise ValueError("invalid expert coactivation prior")
                self.edges[a, b] = count
        self.seed = self._seed(slots)
        self.edges.clear()

    def _seed(self, slots):
        if not self.edges:
            return tuple(map(int, np.argsort(-self.long, kind="stable")[:slots]))
        scores = self.long.copy()
        neighbors = [[] for _ in scores]
        scale = 2 / max(1, max(self.edges.values()))
        for (a, b), weight in self.edges.items():
            neighbors[a].append((b, weight))
            neighbors[b].append((a, weight))
        order = []
        for _ in range(slots):
            best = int(scores.argmax())
            order.append(best)
            scores[best] = -np.inf
            for other, weight in neighbors[best]:
                scores[other] += weight * scale
        return tuple(order)

    def plan(self, resident, selected, *, speculative=False):
        missing = sorted(selected.difference(resident))
        if not speculative:
            self.steps += 1
            self.demand += len(selected)
            self.misses += len(missing)
            self.useful += len(self.pending & selected)
            self.pending.clear()
            self.last = selected
            indices = list(selected)
            self.short *= 0.9786
            self.long *= 0.999965
            self.short[indices] += 1
            self.long[indices] += 1
            if self.profile:
                self.counts[indices] += 1
                self.edges.update(combinations(sorted(selected), 2))
        if not missing:
            return resident, ()
        scores = self.short + 0.125 * self.long
        victims = sorted(
            (slot for slot, e in enumerate(resident) if e not in selected and (not speculative or e not in self.last)),
            key=lambda slot: scores[resident[slot]],
        )
        if not speculative and len(victims) < len(missing):
            raise ValueError("expert demand exceeds resident capacity")
        updated = list(resident)
        loads = []
        for expert, slot in zip(missing, victims):
            if speculative:
                if scores[expert] < scores[resident[slot]]:
                    continue
                self.issued += 1
                self.pending.add(expert)
            updated[slot] = expert
            loads.append((expert, slot))
        return tuple(updated), tuple(loads)

    def observe_sparse(self, resident, selected, cold, staged, source):
        self.steps += 1
        self.demand += len(selected)
        self.useful += len(staged & cold)
        self.misses += len(cold - staged)
        if len(selected) > len(resident):
            self.overflow += 1
        self.last = selected
        indices = list(selected)
        self.short *= 0.9786
        self.long *= 0.999965
        self.short[indices] += 1
        self.long[indices] += 1
        if self.profile:
            self.counts[indices] += 1
            self.edges.update(combinations(sorted(selected), 2))
        if source is not None:
            # Short time constant for the dense-route predictor. For narrow
            # batches remember complete previous-layer signatures, bounded
            # independently of the length of the request.
            self.recent *= 0.75
            self.recent[indices] += 0.25
            if len(selected) <= len(resident):
                self.history.append((source, selected))
        if not cold:
            return resident, ()
        scores = self.short + 0.125 * self.long
        # Cache only the hottest logical IDs. No need to protect hits after
        # assembly. Bound promotion traffic even at a sudden width change.
        victims = np.argsort(scores[list(resident)], kind="stable")[:8]
        best = sorted(cold, key=scores.__getitem__, reverse=True)
        order = list(resident)
        loads = []
        for e, slot in zip(best, victims):
            if scores[e] <= scores[resident[slot]] + 0.25:
                break
            order[slot] = e
            loads.append((e, int(slot)))
        return tuple(order), tuple(loads)

    def forecast(self, source, resident, budget):
        if len(self.last) > len(resident):
            # Bound overfetch. Prefer sustained high occupancy rather than
            # staging the entire complement of the resident table.
            hot = set(np.flatnonzero(self.recent >= 0.80).tolist()).difference(resident)
            return set(sorted(hot, key=self.recent.__getitem__, reverse=True)[: 16 * budget])
        if len(self.history) < 4:
            return set()
        # A repeated source signature is stronger evidence than votes from
        # correlated experts in a single observation. Require independent
        # support from the closest recent batches.
        matches = sorted(
            ((len(source & prev), target) for prev, target in reversed(self.history)),
            key=lambda pair: pair[0],
            reverse=True,
        )[:4]
        if matches[1][0] * 3 < len(source):
            return set()
        votes = Counter(e for _, target in matches for e in target)
        warm = set(resident)
        return set([e for e, n in votes.most_common() if n >= 3 and e not in warm][:budget])

    def predict(self, source, routes, resident):
        # Remember the next layer's observed routes for each source expert.
        # Only promote candidates supported by at least two current routes.
        votes = Counter()
        for expert in routes:
            votes.update(self.transitions.get((source, expert), ()))
        votes.subtract({expert: len(routes) for expert in resident})
        return {expert for expert, count in votes.most_common(2) if count >= 2}

    def snapshot(self):
        return dict(
            counts=self.counts.tolist(),
            edges=[[*pair, n] for pair, n in self.edges.items()],
            steps=self.steps,
            demand=self.demand,
            misses=self.misses,
            issued=self.issued,
            useful=self.useful,
        )


def write_profile(path, bindings):
    target = Path(path)
    temp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps({b.layer_name: b.policy.snapshot() for b in bindings}))
    os.replace(temp, target)
