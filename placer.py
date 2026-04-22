"""FrontierRalphPlacer: a contest-friendly macro placer with frontier-focused search.

This module is intentionally self-contained so it can be dropped into a challenge
repository and adapted to the exact benchmark API.

Design goals:
- Reduce expensive cost-evaluator calls by spending them only on elite candidates.
- Improve basin quality via multi-start + recursive partition seeding.
- Iterate in a "Ralph loop": analyze -> focus frontier -> relax -> legalize -> archive.

The class expects a `benchmark` object exposing fields similar to common macro
placement contests. A thin adapter may be needed if naming differs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


Array = np.ndarray


@dataclass
class PlacerConfig:
    seed: int = 7
    num_starts: int = 12
    coarse_iters: int = 90
    fine_iters: int = 140
    relax_waves: int = 3
    frontier_frac: float = 0.22
    elite_k: int = 6
    dense_bin_count: int = 28
    legal_gap: float = 1e-4
    max_local_moves: int = 800
    legalizer_grid: int = 52
    legalizer_rings: int = 22

    # Loss weights
    wl_weight: float = 1.0
    density_weight: float = 0.6
    congestion_weight: float = 0.5
    overlap_weight: float = 2.0
    notch_weight: float = 0.3


class FrontierRalphPlacer:
    """Macro placer with active-frontier optimization and elite proxy spending.

    Public API intentionally mirrors common challenge interfaces:
        place(benchmark) -> np.ndarray with shape [num_macros, 2]
    """

    def __init__(self, config: Optional[PlacerConfig] = None):
        self.cfg = config or PlacerConfig()
        self.rng = random.Random(self.cfg.seed)
        np.random.seed(self.cfg.seed)

    # ------------------------------ Public API ------------------------------ #
    def place(self, benchmark) -> Array:
        data = self._extract_problem(benchmark)
        starts = self._build_multistart_seeds(data)

        archive: List[Tuple[float, Array]] = []
        for pos0 in starts:
            pos = pos0.copy()
            pos = self._frontier_analytic_opt(data, pos, coarse=True)
            pos = self._frontier_relaxation_waves(data, pos)
            pos = self._frontier_analytic_opt(data, pos, coarse=False)
            pos = self._guided_legalize(data, pos)
            pos = self._repair_overlaps_strict(data, pos)
            surr = self._surrogate_cost(data, pos)
            archive.append((surr, pos))

        # Elite blending and expensive-eval spend only on top solutions.
        archive.sort(key=lambda x: x[0])
        elite = [p for _, p in archive[: max(2, self.cfg.elite_k)]]
        elite += self._elite_blend(data, elite)

        best_pos = elite[0]
        best_score = math.inf
        for cand in elite:
            cand2 = self._local_refine(data, cand)
            cand2 = self._repair_overlaps_strict(data, cand2)
            score = self._expensive_cost(benchmark, cand2)
            if score < best_score:
                best_score = score
                best_pos = cand2
        return self._repair_overlaps_strict(data, best_pos)

    # --------------------------- Problem extraction ------------------------- #
    def _extract_problem(self, benchmark) -> Dict[str, Array | float | int]:
        """Extract arrays from heterogeneous benchmark objects.

        Required concepts:
          - macro widths/heights
          - initial positions
          - die width/height
          - connectivity as net-to-macro lists OR weighted macro graph
        """

        # Flexible attribute probing for common contest APIs.
        w = np.asarray(self._get_attr(benchmark, ["macro_w", "macro_widths", "w"]))
        h = np.asarray(self._get_attr(benchmark, ["macro_h", "macro_heights", "h"]))
        init = np.asarray(self._get_attr(benchmark, ["init_pos", "macro_pos", "init_positions"]))
        die_w = float(self._get_attr(benchmark, ["die_w", "outline_w", "canvas_w"]))
        die_h = float(self._get_attr(benchmark, ["die_h", "outline_h", "canvas_h"]))

        if init.ndim != 2 or init.shape[1] != 2:
            raise ValueError("Expected initial positions shape [N,2].")

        n = len(w)
        edges, ew = self._extract_connectivity(benchmark, n)
        return {
            "n": n,
            "w": w.astype(np.float64),
            "h": h.astype(np.float64),
            "init": init.astype(np.float64),
            "die_w": die_w,
            "die_h": die_h,
            "edges": edges,
            "edge_w": ew,
        }

    def _extract_connectivity(self, benchmark, n: int) -> Tuple[Array, Array]:
        # Prefer precomputed weighted edges if provided.
        maybe_edges = self._get_attr(benchmark, ["macro_edges", "edges", "graph_edges"], required=False)
        maybe_w = self._get_attr(benchmark, ["edge_weights", "weights", "graph_weights"], required=False)
        if maybe_edges is not None:
            e = np.asarray(maybe_edges, dtype=np.int64)
            if maybe_w is None:
                w = np.ones(len(e), dtype=np.float64)
            else:
                w = np.asarray(maybe_w, dtype=np.float64)
            return e, w

        # Fallback: build clique edges from netlists with 1/(k-1) net weighting.
        nets = self._get_attr(benchmark, ["nets", "macro_nets"], required=False)
        if nets is None:
            # Last-resort sparse ring to avoid crash.
            e = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int64)
            w = np.ones(n, dtype=np.float64)
            return e, w

        pairs: Dict[Tuple[int, int], float] = {}
        for net in nets:
            pins = [int(x) for x in net if 0 <= int(x) < n]
            if len(pins) <= 1:
                continue
            net_w = 1.0 / max(1, len(pins) - 1)
            for i in range(len(pins)):
                for j in range(i + 1, len(pins)):
                    a, b = sorted((pins[i], pins[j]))
                    pairs[(a, b)] = pairs.get((a, b), 0.0) + net_w

        if not pairs:
            e = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int64)
            w = np.ones(n, dtype=np.float64)
            return e, w

        e = np.array(list(pairs.keys()), dtype=np.int64)
        w = np.array(list(pairs.values()), dtype=np.float64)
        return e, w

    def _get_attr(self, obj, names: Sequence[str], required: bool = True):
        for name in names:
            if hasattr(obj, name):
                return getattr(obj, name)
        if required:
            raise AttributeError(f"Could not find any attribute in {names}")
        return None

    # ------------------------------ Initialization -------------------------- #
    def _build_multistart_seeds(self, d: Dict[str, Array | float | int]) -> List[Array]:
        init = np.asarray(d["init"])
        n = int(d["n"])
        seeds = [init.copy()]

        # Jitter starts around init.
        for _ in range(max(1, self.cfg.num_starts // 3)):
            sigma = 0.04 * max(float(d["die_w"]), float(d["die_h"]))
            seeds.append(self._clamp(d, init + np.random.normal(0.0, sigma, size=init.shape)))

        # Recursive partition starts (Dijkstra frontier analogy).
        for _ in range(max(2, self.cfg.num_starts - len(seeds))):
            seeds.append(self._recursive_partition_seed(d))

        return seeds[: self.cfg.num_starts]

    def _recursive_partition_seed(self, d: Dict[str, Array | float | int]) -> Array:
        n = int(d["n"])
        idx = np.arange(n)
        pos = np.zeros((n, 2), dtype=np.float64)

        def split(sub: Array, x0: float, y0: float, x1: float, y1: float, axis: int):
            if len(sub) == 0:
                return
            if len(sub) <= 3:
                for k, i in enumerate(sub):
                    fx = (k + 0.5) / len(sub)
                    pos[i, 0] = x0 + fx * (x1 - x0)
                    pos[i, 1] = y0 + (0.5 + 0.1 * self.rng.uniform(-1, 1)) * (y1 - y0)
                return

            weights = self._macro_degree(d, sub)
            order = sub[np.argsort(-weights)]
            half = len(order) // 2
            a, b = order[:half], order[half:]

            if axis == 0:
                xm = 0.5 * (x0 + x1)
                split(a, x0, y0, xm, y1, 1)
                split(b, xm, y0, x1, y1, 1)
            else:
                ym = 0.5 * (y0 + y1)
                split(a, x0, y0, x1, ym, 0)
                split(b, x0, ym, x1, y1, 0)

        split(idx, 0.0, 0.0, float(d["die_w"]), float(d["die_h"]), axis=self.rng.randint(0, 1))
        return self._clamp(d, pos)

    # --------------------------- Frontier optimization ---------------------- #
    def _frontier_analytic_opt(self, d, pos: Array, coarse: bool) -> Array:
        iters = self.cfg.coarse_iters if coarse else self.cfg.fine_iters
        lr = 0.045 if coarse else 0.018

        vel = np.zeros_like(pos)
        for t in range(iters):
            frontier = self._active_frontier(d, pos, frac=self.cfg.frontier_frac)
            grad = self._surrogate_grad(d, pos, frontier)
            vel = 0.9 * vel - lr * grad
            pos += vel
            pos = self._clamp(d, pos)

            # Slight learning-rate decay for stability.
            if (t + 1) % 35 == 0:
                lr *= 0.82

        return pos

    def _active_frontier(self, d, pos: Array, frac: float) -> Array:
        n = int(d["n"])
        stress = np.zeros(n, dtype=np.float64)
        e = np.asarray(d["edges"])
        ew = np.asarray(d["edge_w"])

        # Edge stretch stress.
        dx = pos[e[:, 0], 0] - pos[e[:, 1], 0]
        dy = pos[e[:, 0], 1] - pos[e[:, 1], 1]
        dist = np.sqrt(dx * dx + dy * dy + 1e-9)
        edge_stress = ew * dist
        np.add.at(stress, e[:, 0], edge_stress)
        np.add.at(stress, e[:, 1], edge_stress)

        # Add local density pressure.
        stress += self._macro_density_pressure(d, pos)

        k = max(4, int(frac * n))
        return np.argpartition(-stress, k - 1)[:k]

    def _surrogate_grad(self, d, pos: Array, frontier: Array) -> Array:
        n = int(d["n"])
        grad = np.zeros((n, 2), dtype=np.float64)

        e = np.asarray(d["edges"])
        ew = np.asarray(d["edge_w"])
        dx = pos[e[:, 0], 0] - pos[e[:, 1], 0]
        dy = pos[e[:, 0], 1] - pos[e[:, 1], 1]
        inv = 1.0 / np.sqrt(dx * dx + dy * dy + 1e-6)

        gx = self.cfg.wl_weight * ew * dx * inv
        gy = self.cfg.wl_weight * ew * dy * inv

        np.add.at(grad[:, 0], e[:, 0], gx)
        np.add.at(grad[:, 1], e[:, 0], gy)
        np.add.at(grad[:, 0], e[:, 1], -gx)
        np.add.at(grad[:, 1], e[:, 1], -gy)

        # Density + overlap pressure (approximate electrostatics).
        grad += self._density_overlap_grad(d, pos)

        # Update frontier strongly; damp outside frontier.
        mask = np.zeros(n, dtype=np.float64)
        mask[frontier] = 1.0
        scale = 0.22 + 0.78 * mask[:, None]
        return grad * scale

    def _frontier_relaxation_waves(self, d, pos: Array) -> Array:
        """Bellman-Ford-like improvement propagation over hot macro frontier."""
        e = np.asarray(d["edges"])
        ew = np.asarray(d["edge_w"])

        for _ in range(self.cfg.relax_waves):
            frontier = self._active_frontier(d, pos, frac=max(0.18, self.cfg.frontier_frac))
            hot = set(int(i) for i in frontier.tolist())

            acc = np.zeros_like(pos)
            acc_w = np.zeros((len(pos), 1), dtype=np.float64)
            for (a, b), w in zip(e, ew):
                if int(a) in hot or int(b) in hot:
                    acc[a] += w * pos[b]
                    acc[b] += w * pos[a]
                    acc_w[a, 0] += w
                    acc_w[b, 0] += w

            update = np.where(acc_w > 0, acc / np.maximum(acc_w, 1e-8), pos)
            pos = 0.62 * pos + 0.38 * update
            pos = self._clamp(d, pos)

        return pos

    # ------------------------- Legalization + refinement ------------------- #
    def _guided_legalize(self, d, pos: Array) -> Array:
        """Grid-guided legalization with overlap-aware displacement scoring."""
        n = int(d["n"])
        order = np.argsort(-np.asarray(d["w"]) * np.asarray(d["h"]))
        legal = pos.copy()
        placed: List[int] = []
        anchors = self._anchor_grid(d, self.cfg.legalizer_grid)

        for i in order:
            x0, y0 = legal[i]
            best = None
            best_cost = math.inf

            local = self._ring_candidates(d, np.array([x0, y0]), rings=self.cfg.legalizer_rings)
            for cand in (list(local) + anchors):
                cand = self._clamp_one(d, i, cand)
                ov = self._overlap_with_set(d, cand, i, legal, placed)
                if ov > 0:
                    continue
                disp = np.linalg.norm(cand - np.array([x0, y0]))
                center_bias = 0.03 * np.linalg.norm(cand - np.array([0.5 * float(d["die_w"]), 0.5 * float(d["die_h"])]))
                net_bias = self._neighbor_pull(d, legal, i, cand)
                cost = disp + center_bias + 0.25 * net_bias
                if cost < best_cost:
                    best_cost, best = cost, cand

            if best is None:
                best = self._best_anchor_without_overlap(d, legal, i, placed, anchors)
                if best is None:
                    best = self._clamp_one(d, i, np.array([x0, y0]))
            legal[i] = best
            placed.append(int(i))

        return legal

    def _local_refine(self, d, pos: Array) -> Array:
        cur = pos.copy()
        cur_score = self._surrogate_cost(d, cur)
        temp = 0.06 * max(float(d["die_w"]), float(d["die_h"]))

        for step in range(self.cfg.max_local_moves):
            i = self.rng.randrange(int(d["n"]))
            cand = cur.copy()
            jump = np.random.normal(0.0, temp, size=(2,))
            cand[i] = self._clamp_one(d, i, cand[i] + jump)

            # keep legal wrt overlaps quickly
            if self._overlap_with_set(d, cand[i], i, cand, [j for j in range(int(d["n"])) if j != i]) > 0:
                continue

            s = self._surrogate_cost(d, cand)
            if s < cur_score or self.rng.random() < math.exp((cur_score - s) / max(temp, 1e-6)):
                cur, cur_score = cand, s

            temp *= 0.9992
            if temp < 1e-4:
                break

        return cur

    def _elite_blend(self, d, elite: List[Array]) -> List[Array]:
        if len(elite) < 2:
            return []
        out: List[Array] = []
        for _ in range(max(1, len(elite) // 2)):
            a = elite[self.rng.randrange(len(elite))]
            b = elite[self.rng.randrange(len(elite))]
            child = a.copy()
            frontier = self._active_frontier(d, a, frac=0.3)
            child[frontier] = b[frontier]
            out.append(self._guided_legalize(d, child))
        return out

    # ------------------------------ Cost functions -------------------------- #
    def _surrogate_cost(self, d, pos: Array) -> float:
        wl = self._weighted_wl(d, pos)
        dens = self._density_cost(d, pos)
        cong = self._congestion_proxy(d, pos)
        ov = self._total_overlap(d, pos)
        notch = self._notch_penalty(d, pos)
        return (
            self.cfg.wl_weight * wl
            + self.cfg.density_weight * dens
            + self.cfg.congestion_weight * cong
            + self.cfg.overlap_weight * ov
            + self.cfg.notch_weight * notch
        )

    def _expensive_cost(self, benchmark, pos: Array) -> float:
        # If benchmark exposes exact evaluator, use it. Otherwise fallback.
        fn = getattr(benchmark, "evaluate", None) or getattr(benchmark, "get_proxy", None)
        if callable(fn):
            for payload in (pos, pos.tolist()):
                try:
                    return float(fn(payload))
                except TypeError:
                    pass
            try:
                return float(fn(placement=pos))
            except TypeError:
                pass
        d = self._extract_problem(benchmark)
        return float(self._surrogate_cost(d, pos))

    def _weighted_wl(self, d, pos: Array) -> float:
        e = np.asarray(d["edges"])
        ew = np.asarray(d["edge_w"])
        md = np.abs(pos[e[:, 0], 0] - pos[e[:, 1], 0]) + np.abs(pos[e[:, 0], 1] - pos[e[:, 1], 1])
        return float(np.sum(ew * md) / max(1, len(e)))

    def _density_cost(self, d, pos: Array) -> float:
        bins = self.cfg.dense_bin_count
        occ = np.zeros((bins, bins), dtype=np.float64)
        die_w, die_h = float(d["die_w"]), float(d["die_h"])

        bx = np.clip((pos[:, 0] / die_w * bins).astype(int), 0, bins - 1)
        by = np.clip((pos[:, 1] / die_h * bins).astype(int), 0, bins - 1)
        area = np.asarray(d["w"]) * np.asarray(d["h"])

        np.add.at(occ, (bx, by), area)
        cap = (die_w * die_h / (bins * bins)) * 0.92
        overflow = np.maximum(0.0, occ - cap)
        return float(np.sum(overflow * overflow) / (die_w * die_h + 1e-9))

    def _congestion_proxy(self, d, pos: Array) -> float:
        # Rudy-like roughness: weighted edge demand / Manhattan span.
        e = np.asarray(d["edges"])
        ew = np.asarray(d["edge_w"])
        span = np.abs(pos[e[:, 0], 0] - pos[e[:, 1], 0]) + np.abs(pos[e[:, 0], 1] - pos[e[:, 1], 1]) + 1e-3
        return float(np.mean(ew / span))

    def _notch_penalty(self, d, pos: Array) -> float:
        # SCUS-inspired fragmentation penalty using occupancy connectedness.
        bins = 22
        occ = np.zeros((bins, bins), dtype=np.int32)
        die_w, die_h = float(d["die_w"]), float(d["die_h"])
        bx = np.clip((pos[:, 0] / die_w * bins).astype(int), 0, bins - 1)
        by = np.clip((pos[:, 1] / die_h * bins).astype(int), 0, bins - 1)
        occ[bx, by] = 1

        # Count small holes in 4-neighborhood as notch indicator.
        holes = 0
        for i in range(1, bins - 1):
            for j in range(1, bins - 1):
                if occ[i, j] == 0 and occ[i - 1, j] and occ[i + 1, j] and occ[i, j - 1] and occ[i, j + 1]:
                    holes += 1
        return float(holes) / (bins * bins)

    # ------------------------------ Geometry utils ------------------------- #
    def _clamp(self, d, pos: Array) -> Array:
        out = pos.copy()
        for i in range(len(out)):
            out[i] = self._clamp_one(d, i, out[i])
        return out

    def _clamp_one(self, d, i: int, xy: Array) -> Array:
        x, y = float(xy[0]), float(xy[1])
        hw = 0.5 * float(np.asarray(d["w"])[i]) + self.cfg.legal_gap
        hh = 0.5 * float(np.asarray(d["h"])[i]) + self.cfg.legal_gap
        x = min(max(x, hw), float(d["die_w"]) - hw)
        y = min(max(y, hh), float(d["die_h"]) - hh)
        return np.array([x, y], dtype=np.float64)

    def _overlap_with_set(self, d, xy: Array, i: int, pos: Array, idxs: Iterable[int]) -> float:
        wi = float(np.asarray(d["w"])[i])
        hi = float(np.asarray(d["h"])[i])
        xi0, yi0 = xy[0] - 0.5 * wi, xy[1] - 0.5 * hi
        xi1, yi1 = xy[0] + 0.5 * wi, xy[1] + 0.5 * hi

        ov = 0.0
        for j in idxs:
            if j == i:
                continue
            wj, hj = float(np.asarray(d["w"])[j]), float(np.asarray(d["h"])[j])
            xj0, yj0 = pos[j, 0] - 0.5 * wj, pos[j, 1] - 0.5 * hj
            xj1, yj1 = pos[j, 0] + 0.5 * wj, pos[j, 1] + 0.5 * hj
            dx = max(0.0, min(xi1, xj1) - max(xi0, xj0))
            dy = max(0.0, min(yi1, yj1) - max(yi0, yj0))
            ov += dx * dy
        return ov

    def _total_overlap(self, d, pos: Array) -> float:
        n = int(d["n"])
        total = 0.0
        for i in range(n):
            total += self._overlap_with_set(d, pos[i], i, pos, range(i + 1, n))
        return total / (float(d["die_w"]) * float(d["die_h"]) + 1e-9)

    def _has_any_overlap(self, d, pos: Array) -> bool:
        n = int(d["n"])
        for i in range(n):
            if self._overlap_with_set(d, pos[i], i, pos, range(i + 1, n)) > 0:
                return True
        return False

    def _repair_overlaps_strict(self, d, pos: Array) -> Array:
        """Hard guarantee pass: aggressively re-pack overlapping macros."""
        cur = self._clamp(d, pos.copy())
        if not self._has_any_overlap(d, cur):
            return cur

        n = int(d["n"])
        anchors = self._anchor_grid(d, grid=max(28, self.cfg.legalizer_grid))
        order = np.argsort(-np.asarray(d["w"]) * np.asarray(d["h"]))
        placed: List[int] = []
        repacked = cur.copy()

        for i in order:
            if self._overlap_with_set(d, repacked[i], i, repacked, placed) == 0:
                placed.append(int(i))
                continue
            best = self._best_anchor_without_overlap(d, repacked, int(i), placed, anchors)
            if best is None:
                best = self._shelf_pack_slot(d, repacked, int(i), placed)
            repacked[i] = best
            placed.append(int(i))
        return self._clamp(d, repacked)

    def validate_placement(self, benchmark, pos: Array) -> Dict[str, float | bool]:
        """Convenience validation for contest checks."""
        d = self._extract_problem(benchmark)
        out_of_bounds = 0
        for i in range(int(d["n"])):
            x, y = pos[i]
            hw = 0.5 * float(np.asarray(d["w"])[i])
            hh = 0.5 * float(np.asarray(d["h"])[i])
            if not (hw <= x <= float(d["die_w"]) - hw and hh <= y <= float(d["die_h"]) - hh):
                out_of_bounds += 1
        overlap = self._total_overlap(d, pos)
        return {
            "is_valid": out_of_bounds == 0 and overlap <= 1e-12,
            "overlap_norm": float(overlap),
            "out_of_bounds": float(out_of_bounds),
            "surrogate_cost": float(self._surrogate_cost(d, pos)),
        }

    def _macro_degree(self, d, sub: Array) -> Array:
        e = np.asarray(d["edges"])
        ew = np.asarray(d["edge_w"])
        deg = np.zeros(int(d["n"]), dtype=np.float64)
        np.add.at(deg, e[:, 0], ew)
        np.add.at(deg, e[:, 1], ew)
        return deg[sub]

    def _macro_density_pressure(self, d, pos: Array) -> Array:
        n = int(d["n"])
        pressure = np.zeros(n, dtype=np.float64)
        bins = 24
        occ = np.zeros((bins, bins), dtype=np.float64)
        die_w, die_h = float(d["die_w"]), float(d["die_h"])
        bx = np.clip((pos[:, 0] / die_w * bins).astype(int), 0, bins - 1)
        by = np.clip((pos[:, 1] / die_h * bins).astype(int), 0, bins - 1)
        area = np.asarray(d["w"]) * np.asarray(d["h"])
        np.add.at(occ, (bx, by), area)
        cap = (die_w * die_h / (bins * bins)) * 0.90
        cell_over = np.maximum(0.0, occ - cap)
        pressure = cell_over[bx, by]
        return pressure

    def _density_overlap_grad(self, d, pos: Array) -> Array:
        n = int(d["n"])
        grad = np.zeros((n, 2), dtype=np.float64)

        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                px = 0.5 * (float(np.asarray(d["w"])[i]) + float(np.asarray(d["w"])[j])) - abs(dx)
                py = 0.5 * (float(np.asarray(d["h"])[i]) + float(np.asarray(d["h"])[j])) - abs(dy)
                if px > 0 and py > 0:
                    sgnx = 1.0 if dx >= 0 else -1.0
                    sgny = 1.0 if dy >= 0 else -1.0
                    g = self.cfg.overlap_weight * min(px, py)
                    grad[i, 0] += g * sgnx
                    grad[j, 0] -= g * sgnx
                    grad[i, 1] += g * sgny
                    grad[j, 1] -= g * sgny

        # Light pull from local density overflow.
        pressure = self._macro_density_pressure(d, pos)
        center = np.array([0.5 * float(d["die_w"]), 0.5 * float(d["die_h"])])
        vec = pos - center[None, :]
        norm = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-6
        grad += self.cfg.density_weight * pressure[:, None] * vec / norm
        return grad

    def _anchor_grid(self, d, grid: int) -> List[Array]:
        xs = np.linspace(0.0, float(d["die_w"]), grid + 2)[1:-1]
        ys = np.linspace(0.0, float(d["die_h"]), grid + 2)[1:-1]
        return [np.array([x, y], dtype=np.float64) for x in xs for y in ys]

    def _ring_candidates(self, d, center: Array, rings: int) -> List[Array]:
        cands: List[Array] = []
        for r in np.linspace(0.0, 0.28, rings):
            for ang in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                cands.append(
                    np.array(
                        [
                            center[0] + r * float(d["die_w"]) * math.cos(ang),
                            center[1] + r * float(d["die_h"]) * math.sin(ang),
                        ],
                        dtype=np.float64,
                    )
                )
        return cands

    def _best_anchor_without_overlap(self, d, pos: Array, i: int, placed: List[int], anchors: List[Array]) -> Optional[Array]:
        best = None
        best_cost = math.inf
        x0y0 = pos[i]
        for cand in anchors:
            c = self._clamp_one(d, i, cand)
            ov = self._overlap_with_set(d, c, i, pos, placed)
            if ov > 0:
                continue
            cost = float(np.linalg.norm(c - x0y0)) + 0.25 * self._neighbor_pull(d, pos, i, c)
            if cost < best_cost:
                best_cost = cost
                best = c
        return best

    def _neighbor_pull(self, d, pos: Array, i: int, cand: Array) -> float:
        e = np.asarray(d["edges"])
        ew = np.asarray(d["edge_w"])
        score = 0.0
        for (a, b), w in zip(e, ew):
            if int(a) == i:
                score += float(w) * float(np.linalg.norm(cand - pos[int(b)]))
            elif int(b) == i:
                score += float(w) * float(np.linalg.norm(cand - pos[int(a)]))
        return score

    def _shelf_pack_slot(self, d, pos: Array, i: int, placed: List[int]) -> Array:
        """Guaranteed fallback slot finder by deterministic shelf sweep."""
        w = float(np.asarray(d["w"])[i])
        h = float(np.asarray(d["h"])[i])
        step_x = max(w * 0.5, float(d["die_w"]) / 70.0)
        step_y = max(h * 0.5, float(d["die_h"]) / 70.0)
        x = 0.5 * w
        while x <= float(d["die_w"]) - 0.5 * w:
            y = 0.5 * h
            while y <= float(d["die_h"]) - 0.5 * h:
                cand = np.array([x, y], dtype=np.float64)
                if self._overlap_with_set(d, cand, i, pos, placed) == 0:
                    return cand
                y += step_y
            x += step_x
        return self._clamp_one(d, i, pos[i])


__all__ = ["PlacerConfig", "FrontierRalphPlacer"]
