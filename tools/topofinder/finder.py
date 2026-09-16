"""Degree split, then rings and matchings. mp_degree_override=0 matches the artifact."""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .demand import Demand
from .totient import ring_cables, select_permutations, totient_perms

__all__ = ["FabricPlan", "DegreeSplit", "split_degree", "find_topology"]

INTERFACES_PER_RING = 2


@dataclass(frozen=True)
class DegreeSplit:
    allreduce: int
    model_parallel: int

    @property
    def total(self) -> int:
        return self.allreduce + self.model_parallel

    @property
    def rings(self) -> int:
        return self.allreduce // INTERFACES_PER_RING


@dataclass
class FabricPlan:

    nhosts: int
    degree: int
    cables: list[tuple[int, int]]
    ring_strides: dict[int, list[int]] = field(default_factory=dict)
    split: DegreeSplit | None = None

    def interface_usage(self) -> np.ndarray:
        used = np.zeros(self.nhosts, dtype=int)
        for u, v in self.cables:
            used[u] += 1
            used[v] += 1
        return used

    def graph(self) -> nx.MultiGraph:
        g = nx.MultiGraph()
        g.add_nodes_from(range(self.nhosts))
        g.add_edges_from(self.cables)
        return g

    def check(self) -> None:
        used = self.interface_usage()
        over = np.nonzero(used > self.degree)[0]
        if over.size:
            h = int(over[0])
            raise ValueError(
                f"host {h} needs {used[h]} interfaces but degree is {self.degree}"
            )
        idle = np.nonzero(used == 0)[0]
        if idle.size:
            raise ValueError(f"host {int(idle[0])} has no cables")
        if not nx.is_connected(self.graph()):
            parts = [len(c) for c in nx.connected_components(self.graph())]
            raise ValueError(f"fabric is disconnected, component sizes {parts}")


def split_degree(
    demand: Demand, degree: int, mp_degree_override: int | None = None
) -> DegreeSplit:
    if degree < INTERFACES_PER_RING:
        raise ValueError(
            f"degree must be at least {INTERFACES_PER_RING} to fund one ring, "
            f"got {degree}"
        )

    if mp_degree_override is not None:
        if not 0 <= mp_degree_override <= degree - INTERFACES_PER_RING:
            raise ValueError(
                f"mp_degree_override must be in 0..{degree - INTERFACES_PER_RING}"
            )
        return DegreeSplit(degree - mp_degree_override, mp_degree_override)

    ar = demand.allreduce_wire_bytes
    mp = demand.mp_wire_bytes
    total = ar + mp
    if total <= 0:
        return DegreeSplit(degree, 0)

    if mp <= 0:
        return DegreeSplit(degree, 0)

    d_ar = round(degree * ar / total)
    d_ar -= d_ar % INTERFACES_PER_RING
    d_ar = max(INTERFACES_PER_RING, min(degree, d_ar))
    return DegreeSplit(d_ar, degree - d_ar)


def _allocate_rings(demand: Demand, num_rings: int) -> dict[int, int]:
    by_size = demand.allreduce_by_group_size()
    if not by_size or num_rings <= 0:
        return {}

    total = sum(by_size.values())
    if total <= 0:
        return {max(by_size): num_rings}

    exact = {g: num_rings * b / total for g, b in by_size.items()}
    alloc = {g: int(v) for g, v in exact.items()}
    left = num_rings - sum(alloc.values())
    order = sorted(exact, key=lambda g: (-(exact[g] - alloc[g]), -g))
    for g in order[:left]:
        alloc[g] += 1

    busiest = max(by_size, key=lambda g: (by_size[g], g))
    if alloc.get(busiest, 0) == 0:
        donor = max(alloc, key=lambda g: alloc[g])
        if alloc[donor] > 0:
            alloc[donor] -= 1
            alloc[busiest] = 1

    return {g: k for g, k in alloc.items() if k > 0}


def _build_allreduce_cables(
    demand: Demand, num_rings: int
) -> tuple[list[tuple[int, int]], dict[int, list[int]]]:
    n = demand.nhosts
    cables: list[tuple[int, int]] = []
    strides_by_group: dict[int, list[int]] = {}

    alloc = _allocate_rings(demand, num_rings)
    if not alloc and num_rings > 0:
        alloc = {n: num_rings}

    for group_size, k in sorted(alloc.items()):
        if n % group_size != 0:
            group_size = n
        strides = select_permutations(n, k, totient_perms(n, group_size))
        strides_by_group.setdefault(group_size, [])
        for p in strides:
            if p in strides_by_group[group_size]:
                continue
            strides_by_group[group_size].append(p)
            cables.extend(ring_cables(n, p))

    return cables, strides_by_group


def _build_mp_cables(demand: Demand, num_matchings: int) -> list[tuple[int, int]]:
    n = demand.nhosts
    cables: list[tuple[int, int]] = []
    if num_matchings <= 0:
        return cables

    residual = demand.mp.copy()
    weights = residual + residual.T

    for _ in range(num_matchings):
        g = nx.Graph()
        g.add_nodes_from(range(n))
        for u in range(n):
            for v in range(u + 1, n):
                g.add_edge(u, v, weight=float(weights[u, v]))

        matching = nx.max_weight_matching(g, maxcardinality=True)
        if not matching:
            break

        for u, v in sorted(tuple(sorted(e)) for e in matching):
            cables.append((u, v))
            weights[u, v] *= 0.5
            weights[v, u] *= 0.5

    return cables


def find_topology(
    demand: Demand,
    degree: int,
    mp_degree_override: int | None = None,
) -> FabricPlan:
    n = demand.nhosts
    if n < 2:
        raise ValueError(f"need at least 2 hosts, got {n}")

    split = split_degree(demand, degree, mp_degree_override)
    ar_cables, strides = _build_allreduce_cables(demand, split.rings)
    mp_cables = _build_mp_cables(demand, split.model_parallel)

    plan = FabricPlan(
        nhosts=n,
        degree=degree,
        cables=ar_cables + mp_cables,
        ring_strides=strides,
        split=split,
    )
    plan.check()
    return plan
