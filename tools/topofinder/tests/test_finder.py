
from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from topofinder.demand import AllReduceGroup, Demand
from topofinder.finder import INTERFACES_PER_RING, find_topology, split_degree

def test_wire_bytes():
    g = AllReduceGroup(tuple(range(8)), 1_000.0)
    assert g.wire_bytes == pytest.approx(2 * 7 * 1_000.0)
    assert AllReduceGroup((0,), 1_000.0).wire_bytes == 0.0

def test_dp_split():
    d = Demand.data_parallel(nhosts=16, model_bytes=1e9)
    split = split_degree(d, degree=4)
    assert split.allreduce == 4
    assert split.model_parallel == 0
    assert split.rings == 2

def test_split_proportions():
    n = 16
    ar_bytes = 1e6
    ar_wire = 2 * (n - 1) * ar_bytes
    per_pair = ar_wire / (n * (n - 1))  # total MP == total AllReduce
    d = Demand.with_uniform_alltoall(n, ar_bytes, per_pair)
    assert d.mp_over_allreduce == pytest.approx(1.0)

    split = split_degree(d, degree=8)
    assert split.allreduce == 4
    assert split.model_parallel == 4

def test_split_min_ring():
    d = Demand.with_uniform_alltoall(16, model_bytes=1.0, alltoall_bytes_per_pair=1e9)
    split = split_degree(d, degree=8)
    assert split.rings >= 1
    assert split.allreduce >= INTERFACES_PER_RING

def test_degree_too_small():
    d = Demand.data_parallel(8, 1e6)
    with pytest.raises(ValueError, match="at least 2"):
        split_degree(d, degree=1)

def test_artifact_split():
    d = Demand.with_uniform_alltoall(16, 1e6, 1e6)
    paper = split_degree(d, degree=8)
    artifact = split_degree(d, degree=8, mp_degree_override=0)
    assert artifact.model_parallel == 0
    assert artifact.allreduce == 8
    assert paper.model_parallel > 0, "paper split should fund matchings here"

@pytest.mark.parametrize("degree", [2, 4, 6, 8])
@pytest.mark.parametrize("nhosts", [16, 32, 128])
def test_fabric_degree(nhosts, degree):
    d = Demand.with_uniform_alltoall(nhosts, model_bytes=1e9, alltoall_bytes_per_pair=1e5)
    plan = find_topology(d, degree=degree)
    used = plan.interface_usage()
    assert used.max() <= degree
    assert used.min() >= 1
    assert nx.is_connected(plan.graph())
    plan.check()

def test_matching_heavy_pairs():
    n = 8
    mp = np.full((n, n), 1.0)
    np.fill_diagonal(mp, 0.0)
    mp[2, 5] = mp[5, 2] = 1e9
    d = Demand(nhosts=n, allreduce=[AllReduceGroup(tuple(range(n)), 1e3)], mp=mp)

    plan = find_topology(d, degree=4, mp_degree_override=1)
    assert (2, 5) in plan.cables, f"heavy pair not cabled: {sorted(set(plan.cables))}"

def test_matching_perfect():
    n = 16
    d = Demand.with_uniform_alltoall(n, 1e6, 1e6)
    plan = find_topology(d, degree=6, mp_degree_override=2)
    assert plan.split is not None
    assert plan.split.rings == 2
    assert plan.split.model_parallel == 2
    assert len(plan.cables) == 2 * n + 2 * (n // 2)
    assert set(plan.interface_usage()) == {6}

def test_matching_discount():
    n = 8
    mp = np.zeros((n, n))
    mp[0, 1] = mp[1, 0] = 100.0
    mp[2, 3] = mp[3, 2] = 90.0
    d = Demand(nhosts=n, allreduce=[AllReduceGroup(tuple(range(n)), 1e3)], mp=mp)

    plan = find_topology(d, degree=4, mp_degree_override=2)
    mp_cables = [c for c in plan.cables if c in {(0, 1), (2, 3)}]
    assert (0, 1) in mp_cables
    assert (2, 3) in mp_cables

def test_odd_hosts():
    n = 15
    d = Demand.with_uniform_alltoall(n, 1e6, 1e6)
    plan = find_topology(d, degree=4, mp_degree_override=1)
    plan.check()
    assert plan.interface_usage().min() < plan.interface_usage().max()

def test_odd_degree():
    d = Demand.data_parallel(16, 1e9)
    plan = find_topology(d, degree=5)
    assert plan.interface_usage().max() == 4

def test_ring_strides_recorded():
    d = Demand.data_parallel(128, 1e9)
    plan = find_topology(d, degree=8)
    assert plan.split is not None
    assert plan.split.rings == 4
    strides = plan.ring_strides[128]
    assert len(strides) == 4
    assert strides[0] == 1

def test_stride_exhaustion():
    plan = find_topology(Demand.data_parallel(6, 1e9), degree=4)
    assert plan.ring_strides == {6: [1]}
    assert plan.interface_usage().max() == 2

def _peak_load(plan, demand):
    g = nx.Graph()
    g.add_nodes_from(range(plan.nhosts))
    g.add_edges_from(plan.cables)
    m = demand.mp.copy()
    for grp in demand.allreduce:
        strides = plan.ring_strides.get(grp.group_size) or [1]
        share = 2.0 * (grp.group_size - 1) / grp.group_size * grp.bytes_per_host / len(strides)
        for p in strides:
            for i, src in enumerate(grp.members):
                m[src, grp.members[(i + p) % grp.group_size]] += share
    load = {}
    for src in range(demand.nhosts):
        paths = nx.single_source_shortest_path(g, src)
        for dst in range(demand.nhosts):
            if src == dst or m[src, dst] <= 0:
                continue
            path = paths[dst]
            for a, b in zip(path, path[1:]):
                load[(min(a, b), max(a, b))] = load.get((min(a, b), max(a, b)), 0.0) + m[src, dst]
    return max(load.values())

def test_matchings_help_local_traffic():
    n, model = 128, 14e9
    demand = Demand.with_expert_parallel(n, model, 8, 1.5 * 2 * (n - 1) * model / (n * 7))
    with_matchings = find_topology(demand, degree=8)
    rings_only = find_topology(demand, degree=8, mp_degree_override=0)
    assert _peak_load(with_matchings, demand) < _peak_load(rings_only, demand)

def test_matchings_hurt_uniform_traffic():
    n, model = 128, 14e9
    demand = Demand.with_uniform_alltoall(n, model, 0.4 * 2 * (n - 1) * model / (n * (n - 1)))
    with_matchings = find_topology(demand, degree=4)
    rings_only = find_topology(demand, degree=4, mp_degree_override=0)
    assert _peak_load(rings_only, demand) < _peak_load(with_matchings, demand)
