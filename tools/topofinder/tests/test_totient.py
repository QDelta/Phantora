
from __future__ import annotations

from math import gcd

import pytest

from topofinder.totient import (
    canonical_stride,
    coprime_count,
    ring_cables,
    select_permutations,
    totient_perms,
)

def test_twelve_hosts():
    raw = [p for p in range(1, 12) if gcd(p, 12) == 1]
    assert raw == [1, 5, 7, 11]

    assert totient_perms(12, 12) == [1, 5]

def test_candidate_count():
    for n in (8, 12, 16, 30, 128):
        raw = [p for p in range(1, n) if gcd(p, n) == 1]
        assert len(raw) == coprime_count(n) - 1 or len(raw) == coprime_count(n)
        for p in totient_perms(n, n):
            assert gcd(p, n) == 1

@pytest.mark.parametrize("n", [8, 12, 16, 24, 128])
def test_hamiltonian(n):
    for p in totient_perms(n, n):
        cables = ring_cables(n, p)
        assert len(cables) == n
        deg = {i: 0 for i in range(n)}
        for u, v in cables:
            deg[u] += 1
            deg[v] += 1
        assert set(deg.values()) == {2}

def test_subgroup_cosets():
    n, g = 16, 4
    for p in totient_perms(n, g):
        assert p % (n // g) == 0
        seen, node = set(), 0
        for _ in range(g):
            seen.add(node)
            node = (node + p) % n
        assert node == 0
        assert len(seen) == g

def test_subgroup_divides():
    with pytest.raises(ValueError, match="must divide"):
        totient_perms(12, 5)

def test_canonical_stride():
    assert canonical_stride(11, 12) == 1
    assert canonical_stride(7, 12) == 5
    assert canonical_stride(5, 12) == 5

def test_select_geometric():
    n = 128
    cands = totient_perms(n, n)
    chosen = select_permutations(n, 4, cands)
    assert len(chosen) == 4
    assert chosen[0] == 1
    assert chosen == sorted(set(chosen))
    gaps = [b - a for a, b in zip(chosen, chosen[1:])]
    assert gaps == sorted(gaps), f"expected widening gaps, got {chosen}"

def test_select_degenerate():
    cands = totient_perms(16, 16)
    assert select_permutations(16, 0, cands) == []
    assert select_permutations(16, 1, cands) == [1]
    assert select_permutations(16, 99, cands) == cands

def test_geometric_diameter():
    import networkx as nx

    n, rings = 128, 4
    cands = totient_perms(n, n)

    def diameter(strides):
        g = nx.Graph()
        g.add_nodes_from(range(n))
        for p in strides:
            g.add_edges_from(ring_cables(n, p))
        return nx.diameter(g)

    geometric = diameter(select_permutations(n, rings, cands))
    adjacent = diameter(cands[:rings])
    assert geometric < adjacent, (
        f"geometric spacing gave diameter {geometric}, "
        f"smallest-strides gave {adjacent}"
    )

def test_diameter_bound():
    import networkx as nx

    n = 128
    cands = totient_perms(n, n)
    for rings in (2, 3, 4):
        g = nx.Graph()
        g.add_nodes_from(range(n))
        for p in select_permutations(n, rings, cands):
            g.add_edges_from(ring_cables(n, p))
        bound = rings * n ** (1.0 / rings)
        assert nx.diameter(g) <= bound, (
            f"{rings} rings on {n} hosts: diameter {nx.diameter(g)} "
            f"exceeds bound {bound:.1f}"
        )
