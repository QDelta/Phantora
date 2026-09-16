"""Regular AllReduce rings: host i is followed by (i+p) mod n, valid iff gcd(p, n) == 1."""

from __future__ import annotations

from math import gcd
from typing import Sequence

__all__ = [
    "canonical_stride",
    "coprime_count",
    "totient_perms",
    "select_permutations",
    "ring_cables",
]


def canonical_stride(p: int, n: int) -> int:
    p %= n
    return min(p, n - p)


def totient_perms(n: int, group_size: int) -> list[int]:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if group_size < 2:
        raise ValueError(f"group_size must be at least 2, got {group_size}")
    if n % group_size != 0:
        raise ValueError(
            f"group_size {group_size} must divide the host count {n}; a ring "
            "cannot cover a partial coset"
        )

    base = n // group_size
    out: set[int] = set()
    for j in range(1, group_size + 1):
        if gcd(group_size, j) != 1:
            continue
        stride = base * j
        if stride % n == 0:
            continue
        out.add(canonical_stride(stride, n))

    out.discard(0)
    return sorted(out)


def select_permutations(
    n: int, num_rings: int, candidates: Sequence[int]
) -> list[int]:
    cands = sorted(set(candidates))
    if not cands:
        raise ValueError("no candidate strides to select from")
    if num_rings <= 0:
        return []
    if num_rings >= len(cands):
        return cands

    chosen = [cands[0]]
    if num_rings == 1:
        return chosen

    # n^(1/d), not (max/min)^(1/(d-1)).
    ratio = n ** (1.0 / num_rings)

    current = float(cands[0])
    for _ in range(num_rings - 1):
        target = current * ratio
        remaining = [c for c in cands if c not in chosen]
        if not remaining:
            break
        pick = min(remaining, key=lambda c: (abs(c - target), c))
        chosen.append(pick)
        current = float(pick)

    return sorted(chosen)


def ring_cables(n: int, stride: int) -> list[tuple[int, int]]:
    if stride % n == 0:
        raise ValueError(f"stride {stride} is a no-op modulo {n}")

    cables: set[tuple[int, int]] = set()
    visited: set[int] = set()
    for start in range(n):
        if start in visited:
            continue
        node = start
        while True:
            visited.add(node)
            nxt = (node + stride) % n
            cables.add((min(node, nxt), max(node, nxt)))
            node = nxt
            if node == start:
                break

    return sorted(cables)


def coprime_count(n: int) -> int:
    return sum(1 for p in range(1, n + 1) if gcd(p, n) == 1)
