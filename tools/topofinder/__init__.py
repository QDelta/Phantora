"""Topology search for degree-constrained direct-connect fabrics."""

from .demand import AllReduceGroup, Demand
from .emit import netconfig_direct_connect, spec_from_plan, write_spec
from .finder import DegreeSplit, FabricPlan, find_topology, split_degree
from .totient import (
    canonical_stride,
    coprime_count,
    ring_cables,
    select_permutations,
    totient_perms,
)

__all__ = [
    "AllReduceGroup",
    "Demand",
    "DegreeSplit",
    "FabricPlan",
    "canonical_stride",
    "coprime_count",
    "find_topology",
    "netconfig_direct_connect",
    "ring_cables",
    "select_permutations",
    "spec_from_plan",
    "split_degree",
    "totient_perms",
    "write_spec",
]
