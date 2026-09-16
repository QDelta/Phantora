"""TopoOpt Table 2 cost model. Used to pick a Fat-tree bandwidth of equal cost."""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "COMPONENT_PRICES",
    "CostBreakdown",
    "component_price",
    "direct_connect_cost",
    "fat_tree_cost",
    "fat_tree_ports",
    "cost_matched_bandwidth",
]

# Table 2, USD, keyed by link Gbps. Optical parts do not vary with bandwidth.
COMPONENT_PRICES: dict[int, dict[str, float]] = {
    10: {"transceiver": 20, "nic": 185, "switch_port": 94, "patch_panel_port": 100, "ocs_port": 520, "one_by_two": 25},
    25: {"transceiver": 39, "nic": 185, "switch_port": 144, "patch_panel_port": 100, "ocs_port": 520, "one_by_two": 25},
    40: {"transceiver": 39, "nic": 354, "switch_port": 144, "patch_panel_port": 100, "ocs_port": 520, "one_by_two": 25},
    100: {"transceiver": 99, "nic": 678, "switch_port": 187, "patch_panel_port": 100, "ocs_port": 520, "one_by_two": 25},
    200: {"transceiver": 198, "nic": 815, "switch_port": 374, "patch_panel_port": 100, "ocs_port": 520, "one_by_two": 25},
}

# 30 cents/m, length ~ U(0, 1000) m. Use the expectation so costs are reproducible.
FIBER_COST_PER_METRE = 0.30
MEAN_FIBER_METRES = 500.0
FIBER_COST = FIBER_COST_PER_METRE * MEAN_FIBER_METRES

_TABULATED = sorted(COMPONENT_PRICES)


def component_price(component: str, bandwidth_gbps: float) -> float:
    if bandwidth_gbps <= 0:
        raise ValueError(f"bandwidth must be positive, got {bandwidth_gbps}")

    lo, hi = _TABULATED[0], _TABULATED[-1]
    if bandwidth_gbps <= lo:
        return float(COMPONENT_PRICES[lo][component])
    if bandwidth_gbps > hi:
        return (bandwidth_gbps / hi) * float(COMPONENT_PRICES[hi][component])

    for a, b in zip(_TABULATED, _TABULATED[1:]):
        if a <= bandwidth_gbps <= b:
            t = (bandwidth_gbps - a) / (b - a)
            pa = float(COMPONENT_PRICES[a][component])
            pb = float(COMPONENT_PRICES[b][component])
            return pa + t * (pb - pa)
    raise AssertionError("unreachable")


@dataclass
class CostBreakdown:

    label: str
    total: float
    items: dict[str, float] = field(default_factory=dict)

def direct_connect_cost(
    nhosts: int, degree: int, bandwidth_gbps: float
) -> CostBreakdown:
    interfaces = nhosts * degree
    items = {
        "nic": interfaces * component_price("nic", bandwidth_gbps),
        "transceiver": interfaces * component_price("transceiver", bandwidth_gbps),
        "fiber": interfaces * FIBER_COST,
        "patch_panel_port": 2 * interfaces * component_price(
            "patch_panel_port", bandwidth_gbps
        ),
        "one_by_two_switch": interfaces * component_price("one_by_two", bandwidth_gbps),
    }
    label = f"TopoOpt n={nhosts} d={degree} B={bandwidth_gbps:g}G"
    return CostBreakdown(label, sum(items.values()), items)


def fat_tree_ports(nhosts: int, oversub_ratio: float = 1.0) -> dict[str, float]:
    if oversub_ratio < 1.0:
        raise ValueError(f"oversub_ratio must be at least 1, got {oversub_ratio}")

    host_links = float(nhosts)
    uplinks = nhosts / oversub_ratio

    links = host_links + 2 * uplinks
    switch_ports = host_links + 4 * uplinks
    return {
        "links": links,
        "switch_ports": switch_ports,
        "nics": float(nhosts),
        "transceivers": float(nhosts) + switch_ports,
    }


def fat_tree_cost(
    nhosts: int, link_bandwidth_gbps: float, oversub_ratio: float = 1.0
) -> CostBreakdown:
    counts = fat_tree_ports(nhosts, oversub_ratio)
    items = {
        "nic": counts["nics"] * component_price("nic", link_bandwidth_gbps),
        "switch_port": counts["switch_ports"]
        * component_price("switch_port", link_bandwidth_gbps),
        "transceiver": counts["transceivers"]
        * component_price("transceiver", link_bandwidth_gbps),
        "fiber": counts["links"] * FIBER_COST,
    }
    kind = "Fat-tree" if oversub_ratio == 1.0 else f"{oversub_ratio:g}:1 Fat-tree"
    label = f"{kind} n={nhosts} link={link_bandwidth_gbps:g}G"
    return CostBreakdown(label, sum(items.values()), items)


def cost_matched_bandwidth(
    nhosts: int,
    degree: int,
    bandwidth_gbps: float,
    oversub_ratio: float = 1.0,
    tolerance: float = 1e-6,
) -> float:
    budget = direct_connect_cost(nhosts, degree, bandwidth_gbps).total

    def cost_of(b_prime: float) -> float:
        return fat_tree_cost(nhosts, degree * b_prime, oversub_ratio).total

    lo, hi = 1e-3, bandwidth_gbps
    while cost_of(hi) < budget:
        hi *= 2
        if hi > 1e6:
            raise RuntimeError("no cost-matched bandwidth found below 1 Pbps")

    while hi - lo > tolerance * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if cost_of(mid) < budget:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
