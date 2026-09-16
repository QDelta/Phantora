"""Ideal Switch, cost-matched Fat-tree, independently cost-matched 2:1 tree."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .cost import cost_matched_bandwidth, direct_connect_cost, fat_tree_cost
from .emit import netconfig_fat_tree, netconfig_ideal_switch

__all__ = ["Baseline", "fat_tree_arity", "build_baselines", "write_baselines"]


@dataclass
class Baseline:
    name: str
    netconfig: str
    host_bw_gbps: float
    cost_usd: float
    notes: str = ""


def fat_tree_arity(nhosts: int) -> int:
    k = round((4 * nhosts) ** (1 / 3))
    for candidate in (k - 1, k, k + 1):
        if candidate > 0 and candidate % 2 == 0 and candidate**3 // 4 == nhosts:
            return candidate
    raise ValueError(
        f"{nhosts} hosts is not k^3/4 for any even k, so no exact Fat-tree "
        f"exists; the nearest sizes are {(k - 1) ** 3 // 4} and {(k + 1) ** 3 // 4}"
    )


def build_baselines(
    nhosts: int,
    degree: int,
    bandwidth_gbps: float,
    host_mapping: list[str],
    loopback_gbps: float = 2880.0,
) -> list[Baseline]:
    if len(host_mapping) != nhosts:
        raise ValueError(
            f"{len(host_mapping)} hostnames for {nhosts} hosts"
        )

    budget = direct_connect_cost(nhosts, degree, bandwidth_gbps).total
    k = fat_tree_arity(nhosts)
    out = []

    ideal_bw = degree * bandwidth_gbps
    out.append(
        Baseline(
            name="ideal_switch",
            netconfig=netconfig_ideal_switch(host_mapping, ideal_bw, loopback_gbps),
            host_bw_gbps=ideal_bw,
            cost_usd=fat_tree_cost(nhosts, ideal_bw).total,
            notes=(
                "upper bound: one non-blocking switch, d*B per host. Not "
                "cost-matched, and much more expensive than the fabric."
            ),
        )
    )

    for oversub, name in ((1.0, "fat_tree"), (2.0, "fat_tree_2to1")):
        b_prime = cost_matched_bandwidth(
            nhosts, degree, bandwidth_gbps, oversub_ratio=oversub
        )
        link_bw = degree * b_prime
        out.append(
            Baseline(
                name=name,
                netconfig=netconfig_fat_tree(
                    host_mapping,
                    nports=k,
                    link_bw_gbps=link_bw,
                    loopback_gbps=loopback_gbps,
                    oversub_ratio=oversub,
                ),
                host_bw_gbps=link_bw,
                cost_usd=fat_tree_cost(nhosts, link_bw, oversub).total,
                notes=(
                    f"k={k}, cost-matched to ${budget:,.0f}: B'={b_prime:.2f} Gbps, "
                    f"so {link_bw:.1f} Gbps per host against the fabric's "
                    f"{degree * bandwidth_gbps:.0f}"
                ),
            )
        )

    return out


def write_baselines(baselines: list[Baseline], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lines = [f"{'baseline':<16} {'host Gbps':>10} {'cost $':>14}  notes"]
    for b in baselines:
        d = out / b.name
        d.mkdir(exist_ok=True)
        (d / "netconfig.toml").write_text(b.netconfig)
        lines.append(f"{b.name:<16} {b.host_bw_gbps:>10.1f} {b.cost_usd:>14,.0f}  {b.notes}")

    summary = out / "baselines.txt"
    summary.write_text("\n".join(lines) + "\n")
    return summary
