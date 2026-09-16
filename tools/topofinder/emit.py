"""Write a fabric as JSON and the netconfig.toml that selects it."""

from __future__ import annotations

import json
from pathlib import Path

from .finder import FabricPlan

__all__ = [
    "spec_from_plan",
    "write_spec",
    "netconfig_direct_connect",
    "netconfig_ideal_switch",
    "netconfig_fat_tree",
]


def spec_from_plan(plan: FabricPlan, bandwidth_gbps: float) -> dict:
    return {
        "nhosts": plan.nhosts,
        "degree": plan.degree,
        "bandwidth_gbps": float(bandwidth_gbps),
        "links": [[int(u), int(v)] for u, v in plan.cables],
        "ring_groups": [
            {"group_size": int(g), "strides": [int(p) for p in strides]}
            for g, strides in sorted(plan.ring_strides.items())
        ],
    }


def write_spec(spec: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2) + "\n")
    return path


def _netconfig(
    host_mapping: list[str],
    loopback_gbps: float,
    fairness: str,
    topo_type: str,
    args: dict[str, object],
) -> str:
    hosts = ", ".join(f'"{h}"' for h in host_mapping)
    lines = [
        f"host_mapping = [{hosts}]",
        "",
        "[simulator]",
        f"loopback_speed = {loopback_gbps:g}",
        f'fairness = "{fairness}"',
        "",
        "[topology]",
        f'type = "{topo_type}"',
        "",
        "[topology.args]",
    ]
    for key, value in args.items():
        if isinstance(value, str):
            lines.append(f'{key} = "{value}"')
        elif isinstance(value, float):
            lines.append(f"{key} = {value:g}")
        else:
            lines.append(f"{key} = {value}")
    return "\n".join(lines) + "\n"


def netconfig_ideal_switch(
    host_mapping: list[str],
    host_bw_gbps: float,
    loopback_gbps: float,
    fairness: str = "PerFlowMaxMin",
) -> str:
    return _netconfig(
        host_mapping,
        loopback_gbps,
        fairness,
        "Arbitrary",
        {
            "nracks": 1,
            "rack_size": len(host_mapping),
            "host_bw": float(host_bw_gbps),
            "rack_bw": float(host_bw_gbps) * len(host_mapping),
        },
    )


def netconfig_fat_tree(
    host_mapping: list[str],
    nports: int,
    link_bw_gbps: float,
    loopback_gbps: float,
    oversub_ratio: float = 1.0,
    fairness: str = "PerFlowMaxMin",
) -> str:
    if nports % 2 != 0:
        raise ValueError(f"a Fat-tree needs an even port count, got {nports}")
    expected = nports**3 // 4
    if expected != len(host_mapping):
        raise ValueError(
            f"a {nports}-ary Fat-tree serves {expected} hosts, but "
            f"{len(host_mapping)} were given; pick k = (4n)^(1/3)"
        )
    return _netconfig(
        host_mapping,
        loopback_gbps,
        fairness,
        "FatTree",
        {
            "nports": nports,
            "bandwidth": float(link_bw_gbps),
            "oversub_ratio": float(oversub_ratio),
        },
    )


def netconfig_direct_connect(
    host_mapping: list[str],
    topo_file: str,
    nhosts: int,
    degree: int,
    bandwidth_gbps: float,
    loopback_gbps: float,
    fairness: str = "PerFlowMaxMin",
) -> str:
    return _netconfig(
        host_mapping,
        loopback_gbps,
        fairness,
        "DirectConnect",
        {
            "nhosts": nhosts,
            "degree": degree,
            "bandwidth": float(bandwidth_gbps),
            "topo_file": topo_file,
        },
    )
