#!/usr/bin/env python3
"""Compare topologies on one communication pattern. Communication only."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from topofinder.baselines import build_baselines
from topofinder.cost import direct_connect_cost
from topofinder.demand import Demand
from topofinder.emit import netconfig_direct_connect, spec_from_plan, write_spec
from topofinder.finder import find_topology

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "phantora" / "target" / "debug" / "run_workload"


@dataclass
class Result:
    arch: str
    iteration_ms: float
    bandwidth_tax: float
    mean_hops: float
    host_bw_gbps: float
    cost_usd: float
    detail: str = ""


def make_demand(nhosts: int, model_bytes: float, ratio: float, ep: int) -> Demand:
    if ratio <= 0:
        return Demand.data_parallel(nhosts, model_bytes)
    ar_wire = 2.0 * (nhosts - 1) * model_bytes
    if ep > 1:
        return Demand.with_expert_parallel(
            nhosts, model_bytes, ep, ratio * ar_wire / (nhosts * (ep - 1))
        )
    return Demand.with_uniform_alltoall(
        nhosts, model_bytes, ratio * ar_wire / (nhosts * (nhosts - 1))
    )


def run(config: Path, model_bytes: float, ratio: float, ep: int, collective: str) -> dict:
    cmd = [
        str(RUNNER),
        "--config", str(config),
        "--model-bytes", repr(model_bytes),
        "--alltoall-ratio", repr(ratio),
        "--ep-group-size", str(ep),
        "--collective", collective,
        "--json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout)


def one_point(
    out_dir: Path,
    nhosts: int,
    degree: int,
    bandwidth: float,
    model_bytes: float,
    ratio: float,
    ep: int,
    mp_degree: int | None = None,
) -> list[Result]:
    """Every architecture at one (degree, bandwidth, all-to-all ratio) point."""
    out_dir.mkdir(parents=True, exist_ok=True)
    demand = make_demand(nhosts, model_bytes, ratio, ep)
    hosts = [f"host_{i}" for i in range(nhosts)]
    results = []

    plan = find_topology(demand, degree=degree, mp_degree_override=mp_degree)
    topo = write_spec(
        spec_from_plan(plan, bandwidth_gbps=bandwidth), out_dir / "topo.json"
    )
    cfg = out_dir / "netconfig.toml"
    cfg.write_text(
        netconfig_direct_connect(
            host_mapping=hosts,
            topo_file=str(topo.resolve()),
            nhosts=nhosts,
            degree=degree,
            bandwidth_gbps=bandwidth,
            loopback_gbps=2880.0,
        )
    )
    fabric_cost = direct_connect_cost(nhosts, degree, bandwidth).total

    suffix = "" if mp_degree is None else f" d_MP={mp_degree}"
    for collective, label in (
        ("multiring", "TopoOpt" + suffix),
        ("simple", "TopoOpt (1 ring)" + suffix),
    ):
        r = run(cfg, model_bytes, ratio, ep, collective)
        results.append(
            Result(
                arch=label,
                iteration_ms=r["iteration_ms"],
                bandwidth_tax=r["bandwidth_tax"],
                mean_hops=r["mean_hops"],
                host_bw_gbps=degree * bandwidth,
                cost_usd=fabric_cost,
                detail=r["placement"],
            )
        )

    pretty = {
        "ideal_switch": "Ideal Switch",
        "fat_tree": "Fat-tree",
        "fat_tree_2to1": "Oversub Fat-tree",
    }
    for b in build_baselines(nhosts, degree, bandwidth, hosts):
        d = out_dir / b.name
        d.mkdir(exist_ok=True)
        bcfg = d / "netconfig.toml"
        bcfg.write_text(b.netconfig)
        r = run(bcfg, model_bytes, ratio, ep, "multiring")
        results.append(
            Result(
                arch=pretty.get(b.name, b.name),
                iteration_ms=r["iteration_ms"],
                bandwidth_tax=r["bandwidth_tax"],
                mean_hops=r["mean_hops"],
                host_bw_gbps=b.host_bw_gbps,
                cost_usd=b.cost_usd,
            )
        )
    return results


def table(rows: list[Result], baseline: str = "Fat-tree") -> str:
    ref = next((r.iteration_ms for r in rows if r.arch == baseline), None)
    out = [
        f"{'architecture':<18} {'host Gbps':>9} {'iter ms':>9} "
        f"{'vs ' + baseline:>13} {'tax':>6} {'hops':>6}  detail"
    ]
    for r in rows:
        rel = f"{ref / r.iteration_ms:.2f}x" if ref and r.iteration_ms else "-"
        out.append(
            f"{r.arch:<18} {r.host_bw_gbps:>9.1f} {r.iteration_ms:>9.3f} "
            f"{rel:>13} {r.bandwidth_tax:>6.3f} {r.mean_hops:>6.2f}  {r.detail}"
        )
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nhosts", type=int, default=128)
    p.add_argument("--degree", type=int, default=4)
    p.add_argument("--bandwidth", type=float, default=100.0)
    p.add_argument("--model-bytes", type=float, default=14e9)
    p.add_argument("--alltoall-ratio", type=float, default=0.0)
    p.add_argument("--ep-group-size", type=int, default=8)
    p.add_argument(
        "--sweep",
        choices=["none", "bandwidth", "alltoall", "degree", "mpsplit"],
        default="none",
    )
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    if not RUNNER.exists():
        raise SystemExit(
            f"{RUNNER} is missing; build it with:\n"
            f"  cd phantora/netsim && cargo build --bin run_workload"
        )

    axes = {
        "none": [("", {})],
        "bandwidth": [(f"B={b:g}G", {"bandwidth": b}) for b in (10, 25, 40, 100, 200)],
        "alltoall": [
            (f"a2a={r:g}", {"ratio": r}) for r in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
        ],
        "degree": [(f"d={d}", {"degree": d}) for d in (2, 4, 6, 8)],
        # None is the paper's proportional split; 0 is the artifact.
        "mpsplit": [
            (f"dMP={m}", {"mp": m}) for m in (0, 2, 4, 6, None)
        ],
    }[args.sweep]

    all_rows: dict[str, list[Result]] = {}
    for label, override in axes:
        degree = override.get("degree", args.degree)
        bandwidth = override.get("bandwidth", args.bandwidth)
        ratio = override.get("ratio", args.alltoall_ratio)
        mp = override.get("mp", None) if args.sweep == "mpsplit" else None
        tag = label or f"d{degree}_{bandwidth:g}G"
        print(f"\n=== {tag}  (n={args.nhosts}, d={degree}, B={bandwidth:g}G, "
              f"a2a={ratio:g}, EP={args.ep_group_size}) ===")
        rows = one_point(
            args.out / tag.replace("=", "").replace(" ", "_"),
            args.nhosts,
            degree,
            bandwidth,
            args.model_bytes,
            ratio,
            args.ep_group_size,
            mp,
        )
        print(table(rows))
        all_rows[tag] = rows

    args.out.mkdir(parents=True, exist_ok=True)
    summary = args.out / f"sweep_{args.sweep}.json"
    summary.write_text(
        json.dumps(
            {k: [vars(r) for r in v] for k, v in all_rows.items()}, indent=2
        )
        + "\n"
    )
    print(f"\nwrote {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
