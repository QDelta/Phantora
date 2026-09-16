"""Generate a direct-connect fabric and the netsim config that selects it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .demand import Demand
from .emit import netconfig_direct_connect, spec_from_plan, write_spec
from .finder import find_topology


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="topofinder",
        description="Search for a degree-constrained direct-connect fabric.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--nhosts", type=int, required=True, help="number of hosts")
    p.add_argument(
        "--degree", type=int, required=True, help="network interfaces per host"
    )
    p.add_argument(
        "--bandwidth",
        type=float,
        required=True,
        help="Gbps per cable (aggregate per host is degree * this)",
    )

    src = p.add_argument_group("demand")
    src.add_argument(
        "--demand-file",
        type=Path,
        help="load demand from JSON instead of synthesising it",
    )
    src.add_argument(
        "--model-bytes",
        type=float,
        help="bytes of parameters to AllReduce per host",
    )
    src.add_argument(
        "--alltoall-ratio",
        type=float,
        default=0.0,
        help=(
            "total all-to-all bytes as a fraction of total AllReduce wire bytes; "
            "0 means pure data parallelism"
        ),
    )
    src.add_argument(
        "--ep-group-size",
        type=int,
        default=8,
        help=(
            "expert-parallel group size the all-to-all is confined to; pass 0 to "
            "spread it uniformly over the whole cluster instead"
        ),
    )

    out = p.add_argument_group("output")
    out.add_argument("--out", type=Path, required=True, help="output directory")
    out.add_argument(
        "--mp-degree",
        type=int,
        default=None,
        help=(
            "override interfaces given to model-parallel matchings; pass 0 to "
            "reproduce the released TopoOpt artifact, which disables them"
        ),
    )
    out.add_argument(
        "--loopback",
        type=float,
        default=2880.0,
        help="Gbps for intra-host traffic in the generated netconfig",
    )
    out.add_argument(
        "--host-prefix",
        default="host-",
        help="container hostname prefix for the netconfig host_mapping",
    )
    out.add_argument(
        "--topo-file-path",
        default=None,
        help=(
            "path to the fabric JSON as the simulator will see it; defaults to "
            "the absolute path just written"
        ),
    )
    return p


def resolve_demand(args: argparse.Namespace) -> Demand:
    if args.demand_file:
        d = Demand.load(args.demand_file)
        if d.nhosts != args.nhosts:
            raise SystemExit(
                f"--nhosts {args.nhosts} disagrees with {args.demand_file} "
                f"({d.nhosts} hosts)"
            )
        return d

    if args.model_bytes is None:
        raise SystemExit("pass either --demand-file or --model-bytes")

    n = args.nhosts
    if args.alltoall_ratio <= 0:
        return Demand.data_parallel(n, args.model_bytes)

    ar_wire = 2.0 * (n - 1) * args.model_bytes
    if args.ep_group_size and args.ep_group_size > 1:
        e = args.ep_group_size
        num_pairs = n * (e - 1)
        per_pair = args.alltoall_ratio * ar_wire / num_pairs
        return Demand.with_expert_parallel(n, args.model_bytes, e, per_pair)

    per_pair = args.alltoall_ratio * ar_wire / (n * (n - 1))
    return Demand.with_uniform_alltoall(n, args.model_bytes, per_pair)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    demand = resolve_demand(args)

    plan = find_topology(
        demand, degree=args.degree, mp_degree_override=args.mp_degree
    )

    args.out.mkdir(parents=True, exist_ok=True)
    spec = spec_from_plan(plan, args.bandwidth)
    topo_path = write_spec(spec, args.out / "topo.json")

    netconfig = netconfig_direct_connect(
        host_mapping=[f"{args.host_prefix}{i + 1}" for i in range(args.nhosts)],
        topo_file=args.topo_file_path or str(topo_path.resolve()),
        nhosts=args.nhosts,
        degree=args.degree,
        bandwidth_gbps=args.bandwidth,
        loopback_gbps=args.loopback,
    )
    (args.out / "netconfig.toml").write_text(netconfig)

    demand.save(args.out / "demand.json")
    print(
        f"rings={plan.ring_strides} cables={len(plan.cables)} "
        f"split={plan.split}"
    )
    print(f"wrote {args.out}/{{topo.json,netconfig.toml,demand.json}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
