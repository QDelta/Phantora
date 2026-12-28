# Configured network fabrics

`Fabric` describes hosts, electrical packet switches, optical circuit switches,
physical cables, and active optical circuits in the existing network TOML file.
Devices can have different port counts, port rates, and reconfiguration latencies.

Run the [mixed-optics example](examples/heterogeneous.toml) without a GPU:

```bash
cd phantora
cargo run -p netsim --example heterogeneous
```

The example uses the same `Config` and `build_cloud` entrypoints as the Phantora
server and prints `1 MB transfer: 160000 ns`. Its active optical path has 50 Gbps
links. The fast OCS is wired but has no active circuit. Changing the circuit's
`device` from `slow_ocs` to `fast_ocs` selects the existing 100 Gbps path, giving
`80000 ns` when the example is run with that configuration.

An explicit configuration path can be passed after the example name:

```bash
cargo run -p netsim --example heterogeneous -- /path/to/netconfig.toml
```

## Configuration

Set `[topology] type = "Fabric"`. Its `[topology.args]` contains:

| Field | Meaning |
| --- | --- |
| `name` | Nonempty fabric name. |
| `devices` | Hosts, packet switches, and optical switches. |
| `links` | Duplex physical cables between device ports. |
| `circuits` | Active duplex port pairings inside optical switches. Defaults to empty. |
| `allow_disconnected` | Permit intentional partitions or isolated hosts. Defaults to false. |

Each device has a unique `name`, a `kind` (`Host`, `ElectricalPacketSwitch`, or
`OpticalCircuitSwitch`), a positive `ports` count, and
`port_bandwidth_gbps`. Optical devices can also specify
`reconfiguration_latency_ns`, which defaults to zero. This is a device property;
static construction does not add a setup delay or charge it to every transfer.

Each cable has `from` and `to` endpoints of the form
`{ device = "leaf_a", port = 0 }`, plus `bandwidth_gbps`. Port indices start at
zero. One physical port accepts one cable. Parallel cables use different ports.
The link rate can be below either endpoint's port rate, but cannot exceed it.

Each optical circuit specifies an optical `device` and a pair of distinct port
indices, for example:

```toml
[[topology.args.circuits]]
device = "slow_ocs"
ports = [0, 1]
```

An optical port participates in at most one circuit. Active circuit endpoints
must have physical cables. Spare ports and unpaired, wired ports are allowed.
Unpaired optical ports do not create paths to the other ports of the switch.
Electrical packet switches provide nonblocking forwarding between their ports.

The Phantora configuration boundary retains its existing host mapping convention:
internal fabric hosts are named `host_0`, `host_1`, and so on, and `host_mapping`
contains one unique external hostname per internal host. The library's
`FabricSpec::build_cluster` also supports arbitrary host names when used directly.

## Validation and routing

`FabricSpec::validate()` and `build_cluster()` return contextual errors for
duplicate/unknown devices, invalid or reused ports, self-cables, non-finite or
unrepresentable rates, links exceeding port rates, invalid circuit pairings, and
unreachable hosts. Unknown fields are rejected by the deserializer.

Use `allow_disconnected = true` for intentional partitions. A transfer between
unconnected hosts then fails explicitly when a route is requested. Hosts are
endpoints and do not provide implicit forwarding between other hosts.

The builder collapses a configured optical path into a duplex effective link
with the minimum rate of its physical segments. Circuit pairings ensure these
paths do not share an optical port or cable. Hosts and packet switches remain
vertices in the routed graph; routing uses deterministic, unweighted shortest
paths. This supports non-tree packet graphs while keeping the existing tree
routing behavior for `FatTree`, `Arbitrary`, and `TwoLayerMultiPath`.

The physical device/cable/circuit description remains available through
`Cluster::fabric_spec()`. Cluster node/switch counts describe the forwarding
graph; inspect the physical specification for optical-device inventory.
Tree-specific `TopoArgs` helpers such as `rack_size()` are undefined for a
heterogeneous fabric and report that explicitly.

This is a static flow-level model: it prices serialization and contention, with
no packet propagation delay, queueing, or dynamic reconfiguration transition.
Runtime circuit changes and scoped disruption are separate work. Their builder
can reuse this validated physical description and circuit compilation.
