use netsim::cluster::{RouteHint, Topology};
use netsim::config::{build_cloud, Config};
use netsim::fabric::{DeviceKind, FabricCircuit, FabricDevice, FabricLink, FabricPort, FabricSpec};
use netsim::simulator::{Executor, Simulator, SimulatorBuilder};
use netsim::{Flow, Trace, TraceRecord};

fn fixture() -> Config {
    toml::from_str(include_str!("../examples/heterogeneous.toml")).unwrap()
}

fn spec() -> FabricSpec {
    match fixture().topology {
        netsim::architecture::TopoArgs::Fabric(spec) => spec,
        _ => unreachable!(),
    }
}

fn duration(spec: &FabricSpec, flows: Vec<Flow>) -> Vec<u64> {
    let mut trace = Trace::new();
    for flow in flows {
        trace.add_record(TraceRecord::new(0, flow, None));
    }
    let mut simulator = Simulator::new(spec.build_cluster().unwrap());
    let mut result: Vec<_> = simulator
        .run_with_trace(trace)
        .recs
        .iter()
        .map(|r| r.dura.unwrap())
        .collect();
    result.sort_unstable();
    result
}

fn bad(spec: &FabricSpec, message: &str) {
    let error = spec.validate().unwrap_err().to_string();
    assert!(
        error.contains(message),
        "expected {message:?}, got {error:?}"
    );
}

#[test]
fn configuration_builds_through_the_server_entrypoint() {
    let config = fixture();
    let cluster = build_cloud(&config);
    assert_eq!(cluster.num_hosts(), 2);
    assert_eq!(cluster.num_switches(), 2); // OCS paths are not packet switches.
    let physical = cluster.fabric_spec().unwrap();
    assert_eq!(physical.devices.len(), 6);
    assert_eq!(physical.devices[4].reconfiguration_latency_ns, 10_000_000);
    assert_eq!(physical.devices[5].reconfiguration_latency_ns, 500);
    assert_eq!(physical.devices[4].ports, 4);
    assert_eq!(physical.devices[5].ports, 2);
    let mut simulator = SimulatorBuilder::new()
        .with_setting(config.simulator)
        .cluster(cluster)
        .host_mapping(config.host_mapping)
        .build()
        .unwrap();
    let mut trace = Trace::new();
    trace.add_record(TraceRecord::new(
        0,
        Flow::new(1_000_000, "rank-0", "rank-1", None),
        None,
    ));
    let output = simulator.run_with_trace(trace);
    assert_eq!(output.recs[0].dura, Some(160_000));
}

#[test]
fn active_circuits_and_link_rates_determine_transfer_time() {
    let mut topology = spec();
    let flow = || Flow::new(1_000_000, "host_0", "host_1", None);
    assert_eq!(duration(&topology, vec![flow()]), vec![160_000]);
    topology.circuits[0].device = "fast_ocs".into();
    assert_eq!(duration(&topology, vec![flow()]), vec![80_000]);
    // Configuration latency is metadata, not per-transfer latency.
    topology.devices[5].reconfiguration_latency_ns = 1_000_000_000;
    assert_eq!(duration(&topology, vec![flow()]), vec![80_000]);
}

#[test]
fn duplex_directions_are_independent_and_same_direction_flows_contend() {
    let topology = spec();
    assert_eq!(
        duration(
            &topology,
            vec![
                Flow::new(1_000_000, "host_0", "host_1", None),
                Flow::new(1_000_000, "host_1", "host_0", None),
            ]
        ),
        vec![160_000, 160_000]
    );
    assert_eq!(
        duration(
            &topology,
            vec![
                Flow::new(1_000_000, "host_0", "host_1", None),
                Flow::new(1_000_000, "host_0", "host_1", None),
            ]
        ),
        vec![320_000, 320_000]
    );
}

#[test]
fn unpaired_optical_ports_do_not_create_packet_switch_connectivity() {
    let mut topology = spec();
    topology.circuits.clear();
    bad(&topology, "no configured circuit/packet path");
    topology.allow_disconnected = true;
    let mut cluster = topology.build_cluster().unwrap();
    cluster.refresh_node_map(); // Isolated hosts must retain their identities.
    assert_eq!(cluster[cluster.get_node_index("host_0")].name, "host_0");
    assert!(std::panic::catch_unwind(|| cluster.resolve_route(
        "host_0",
        "host_1",
        &RouteHint::default()
    ))
    .is_err());
}

#[test]
fn duplicate_names_and_invalid_ports_are_rejected_before_construction() {
    let mut topology = spec();
    topology.devices.push(topology.devices[0].clone());
    bad(&topology, "duplicate device");
    let mut topology = spec();
    topology.links[0].from.port = 1;
    bad(&topology, "outside 0..1");
    let mut topology = spec();
    topology.links[0].to.device = "typo".into();
    bad(&topology, "unknown device typo");
    let mut topology = spec();
    topology.devices[0].ports = 0;
    bad(&topology, "at least one port");
}

#[test]
fn physical_ports_cannot_be_overcommitted() {
    let mut topology = spec();
    topology.links.push(topology.links[0].clone());
    bad(&topology, "more than one cable");
    let mut topology = spec();
    topology.devices[4].ports = 1;
    bad(&topology, "outside 0..1");
}

#[test]
fn circuit_pairing_is_a_partial_matching_on_optical_ports() {
    let mut topology = spec();
    topology.circuits.push(topology.circuits[0].clone());
    bad(&topology, "more than one circuit");
    let mut topology = spec();
    topology.circuits[0].ports = [0, 0];
    bad(&topology, "two distinct ports");
    let mut topology = spec();
    topology.circuits[0].device = "leaf_a".into();
    bad(&topology, "not an optical circuit switch");
    let mut topology = spec();
    topology.circuits[0].ports = [2, 3];
    bad(&topology, "has no cable");
}

#[test]
fn invalid_and_overrated_bandwidth_is_rejected() {
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-12, 1e100] {
        let mut topology = spec();
        topology.links[0].bandwidth_gbps = rate;
        bad(&topology, "bandwidth must be");
        let mut topology = spec();
        topology.devices[0].port_bandwidth_gbps = rate;
        bad(&topology, "bandwidth must be");
    }
    let mut topology = spec();
    topology.links[0].bandwidth_gbps = 101.0;
    bad(&topology, "exceeds the port bandwidth");
}

#[test]
fn device_and_serialization_constraints_are_explicit() {
    let mut topology = spec();
    topology.name.clear();
    bad(&topology, "fabric name");
    let mut topology = spec();
    topology.devices[0].reconfiguration_latency_ns = 1;
    bad(&topology, "only defined for optical");
    let misspelled = toml::to_string(&spec())
        .unwrap()
        .replace("port_bandwidth_gbps", "port_bandwith_gbps");
    assert!(toml::from_str::<FabricSpec>(&misspelled).is_err());
    let original = spec();
    let roundtrip: FabricSpec = toml::from_str(&toml::to_string(&original).unwrap()).unwrap();
    assert_eq!(
        duration(
            &roundtrip,
            vec![Flow::new(1_000_000, "host_0", "host_1", None)]
        ),
        vec![160_000]
    );
}

#[test]
fn host_mapping_is_checked_at_the_configuration_boundary() {
    let mut config = fixture();
    config.host_mapping.pop();
    assert!(std::panic::catch_unwind(|| build_cloud(&config)).is_err());
    let mut config = fixture();
    config.host_mapping[1] = config.host_mapping[0].clone();
    assert!(std::panic::catch_unwind(|| build_cloud(&config)).is_err());
    let mut config = fixture();
    if let netsim::architecture::TopoArgs::Fabric(ref mut topology) = config.topology {
        topology.devices[0].name = "worker".into();
        topology.links[0].from.device = "worker".into();
        assert!(topology.build_cluster().is_ok()); // Library names remain general.
    }
    assert!(std::panic::catch_unwind(|| build_cloud(&config)).is_err());
}

#[test]
fn optical_pairs_remain_isolated_while_packet_switches_forward_across_ports() {
    let mut topology = spec();
    topology.devices = (0..4)
        .map(|i| FabricDevice {
            name: format!("host_{i}"),
            kind: DeviceKind::Host,
            ports: 1,
            port_bandwidth_gbps: 100.0,
            reconfiguration_latency_ns: 0,
        })
        .collect();
    topology.devices.push(FabricDevice {
        name: "switch".into(),
        kind: DeviceKind::OpticalCircuitSwitch,
        ports: 4,
        port_bandwidth_gbps: 100.0,
        reconfiguration_latency_ns: 1000,
    });
    topology.links = (0..4)
        .map(|i| FabricLink {
            from: FabricPort {
                device: format!("host_{i}"),
                port: 0,
            },
            to: FabricPort {
                device: "switch".into(),
                port: i,
            },
            bandwidth_gbps: 100.0,
        })
        .collect();
    topology.circuits = vec![
        FabricCircuit {
            device: "switch".into(),
            ports: [0, 1],
        },
        FabricCircuit {
            device: "switch".into(),
            ports: [2, 3],
        },
    ];
    topology.allow_disconnected = true;
    assert_eq!(
        duration(
            &topology,
            vec![
                Flow::new(1_000_000, "host_0", "host_1", None),
                Flow::new(1_000_000, "host_2", "host_3", None),
            ]
        ),
        vec![80_000, 80_000]
    );
    let cluster = topology.build_cluster().unwrap();
    assert!(std::panic::catch_unwind(|| cluster.resolve_route(
        "host_0",
        "host_2",
        &RouteHint::default()
    ))
    .is_err());
    topology.devices[4].kind = DeviceKind::ElectricalPacketSwitch;
    topology.devices[4].reconfiguration_latency_ns = 0;
    topology.circuits.clear();
    topology.allow_disconnected = false;
    assert_eq!(
        duration(
            &topology,
            vec![Flow::new(1_000_000, "host_0", "host_2", None)]
        ),
        vec![80_000]
    );
}

#[test]
fn unused_ports_do_not_expand_the_routed_graph() {
    let mut topology = spec();
    topology.devices[4].ports = 1_000_000;
    let cluster = topology.build_cluster().unwrap();
    assert_eq!(cluster.num_hosts(), 2);
    assert_eq!(cluster.num_switches(), 2);
}

#[test]
fn device_order_and_cable_orientation_preserve_duplex_behavior() {
    let mut topology = spec();
    topology.devices.reverse();
    topology.links.reverse();
    for link in &mut topology.links {
        std::mem::swap(&mut link.from, &mut link.to);
    }
    topology.circuits[0].ports.reverse();
    assert_eq!(
        duration(
            &topology,
            vec![Flow::new(1_000_000, "host_0", "host_1", None)]
        ),
        vec![160_000]
    );
}

#[test]
fn hosts_are_endpoints_rather_than_implicit_routers() {
    let mut topology = spec();
    topology.devices = (0..3)
        .map(|i| FabricDevice {
            name: format!("host_{i}"),
            kind: DeviceKind::Host,
            ports: 2,
            port_bandwidth_gbps: 100.0,
            reconfiguration_latency_ns: 0,
        })
        .collect();
    topology.circuits.clear();
    topology.links = vec![
        FabricLink {
            from: FabricPort {
                device: "host_0".into(),
                port: 0,
            },
            to: FabricPort {
                device: "host_1".into(),
                port: 0,
            },
            bandwidth_gbps: 100.0,
        },
        FabricLink {
            from: FabricPort {
                device: "host_1".into(),
                port: 1,
            },
            to: FabricPort {
                device: "host_2".into(),
                port: 0,
            },
            bandwidth_gbps: 100.0,
        },
    ];
    bad(&topology, "no configured circuit/packet path");
    topology.allow_disconnected = true;
    let cluster = topology.build_cluster().unwrap();
    assert!(std::panic::catch_unwind(|| cluster.resolve_route(
        "host_0",
        "host_2",
        &RouteHint::default()
    ))
    .is_err());
}

#[test]
fn chained_optical_switches_preserve_the_end_to_end_bottleneck() {
    let mut topology = spec();
    topology.links.retain(|link| link.from.port != 2); // Remove leaf -> fast OCS cables.
    topology
        .links
        .retain(|link| link.to.device != "slow_ocs" || link.to.port != 1);
    topology.links.push(FabricLink {
        from: FabricPort {
            device: "slow_ocs".into(),
            port: 1,
        },
        to: FabricPort {
            device: "fast_ocs".into(),
            port: 0,
        },
        bandwidth_gbps: 25.0,
    });
    topology.links.push(FabricLink {
        from: FabricPort {
            device: "fast_ocs".into(),
            port: 1,
        },
        to: FabricPort {
            device: "leaf_b".into(),
            port: 1,
        },
        bandwidth_gbps: 50.0,
    });
    topology.circuits.push(FabricCircuit {
        device: "fast_ocs".into(),
        ports: [0, 1],
    });
    assert_eq!(
        duration(
            &topology,
            vec![Flow::new(1_000_000, "host_0", "host_1", None)]
        ),
        vec![320_000]
    );
}

#[test]
fn legacy_topologies_still_build_and_route() {
    for topology in [
        "type = 'Arbitrary'\n[topology.args]\nnracks=1\nrack_size=2\nhost_bw=100\nrack_bw=200",
        "type = 'FatTree'\n[topology.args]\nnports=2\nbandwidth=100\noversub_ratio=1",
        "type = 'TwoLayerMultiPath'\n[topology.args]\nnspines=1\nnracks=1\nrack_size=2\nhost_bw=100\nrack_uplink_port_bw=200\nload_balancer_type='EcmpEverything'",
    ] {
        let input=format!("host_mapping=['rank-0','rank-1']\n[simulator]\nloopback_speed=2880\nfairness='PerFlowMaxMin'\n[topology]\n{topology}");
        let config: Config=toml::from_str(&input).unwrap();
        let cluster=build_cloud(&config);
        assert!(cluster.fabric_spec().is_none());
        assert_eq!(cluster.num_hosts(),2);
        assert!(!cluster.resolve_route("host_0","host_1",&RouteHint::default()).path.is_empty());
    }
}
