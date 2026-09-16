use netsim::architecture::{build_arbitrary_cluster, build_fatree_fake};
use netsim::bandwidth::BandwidthTrait;
use netsim::cluster::Cluster;
use netsim::direct_connect::{
    build_direct_connect_cluster, ring_flows, DirectConnectSpec, RingGroup,
};
use netsim::instrument::FabricReport;
use netsim::simulator::{Executor, Simulator};
use netsim::{Flow, Trace, TraceRecord};

fn run(cluster: Cluster, flows: Vec<Flow>) -> FabricReport {
    let mut trace = Trace::new();
    for f in flows {
        trace.add_record(TraceRecord::new(0, f, None));
    }
    let mut sim = Simulator::new(cluster);
    sim.run_with_trace(trace);
    sim.fabric_report()
}

fn circulant(nhosts: usize, strides: &[usize]) -> DirectConnectSpec {
    let mut links = Vec::new();
    for &p in strides {
        for i in 0..nhosts {
            let j = (i + p) % nhosts;
            let (a, b) = (i.min(j), i.max(j));
            if a != b && !links.contains(&[a, b]) {
                links.push([a, b]);
            }
        }
    }
    DirectConnectSpec {
        nhosts,
        degree: 2 * strides.len(),
        bandwidth_gbps: 100.0,
        links,
        ring_groups: vec![RingGroup {
            group_size: nhosts,
            strides: strides.to_vec(),
        }],
    }
}

#[test]
fn switch_bandwidth_tax() {
    let nhosts = 128;
    let flows: Vec<Flow> = (0..nhosts)
        .map(|i| {
            Flow::new(
                1024 * 1024,
                &format!("host_{}", i),
                &format!("host_{}", (i + 64) % nhosts),
                None,
            )
        })
        .collect();

    let tree = run(build_fatree_fake(8, 100.0.gbps(), 1.0), flows.clone());
    assert_eq!(tree.bandwidth_tax(), 1.0);
    assert_eq!(tree.mean_hops(), 4.0);

    let switch = run(
        build_arbitrary_cluster(1, nhosts, 400.0.gbps(), (400.0 * 128.0).gbps()),
        flows,
    );
    assert_eq!(switch.bandwidth_tax(), 1.0);
    assert_eq!(switch.mean_hops(), 2.0);
}

#[test]
fn forwarded_transfer_tax() {
    let spec = circulant(8, &[1]);
    let report = run(
        build_direct_connect_cluster(&spec),
        vec![Flow::new(1024 * 1024, "host_0", "host_3", None)],
    );

    assert_eq!(report.mean_hops(), 3.0);
    assert_eq!(report.bandwidth_tax(), 3.0);
    assert_eq!(report.host_tx_bytes, 3.0 * 1024.0 * 1024.0);
}

#[test]
fn tax_is_byte_weighted() {
    let spec = circulant(8, &[1]);
    let report = run(
        build_direct_connect_cluster(&spec),
        vec![
            Flow::new(9_000_000, "host_0", "host_1", None),
            Flow::new(1_000_000, "host_4", "host_7", None),
        ],
    );

    let expected = (9_000_000.0 * 1.0 + 1_000_000.0 * 3.0) / 10_000_000.0;
    assert!(
        (report.bandwidth_tax() - expected).abs() < 1e-9,
        "tax {} != {}",
        report.bandwidth_tax(),
        expected
    );
    assert_eq!(report.mean_hops(), 2.0);
}

#[test]
fn placed_collective_untaxed() {
    let nhosts = 64;
    let spec = circulant(nhosts, &[1, 3, 11, 23]);
    let names: Vec<String> = (0..nhosts).map(|i| format!("host_{}", i)).collect();
    let fabric: Vec<usize> = (0..nhosts).collect();

    let (flows, err) = ring_flows(&spec, &fabric, &names, 8 * 1024 * 1024);
    assert!(err.is_none());

    let report = run(build_direct_connect_cluster(&spec), flows);
    assert_eq!(report.bandwidth_tax(), 1.0);
    assert_eq!(report.mean_hops(), 1.0);
}

#[test]
fn model_parallel_tax() {
    let nhosts = 64;
    let spec = circulant(nhosts, &[1, 3, 11, 23]);
    let flows: Vec<Flow> = (0..nhosts)
        .map(|i| {
            Flow::new(
                1024 * 1024,
                &format!("host_{}", i),
                &format!("host_{}", (i + 16) % nhosts),
                None,
            )
        })
        .collect();

    let report = run(build_direct_connect_cluster(&spec), flows);
    assert!(
        report.bandwidth_tax() > 1.0,
        "unplaceable traffic must be taxed, got {}",
        report.bandwidth_tax()
    );
    assert_eq!(report.bandwidth_tax(), report.mean_hops());
}

#[test]
fn link_byte_accounting() {
    let spec = circulant(16, &[1, 3]);
    let bytes = 4 * 1024 * 1024;
    let flows: Vec<Flow> = (0..16)
        .map(|i| {
            Flow::new(
                bytes,
                &format!("host_{}", i),
                &format!("host_{}", (i + 5) % 16),
                None,
            )
        })
        .collect();

    let report = run(build_direct_connect_cluster(&spec), flows);
    let on_links: f64 = report.link_bytes.values().sum();
    assert!(
        (on_links - report.host_tx_bytes).abs() < 1e-6,
        "{} bytes on links vs {} transmitted",
        on_links,
        report.host_tx_bytes
    );
    assert_eq!(report.logical_bytes, 16.0 * bytes as f64);
}

#[test]
fn unused_links_excluded() {
    let spec = circulant(16, &[1, 3]);
    let report = run(
        build_direct_connect_cluster(&spec),
        vec![Flow::new(1024, "host_0", "host_1", None)],
    );

    assert_eq!(report.link_bytes.len(), 2 * 2 * 16, "both directions of both rings");
    let carrying = report.link_bytes.values().filter(|&&b| b > 0.0).count();
    assert_eq!(carrying, 1);
    assert_eq!(report.load_imbalance(), Some(0.0));
}

#[test]
fn load_imbalance() {
    let spec = circulant(8, &[1]);
    let report = run(
        build_direct_connect_cluster(&spec),
        vec![
            Flow::new(1_000_000, "host_0", "host_1", None),
            Flow::new(250_000, "host_2", "host_3", None),
        ],
    );
    assert_eq!(report.load_imbalance(), Some(0.75));
}

#[test]
fn demand_matrix() {
    let nhosts = 8;
    let report = run(
        build_arbitrary_cluster(1, nhosts, 100.0.gbps(), 800.0.gbps()),
        vec![
            Flow::new(1000, "host_0", "host_3", None),
            Flow::new(2000, "host_0", "host_3", None),
            Flow::new(500, "host_5", "host_1", None),
        ],
    );

    let m = report.demand_matrix(nhosts);
    assert_eq!(m.len(), nhosts * nhosts);
    assert_eq!(m[0 * nhosts + 3], 3000.0, "repeated pairs must accumulate");
    assert_eq!(m[5 * nhosts + 1], 500.0);
    assert_eq!(m.iter().sum::<f64>(), 3500.0);
    for i in 0..nhosts {
        assert_eq!(m[i * nhosts + i], 0.0);
    }
}

#[test]
fn report_reproducible() {
    let spec = circulant(32, &[1, 7]);
    let flows: Vec<Flow> = (0..32)
        .map(|i| {
            Flow::new(
                1024 * 1024,
                &format!("host_{}", i),
                &format!("host_{}", (i + 9) % 32),
                None,
            )
        })
        .collect();

    let a = run(build_direct_connect_cluster(&spec), flows.clone());
    let b = run(build_direct_connect_cluster(&spec), flows);

    assert_eq!(a.num_flows, b.num_flows);
    assert_eq!(a.logical_bytes, b.logical_bytes);
    assert_eq!(a.host_tx_bytes, b.host_tx_bytes);
    assert_eq!(a.link_bytes, b.link_bytes);
    assert_eq!(a.hop_hist, b.hop_hist);
}

#[test]
fn empty_report() {
    let cluster = build_direct_connect_cluster(&circulant(8, &[1]));
    let report = netsim::instrument::ReportBuilder::new(&cluster).finish();

    assert_eq!(report.num_flows, 0);
    assert_eq!(report.bandwidth_tax(), 1.0);
    assert_eq!(report.mean_hops(), 0.0);
    assert_eq!(report.load_imbalance(), None);
}
