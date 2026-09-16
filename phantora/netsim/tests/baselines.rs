use netsim::architecture::{build_arbitrary_cluster, build_fatree_fake};
use netsim::bandwidth::BandwidthTrait;
use netsim::cluster::Cluster;
use netsim::simulator::{Executor, Simulator};
use netsim::{Flow, Trace, TraceRecord};

fn makespan(cluster: Cluster, flows: Vec<Flow>) -> f64 {
    let mut trace = Trace::new();
    for f in flows {
        trace.add_record(TraceRecord::new(0, f, None));
    }
    let mut sim = Simulator::new(cluster);
    sim.run_with_trace(trace)
        .recs
        .iter()
        .map(|r| (r.ts + r.dura.unwrap_or(0)) as f64)
        .fold(0.0, f64::max)
}

fn cross_cluster_shuffle(nhosts: usize, bytes: usize) -> Vec<Flow> {
    let half = nhosts / 2;
    (0..half)
        .flat_map(|i| {
            let a = format!("host_{}", i);
            let b = format!("host_{}", i + half);
            [
                Flow::new(bytes, &a, &b, None),
                Flow::new(bytes, &b, &a, None),
            ]
        })
        .collect()
}

#[test]
fn ideal_switch_host_limited() {
    let nhosts = 128;
    let bw = 400.0;
    let bytes = 32 * 1024 * 1024;

    let cluster = build_arbitrary_cluster(
        1,
        nhosts,
        bw.gbps(),
        (bw * nhosts as f64).gbps(),
    );
    let t = makespan(cluster, cross_cluster_shuffle(nhosts, bytes));
    let expected = bytes as f64 * 8.0 / (bw * 1e9) * 1e9;

    assert!(
        (t / expected - 1.0).abs() < 0.02,
        "ideal switch took {:.0} ns, expected {:.0} ns at line rate",
        t,
        expected
    );
}

#[test]
fn oversub_halves_throughput() {
    let bw = 100.0;
    let bytes = 16 * 1024 * 1024;
    let nhosts = 128;

    let full = makespan(
        build_fatree_fake(8, bw.gbps(), 1.0),
        cross_cluster_shuffle(nhosts, bytes),
    );
    let over = makespan(
        build_fatree_fake(8, bw.gbps(), 2.0),
        cross_cluster_shuffle(nhosts, bytes),
    );

    let ratio = over / full;
    assert!(
        (ratio - 2.0).abs() < 0.1,
        "expected a 2:1 tree to be 2x slower on cross-cluster traffic, got {:.2}x \
         ({:.0} ns vs {:.0} ns)",
        ratio,
        over,
        full
    );
}

#[test]
fn full_bisection_line_rate() {
    let bw = 100.0;
    let bytes = 16 * 1024 * 1024;
    let nhosts = 128;

    let t = makespan(
        build_fatree_fake(8, bw.gbps(), 1.0),
        cross_cluster_shuffle(nhosts, bytes),
    );
    let expected = bytes as f64 * 8.0 / (bw * 1e9) * 1e9;
    assert!(
        (t / expected - 1.0).abs() < 0.02,
        "full-bisection tree took {:.0} ns, expected {:.0} ns",
        t,
        expected
    );
}

#[test]
fn cost_matched_tree_slower() {
    let bytes = 32 * 1024 * 1024;
    let nhosts = 128;

    let tree = makespan(
        build_fatree_fake(8, 214.717.gbps(), 1.0),
        cross_cluster_shuffle(nhosts, bytes),
    );
    let ideal = makespan(
        build_arbitrary_cluster(1, nhosts, 400.0.gbps(), (400.0 * 128.0).gbps()),
        cross_cluster_shuffle(nhosts, bytes),
    );

    let ratio = tree / ideal;
    assert!(
        (ratio - 400.0 / 214.717).abs() < 0.05,
        "expected the cost-matched tree to be {:.2}x slower than a 400 Gbps ideal \
         switch, got {:.2}x",
        400.0 / 214.717,
        ratio
    );
}
