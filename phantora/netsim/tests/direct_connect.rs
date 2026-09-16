use netsim::direct_connect::{build_direct_connect_cluster, DirectConnectSpec, RingGroup};
use netsim::simulator::{Executor, Simulator};
use netsim::{Flow, Trace, TraceRecord};

fn spec(nhosts: usize, degree: usize, bw: f64, links: Vec<[usize; 2]>) -> DirectConnectSpec {
    DirectConnectSpec {
        nhosts,
        degree,
        bandwidth_gbps: bw,
        links,
        ring_groups: Vec::new(),
    }
}

fn ring(n: usize) -> Vec<[usize; 2]> {
    (0..n).map(|i| [i, (i + 1) % n]).collect()
}

fn circulant(n: usize, strides: &[usize]) -> Vec<[usize; 2]> {
    let mut links = Vec::new();
    for &p in strides {
        for i in 0..n {
            let j = (i + p) % n;
            if i < j || (i + p) % n == i {
                links.push([i, j]);
            } else if j < i && !strides.contains(&(n - p)) {
                links.push([i, j]);
            }
        }
    }
    links
}

#[test]
fn rejects_degree_violation() {
    let s = spec(
        4,
        2,
        10.0,
        vec![[0, 1], [0, 2], [0, 3], [1, 2]],
    );
    let err = s.validate().expect_err("degree violation must be rejected");
    assert!(err.contains("host 0"), "unexpected message: {}", err);
    assert!(err.contains("3 interfaces"), "unexpected message: {}", err);
}

#[test]
fn rejects_disconnected() {
    let s = spec(
        4,
        2,
        10.0,
        vec![[0, 1], [1, 2], [2, 0]],
    );
    assert!(s.validate().unwrap_err().contains("host 3"));

    let s = spec(2, 2, 10.0, vec![[0, 0], [0, 1]]);
    assert!(s.validate().unwrap_err().contains("self-loop"));
}

#[test]
fn ring_paths_and_hop_counts() {
    let s = spec(4, 2, 10.0, ring(4));
    let cluster = build_direct_connect_cluster(&s);
    let table = cluster.route_table().unwrap();

    assert_eq!(table.lookup(0, 1).unwrap().len(), 1);
    assert_eq!(table.lookup(0, 3).unwrap().len(), 1);
    assert_eq!(table.lookup(0, 2).unwrap().len(), 2);
    assert!(table.lookup(1, 1).unwrap().is_empty());
}

#[test]
fn multihop_line_rate() {
    let s = spec(4, 2, 10.0, ring(4));
    let cluster = build_direct_connect_cluster(&s);

    let bytes = 10_000_000usize; // 10 MB over 10 Gbps = 8 ms
    let mut trace = Trace::new();
    trace.add_record(TraceRecord::new(
        0,
        Flow::new(bytes, "host_0", "host_2", None),
        None,
    ));

    let out = Simulator::new(cluster).run_with_trace(trace);
    assert_eq!(out.recs[0].dura, Some(8_000_000));
}

#[test]
fn transit_contention() {
    let s = spec(4, 2, 10.0, ring(4));
    let cluster = build_direct_connect_cluster(&s);

    let table = cluster.route_table().unwrap();
    let via_h1 = table.lookup(0, 2).unwrap();
    let h0_h1 = table.lookup(0, 1).unwrap();
    assert_eq!(via_h1[0], h0_h1[0], "0->2 should transit host_1");

    let bytes = 10_000_000usize;
    let mut trace = Trace::new();
    trace.add_record(TraceRecord::new(
        0,
        Flow::new(bytes, "host_0", "host_2", None),
        None,
    ));
    trace.add_record(TraceRecord::new(
        0,
        Flow::new(bytes, "host_0", "host_1", None),
        None,
    ));

    let out = Simulator::new(cluster).run_with_trace(trace);
    for rec in &out.recs {
        assert_eq!(rec.dura, Some(16_000_000), "expected 5 Gbps each");
    }
}

#[test]
fn totient_one_hop() {
    let n = 12;
    let strides = [1usize, 5, 7, 11];
    for &p in &strides {
        assert_eq!(gcd(p, n), 1, "stride {} must be co-prime with {}", p, n);
    }

    let links = circulant(n, &[1, 5]);
    let s = spec(n, 4, 25.0, links);
    let cluster = build_direct_connect_cluster(&s);
    let table = cluster.route_table().unwrap();

    for i in 0..n {
        for &p in &strides {
            let j = (i + p) % n;
            assert_eq!(
                table.lookup(i, j).unwrap().len(),
                1,
                "stride {} from host_{} should be one hop",
                p,
                i
            );
        }
    }

    let max_hops = (0..n)
        .flat_map(|i| (0..n).map(move |j| table.lookup(i, j).unwrap().len()))
        .max()
        .unwrap();
    assert!(max_hops <= 3, "diameter {max_hops}");
}

#[test]
fn ring_groups_round_trip() {
    let s = DirectConnectSpec {
        nhosts: 8,
        degree: 2,
        bandwidth_gbps: 100.0,
        links: ring(8),
        ring_groups: vec![RingGroup {
            group_size: 8,
            strides: vec![1, 3],
        }],
    };
    let json = serde_json::to_string(&s).unwrap();
    let back: DirectConnectSpec = serde_json::from_str(&json).unwrap();
    assert_eq!(back.ring_groups.len(), 1);
    assert_eq!(back.ring_groups[0].strides, vec![1, 3]);
    back.validate().unwrap();
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}
