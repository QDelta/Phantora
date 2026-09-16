use netsim::direct_connect::{
    build_direct_connect_cluster, ring_flows, DirectConnectSpec, RingGroup,
};
use netsim::simulator::{Executor, Simulator};
use netsim::{Trace, TraceRecord};

const GBPS: f64 = 100.0;

fn circulant_spec(nhosts: usize, strides: &[usize]) -> DirectConnectSpec {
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
        bandwidth_gbps: GBPS,
        links,
        ring_groups: vec![RingGroup {
            group_size: nhosts,
            strides: strides.to_vec(),
        }],
    }
}

fn host_names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("host_{}", i)).collect()
}

fn makespan(spec: &DirectConnectSpec, flows: Vec<netsim::Flow>) -> u64 {
    let cluster = build_direct_connect_cluster(spec);
    let mut trace = Trace::new();
    for f in flows {
        trace.add_record(TraceRecord::new(0, f, None));
    }
    let mut sim = Simulator::new(cluster);
    let output = sim.run_with_trace(trace);
    output
        .recs
        .iter()
        .map(|r| (r.ts + r.dura.unwrap_or(0)) as u64)
        .max()
        .expect("the collective should produce flows")
}

fn expected_ns(bytes: usize, cables: usize) -> f64 {
    let bits_per_cable = (bytes / cables) as f64 * 8.0;
    bits_per_cable / (GBPS * 1e9) * 1e9
}

#[test]
fn multi_ring_speedup() {
    let n = 64;
    let strides = [1, 3, 11, 23];
    let spec = circulant_spec(n, &strides);
    let names = host_names(n);
    let fabric: Vec<usize> = (0..n).collect();
    let bytes_per_host = 64 * 1024 * 1024;

    let (multi, err) = ring_flows(&spec, &fabric, &names, bytes_per_host);
    assert!(err.is_none(), "rings should place: {:?}", err);
    assert_eq!(multi.len(), 8 * n, "four rings, both directions, one flow per host each");

    let single: Vec<netsim::Flow> = (0..n)
        .map(|i| {
            netsim::Flow::new(bytes_per_host, &names[i], &names[(i + 1) % n], None)
        })
        .collect();

    let t_multi = makespan(&spec, multi) as f64;
    let t_single = makespan(&spec, single) as f64;

    assert!(
        (t_single / expected_ns(bytes_per_host, 1) - 1.0).abs() < 0.02,
        "single ring took {} ns, expected about {}",
        t_single,
        expected_ns(bytes_per_host, 1)
    );
    assert!(
        (t_multi / expected_ns(bytes_per_host, 8) - 1.0).abs() < 0.02,
        "four bidirectional rings took {} ns, expected about {}",
        t_multi,
        expected_ns(bytes_per_host, 8)
    );
    let speedup = t_single / t_multi;
    assert!(
        (speedup - 8.0).abs() < 0.2,
        "expected an 8x speedup from four bidirectional rings on a degree-8 \
         fabric, got {:.2}x",
        speedup
    );
}

#[test]
fn split_preserves_bytes() {
    let n = 32;
    let spec = circulant_spec(n, &[1, 3, 7]);
    let names = host_names(n);
    let fabric: Vec<usize> = (0..n).collect();
    let bytes_per_host = 3 * 1024 * 1024;

    let (flows, err) = ring_flows(&spec, &fabric, &names, bytes_per_host);
    assert!(err.is_none());

    let mut sent_per_host = vec![0usize; n];
    for f in &flows {
        let idx: usize = f.src.trim_start_matches("host_").parse().unwrap();
        sent_per_host[idx] += f.bytes;
    }
    for (i, &sent) in sent_per_host.iter().enumerate() {
        assert_eq!(
            sent, bytes_per_host,
            "host {} sent {} bytes, expected {}",
            i, sent, bytes_per_host
        );
    }
}

#[test]
fn remainder_not_dropped() {
    let n = 8;
    let spec = circulant_spec(n, &[1, 3, 5]);
    let names = host_names(n);
    let fabric: Vec<usize> = (0..n).collect();

    let (flows, err) = ring_flows(&spec, &fabric, &names, 100);
    assert!(err.is_none());
    let total: usize = flows.iter().filter(|f| f.src == "host_0").map(|f| f.bytes).sum();
    assert_eq!(total, 100);
}

#[test]
fn unplaceable_fallback() {
    let spec = circulant_spec(16, &[1, 3]);
    let names: Vec<String> = vec!["host_0".into(), "host_1".into(), "host_2".into()];
    let (flows, err) = ring_flows(&spec, &[0, 1, 2], &names, 1024);

    assert!(err.is_some(), "an unplaceable collective must be reported");
    assert_eq!(flows.len(), 3, "and must still emit a working single ring");
    let total: usize = flows.iter().filter(|f| f.src == "host_0").map(|f| f.bytes).sum();
    assert_eq!(total, 1024);
}

#[test]
fn degree_bound() {
    let n = 32;
    let bytes = 32 * 1024 * 1024;

    let d4 = circulant_spec(n, &[1, 5]);
    let names = host_names(n);
    let fabric: Vec<usize> = (0..n).collect();
    let (flows, err) = ring_flows(&d4, &fabric, &names, bytes);
    assert!(err.is_none());

    let t = makespan(&d4, flows) as f64;
    let ideal = expected_ns(bytes, 4);
    assert!(
        (t / ideal - 1.0).abs() < 0.02,
        "degree-4 fabric took {} ns, expected about {} (host bandwidth bound)",
        t,
        ideal
    );

    let switch = {
        use netsim::architecture::build_arbitrary_cluster;
        use netsim::bandwidth::BandwidthTrait;
        let cluster = build_arbitrary_cluster(
            1,
            n,
            (4.0 * GBPS).gbps(),
            (4.0 * GBPS * n as f64).gbps(),
        );
        let mut trace = Trace::new();
        for i in 0..n {
            trace.add_record(TraceRecord::new(
                0,
                netsim::Flow::new(bytes, &names[i], &names[(i + 1) % n], None),
                None,
            ));
        }
        let mut sim = Simulator::new(cluster);
        sim.run_with_trace(trace)
            .recs
            .iter()
            .map(|r| (r.ts + r.dura.unwrap_or(0)) as f64)
            .fold(0.0, f64::max)
    };
    assert!(
        (t / switch - 1.0).abs() < 0.02,
        "a well-placed collective should match an ideal switch: {} ns vs {} ns",
        t,
        switch
    );
}
