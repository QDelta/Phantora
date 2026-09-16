use std::path;

use clap::Parser;
use netsim::cluster::Topology;
use netsim::direct_connect::ring_flows;
use netsim::simulator::{Executor, Simulator};
use netsim::{Flow, Trace, TraceRecord};

#[derive(Debug, Clone, Parser)]
#[command(name = "run_workload", about = "Time one iteration of collective traffic")]
struct Args {
    /// Network configuration file
    #[arg(long)]
    config: path::PathBuf,

    #[arg(long)]
    model_bytes: f64,

    /// All-to-all bytes as a fraction of AllReduce wire bytes. 0 is pure data parallel.
    #[arg(long, default_value_t = 0.0)]
    alltoall_ratio: f64,

    /// Expert-parallel group size. 0 spreads the all-to-all over the whole cluster.
    #[arg(long, default_value_t = 8)]
    ep_group_size: usize,

    /// `multiring` or `simple` (one ring in rank order).
    #[arg(long, default_value = "multiring")]
    collective: String,

    /// JSON list of host-index lists; all-to-all stays inside each list.
    #[arg(long)]
    groups_file: Option<path::PathBuf>,

    /// JSON list of jobs sharing this fabric. Each entry times its own hosts.
    #[arg(long)]
    jobs: Option<path::PathBuf>,

    #[arg(long)]
    json: bool,
}

#[derive(Debug, serde::Deserialize)]
struct JobSpec {
    hosts: Vec<usize>,
    model_bytes: f64,
    #[serde(default)]
    alltoall_ratio: f64,
    #[serde(default = "one")]
    ep_group_size: usize,
}

fn one() -> usize {
    1
}

fn main() {
    let args = Args::parse();
    let config: netsim::config::Config = netsim::config::read_config(&args.config);
    let cluster = netsim::config::build_cloud(&config);
    let nhosts = cluster.num_hosts();
    let names: Vec<String> = (0..nhosts).map(|i| format!("host_{}", i)).collect();
    if let Some(path) = &args.jobs {
        run_jobs(&names, cluster, path, args.json);
        return;
    }

    let ar_bytes_per_host =
        (2.0 * (nhosts - 1) as f64 / nhosts as f64 * args.model_bytes).round() as usize;

    let spec = netsim::config::direct_connect_spec(&config);
    let mut flows: Vec<Flow> = Vec::new();
    let mut placement = String::from("single ring, rank order");

    match (args.collective.as_str(), &spec) {
        ("multiring", Some(spec)) => {
            let fabric: Vec<usize> = (0..nhosts).collect();
            let (f, err) = ring_flows(spec, &fabric, &names, ar_bytes_per_host);
            placement = match err {
                None => {
                    let rings = spec
                        .ring_groups
                        .iter()
                        .find(|g| g.group_size == nhosts)
                        .map(|g| g.strides.len())
                        .unwrap_or(1);
                    format!("{} cabled rings", rings)
                }
                Some(e) => format!("fell back ({})", e),
            };
            flows.extend(f);
        }
        ("multiring", None) => {
            placement = "single ring (switch topology)".into();
            flows.extend(naive_ring(&names, ar_bytes_per_host));
        }
        ("simple", _) => flows.extend(naive_ring(&names, ar_bytes_per_host)),
        other => panic!("unknown --collective {:?}; use multiring or simple", other.0),
    }

    let mut a2a_flows = 0usize;
    if args.alltoall_ratio > 0.0 {
        let ar_wire = 2.0 * (nhosts - 1) as f64 * args.model_bytes;
        let group = if args.ep_group_size > 1 {
            args.ep_group_size
        } else {
            nhosts
        };
        assert_eq!(
            nhosts % group,
            0,
            "expert-parallel group {} does not divide {} hosts",
            group,
            nhosts
        );
        let pairs = nhosts * (group - 1);
        let per_pair = (args.alltoall_ratio * ar_wire / pairs as f64).round() as usize;
        if per_pair > 0 {
            let groups = match &args.groups_file {
                Some(path) => {
                    let text = std::fs::read_to_string(path).expect("fail to open file");
                    serde_json::from_str::<Vec<Vec<usize>>>(&text).expect("parse failed")
                }
                None => (0..nhosts)
                    .step_by(group)
                    .map(|s| (s..s + group).collect())
                    .collect(),
            };
            for grp in &groups {
                for &i in grp {
                    for &j in grp {
                        if i != j {
                            flows.push(Flow::new(per_pair, &names[i], &names[j], None));
                            a2a_flows += 1;
                        }
                    }
                }
            }
        }
    }

    let mut trace = Trace::new();
    for f in flows {
        trace.add_record(TraceRecord::new(0, f, None));
    }
    let total_flows = trace.recs.len();

    let mut sim = Simulator::new(cluster);
    let output = sim.run_with_trace(trace);
    let makespan_ns = output
        .recs
        .iter()
        .map(|r| (r.ts + r.dura.unwrap_or(0)) as f64)
        .fold(0.0, f64::max);
    let report = sim.fabric_report();

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "topology": config.topology.to_string(),
                "nhosts": nhosts,
                "collective": args.collective,
                "placement": placement,
                "flows": total_flows,
                "alltoall_flows": a2a_flows,
                "iteration_ms": makespan_ns / 1e6,
                "bandwidth_tax": report.bandwidth_tax(),
                "mean_hops": report.mean_hops(),
                "load_imbalance": report.load_imbalance(),
                "logical_bytes": report.logical_bytes,
                "host_tx_bytes": report.host_tx_bytes,
            }))
            .unwrap()
        );
    } else {
        println!("topology:     {}", config.topology);
        println!("hosts:        {}", nhosts);
        println!("collective:   {} ({})", args.collective, placement);
        println!("flows:        {} ({} all-to-all)", total_flows, a2a_flows);
        println!("iteration:    {:.3} ms", makespan_ns / 1e6);
        println!("{}", report.summary());
    }
}

fn run_jobs(
    names: &[String],
    cluster: netsim::cluster::Cluster,
    path: &path::Path,
    json: bool,
) {
    let text = std::fs::read_to_string(path).expect("fail to open file");
    let jobs: Vec<JobSpec> = serde_json::from_str(&text).expect("parse failed");
    let mut trace = Trace::new();
    let mut counts = vec![0usize; jobs.len()];
    for (id, job) in jobs.iter().enumerate() {
        let job_names: Vec<String> = job.hosts.iter().map(|&i| names[i].clone()).collect();
        let n = job_names.len();
        let bytes = (2.0 * (n - 1) as f64 / n as f64 * job.model_bytes).round() as usize;
        let mut job_flows = naive_ring(&job_names, bytes);
        if job.alltoall_ratio > 0.0 && job.ep_group_size > 1 {
            let ar_wire = 2.0 * (n - 1) as f64 * job.model_bytes;
            let group = job.ep_group_size;
            assert_eq!(n % group, 0, "ep group {} does not divide {} hosts", group, n);
            let pairs = n * (group - 1);
            let per_pair = (job.alltoall_ratio * ar_wire / pairs as f64).round() as usize;
            if per_pair > 0 {
                for start in (0..n).step_by(group) {
                    for i in start..start + group {
                        for j in start..start + group {
                            if i != j {
                                job_flows.push(Flow::new(
                                    per_pair,
                                    &job_names[i],
                                    &job_names[j],
                                    Some(netsim::Token(id)),
                                ));
                            }
                        }
                    }
                }
            }
        }
        for f in &mut job_flows {
            f.token = Some(netsim::Token(id));
        }
        counts[id] = job_flows.len();
        for f in job_flows {
            trace.add_record(TraceRecord::new(0, f, None));
        }
    }

    let mut sim = Simulator::new(cluster);
    let output = sim.run_with_trace(trace);
    let mut makespan = vec![0.0f64; jobs.len()];
    for rec in &output.recs {
        let id = rec.flow.token.as_ref().map(|t| t.0).unwrap_or(0);
        let end = (rec.ts + rec.dura.unwrap_or(0)) as f64;
        if end > makespan[id] {
            makespan[id] = end;
        }
    }
    if json {
        let rows: Vec<_> = makespan
            .iter()
            .enumerate()
            .map(|(id, ms)| {
                serde_json::json!({
                    "job": id,
                    "flows": counts[id],
                    "iteration_ms": ms / 1e6,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "nhosts": names.len(),
                "jobs": rows,
            }))
            .unwrap()
        );
    }
}

fn naive_ring(names: &[String], bytes_per_host: usize) -> Vec<Flow> {
    let n = names.len();
    (0..n)
        .map(|i| Flow::new(bytes_per_host, &names[i], &names[(i + 1) % n], None))
        .collect()
}
