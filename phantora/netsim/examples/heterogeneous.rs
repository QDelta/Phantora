//! Run with: cargo run -p netsim --example heterogeneous -- [netconfig.toml]
use netsim::config::{build_cloud, read_config, Config};
use netsim::simulator::{Executor, SimulatorBuilder};
use netsim::{Flow, Trace, TraceRecord};

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/examples/heterogeneous.toml").into()
    });
    let config: Config = read_config(path);
    let cluster = build_cloud(&config);
    let flow = Flow::new(
        1_000_000,
        &config.host_mapping[0],
        &config.host_mapping[1],
        None,
    );
    let mut simulator = SimulatorBuilder::new()
        .with_setting(config.simulator)
        .cluster(cluster)
        .host_mapping(config.host_mapping)
        .build()
        .expect("valid configured fabric");
    let mut trace = Trace::new();
    trace.add_record(TraceRecord::new(0, flow, None));
    let output = simulator.run_with_trace(trace);
    println!("1 MB transfer: {} ns", output.recs[0].dura.unwrap());
}
