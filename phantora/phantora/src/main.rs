use phantora::args::get_args;
use phantora::simulator;
use phantora::torch_call::{TorchCallJson, TorchCallMsg};

use cuda_call::{capi, CudaCallMsg, HostId, ResponseId};
use serde::{Deserialize, Serialize};
use std::fs;
use std::os::unix::net::UnixDatagram;

fn main() {
    let env = env_logger::Env::new()
        .filter("PHANTORA_LOG")
        .write_style("PHANTORA_LOG_STYLE");
    env_logger::init_from_env(env);

    let _args = get_args();
    main_loop();
}

#[derive(Serialize, Deserialize)]
enum Message {
    Cuda(CudaCallMsg),
    Torch(TorchCallMsg, i32 /* device index */),
    Exit(ResponseId, i64),
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ExitJson {
    pub pid: u32,
    pub tid: i32,
    pub hostname: String,
    pub cur: i64,
}

fn select_nccl_ops(netconfig: &netsim::config::Config) -> Box<dyn phantora::nccl_ops::NcclOps> {
    let requested = std::env::var("PHANTORA_COLLECTIVE").unwrap_or_default();
    let spec = netsim::config::direct_connect_spec(netconfig);

    match (requested.as_str(), spec) {
        ("simple", _) => {
            println!("collective: SimpleRing (single ring, application rank order)");
            Box::new(phantora::nccl_ops::SimpleRing::default())
        }
        ("multiring", None) => panic!(
            "PHANTORA_COLLECTIVE=multiring needs a DirectConnect topology; \
             this netconfig has none"
        ),
        ("" | "multiring", Some(spec)) => {
            println!(
                "collective: MultiRing over {} host(s), rings {:?}",
                spec.nhosts,
                spec.ring_groups
                    .iter()
                    .map(|g| (g.group_size, &g.strides))
                    .collect::<Vec<_>>()
            );
            Box::new(phantora::nccl_ops::MultiRing::new(
                &spec,
                &netconfig.host_mapping,
            ))
        }
        ("", None) => {
            println!("collective: SimpleRing (switch topology)");
            Box::new(phantora::nccl_ops::SimpleRing::default())
        }
        (other, _) => panic!(
            "unknown PHANTORA_COLLECTIVE={:?}; expected \"simple\" or \"multiring\"",
            other
        ),
    }
}

fn main_loop() {
    // Create domain socket for Phantora simulator
    let socket_path = capi::simulator_socket_path();
    let _ = fs::remove_file(&socket_path);
    let recv_socket = UnixDatagram::bind(socket_path).unwrap();

    let mut buf = [0u8; 1024 * 1024];
    let netconfig: netsim::config::Config = netsim::config::read_config(&get_args().net_config);
    println!("netconfig: {:#?}", netconfig);
    let cluster = netsim::config::build_cloud(&netconfig);
    let nccl_ops = select_nccl_ops(&netconfig);
    let netsim = netsim::simulator::SimulatorBuilder::new()
        .with_setting(netconfig.simulator)
        .cluster(cluster)
        .host_mapping(netconfig.host_mapping)
        .build()
        .expect("Fail to create network simulator");
    let mut simulator = simulator::Simulator::with_nccl_ops(netsim, nccl_ops);

    loop {
        let sz = recv_socket.recv(&mut buf).unwrap();
        assert!(sz < buf.len());
        let last = sz - 1;
        let tag = buf[last];
        let buf = &buf[..last];
        let message;
        if tag == 1 {
            // CUDA call message
            let msg = bincode::deserialize::<CudaCallMsg>(&buf).unwrap();
            message = Message::Cuda(msg);
        } else if tag == 2 {
            // torch call message
            let info = std::str::from_utf8(&buf).unwrap();
            let callmsg = serde_json::from_str::<TorchCallJson>(info)
                .unwrap()
                .into_msg();
            if let Some(arg_device) = callmsg.gpu_index() {
                message = Message::Torch(callmsg, arg_device as _);
            } else {
                continue;
            }
        } else if tag == 3 {
            // Exit message
            let info = std::str::from_utf8(&buf).unwrap();
            let exitmsg = serde_json::from_str::<ExitJson>(info).unwrap();
            message = Message::Exit(
                ResponseId {
                    host: HostId {
                        hostname: exitmsg.hostname,
                        pid: exitmsg.pid,
                    },
                    tid: exitmsg.tid,
                },
                exitmsg.cur,
            );
        } else {
            panic!("Unknown message tag {}", tag);
        }

        match message {
            Message::Cuda(msg) => {
                log::debug!("{:?}", msg);
                simulator.handle_cuda_call(msg);
            }
            Message::Torch(callmsg, arg_device) => {
                log::debug!("{:?}", callmsg);
                if let Some(call) = callmsg.into_call(arg_device) {
                    simulator.handle_torch_call(call);
                }
            }
            Message::Exit(host, cur) => {
                log::debug!("{:?} exited at {}", host, cur);
                simulator.handle_exit(host, cur);
            }
        }
        simulator.pump_parked_syncs();
    }
}
