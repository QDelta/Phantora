//! Physical devices, cabling and the active circuits of a heterogeneous fabric.
//!
//! Electrical switches forward between ports. Optical switches forward only
//! between explicitly paired ports. Circuit paths are collapsed into effective
//! links: no physical segment can be shared by two such paths because every
//! port has at most one cable and one circuit partner.

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::bandwidth::BandwidthTrait;
use crate::cluster::{Cluster, Node, NodeType};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FabricSpec {
    pub name: String,
    pub devices: Vec<FabricDevice>,
    pub links: Vec<FabricLink>,
    #[serde(default)]
    pub circuits: Vec<FabricCircuit>,
    /// Permit isolated hosts or separate job partitions. Unreachable transfers
    /// still fail explicitly when a route is requested.
    #[serde(default)]
    pub allow_disconnected: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceKind {
    Host,
    ElectricalPacketSwitch,
    OpticalCircuitSwitch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FabricDevice {
    pub name: String,
    pub kind: DeviceKind,
    pub ports: usize,
    pub port_bandwidth_gbps: f64,
    /// Device property for runtime reconfiguration. Static construction does
    /// not charge this as a packet latency or an initial setup delay.
    #[serde(default)]
    pub reconfiguration_latency_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FabricPort {
    pub device: String,
    pub port: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FabricLink {
    pub from: FabricPort,
    pub to: FabricPort,
    pub bandwidth_gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FabricCircuit {
    pub device: String,
    pub ports: [usize; 2],
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct FabricError(String);

type Endpoint = (usize, usize);

struct CompiledLink {
    from: usize,
    to: usize,
    bandwidth_gbps: f64,
}

struct CompiledFabric {
    links: Vec<CompiledLink>,
}

fn invalid(message: impl Into<String>) -> FabricError {
    FabricError(message.into())
}

fn validate_bandwidth(value: f64, context: &str) -> Result<(), FabricError> {
    let bps = value * 1e9;
    if !value.is_finite() || bps < 1.0 || bps >= u64::MAX as f64 {
        return Err(invalid(format!(
            "{context}: bandwidth must be finite, positive and representable in bits/s"
        )));
    }
    Ok(())
}

impl FabricSpec {
    /// Validate the physical description and active circuit connectivity.
    pub fn validate(&self) -> Result<(), FabricError> {
        self.compile().map(|_| ())
    }

    /// Construct a static flow-level network while retaining the physical
    /// specification for inspection and subsequent reconfiguration work.
    pub fn build_cluster(&self) -> Result<Cluster, FabricError> {
        let compiled = self.compile()?;
        let nodes = self
            .devices
            .iter()
            .filter(|device| device.kind != DeviceKind::OpticalCircuitSwitch)
            .map(|device| {
                Node::new(
                    &device.name,
                    if device.kind == DeviceKind::Host {
                        2
                    } else {
                        1
                    },
                    if device.kind == DeviceKind::Host {
                        NodeType::Host
                    } else {
                        NodeType::Switch
                    },
                )
            })
            .collect();
        let mut cluster = Cluster::from_nodes(nodes);
        for link in compiled.links {
            let (from, to) = (&self.devices[link.from], &self.devices[link.to]);
            // Preserve the existing access-port convention where possible.
            if from.kind == DeviceKind::Host && to.kind != DeviceKind::Host {
                cluster.add_link_by_name(&to.name, &from.name, link.bandwidth_gbps.gbps());
            } else {
                cluster.add_link_by_name(&from.name, &to.name, link.bandwidth_gbps.gbps());
            }
        }
        cluster.set_fabric_spec(self.clone());
        Ok(cluster)
    }

    fn compile(&self) -> Result<CompiledFabric, FabricError> {
        if self.name.trim().is_empty() {
            return Err(invalid("fabric name must not be empty"));
        }
        let mut by_name = HashMap::new();
        let mut hosts = Vec::new();
        for (index, device) in self.devices.iter().enumerate() {
            if device.name.is_empty() || device.name.trim() != device.name {
                return Err(invalid(
                    "device names must be nonempty and have no surrounding whitespace",
                ));
            }
            if by_name.insert(device.name.as_str(), index).is_some() {
                return Err(invalid(format!("duplicate device {}", device.name)));
            }
            if device.ports == 0 {
                return Err(invalid(format!(
                    "{} must have at least one port",
                    device.name
                )));
            }
            validate_bandwidth(device.port_bandwidth_gbps, &device.name)?;
            if device.kind != DeviceKind::OpticalCircuitSwitch
                && device.reconfiguration_latency_ns != 0
            {
                return Err(invalid(format!(
                    "{}: reconfiguration latency is only defined for optical circuit switches",
                    device.name
                )));
            }
            if device.kind == DeviceKind::Host {
                hosts.push(index);
            }
        }
        if hosts.is_empty() {
            return Err(invalid("fabric must contain at least one host"));
        }

        let endpoint = |name: &str, port: usize| -> Result<Endpoint, FabricError> {
            let index = *by_name
                .get(name)
                .ok_or_else(|| invalid(format!("unknown device {name}")))?;
            let device = &self.devices[index];
            if port >= device.ports {
                return Err(invalid(format!(
                    "{}: port {} is outside 0..{}",
                    device.name, port, device.ports
                )));
            }
            Ok((index, port))
        };

        // Each entry is the cable peer and the physical link rate.
        let mut cables: HashMap<Endpoint, (Endpoint, f64)> = HashMap::new();
        for link in &self.links {
            validate_bandwidth(link.bandwidth_gbps, "physical link")?;
            let from = endpoint(&link.from.device, link.from.port)?;
            let to = endpoint(&link.to.device, link.to.port)?;
            if from.0 == to.0 {
                return Err(invalid(format!("self-cable on {}", link.from.device)));
            }
            for port in [from, to] {
                let device = &self.devices[port.0];
                if link.bandwidth_gbps > device.port_bandwidth_gbps {
                    return Err(invalid(format!(
                        "{} port {}: link bandwidth exceeds the port bandwidth",
                        device.name, port.1
                    )));
                }
                if cables.contains_key(&port) {
                    return Err(invalid(format!(
                        "{} port {} is connected by more than one cable",
                        device.name, port.1
                    )));
                }
            }
            cables.insert(from, (to, link.bandwidth_gbps));
            cables.insert(to, (from, link.bandwidth_gbps));
        }

        let mut partners: HashMap<Endpoint, Endpoint> = HashMap::new();
        for circuit in &self.circuits {
            let a = endpoint(&circuit.device, circuit.ports[0])?;
            let b = endpoint(&circuit.device, circuit.ports[1])?;
            if self.devices[a.0].kind != DeviceKind::OpticalCircuitSwitch {
                return Err(invalid(format!(
                    "{} is not an optical circuit switch",
                    circuit.device
                )));
            }
            if a == b {
                return Err(invalid(format!(
                    "{}: a circuit needs two distinct ports",
                    circuit.device
                )));
            }
            for port in [a, b] {
                if !cables.contains_key(&port) {
                    return Err(invalid(format!(
                        "{} port {}: active circuit endpoint has no cable",
                        circuit.device, port.1
                    )));
                }
                if partners.contains_key(&port) {
                    return Err(invalid(format!(
                        "{} port {} belongs to more than one circuit",
                        circuit.device, port.1
                    )));
                }
            }
            partners.insert(a, b);
            partners.insert(b, a);
        }

        let mut links = Vec::new();
        // Start only at hosts/EPSs. Optical switches are not packet-forwarding
        // vertices: an unpaired port stops the path instead of creating routes
        // to all the other attached ports.
        let mut starts: Vec<_> = cables
            .keys()
            .copied()
            .filter(|port| self.devices[port.0].kind != DeviceKind::OpticalCircuitSwitch)
            .collect();
        starts.sort_unstable();
        for start in starts {
            let (index, _) = start;
            let device = &self.devices[index];
            let (mut next, mut bandwidth) = cables[&start];
            let mut seen = HashSet::new();
            while self.devices[next.0].kind == DeviceKind::OpticalCircuitSwitch {
                if !seen.insert(next) {
                    return Err(invalid("optical circuit path contains a loop"));
                }
                let Some(&paired) = partners.get(&next) else {
                    break;
                };
                let &(peer, rate) = cables.get(&paired).expect("validated circuit endpoint");
                bandwidth = bandwidth.min(rate);
                next = peer;
            }
            if self.devices[next.0].kind != DeviceKind::OpticalCircuitSwitch && start < next {
                if start.0 == next.0 {
                    return Err(invalid(format!(
                        "optical path loops back to {}",
                        device.name
                    )));
                }
                links.push(CompiledLink {
                    from: index,
                    to: next.0,
                    bandwidth_gbps: bandwidth,
                });
            }
        }

        if !self.allow_disconnected {
            let mut adjacency = vec![Vec::new(); self.devices.len()];
            for link in &links {
                adjacency[link.from].push(link.to);
                adjacency[link.to].push(link.from);
            }
            for &start in &hosts {
                let mut seen = HashSet::from([start]);
                let mut pending = VecDeque::from([start]);
                while let Some(node) = pending.pop_front() {
                    if node != start && self.devices[node].kind == DeviceKind::Host {
                        continue; // Hosts do not provide implicit packet forwarding.
                    }
                    for &next in &adjacency[node] {
                        if seen.insert(next) {
                            pending.push_back(next);
                        }
                    }
                }
                if let Some(&unreachable) = hosts.iter().find(|host| !seen.contains(host)) {
                    return Err(invalid(format!(
                        "no configured circuit/packet path from {} to {}; use allow_disconnected only for intentional partitions",
                        self.devices[start].name, self.devices[unreachable].name
                    )));
                }
            }
        }
        Ok(CompiledFabric { links })
    }
}
