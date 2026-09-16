use std::collections::VecDeque;
use std::path;

use petgraph::visit::EdgeRef;
use petgraph::Direction;
use serde::{Deserialize, Serialize};

use crate::bandwidth::{Bandwidth, BandwidthTrait};
use crate::cluster::{Cluster, Node, NodeType, RouteTable};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RingGroup {
    pub group_size: usize,
    pub strides: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlacementError {
    NoRingsForGroupSize {
        group_size: usize,
        available: Vec<usize>,
    },
    NotACoset { group_size: usize },
    NoUsableStride {
        group_size: usize,
        strides: Vec<usize>,
    },
}

impl std::fmt::Display for PlacementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoRingsForGroupSize {
                group_size,
                available,
            } => write!(
                f,
                "fabric has no rings for a {}-host collective (it has rings for {:?})",
                group_size, available
            ),
            Self::NotACoset { group_size } => write!(
                f,
                "the {} hosts in this collective are not evenly spaced in fabric \
                 index, so they do not form a coset a regular ring can walk",
                group_size
            ),
            Self::NoUsableStride {
                group_size,
                strides,
            } => write!(
                f,
                "none of the strides {:?} generates a single cycle over {} hosts",
                strides, group_size
            ),
        }
    }
}

pub fn ring_orders(
    spec: &DirectConnectSpec,
    fabric_indices: &[usize],
) -> Result<Vec<Vec<usize>>, PlacementError> {
    let m = fabric_indices.len();
    let strides: Vec<usize> = spec
        .ring_groups
        .iter()
        .filter(|g| g.group_size == m)
        .flat_map(|g| g.strides.iter().copied())
        .collect();

    if strides.is_empty() {
        let mut available: Vec<usize> = spec.ring_groups.iter().map(|g| g.group_size).collect();
        available.sort_unstable();
        available.dedup();
        return Err(PlacementError::NoRingsForGroupSize {
            group_size: m,
            available,
        });
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by_key(|&i| fabric_indices[i]);

    if m == 0 || spec.nhosts % m != 0 {
        return Err(PlacementError::NotACoset { group_size: m });
    }
    let base = spec.nhosts / m;
    let first = fabric_indices[order[0]];
    for (k, &i) in order.iter().enumerate() {
        if fabric_indices[i] != first + k * base {
            return Err(PlacementError::NotACoset { group_size: m });
        }
    }

    let mut orders = Vec::new();
    for &p in &strides {
        if p % base != 0 {
            continue;
        }
        let q = (p / base) % m;
        if q == 0 || gcd(q, m) != 1 {
            continue;
        }
        orders.push((0..m).map(|k| order[(k * q) % m]).collect::<Vec<_>>());
    }

    if orders.is_empty() {
        return Err(PlacementError::NoUsableStride {
            group_size: m,
            strides,
        });
    }
    Ok(orders)
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

pub fn ring_flows(
    spec: &DirectConnectSpec,
    fabric_indices: &[usize],
    names: &[String],
    bytes_per_host: usize,
) -> (Vec<crate::Flow>, Option<PlacementError>) {
    assert_eq!(
        fabric_indices.len(),
        names.len(),
        "every rank needs both a fabric index and a hostname"
    );
    let m = names.len();
    if m < 2 || bytes_per_host == 0 {
        return (Vec::new(), None);
    }

    let orders = match ring_orders(spec, fabric_indices) {
        Ok(orders) => orders,
        Err(e) => {
            let flows = (0..m)
                .map(|i| crate::Flow::new(bytes_per_host, &names[i], &names[(i + 1) % m], None))
                .collect();
            return (flows, Some(e));
        }
    };

    let streams = 2 * orders.len();
    let mut flows = Vec::with_capacity(streams * m);
    for (j, order) in orders.iter().enumerate() {
        for (dir, forward) in [(0usize, true), (1usize, false)].iter().copied() {
            let idx = 2 * j + dir;
            let share = bytes_per_host / streams + usize::from(idx < bytes_per_host % streams);
            if share == 0 {
                continue;
            }
            for k in 0..m {
                let (from, to) = if forward {
                    (order[k], order[(k + 1) % m])
                } else {
                    (order[(k + 1) % m], order[k])
                };
                flows.push(crate::Flow::new(share, &names[from], &names[to], None));
            }
        }
    }
    (flows, None)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectConnectSpec {
    pub nhosts: usize,
    pub degree: usize,
    pub bandwidth_gbps: f64,
    pub links: Vec<[usize; 2]>,
    #[serde(default)]
    pub ring_groups: Vec<RingGroup>,
}

impl DirectConnectSpec {
    pub fn from_file<P: AsRef<path::Path>>(p: P) -> Self {
        use std::io::Read;
        let mut file = std::fs::File::open(p.as_ref()).expect("fail to open file");
        let mut content = String::new();
        file.read_to_string(&mut content).unwrap();
        serde_json::from_str(&content).expect("parse failed")
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.nhosts == 0 {
            return Err("nhosts must be > 0".into());
        }
        if self.degree == 0 {
            return Err("degree must be > 0".into());
        }
        if !(self.bandwidth_gbps > 0.0) {
            return Err(format!("bandwidth_gbps must be > 0, got {}", self.bandwidth_gbps));
        }

        let mut used = vec![0usize; self.nhosts];
        for &[u, v] in &self.links {
            if u >= self.nhosts || v >= self.nhosts {
                return Err(format!(
                    "link [{}, {}] refers to a host outside 0..{}",
                    u, v, self.nhosts
                ));
            }
            if u == v {
                return Err(format!("self-loop on host {} is not a cable", u));
            }
            used[u] += 1;
            used[v] += 1;
        }

        if let Some((host, &n)) = used.iter().enumerate().find(|(_, &n)| n > self.degree) {
            return Err(format!(
                "host {} uses {} interfaces but degree is {}",
                host, n, self.degree
            ));
        }

        if let Some(isolated) = used.iter().position(|&n| n == 0) {
            return Err(format!("host {} has no cables", isolated));
        }

        Ok(())
    }
}

pub fn build_direct_connect_cluster(spec: &DirectConnectSpec) -> Cluster {
    spec.validate()
        .unwrap_or_else(|e| panic!("invalid direct-connect topology: {}", e));

    let bw: Bandwidth = spec.bandwidth_gbps.gbps();
    let mut cluster = Cluster::new();

    for i in 0..spec.nhosts {
        cluster.add_node(Node::new(&format!("host_{}", i), HOST_DEPTH, NodeType::Host));
    }

    for &[u, v] in &spec.links {
        cluster.add_link_by_name(&format!("host_{}", u), &format!("host_{}", v), bw);
    }

    let table = build_route_table(&cluster, spec.nhosts);
    cluster.set_route_table(table);
    cluster
}

pub const HOST_DEPTH: usize = 3;

fn build_route_table(cluster: &Cluster, nhosts: usize) -> RouteTable {
    let graph = cluster.raw_graph();
    let mut table = RouteTable::new(nhosts);

    for src in 0..nhosts {
        let mut parent: Vec<Option<(usize, usize)>> = vec![None; nhosts];
        let mut seen = vec![false; nhosts];
        seen[src] = true;
        let mut queue = VecDeque::new();
        queue.push_back(src);

        while let Some(u) = queue.pop_front() {
            let mut edges: Vec<(usize, usize)> = graph
                .edges_directed(petgraph::graph::NodeIndex::new(u), Direction::Outgoing)
                .map(|e| (e.target().index(), e.id().index()))
                .collect();
            edges.sort_unstable();
            for (v, link) in edges {
                if seen[v] {
                    continue;
                }
                seen[v] = true;
                parent[v] = Some((u, link));
                queue.push_back(v);
            }
        }

        for dst in 0..nhosts {
            if src == dst {
                table.set(src, dst, Vec::new());
                continue;
            }
            assert!(
                seen[dst],
                "host_{} cannot reach host_{}: the fabric is disconnected",
                src,
                dst
            );
            let mut path = Vec::new();
            let mut v = dst;
            while v != src {
                let (prev, link) = parent[v].expect("parent missing on a reachable host");
                path.push(link);
                v = prev;
            }
            path.reverse();
            table.set(src, dst, path);
        }
    }
    table
}
