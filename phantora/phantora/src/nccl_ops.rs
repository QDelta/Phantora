use std::collections::{HashMap, HashSet};

use cuda_call::{HostId, NcclDatatype};
use netsim::direct_connect::DirectConnectSpec;
use netsim::Flow;

pub type Trace = Vec<Flow>;

pub trait NcclOps {
    fn bcast(
        &mut self,
        root: i32,
        // [(host_id, device_id)]
        ranks: &[(HostId, i32)],
        count: usize,
        dtype: NcclDatatype,
    ) -> Trace;
    // fn reduce(
    //     &mut self,
    //     root: i32,
    //     ranks: &[(u32, i32)],
    //     count: usize,
    //     dtype: NcclDatatype,
    // ) -> Trace;
    fn allreduce(&mut self, ranks: &[(HostId, i32)], count: usize, dtype: NcclDatatype) -> Trace;
    fn allgather(&mut self, ranks: &[(HostId, i32)], count: usize, dtype: NcclDatatype) -> Trace;
    fn reduce_scatter(
        &mut self,
        ranks: &[(HostId, i32)],
        count: usize,
        dtype: NcclDatatype,
    ) -> Trace;
}

pub struct SimpleRing {
    #[allow(unused)]
    num_rings: u32,
}

impl Default for SimpleRing {
    fn default() -> Self {
        SimpleRing { num_rings: 1 }
    }
}

impl SimpleRing {
    #[allow(unused)]
    fn new(num_rings: u32) -> Self {
        SimpleRing { num_rings }
    }
}

impl NcclOps for SimpleRing {
    fn bcast(
        &mut self,
        root: i32,
        ranks: &[(HostId, i32)],
        count: usize,
        dtype: NcclDatatype,
    ) -> Trace {
        let mut trace = Trace::new();
        let n = ranks.len();
        let size = count * dtype.size();
        for i in 1..n {
            let src = &ranks[root as usize].0.hostname;
            let dst = &ranks[(root as usize + i) % n].0.hostname;
            trace.push(Flow::new(size, src, dst, None));
        }
        trace
    }

    fn allreduce(&mut self, ranks: &[(HostId, i32)], count: usize, dtype: NcclDatatype) -> Trace {
        let mut trace = Trace::new();
        let n = ranks.len();
        let size = count * dtype.size() * 2 * (n - 1) / n;
        for i in 0..n {
            let src = &ranks[i].0.hostname;
            let dst = &ranks[(i + 1) % n].0.hostname;
            trace.push(Flow::new(size, src, dst, None));
        }
        trace
    }

    fn allgather(&mut self, ranks: &[(HostId, i32)], count: usize, dtype: NcclDatatype) -> Trace {
        let mut trace = Trace::new();
        let n = ranks.len();
        let send_size = count * dtype.size() * n;
        let size = send_size / n * (n - 1);
        for i in 0..n {
            let src = &ranks[i].0.hostname;
            let dst = &ranks[(i + 1) % n].0.hostname;
            trace.push(Flow::new(size, src, dst, None));
        }
        trace
    }

    fn reduce_scatter(
        &mut self,
        ranks: &[(HostId, i32)],
        count: usize,
        dtype: NcclDatatype,
    ) -> Trace {
        let mut trace = Trace::new();
        let n = ranks.len();
        let send_size = count * dtype.size() * n;
        let size = send_size / n * (n - 1);
        for i in 0..n {
            let src = &ranks[i].0.hostname;
            let dst = &ranks[(i + 1) % n].0.hostname;
            trace.push(Flow::new(size, src, dst, None));
        }
        trace
    }
}

pub struct MultiRing {
    spec: DirectConnectSpec,
    host_index: HashMap<String, usize>,
    warned: HashSet<usize>,
}

impl MultiRing {
    pub fn new(spec: &DirectConnectSpec, host_mapping: &[String]) -> Self {
        assert_eq!(
            host_mapping.len(),
            spec.nhosts,
            "netconfig lists {} hosts but the fabric has {}",
            host_mapping.len(),
            spec.nhosts
        );
        MultiRing {
            spec: spec.clone(),
            host_index: host_mapping
                .iter()
                .enumerate()
                .map(|(i, h)| (h.clone(), i))
                .collect(),
            warned: HashSet::new(),
        }
    }

    fn locate(&mut self, ranks: &[(HostId, i32)]) -> Option<(Vec<usize>, Vec<String>)> {
        let m = ranks.len();
        let mut indices = Vec::with_capacity(m);
        let mut names = Vec::with_capacity(m);
        for (host, _) in ranks {
            match self.host_index.get(&host.hostname) {
                Some(&idx) => {
                    indices.push(idx);
                    names.push(host.hostname.clone());
                }
                None => {
                    if self.warned.insert(m) {
                        log::warn!(
                            "host {} is absent from the netconfig host_mapping, so its \
                             {}-rank collective cannot be placed on the fabric's rings",
                            host.hostname,
                            m
                        );
                    }
                    return None;
                }
            }
        }
        Some((indices, names))
    }

    fn ring_collective(&mut self, ranks: &[(HostId, i32)], bytes_per_host: usize) -> Trace {
        let m = ranks.len();
        let Some((indices, names)) = self.locate(ranks) else {
            return (0..m)
                .map(|i| {
                    Flow::new(
                        bytes_per_host,
                        &ranks[i].0.hostname,
                        &ranks[(i + 1) % m].0.hostname,
                        None,
                    )
                })
                .collect();
        };

        let (flows, err) =
            netsim::direct_connect::ring_flows(&self.spec, &indices, &names, bytes_per_host);
        if let Some(e) = err {
            if self.warned.insert(m) {
                log::warn!(
                    "{}; falling back to the application's rank order, which will pay a \
                     bandwidth tax",
                    e
                );
            }
        }
        flows
    }
}

impl NcclOps for MultiRing {
    fn bcast(
        &mut self,
        root: i32,
        ranks: &[(HostId, i32)],
        count: usize,
        dtype: NcclDatatype,
    ) -> Trace {
        let mut trace = Trace::new();
        let n = ranks.len();
        let size = count * dtype.size();
        for i in 1..n {
            let src = &ranks[root as usize].0.hostname;
            let dst = &ranks[(root as usize + i) % n].0.hostname;
            trace.push(Flow::new(size, src, dst, None));
        }
        trace
    }

    fn allreduce(&mut self, ranks: &[(HostId, i32)], count: usize, dtype: NcclDatatype) -> Trace {
        let n = ranks.len();
        let bytes_per_host = count * dtype.size() * 2 * (n - 1) / n;
        self.ring_collective(ranks, bytes_per_host)
    }

    fn allgather(&mut self, ranks: &[(HostId, i32)], count: usize, dtype: NcclDatatype) -> Trace {
        let n = ranks.len();
        let bytes_per_host = count * dtype.size() * (n - 1);
        self.ring_collective(ranks, bytes_per_host)
    }

    fn reduce_scatter(
        &mut self,
        ranks: &[(HostId, i32)],
        count: usize,
        dtype: NcclDatatype,
    ) -> Trace {
        let n = ranks.len();
        let bytes_per_host = count * dtype.size() * (n - 1);
        self.ring_collective(ranks, bytes_per_host)
    }
}
