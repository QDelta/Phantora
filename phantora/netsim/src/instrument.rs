use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::cluster::{Cluster, LinkIx, NodeType, Topology};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FabricReport {
    pub num_flows: usize,
    pub logical_bytes: f64,
    pub host_tx_bytes: f64,
    pub link_bytes: BTreeMap<String, f64>,
    pub pair_bytes: BTreeMap<String, f64>,
    pub hop_hist: BTreeMap<usize, usize>,
}

impl FabricReport {
    pub fn bandwidth_tax(&self) -> f64 {
        if self.logical_bytes <= 0.0 {
            return 1.0;
        }
        self.host_tx_bytes / self.logical_bytes
    }

    pub fn mean_hops(&self) -> f64 {
        let mut total = 0usize;
        let mut count = 0usize;
        for (&hops, &n) in &self.hop_hist {
            if hops == 0 {
                continue;
            }
            total += hops * n;
            count += n;
        }
        if count == 0 {
            0.0
        } else {
            total as f64 / count as f64
        }
    }

    pub fn load_imbalance(&self) -> Option<f64> {
        let loads: Vec<f64> = self.link_bytes.values().copied().filter(|&b| b > 0.0).collect();
        let hi = loads.iter().copied().fold(0.0f64, f64::max);
        let lo = loads.iter().copied().fold(f64::MAX, f64::min);
        if loads.is_empty() || hi <= 0.0 {
            return None;
        }
        Some((hi - lo) / hi)
    }

    pub fn demand_matrix(&self, nhosts: usize) -> Vec<f64> {
        let mut m = vec![0.0; nhosts * nhosts];
        for (pair, &bytes) in &self.pair_bytes {
            let Some((src, dst)) = pair.split_once("->") else {
                continue;
            };
            let parse = |s: &str| s.strip_prefix("host_").and_then(|n| n.parse::<usize>().ok());
            if let (Some(i), Some(j)) = (parse(src), parse(dst)) {
                if i < nhosts && j < nhosts {
                    m[i * nhosts + j] += bytes;
                }
            }
        }
        m
    }

    pub fn summary(&self) -> String {
        let mut lines = vec![
            format!("flows:          {}", self.num_flows),
            format!("logical bytes:  {:.4e}", self.logical_bytes),
            format!("host tx bytes:  {:.4e}", self.host_tx_bytes),
            format!("bandwidth tax:  {:.4}", self.bandwidth_tax()),
            format!("mean hops:      {:.4}", self.mean_hops()),
        ];
        if let Some(imb) = self.load_imbalance() {
            lines.push(format!("load imbalance: {:.1}%", imb * 100.0));
        }
        let carrying = self.link_bytes.values().filter(|&&b| b > 0.0).count();
        lines.push(format!(
            "links used:     {} of {}",
            carrying,
            self.link_bytes.len()
        ));
        for (hops, n) in &self.hop_hist {
            lines.push(format!("  {:>3} links: {} flows", hops, n));
        }
        lines.join("\n")
    }
}

pub struct ReportBuilder<'a> {
    cluster: &'a Cluster,
    report: FabricReport,
}

impl<'a> ReportBuilder<'a> {
    pub fn new(cluster: &'a Cluster) -> Self {
        let mut link_bytes = BTreeMap::new();
        for link in cluster.all_links() {
            link_bytes.insert(Self::link_name(cluster, link), 0.0);
        }
        ReportBuilder {
            cluster,
            report: FabricReport {
                link_bytes,
                ..Default::default()
            },
        }
    }

    fn link_name(cluster: &Cluster, link: LinkIx) -> String {
        let src = &cluster[cluster.get_source(link)].name;
        let dst = &cluster[cluster.get_target(link)].name;
        format!("{}->{}", src, dst)
    }

    pub fn record(&mut self, src: &str, dst: &str, bytes: f64, path: &[LinkIx]) {
        self.report.num_flows += 1;
        self.report.logical_bytes += bytes;
        *self
            .report
            .pair_bytes
            .entry(format!("{}->{}", src, dst))
            .or_insert(0.0) += bytes;
        *self.report.hop_hist.entry(path.len()).or_insert(0) += 1;

        for &link in path {
            *self
                .report
                .link_bytes
                .entry(Self::link_name(self.cluster, link))
                .or_insert(0.0) += bytes;
            if self.cluster[self.cluster.get_source(link)].node_type == NodeType::Host {
                self.report.host_tx_bytes += bytes;
            }
        }
    }

    pub fn finish(self) -> FabricReport {
        self.report
    }
}
