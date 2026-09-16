use std::collections::HashSet;

use netsim::direct_connect::{ring_orders, DirectConnectSpec, PlacementError, RingGroup};

fn circulant_spec(nhosts: usize, strides: &[usize], groups: Vec<RingGroup>) -> DirectConnectSpec {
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
        bandwidth_gbps: 100.0,
        links,
        ring_groups: groups,
    }
}

fn cable_set(spec: &DirectConnectSpec) -> HashSet<(usize, usize)> {
    spec.links
        .iter()
        .map(|&[u, v]| (u.min(v), u.max(v)))
        .collect()
}

fn assert_rings_are_cabled(
    spec: &DirectConnectSpec,
    fabric_indices: &[usize],
    orders: &[Vec<usize>],
) {
    let cables = cable_set(spec);
    let m = fabric_indices.len();
    for order in orders {
        assert_eq!(order.len(), m, "a ring must visit every rank exactly once");
        assert_eq!(
            order.iter().copied().collect::<HashSet<_>>().len(),
            m,
            "a ring must not repeat a rank: {:?}",
            order
        );
        for k in 0..m {
            let a = fabric_indices[order[k]];
            let b = fabric_indices[order[(k + 1) % m]];
            let key = (a.min(b), a.max(b));
            assert!(
                cables.contains(&key),
                "ring hop {} -> {} has no cable; ring {:?} over {:?}",
                a,
                b,
                order,
                fabric_indices
            );
        }
    }
}

#[test]
fn ring_hops_cabled() {
    let strides = [1, 3, 11, 37];
    let spec = circulant_spec(
        128,
        &strides,
        vec![RingGroup {
            group_size: 128,
            strides: strides.to_vec(),
        }],
    );
    let fabric_indices: Vec<usize> = (0..128).collect();

    let orders = ring_orders(&spec, &fabric_indices).expect("rings should place");
    assert_eq!(orders.len(), strides.len(), "one ring per cabled stride");
    assert_rings_are_cabled(&spec, &fabric_indices, &orders);
}

#[test]
fn placement_order_independent() {
    let strides = [1, 5];
    let spec = circulant_spec(
        16,
        &strides,
        vec![RingGroup {
            group_size: 16,
            strides: strides.to_vec(),
        }],
    );

    let reversed: Vec<usize> = (0..16).rev().collect();
    let orders = ring_orders(&spec, &reversed).expect("rings should place");
    assert_rings_are_cabled(&spec, &reversed, &orders);

    let scrambled = vec![7, 0, 13, 2, 9, 4, 15, 6, 1, 8, 11, 10, 5, 12, 3, 14];
    let orders = ring_orders(&spec, &scrambled).expect("rings should place");
    assert_rings_are_cabled(&spec, &scrambled, &orders);
}

#[test]
fn split_stride_rejected() {
    let spec = circulant_spec(
        16,
        &[1, 4],
        vec![RingGroup {
            group_size: 16,
            strides: vec![1, 4],
        }],
    );
    let fabric_indices: Vec<usize> = (0..16).collect();

    let orders = ring_orders(&spec, &fabric_indices).expect("stride 1 still works");
    assert_eq!(orders.len(), 1, "only the co-prime stride yields a ring");
    assert_rings_are_cabled(&spec, &fabric_indices, &orders);
}

#[test]
fn subgroup_on_coset() {
    let spec = circulant_spec(
        32,
        &[1, 4, 12],
        vec![RingGroup {
            group_size: 8,
            strides: vec![4, 12],
        }],
    );
    let fabric_indices: Vec<usize> = (0..8).map(|k| 1 + 4 * k).collect();

    let orders = ring_orders(&spec, &fabric_indices).expect("coset rings should place");
    assert_eq!(orders.len(), 2);
    assert_rings_are_cabled(&spec, &fabric_indices, &orders);
}

#[test]
fn irregular_group_rejected() {
    let spec = circulant_spec(
        32,
        &[1, 8],
        vec![RingGroup {
            group_size: 4,
            strides: vec![8],
        }],
    );

    let err = ring_orders(&spec, &[0, 1, 2, 3]).unwrap_err();
    assert_eq!(err, PlacementError::NotACoset { group_size: 4 });
}

#[test]
fn missing_group_size() {
    let spec = circulant_spec(
        32,
        &[1],
        vec![RingGroup {
            group_size: 32,
            strides: vec![1],
        }],
    );

    let err = ring_orders(&spec, &(0..4).map(|k| k * 8).collect::<Vec<_>>()).unwrap_err();
    match err {
        PlacementError::NoRingsForGroupSize {
            group_size,
            available,
        } => {
            assert_eq!(group_size, 4);
            assert_eq!(available, vec![32]);
        }
        other => panic!("expected NoRingsForGroupSize, got {:?}", other),
    }
}

#[test]
fn no_usable_stride() {
    let spec = circulant_spec(
        12,
        &[4],
        vec![RingGroup {
            group_size: 12,
            strides: vec![4],
        }],
    );

    let err = ring_orders(&spec, &(0..12).collect::<Vec<_>>()).unwrap_err();
    match err {
        PlacementError::NoUsableStride { group_size, .. } => assert_eq!(group_size, 12),
        other => panic!("expected NoUsableStride, got {:?}", other),
    }
}

#[test]
fn strides_disjoint() {
    let strides = [1, 3, 11, 37];
    let spec = circulant_spec(
        128,
        &strides,
        vec![RingGroup {
            group_size: 128,
            strides: strides.to_vec(),
        }],
    );
    let fabric_indices: Vec<usize> = (0..128).collect();
    let orders = ring_orders(&spec, &fabric_indices).unwrap();

    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    for order in &orders {
        for k in 0..order.len() {
            let a = fabric_indices[order[k]];
            let b = fabric_indices[order[(k + 1) % order.len()]];
            let key = (a.min(b), a.max(b));
            assert!(
                seen.insert(key),
                "cable {:?} is reused by a second ring, so the rings are not disjoint",
                key
            );
        }
    }
    assert_eq!(seen.len(), 128 * strides.len());
}

#[test]
fn two_rank_collective() {
    let spec = circulant_spec(
        4,
        &[1, 2],
        vec![RingGroup {
            group_size: 2,
            strides: vec![2],
        }],
    );
    let orders = ring_orders(&spec, &[0, 2]).expect("a pair should place");
    assert_eq!(orders.len(), 1);
    assert_rings_are_cabled(&spec, &[0, 2], &orders);
}
