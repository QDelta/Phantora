
from __future__ import annotations

import pytest

from topofinder.baselines import build_baselines, fat_tree_arity
from topofinder.cost import (
    COMPONENT_PRICES,
    component_price,
    cost_matched_bandwidth,
    direct_connect_cost,
    fat_tree_cost,
    fat_tree_ports,
)

def test_fat_tree_ports():
    assert fat_tree_ports(128)["switch_ports"] == 640

def test_fat_tree_arity():
    assert [fat_tree_arity(n) for n in (128, 432, 1024, 2000)] == [8, 12, 16, 20]

def test_fat_tree_arity_reject():
    with pytest.raises(ValueError, match="nearest sizes"):
        fat_tree_arity(500)

def test_transceiver_count():
    counts = fat_tree_ports(128)
    assert counts["transceivers"] == counts["nics"] + counts["switch_ports"]

def test_patch_panel_ports():
    cost = direct_connect_cost(128, 4, 100)
    per_port = COMPONENT_PRICES[100]["patch_panel_port"]
    assert cost.items["patch_panel_port"] == 2 * 128 * 4 * per_port
    assert cost.items["nic"] == 128 * 4 * COMPONENT_PRICES[100]["nic"]

def test_optical_prices():
    for component in ("patch_panel_port", "ocs_port", "one_by_two"):
        prices = {COMPONENT_PRICES[b][component] for b in COMPONENT_PRICES}
        assert len(prices) == 1, f"{component} varies with bandwidth: {prices}"

def test_tabulated_prices():
    for bw, row in COMPONENT_PRICES.items():
        for component, price in row.items():
            assert component_price(component, bw) == pytest.approx(price)

def test_prices_monotonic():
    for component in ("transceiver", "nic", "switch_port"):
        prices = [component_price(component, b) for b in (10, 25, 40, 100, 200, 400, 1600)]
        assert prices == sorted(prices), f"{component}: {prices}"

def test_lane_aggregation():
    assert component_price("switch_port", 400) == pytest.approx(
        2 * COMPONENT_PRICES[200]["switch_port"]
    )
    assert component_price("switch_port", 300) == pytest.approx(
        1.5 * COMPONENT_PRICES[200]["switch_port"]
    )

def test_price_floor():
    assert component_price("nic", 1) == COMPONENT_PRICES[10]["nic"]

def test_cost_match():
    for degree, bandwidth in ((4, 100.0), (8, 100.0), (8, 200.0), (4, 25.0)):
        for oversub in (1.0, 2.0):
            b_prime = cost_matched_bandwidth(128, degree, bandwidth, oversub_ratio=oversub)
            budget = direct_connect_cost(128, degree, bandwidth).total
            matched = fat_tree_cost(128, degree * b_prime, oversub).total
            assert matched == pytest.approx(budget, rel=1e-4)

def test_matched_tree_slower():
    b_prime = cost_matched_bandwidth(128, 4, 100.0)
    assert b_prime < 100.0
    assert 4 * b_prime < 4 * 100.0

def test_oversub_bandwidth():
    full = cost_matched_bandwidth(128, 4, 100.0, oversub_ratio=1.0)
    over = cost_matched_bandwidth(128, 4, 100.0, oversub_ratio=2.0)
    assert over > full

def test_cost_match_scale_free():
    b_primes = {cost_matched_bandwidth(n, 4, 100.0) for n in (128, 432, 1024, 2000)}
    assert max(b_primes) - min(b_primes) < 1e-6

def test_ideal_switch_cost():
    ratios = [
        fat_tree_cost(n, d * b).total / direct_connect_cost(n, d, b).total
        for n in (128, 432, 1024, 2000)
        for d, b in ((4, 100.0), (8, 200.0))
    ]
    mean = sum(ratios) / len(ratios)
    assert 1.5 < mean < 3.5, mean
    assert all(r > 1.0 for r in ratios), "the ideal switch must cost more"

def test_baseline_names():
    hosts = [f"host-{i + 1}" for i in range(128)]
    baselines = build_baselines(128, 4, 100.0, hosts)
    by_name = {b.name: b for b in baselines}

    assert set(by_name) == {"ideal_switch", "fat_tree", "fat_tree_2to1"}

    assert by_name["ideal_switch"].host_bw_gbps == 400.0
    assert by_name["fat_tree"].host_bw_gbps < 400.0
    assert by_name["fat_tree_2to1"].host_bw_gbps < 400.0

    budget = direct_connect_cost(128, 4, 100.0).total
    assert by_name["fat_tree"].cost_usd == pytest.approx(budget, rel=1e-4)
    assert by_name["fat_tree_2to1"].cost_usd == pytest.approx(budget, rel=1e-4)
    assert by_name["ideal_switch"].cost_usd > budget

def test_baseline_netconfig():
    hosts = [f"host-{i + 1}" for i in range(128)]
    by_name = {b.name: b for b in build_baselines(128, 4, 100.0, hosts)}

    assert 'type = "Arbitrary"' in by_name["ideal_switch"].netconfig
    assert "nracks = 1" in by_name["ideal_switch"].netconfig
    assert "rack_size = 128" in by_name["ideal_switch"].netconfig

    assert 'type = "FatTree"' in by_name["fat_tree"].netconfig
    assert "nports = 8" in by_name["fat_tree"].netconfig
    assert "oversub_ratio = 1" in by_name["fat_tree"].netconfig
    assert "oversub_ratio = 2" in by_name["fat_tree_2to1"].netconfig

def test_fat_tree_size():
    from topofinder.emit import netconfig_fat_tree

    with pytest.raises(ValueError, match=r"serves 128 hosts"):
        netconfig_fat_tree([f"h{i}" for i in range(64)], 8, 100.0, 2880.0)
