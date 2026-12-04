"""测试 5 节点直流微网物理底座（潮流解析校验、功率守恒、分级切负荷与 SOH 老化）。"""

from __future__ import annotations

import math

import pytest

from sim.paths import DEFAULT_CONFIG_PATH
from sim.plant import FiveBusDCMicrogridPlant
from sim.schemas import ActualStep, ControlAction, MicrogridConfig


def _default_cfg() -> MicrogridConfig:
    return MicrogridConfig.from_json(DEFAULT_CONFIG_PATH)


def test_five_bus_dc_power_flow_matches_analytical_solution():
    """验证 400V 直流支路 240kW 单端负荷的压降、电流与 I^2R 网损严格吻合解析解。"""
    cfg = _default_cfg()
    plant = FiveBusDCMicrogridPlant(cfg)
    flow = plant.power_flow.solve({
        "Source_Bus": 0.0,
        "Load_Base_Bus": 0.0,
        "Load_FastEV_Bus": -240.0,
        "Load_FlexEV_Bus": 0.0,
    })
    # 解析解: I = 240kW / 0.4kV = 600 A; ΔV = 600 * 0.005 = 3 V -> Δu = 3/400 = 0.0075 pu
    # 网损: I^2 * R / 1000 = 360000 * 0.005 / 1000 = 1.8 kW
    assert math.isclose(flow["voltage_pu"]["Storage_Bus"], 1.0, abs_tol=1e-12)
    assert math.isclose(flow["voltage_pu"]["Load_FastEV_Bus"], 1.0 - 0.0075, abs_tol=1e-9)
    assert math.isclose(flow["losses_kw"], 1.8, abs_tol=1e-9)
    assert flow["voltage_feasible"] is True


def test_priority_load_shedding_order_p3_then_p2_then_p1():
    """在 SOC 触及备用底线且严重缺电时，必须严格先切 P3、再切 P2、保护 P1。"""
    cfg = _default_cfg()
    cfg.storage.soc_init = cfg.storage.soc_reserve  # SOC=20%，无可用放电裕度
    plant = FiveBusDCMicrogridPlant(cfg)
    plant.reset()

    actual = ActualStep(
        step_idx=0,
        timestamp="2021-05-15 12:00:00",
        hour_of_day=12,
        date_str="2021-05-15",
        source_avail_kw=100.0,
        load_base_kw=60.0,
        load_fast_kw=120.0,
        load_flex_kw=100.0,
    )
    action = ControlAction(p_bess_cmd_kw=200.0, flex_ev_target_kw=None)
    rec = plant.step(actual, action, (100.0, 60.0, 120.0, 100.0))

    # 功率严格平衡
    assert abs(rec.power_residual_kw) < 1e-5
    # 储能无法突破备用底线放电
    assert abs(rec.p_bess_act_kw) < 1e-6
    assert rec.soc_end >= cfg.storage.soc_reserve - 1e-9
    # P1 基础刚性负荷 100% 保障；P3 柔性充电先被全切；P2 部分保障
    assert math.isclose(rec.load_base_served_kw, 60.0, abs_tol=1e-6)
    assert rec.load_base_shed_kw < 1e-6
    assert rec.load_flex_served_kw < 1e-6
    assert rec.load_flex_shed_kw > 99.0
    assert 0.0 < rec.load_fast_served_kw < 40.0
    assert rec.load_fast_shed_kw > 80.0


def test_surplus_curtailment_at_soc_max():
    """储能满电 (90%) 且绿电远超负荷时，多余绿电准确转为弃电且不越限。"""
    cfg = _default_cfg()
    cfg.storage.soc_init = cfg.storage.soc_max
    plant = FiveBusDCMicrogridPlant(cfg)
    plant.reset()

    actual = ActualStep(
        step_idx=0,
        timestamp="2021-05-15 12:00:00",
        hour_of_day=12,
        date_str="2021-05-15",
        source_avail_kw=480.0,
        load_base_kw=50.0,
        load_fast_kw=40.0,
        load_flex_kw=30.0,
    )
    action = ControlAction(p_bess_cmd_kw=-300.0, flex_ev_target_kw=None)
    rec = plant.step(actual, action, (480.0, 50.0, 40.0, 30.0))

    assert abs(rec.power_residual_kw) < 1e-5
    assert rec.soc_end <= cfg.storage.soc_max + 1e-9
    assert rec.source_curtailed_kw > 350.0
    assert math.isclose(rec.source_used_kw + rec.source_curtailed_kw, 480.0, abs_tol=1e-6)
    assert rec.load_base_shed_kw == 0.0
    assert rec.load_fast_shed_kw == 0.0
    assert rec.load_flex_shed_kw == 0.0


def test_soh_aging_increases_with_high_soc_and_throughput():
    """验证高 SOC + 大吞吐下的电池日老化衰减与折旧严格高于轻工况。"""
    cfg = _default_cfg()
    p_light = FiveBusDCMicrogridPlant(cfg)
    p_heavy = FiveBusDCMicrogridPlant(cfg)

    ag_light = p_light.apply_daily_aging([0.45] * 25, [20.0] * 24)
    ag_heavy = p_heavy.apply_daily_aging([0.88, 0.30] * 12 + [0.88], [400.0] * 24)

    assert ag_heavy["delta_soh_total"] > ag_light["delta_soh_total"]
    assert ag_heavy["cost_total"] > ag_light["cost_total"]
    assert p_heavy.soh < p_light.soh < 1.0
