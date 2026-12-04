"""闭环仿真综合评价指标引擎。

统一输出四大类指标：
1. 供能可靠性与绿电消纳（P1/P2/P3 分级满足率、弃电率）；
2. 直流潮流与电气安全（5 节点电压极值、4 支路最大电流、网损、平衡残差）；
3. 储能运行与电池资产健康（SOC 区间、吞吐量、日历+循环老化 SOH 衰减与折旧）；
4. 综合经济效益（含初末 SOC 能量差校正的公平对比口径）。
"""

from __future__ import annotations

from typing import Any, Dict, List

from sim.schemas import MicrogridConfig, StepRecord


def summarize_simulation(
    config: MicrogridConfig,
    steps: List[StepRecord],
    daily_aging_records: List[Dict[str, float]],
) -> Dict[str, Any]:
    """根据逐时物理记录与逐日电池老化明细汇总全部 KPI。"""
    dt = float(config.simulation.dt_hours)
    ec = config.economics

    src_avail = sum(s.source_avail_kw * dt for s in steps)
    src_used = sum(s.source_used_kw * dt for s in steps)
    src_curt = sum(s.source_curtailed_kw * dt for s in steps)

    base_req = sum(s.load_base_req_kw * dt for s in steps)
    base_srv = sum(s.load_base_served_kw * dt for s in steps)
    base_shed = sum(s.load_base_shed_kw * dt for s in steps)

    fast_req = sum(s.load_fast_req_kw * dt for s in steps)
    fast_srv = sum(s.load_fast_served_kw * dt for s in steps)
    fast_shed = sum(s.load_fast_shed_kw * dt for s in steps)

    flex_arr = sum(s.load_flex_arrival_kw * dt for s in steps)
    flex_srv = sum(s.load_flex_served_kw * dt for s in steps)
    flex_shed = sum(s.load_flex_shed_kw * dt for s in steps)
    flex_backlog_end = steps[-1].flex_backlog_end_kwh if steps else 0.0
    flex_backlog_integral = sum(s.flex_backlog_end_kwh * dt for s in steps)

    total_req = base_req + fast_req + flex_arr
    total_srv = base_srv + fast_srv + flex_srv
    effective_flex_unserved = flex_shed + flex_backlog_end
    total_unserved = base_shed + fast_shed + effective_flex_unserved

    bess_dis = sum(max(0.0, s.p_bess_act_kw) * dt for s in steps)
    bess_ch = sum(max(0.0, -s.p_bess_act_kw) * dt for s in steps)
    bess_thru = bess_dis + bess_ch

    losses_kwh = sum(s.losses_kw * dt for s in steps)
    max_resid = max((abs(s.power_residual_kw) for s in steps), default=0.0)
    vmin_pu = min((s.vmin_pu for s in steps), default=1.0)
    vmax_pu = max((s.vmax_pu for s in steps), default=1.0)
    v_viol_hours = sum(1 for s in steps if not s.voltage_feasible)
    max_curr_a = max((s.max_branch_current_a for s in steps), default=0.0)

    branch_names = list(steps[0].branch_currents_a.keys()) if steps else []
    branch_max_a = {
        b: round(max((s.branch_currents_a[b] for s in steps), default=0.0), 2)
        for b in branch_names
    }

    socs = ([steps[0].soc_start] + [s.soc_end for s in steps]) if steps else [0.5]
    soc_start = socs[0]
    soc_end = socs[-1]
    soc_min = min(socs)
    soc_max = max(socs)
    soc_avg = sum(socs) / len(socs)

    soh_start = float(config.storage.soh_init)
    soh_end = daily_aging_records[-1]["soh_end"] if daily_aging_records else soh_start
    delta_soh_cal = sum(r["delta_soh_cal"] for r in daily_aging_records)
    delta_soh_cyc = sum(r["delta_soh_cyc"] for r in daily_aging_records)
    delta_soh_total = sum(r["delta_soh_total"] for r in daily_aging_records)
    cost_cal = sum(r["cost_cal"] for r in daily_aging_records)
    cost_cyc = sum(r["cost_cyc"] for r in daily_aging_records)
    cost_aging = sum(r["cost_total"] for r in daily_aging_records)

    # 综合经济评价（固定充电服务单价，不含动态定价）
    ev_served_kwh = fast_srv + flex_srv
    ev_revenue = ec.fixed_ev_price_yuan_per_kwh * ev_served_kwh
    cost_curt = ec.penalty_curt_yuan_per_kwh * src_curt
    cost_shed_base = ec.penalty_shed_base_yuan_per_kwh * base_shed
    cost_shed_fast = ec.penalty_shed_fast_yuan_per_kwh * fast_shed
    cost_shed_flex = ec.penalty_shed_flex_yuan_per_kwh * effective_flex_unserved
    cost_defer = ec.penalty_defer_flex_yuan_per_kwh * flex_backlog_integral
    total_cost = (
        cost_aging
        + cost_curt
        + cost_shed_base
        + cost_shed_fast
        + cost_shed_flex
        + cost_defer
    )
    net_benefit = ev_revenue - total_cost

    # 初末 SOC 能量差校正（按等价补电价值 0.8 元/kWh 核算，保证不同终态 SOC 策略公平对比）
    usable_cap = float(config.storage.capacity_kwh) * soh_end
    soc_delta_kwh = (soc_end - soc_start) * usable_cap
    soc_delta_value_yuan = soc_delta_kwh * ec.penalty_deficit_mpc_yuan_per_kwh
    adjusted_net_benefit = net_benefit + soc_delta_value_yuan

    solve_ms = [s.solve_time_ms for s in steps]
    avg_solve_ms = sum(solve_ms) / max(len(solve_ms), 1)
    max_solve_ms = max(solve_ms, default=0.0)

    def _pct(num: float, den: float) -> float:
        return round(100.0 * num / den, 2) if den > 1e-9 else 100.0

    return {
        # 绿电消纳
        "source_avail_kwh": round(src_avail, 2),
        "source_used_kwh": round(src_used, 2),
        "source_curtailed_kwh": round(src_curt, 2),
        "green_utilization_pct": _pct(src_used, src_avail),
        # 三路负载分级保障
        "load_base_req_kwh": round(base_req, 2),
        "load_base_served_kwh": round(base_srv, 2),
        "load_base_shed_kwh": round(base_shed, 2),
        "base_service_rate_pct": _pct(base_srv, base_req),
        "load_fast_req_kwh": round(fast_req, 2),
        "load_fast_served_kwh": round(fast_srv, 2),
        "load_fast_shed_kwh": round(fast_shed, 2),
        "fast_service_rate_pct": _pct(fast_srv, fast_req),
        "load_flex_arrival_kwh": round(flex_arr, 2),
        "load_flex_served_kwh": round(flex_srv, 2),
        "load_flex_shed_kwh": round(flex_shed, 2),
        "flex_backlog_end_kwh": round(flex_backlog_end, 2),
        "flex_service_rate_pct": _pct(flex_srv, flex_arr),
        "total_load_req_kwh": round(total_req, 2),
        "total_load_served_kwh": round(total_srv, 2),
        "total_unserved_kwh": round(total_unserved, 2),
        "overall_service_rate_pct": _pct(total_srv, total_req),
        # 直流电气安全
        "total_losses_kwh": round(losses_kwh, 2),
        "loss_rate_pct": round(100.0 * losses_kwh / max(total_srv + losses_kwh, 1e-9), 3),
        "max_power_residual_kw": round(max_resid, 8),
        "voltage_min_pu": round(vmin_pu, 5),
        "voltage_max_pu": round(vmax_pu, 5),
        "voltage_violation_hours": int(v_viol_hours),
        "max_branch_current_a": round(max_curr_a, 2),
        "branch_max_currents_a": branch_max_a,
        # 储能与电池健康
        "bess_charge_kwh": round(bess_ch, 2),
        "bess_discharge_kwh": round(bess_dis, 2),
        "bess_throughput_kwh": round(bess_thru, 2),
        "soc_start_pct": round(soc_start * 100.0, 2),
        "soc_end_pct": round(soc_end * 100.0, 2),
        "soc_min_pct": round(soc_min * 100.0, 2),
        "soc_max_pct": round(soc_max * 100.0, 2),
        "soc_avg_pct": round(soc_avg * 100.0, 2),
        "soh_start_pct": round(soh_start * 100.0, 4),
        "soh_end_pct": round(soh_end * 100.0, 4),
        "delta_soh_pct": round(delta_soh_total * 100.0, 5),
        "delta_soh_cal_pct": round(delta_soh_cal * 100.0, 5),
        "delta_soh_cyc_pct": round(delta_soh_cyc * 100.0, 5),
        # 经济评价（固定单价）
        "ev_revenue_yuan": round(ev_revenue, 2),
        "cost_battery_cal_yuan": round(cost_cal, 2),
        "cost_battery_cyc_yuan": round(cost_cyc, 2),
        "cost_battery_aging_yuan": round(cost_aging, 2),
        "cost_curtail_yuan": round(cost_curt, 2),
        "cost_shed_base_yuan": round(cost_shed_base, 2),
        "cost_shed_fast_yuan": round(cost_shed_fast, 2),
        "cost_shed_flex_yuan": round(cost_shed_flex, 2),
        "cost_defer_yuan": round(cost_defer, 2),
        "total_penalty_and_aging_yuan": round(total_cost, 2),
        "net_benefit_yuan": round(net_benefit, 2),
        "soc_terminal_delta_kwh": round(soc_delta_kwh, 2),
        "adjusted_net_benefit_yuan": round(adjusted_net_benefit, 2),
        # 求解效率
        "avg_solve_time_ms": round(avg_solve_ms, 3),
        "max_solve_time_ms": round(max_solve_ms, 3),
    }
