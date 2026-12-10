"""高速走廊空间建模：充电桩距离、源荷储位置关系与跨站能量流。

在单服务区 5 节点直流微网（1 源 1 储 3 负载）之上，增加一层“走廊尺度”模型：

1. **位置**：N 个服务区沿高速公路一维排布，各自给出里程 ``km`` 与充电桩数量；
2. **距离**：相邻服务区之间由 10 kV 直流联络线相连，线路电阻
   ``R = r_per_km * d``，距离直接决定跨站送电损耗；
3. **能量流**：每小时先由本站“源—储—荷”自平衡，盈余/缺口再沿联络线
   按最小线损原则互济，形成可追溯的站间功率流。

模型输出逐小时 24 点时序与逐段潮流，供网页工作台绘制空间能量流图。
跨站潮流采用线性化直流潮流 LP 求解（HiGHS），线损系数按典型负载率折算，
避免非线性迭代，同时保留“距离越远、损耗越大”的物理单调性。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.optimize import linprog

HOURS: int = 24


@dataclass
class ServiceArea:
    """单个高速服务区的空间位置与源荷储规模。"""

    id: str
    name: str
    km: float
    piles: int = 8
    pile_kw: float = 60.0
    source_kw: float = 600.0
    storage_kwh: float = 1200.0
    storage_kw: float = 400.0
    base_kw: float = 80.0
    soc_init: float = 0.50
    solar_share: Optional[float] = None  # None 表示沿用走廊全局风光配比
    ev_shift_h: float = 0.0             # 车流波峰沿里程的时移（小时）


@dataclass
class CorridorSettings:
    """走廊联络线与求解口径。"""

    name: str = "高速服务区源—储—荷走廊（参数化示例）"
    line_voltage_kv: float = 10.0
    resistance_ohm_per_km: float = 0.045
    line_rating_kw: float = 1200.0
    ev_simultaneity: float = 0.35
    solar_share: float = 0.65
    transfer_enabled: bool = True
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_reserve: float = 0.20
    eta_charge: float = 0.95
    eta_discharge: float = 0.95


def default_service_areas() -> List[ServiceArea]:
    """默认走廊：5 个服务区，站间里程 38~46 km（可在工作台中修改）。

    各站风光配比与车流峰值时刻刻意错开：西段以集中式绿电基地为主，
    东段为风光基地 + 重载充电站，中段为综合服务区，从而形成可观测的
    “基地送电—沿线消纳”跨站功率互济。
    """
    return [
        ServiceArea("S1", "绿电基地站", 0.0, piles=4, source_kw=1600.0,
                    storage_kwh=1000.0, storage_kw=500.0, base_kw=60.0,
                    solar_share=0.80, ev_shift_h=-1.0),
        ServiceArea("S2", "近郊充电站", 38.0, piles=16, source_kw=300.0,
                    storage_kwh=500.0, storage_kw=250.0, base_kw=90.0,
                    solar_share=0.60, ev_shift_h=0.0),
        ServiceArea("S3", "综合服务区", 82.0, piles=10, source_kw=700.0,
                    storage_kwh=900.0, storage_kw=450.0, base_kw=100.0,
                    solar_share=0.55, ev_shift_h=0.5),
        ServiceArea("S4", "货运重载站", 126.0, piles=18, source_kw=200.0,
                    storage_kwh=400.0, storage_kw=220.0, base_kw=80.0,
                    solar_share=0.40, ev_shift_h=1.0),
        ServiceArea("S5", "东部风光基地", 168.0, piles=8, source_kw=1400.0,
                    storage_kwh=1100.0, storage_kw=550.0, base_kw=90.0,
                    solar_share=0.25, ev_shift_h=1.5),
    ]


def _gauss(hour: float, mu: float, sigma: float) -> float:
    return math.exp(-((hour - mu) ** 2) / (2.0 * sigma ** 2))


def _solar_profile(hour: int) -> float:
    if hour < 6 or hour > 18:
        return 0.0
    return max(0.0, math.sin(math.pi * (hour - 6) / 12.0)) ** 1.15


def _wind_profile(hour: int) -> float:
    return max(
        0.0,
        0.42 + 0.16 * math.sin(2.0 * math.pi * (hour - 3) / 24.0)
        + 0.08 * math.sin(2.0 * math.pi * hour / 6.5),
    )


def _source_profile(hour: int, solar_share: float) -> float:
    """风光合并出力标幺曲线（0~1）。"""
    return solar_share * _solar_profile(hour) + (1.0 - solar_share) * _wind_profile(hour)


def _base_profile(hour: int) -> float:
    """基础非 EV 负荷日曲线标幺值。"""
    return 0.55 + 0.35 * _gauss(hour, 12.0, 3.6) + 0.28 * _gauss(hour, 19.5, 2.8)


def _ev_profile(hour: int) -> float:
    """充电负荷日曲线标幺值（上午、下午双峰 + 夜间小峰）。"""
    value = (
        0.12
        + 0.75 * _gauss(hour, 10.5, 2.2)
        + 0.95 * _gauss(hour, 16.0, 2.6)
        + 0.35 * _gauss(hour, 21.0, 2.0)
    )
    return min(1.15, value)


def _solve_link_flow(
    net_kw: List[float],
    lam: List[float],
    rating_kw: float,
    transfer_enabled: bool,
) -> Dict[str, Any]:
    """求解单小时走廊潮流。

    ``net_kw[i]`` 为服务区 i 经本地储能调节后的净注入（正=盈余，负=缺口）。
    变量：每个区段两个方向 u/v（kW），各站弃电 curt 与未满足 unmet。
    约束：节点功率守恒，送入功率按 (1 - lam) 折损。
    """
    n = len(net_kw)
    edges = n - 1
    nvar = 2 * edges + 2 * n
    u0, v0 = 0, edges
    c0, m0 = 2 * edges, 2 * edges + n

    if not transfer_enabled or edges == 0:
        curt = [max(0.0, x) for x in net_kw]
        unmet = [max(0.0, -x) for x in net_kw]
        return {
            "u": [0.0] * edges,
            "v": [0.0] * edges,
            "curtail": curt,
            "unmet": unmet,
            "loss_kw": 0.0,
        }

    # 联络线单位功率代价需高于弃电代价，避免 LP 用“双向对冲”把盈余烧成线损
    cost = np.zeros(nvar)
    cost[u0:u0 + edges] = 4.0
    cost[v0:v0 + edges] = 4.0
    cost[c0:c0 + n] = 3.0
    cost[m0:m0 + n] = 1000.0

    a_eq = np.zeros((n, nvar))
    b_eq = np.zeros(n)
    for i in range(n):
        b_eq[i] = -net_kw[i]
        if i < edges:
            a_eq[i, u0 + i] = -1.0
            a_eq[i, v0 + i] = 1.0 - lam[i]
        if i > 0:
            a_eq[i, u0 + i - 1] = 1.0 - lam[i - 1]
            a_eq[i, v0 + i - 1] = -1.0
        a_eq[i, c0 + i] = -1.0
        a_eq[i, m0 + i] = 1.0

    bounds = [(0.0, float(rating_kw))] * (2 * edges) + [(0.0, None)] * (2 * n)
    try:
        res = linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    except Exception:  # noqa: BLE001
        res = None
    if res is None or not res.success:
        curt = [max(0.0, x) for x in net_kw]
        unmet = [max(0.0, -x) for x in net_kw]
        return {
            "u": [0.0] * edges,
            "v": [0.0] * edges,
            "curtail": curt,
            "unmet": unmet,
            "loss_kw": 0.0,
        }

    u = [max(0.0, float(x)) for x in res.x[u0:u0 + edges]]
    v = [max(0.0, float(x)) for x in res.x[v0:v0 + edges]]
    curt = [max(0.0, float(x)) for x in res.x[c0:c0 + n]]
    unmet = [max(0.0, float(x)) for x in res.x[m0:m0 + n]]
    loss = sum((u[e] + v[e]) * lam[e] for e in range(edges))
    return {"u": u, "v": v, "curtail": curt, "unmet": unmet, "loss_kw": loss}


def simulate_corridor(
    stations: Optional[List[ServiceArea]] = None,
    settings: Optional[CorridorSettings] = None,
) -> Dict[str, Any]:
    """运行 24 小时走廊空间仿真并返回可视化所需数据。"""
    stations = stations or default_service_areas()
    cfg = settings or CorridorSettings()
    stations = sorted(stations, key=lambda s: s.km)
    n = len(stations)
    if n < 2:
        raise ValueError("走廊至少需要 2 个服务区")

    distances = [stations[i + 1].km - stations[i].km for i in range(n - 1)]
    resistances = [max(1e-6, cfg.resistance_ohm_per_km * d) for d in distances]
    # 线损系数按 60% 额定负载线性化：lam = 0.6 * S * R / (1000 * V^2)
    # （S 单位 kW、R 单位 Ω、V 单位 kV 时，I = S/V，P_loss = I^2 R / 1000）
    lam = [
        0.6 * cfg.line_rating_kw * r / (1000.0 * cfg.line_voltage_kv ** 2)
        for r in resistances
    ]

    src = np.zeros((n, HOURS))
    load = np.zeros((n, HOURS))
    net_local = np.zeros((n, HOURS))
    bess = np.zeros((n, HOURS))
    soc = np.zeros((n, HOURS))
    curt = np.zeros((n, HOURS))
    unmet = np.zeros((n, HOURS))
    u_hist = np.zeros((n - 1, HOURS))
    v_hist = np.zeros((n - 1, HOURS))
    loss_hist = np.zeros((n - 1, HOURS))

    soc_state = [s.storage_kwh * s.soc_init for s in stations]

    for h in range(HOURS):
        for i, st in enumerate(stations):
            share = st.solar_share if st.solar_share is not None else cfg.solar_share
            p_src = st.source_kw * _source_profile(h, share)
            ev_hour = (h - st.ev_shift_h) % 24
            p_load = (
                st.base_kw * _base_profile(h)
                + st.pile_kw * st.piles * cfg.ev_simultaneity * _ev_profile(ev_hour)
            )
            net = p_src - p_load

            cap = st.storage_kwh
            p_bess = 0.0
            if net > 0.0:
                room = max(0.0, cap * cfg.soc_max - soc_state[i]) / cfg.eta_charge
                charge = min(net, st.storage_kw, room)
                soc_state[i] += charge * cfg.eta_charge
                p_bess = -charge
                net -= charge
            elif net < 0.0:
                avail = max(0.0, soc_state[i] - cap * cfg.soc_reserve) * cfg.eta_discharge
                discharge = min(-net, st.storage_kw, avail)
                soc_state[i] -= discharge / cfg.eta_discharge
                p_bess = discharge
                net += discharge

            src[i, h] = p_src
            load[i, h] = p_load
            net_local[i, h] = net
            bess[i, h] = p_bess
            soc[i, h] = soc_state[i] / cap if cap > 0 else 0.0

        flow = _solve_link_flow(
            net_kw=net_local[:, h].tolist(),
            lam=lam,
            rating_kw=cfg.line_rating_kw,
            transfer_enabled=cfg.transfer_enabled,
        )
        u_hist[:, h] = flow["u"]
        v_hist[:, h] = flow["v"]
        curt[:, h] = flow["curtail"]
        unmet[:, h] = flow["unmet"]
        for e in range(n - 1):
            loss_hist[e, h] = (flow["u"][e] + flow["v"][e]) * lam[e]

    total_km = stations[-1].km - stations[0].km
    demand_kwh = float(load.sum())
    source_kwh = float(src.sum())
    unmet_kwh = float(unmet.sum())
    curt_kwh = float(curt.sum())
    loss_kwh = float(loss_hist.sum())
    charge_kwh = float(np.clip(-bess, 0.0, None).sum())
    discharge_kwh = float(np.clip(bess, 0.0, None).sum())
    transfer_kwh = float(u_hist.sum() + v_hist.sum())
    weighted = sum(
        float((u_hist[e] + v_hist[e]).sum()) * distances[e] for e in range(n - 1)
    )
    avg_distance = weighted / transfer_kwh if transfer_kwh > 1e-9 else 0.0

    station_series = []
    for i, st in enumerate(stations):
        station_series.append({
            "id": st.id,
            "source": [round(float(x), 2) for x in src[i]],
            "load": [round(float(x), 2) for x in load[i]],
            "net_after_storage": [round(float(x), 2) for x in net_local[i]],
            "bess": [round(float(x), 2) for x in bess[i]],
            "soc": [round(float(x), 4) for x in soc[i]],
            "curtail": [round(float(x), 2) for x in curt[i]],
            "unmet": [round(float(x), 2) for x in unmet[i]],
        })

    links = []
    for e in range(n - 1):
        links.append({
            "from": stations[e].id,
            "to": stations[e + 1].id,
            "distance_km": round(distances[e], 1),
            "resistance_ohm": round(resistances[e], 4),
            "loss_rate_at_60pct": round(lam[e], 5),
            "flow": [round(float(u_hist[e, h] - v_hist[e, h]), 2) for h in range(HOURS)],
            "loss_kw": [round(float(loss_hist[e, h]), 2) for h in range(HOURS)],
        })

    self_sufficiency = (
        (demand_kwh - unmet_kwh) / demand_kwh if demand_kwh > 1e-9 else 1.0
    )
    return {
        "corridor": {
            "name": cfg.name,
            "total_km": round(total_km, 1),
            "line_voltage_kv": cfg.line_voltage_kv,
            "resistance_ohm_per_km": cfg.resistance_ohm_per_km,
            "line_rating_kw": cfg.line_rating_kw,
            "transfer_enabled": cfg.transfer_enabled,
            "ev_simultaneity": cfg.ev_simultaneity,
            "solar_share": cfg.solar_share,
            "stations": [
                {
                    "id": s.id,
                    "name": s.name,
                    "km": s.km,
                    "piles": s.piles,
                    "pile_kw": s.pile_kw,
                    "source_kw": s.source_kw,
                    "storage_kwh": s.storage_kwh,
                    "storage_kw": s.storage_kw,
                    "base_kw": s.base_kw,
                }
                for s in stations
            ],
            "links": links,
        },
        "hours": list(range(HOURS)),
        "stations": station_series,
        "totals": {
            "demand_kwh": round(demand_kwh, 2),
            "source_kwh": round(source_kwh, 2),
            "unmet_kwh": round(unmet_kwh, 2),
            "curtail_kwh": round(curt_kwh, 2),
            "corridor_loss_kwh": round(loss_kwh, 2),
            "transfer_kwh": round(transfer_kwh, 2),
            "storage_charge_kwh": round(charge_kwh, 2),
            "storage_discharge_kwh": round(discharge_kwh, 2),
            "self_sufficiency": round(float(self_sufficiency), 4),
            "avg_transfer_distance_km": round(float(avg_distance), 1),
        },
    }
