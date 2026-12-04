"""策略 5：无动态电价的滚动 MILP 最优功率规划控制器。

借鉴原仓 ``src/game/baseline.py`` 与 ``src/game/safety.py`` 的 Pyomo + HiGHS
混合整数线性规划建模框架，移除动态电价与主从博弈变量，直接面向
「1 源 + 1 储 + 3 异质负载」进行未来 H 小时滚动协同优化：
  - 储能充/放电功率与互斥二进制约束；
  - 动态 SOC 方程、备用底线与吞吐/高 SOC 日历老化线性代价；
  - P1 基础非 EV、P2 高优先级快充、P3 可调节柔性充电的分级失负荷惩罚；
  - P3 柔性延迟积压队列动态守恒与终端清空惩罚（防止将需求推至窗口外）。
"""

from __future__ import annotations

import logging
import time

import pyomo.environ as pyo

from sim.controllers.base import DispatchController
from sim.paths import ensure_dispatch_repo_on_path
from sim.schemas import ControlAction, ForecastSlice, MicrogridConfig, PlantState

ensure_dispatch_repo_on_path()

from src.game.solvers import solve as solve_pyomo  # noqa: E402

logger = logging.getLogger(__name__)


class RollingMILPController(DispatchController):
    """预测驱动的无博弈滚动最优功率调度控制器（Pyomo + HiGHS）。"""

    name = "rolling_milp"
    label = "滚动最优功率规划 (MILP)"
    description = "基于原仓 Pyomo/HiGHS 框架去除电价博弈，联合优化储能充放电与三路异质负载优先级及 P3 柔性延迟队列。"
    uses_forecast = True
    uses_interval = False

    def __init__(self, config: MicrogridConfig, loss_margin_ratio: float = 0.015):
        super().__init__(config)
        # 线性规划内预留 1.5% 直流线路网损裕度，避免真值潮流执行时贴边触底
        self.loss_margin_ratio = float(loss_margin_ratio)

    def decide(self, state: PlantState, forecast: ForecastSlice) -> ControlAction:
        t0 = time.perf_counter()
        H = forecast.horizon
        dt = float(self.config.simulation.dt_hours)
        st = self.config.storage
        ld = self.config.loads
        ec = self.config.economics

        cap_kwh = max(state.usable_capacity_kwh, 1.0)
        p_max = float(st.power_kw)
        soc_lo = float(st.soc_reserve)
        soc_hi = float(st.soc_max)
        soc0 = min(soc_hi, max(float(st.soc_min), float(state.soc)))

        src = forecast.source_pred_kw
        l_base = forecast.load_base_pred_kw
        l_fast = [min(v, float(ld.fast_ev_rated_kw)) for v in forecast.load_fast_pred_kw]
        l_flex = forecast.load_flex_pred_kw
        max_backlog = float(ld.flex_ev_rated_kw) * float(ld.flex_max_backlog_hours)
        max_defer_ratio = float(ld.flex_max_defer_ratio)

        m = pyo.ConcreteModel("rolling_1s1b3l_milp")
        m.T = pyo.RangeSet(0, H - 1)
        m.S = pyo.RangeSet(0, H)

        m.Pch = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0.0, p_max))
        m.Pdis = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0.0, p_max))
        m.uch = pyo.Var(m.T, domain=pyo.Binary)
        m.Pcurt = pyo.Var(m.T, domain=pyo.NonNegativeReals)

        m.ShedBase = pyo.Var(m.T, domain=pyo.NonNegativeReals)
        m.ShedFast = pyo.Var(m.T, domain=pyo.NonNegativeReals)
        m.ShedFlex = pyo.Var(m.T, domain=pyo.NonNegativeReals)
        m.PflexSrv = pyo.Var(
            m.T, domain=pyo.NonNegativeReals, bounds=(0.0, float(ld.flex_ev_rated_kw))
        )
        m.Backlog = pyo.Var(m.S, domain=pyo.NonNegativeReals, bounds=(0.0, max_backlog))
        m.SOC = pyo.Var(m.S, domain=pyo.NonNegativeReals)
        # 高 SOC (>80%) 辅助松弛变量，用于线性近似原仓日历老化加速区
        m.SocHighExcess = pyo.Var(m.S, domain=pyo.NonNegativeReals)

        m.soc_init = pyo.Constraint(expr=m.SOC[0] == soc0)
        m.backlog_init = pyo.Constraint(expr=m.Backlog[0] == min(state.flex_backlog_kwh, max_backlog))

        m.soc_dyn = pyo.Constraint(
            m.T,
            rule=lambda mod, t: mod.SOC[t + 1]
            == mod.SOC[t]
            + (st.eta_charge * mod.Pch[t] - mod.Pdis[t] / st.eta_discharge) * dt / cap_kwh,
        )
        # 若初始 SOC 已略低于 soc_reserve，允许 t=0 保持，从 t>=1 起强制不低于 soc_reserve
        m.soc_lo = pyo.Constraint(
            m.T,
            rule=lambda mod, t: mod.SOC[t + 1] >= min(soc_lo, soc0),
        )
        m.soc_hi = pyo.Constraint(m.S, rule=lambda mod, t: mod.SOC[t] <= soc_hi)
        m.soc_high_excess_def = pyo.Constraint(
            m.S, rule=lambda mod, t: mod.SocHighExcess[t] >= mod.SOC[t] - 0.80
        )

        m.pch_lim = pyo.Constraint(m.T, rule=lambda mod, t: mod.Pch[t] <= p_max * mod.uch[t])
        m.pdis_lim = pyo.Constraint(m.T, rule=lambda mod, t: mod.Pdis[t] <= p_max * (1 - mod.uch[t]))
        m.curt_lim = pyo.Constraint(m.T, rule=lambda mod, t: mod.Pcurt[t] <= src[t])
        m.shed_base_lim = pyo.Constraint(m.T, rule=lambda mod, t: mod.ShedBase[t] <= l_base[t])
        m.shed_fast_lim = pyo.Constraint(m.T, rule=lambda mod, t: mod.ShedFast[t] <= l_fast[t])

        # P3 柔性队列守恒：新积压 = 旧积压 + (新到达 - 本步服务 - 本步永久削减) * dt
        m.backlog_dyn = pyo.Constraint(
            m.T,
            rule=lambda mod, t: mod.Backlog[t + 1]
            == mod.Backlog[t] + (l_flex[t] - mod.PflexSrv[t] - mod.ShedFlex[t]) * dt,
        )
        # 防止无底线延迟：本步实际服务功率不低于 (1 - max_defer_ratio) 的到达量（与物理底座一致）
        m.flex_floor = pyo.Constraint(
            m.T,
            rule=lambda mod, t: mod.PflexSrv[t] + mod.ShedFlex[t]
            >= min(float(ld.flex_ev_rated_kw), l_flex[t] * (1.0 - max_defer_ratio)),
        )
        # 无物理迫不得已时，本步主动计划服务功率亦不低于未削减下的柔性下限
        m.flex_service_cap = pyo.Constraint(
            m.T,
            rule=lambda mod, t: mod.PflexSrv[t] * dt <= mod.Backlog[t] + l_flex[t] * dt,
        )

        # 含网损保守裕度的功率平衡
        loss_k = 1.0 + self.loss_margin_ratio
        m.balance = pyo.Constraint(
            m.T,
            rule=lambda mod, t: (
                (src[t] - mod.Pcurt[t]) + mod.Pdis[t]
                == loss_k * (
                    (l_base[t] - mod.ShedBase[t])
                    + (l_fast[t] - mod.ShedFast[t])
                    + mod.PflexSrv[t]
                )
                + mod.Pch[t]
            ),
        )

        # 目标函数与闭环评价体系统一：最大化净效益 <=> 最小化（惩罚 + 退化 - EV服务收入 - 终端SOC价值）
        cal_high_penalty = 20.0  # 温和抑制长期停驻在 >80% 高 SOC 加速日历老化区间
        stage_cost = sum(
            (
                ec.penalty_shed_base_yuan_per_kwh * m.ShedBase[t]
                + ec.penalty_shed_fast_yuan_per_kwh * m.ShedFast[t]
                + ec.penalty_shed_flex_yuan_per_kwh * m.ShedFlex[t]
                + ec.penalty_defer_flex_yuan_per_kwh * m.Backlog[t + 1]
                + ec.penalty_curt_yuan_per_kwh * m.Pcurt[t]
                + st.deg_cost_linear_yuan_per_kwh * (m.Pch[t] + m.Pdis[t])
                - ec.fixed_ev_price_yuan_per_kwh * ((l_fast[t] - m.ShedFast[t]) + m.PflexSrv[t])
            ) * dt
            + cal_high_penalty * m.SocHighExcess[t + 1]
            for t in m.T
        )
        # 终端未清空队列按柔性失负荷等价惩罚；终端 SOC 变化按补电价值折算
        terminal_cost = (
            ec.penalty_shed_flex_yuan_per_kwh * m.Backlog[H]
            - ec.penalty_deficit_mpc_yuan_per_kwh * (m.SOC[H] - soc0) * cap_kwh
        )
        m.obj = pyo.Objective(expr=stage_cost + terminal_cost, sense=pyo.minimize)

        try:
            term, solver_name = solve_pyomo(m, prefer="appsi_highs", time_limit=5.0)
            if term not in (
                pyo.TerminationCondition.optimal,
                pyo.TerminationCondition.feasible,
            ):
                raise RuntimeError(f"MILP 终止状态非最优: {term}")
            p_bess = float(pyo.value(m.Pdis[0]) - pyo.value(m.Pch[0]))
            flex_target = float(pyo.value(m.PflexSrv[0]))
            tag = f"rolling_milp({solver_name})"
        except Exception as exc:  # noqa: BLE001
            logger.warning("RollingMILP 求解回退至简单平衡: %s", exc)
            net_need = forecast.load_total_pred_kw[0] - src[0]
            p_bess = max(-p_max, min(p_max, net_need))
            flex_target = None
            tag = "rolling_milp_fallback"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlAction(
            p_bess_cmd_kw=p_bess,
            flex_ev_target_kw=flex_target,
            strategy_tag=tag,
            solve_time_ms=elapsed_ms,
        )
