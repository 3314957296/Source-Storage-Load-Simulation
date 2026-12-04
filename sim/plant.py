"""5 节点直流微网物理底座（1 绿电综合源 + 1 储能 + 3 异质负载）。

直接复用 ``power_plant_dispatching/src/game/dc_microgrid.py`` 中的标幺节点电导矩阵
``DCMicrogridPowerFlow`` 与动态储能状态模型 ``DCSOCState``，并在其上实现：
1. 1 源 + 1 储 + 3 负载（P1 基础非 EV、P2 高优先级快充、P3 可调节柔性充电）的
   真值闭环功率平衡；
2. 含 4 条直流线路真实 I^2R 网损的迭代潮流求解；
3. P3 柔性负载短时延迟补充队列与分级切负荷保护；
4. 逐日 SOH 日历老化与循环老化更新（复用原仓 ``src/game/soh.py``）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from sim.paths import ensure_dispatch_repo_on_path
from sim.schemas import ActualStep, ControlAction, MicrogridConfig, PlantState, StepRecord

ensure_dispatch_repo_on_path()

from src.game.dc_microgrid import (  # noqa: E402
    DCBranch,
    DCMicrogridPowerFlow,
    DCNetworkConfig,
    DCSOCConfig,
    DCSOCState,
)
from src.game.soh import evaluate_soh  # noqa: E402

BUS_NAMES: Tuple[str, ...] = (
    "Storage_Bus",
    "Source_Bus",
    "Load_Base_Bus",
    "Load_FastEV_Bus",
    "Load_FlexEV_Bus",
)


class FiveBusDCMicrogridPlant:
    """5 节点电阻型直流微网物理仿真器。"""

    def __init__(self, config: MicrogridConfig):
        self.config = config
        self.dc_config = self._build_dc_config(config)
        self.power_flow = DCMicrogridPowerFlow(self.dc_config)
        self.base_capacity_kwh = float(config.storage.capacity_kwh)
        self.soc_config = DCSOCConfig(
            capacity_kwh=self.base_capacity_kwh * float(config.storage.soh_init),
            power_kw=float(config.storage.power_kw),
            soc_min=float(config.storage.soc_min),
            soc_reserve=float(config.storage.soc_reserve),
            soc_max=float(config.storage.soc_max),
            eta_charge=float(config.storage.eta_charge),
            eta_discharge=float(config.storage.eta_discharge),
        )
        self.soc_state = DCSOCState(self.soc_config, float(config.storage.soc_init))
        self.soh = float(config.storage.soh_init)
        self.flex_backlog_kwh = 0.0
        self.step_count = 0

    @staticmethod
    def _build_dc_config(config: MicrogridConfig) -> DCNetworkConfig:
        branches = [
            DCBranch(
                from_bus=b.from_bus,
                to_bus=b.to_bus,
                resistance_ohm=float(b.resistance_ohm),
                current_limit_a=float(b.current_limit_a),
            )
            for b in config.network.branches
        ]
        ev_total_kw = config.loads.fast_ev_rated_kw + config.loads.flex_ev_rated_kw
        return DCNetworkConfig(
            buses=BUS_NAMES,
            reference_bus=config.network.reference_bus,
            base_voltage_kv=float(config.network.base_voltage_kv),
            base_power_kw=float(config.network.base_power_kw),
            voltage_min_pu=float(config.network.voltage_min_pu),
            voltage_max_pu=float(config.network.voltage_max_pu),
            ev_posts=max(1, int(round(ev_total_kw / 60.0))),
            ev_post_kw=60.0,
            branches=branches,
        )

    def reset(
        self,
        soc: float | None = None,
        soh: float | None = None,
        flex_backlog_kwh: float = 0.0,
    ) -> None:
        """重置物理微网初始状态。"""
        init_soc = self.config.storage.soc_init if soc is None else float(soc)
        init_soh = self.config.storage.soh_init if soh is None else float(soh)
        self.soh = max(0.7, min(1.0, init_soh))
        self.soc_config.capacity_kwh = self.base_capacity_kwh * self.soh
        self.soc_state = DCSOCState(self.soc_config, init_soc)
        self.flex_backlog_kwh = max(0.0, float(flex_backlog_kwh))
        self.step_count = 0

    def get_state(self, timestamp: str) -> PlantState:
        """返回控制器在决策前可观测的真实物理状态。"""
        return PlantState(
            step_idx=self.step_count,
            timestamp=timestamp,
            soc=self.soc_state.soc,
            soh=self.soh,
            usable_capacity_kwh=self.soc_config.capacity_kwh,
            flex_backlog_kwh=self.flex_backlog_kwh,
        )

    def topology_metadata(self) -> Dict[str, Any]:
        """导出可供网页工作台直接绘制拓扑的静态描述。"""
        return {
            "buses": [
                {
                    "id": "Storage_Bus",
                    "label": "储能参考母线 (1 储)",
                    "role": "storage_slack",
                    "rated_power_kw": self.config.storage.power_kw,
                    "capacity_kwh": self.config.storage.capacity_kwh,
                    "base_voltage_kv": self.config.network.base_voltage_kv,
                },
                {
                    "id": "Source_Bus",
                    "label": "绿电综合源 (1 源)",
                    "role": "source",
                    "source_mode": self.config.source.mode,
                    "rated_power_kw": self.config.source.rated_kw,
                },
                {
                    "id": "Load_Base_Bus",
                    "label": "基础非 EV 刚性负荷 (P1)",
                    "role": "load_p1",
                    "priority": 1,
                    "nominal_kw": self.config.loads.base_mean_kw,
                },
                {
                    "id": "Load_FastEV_Bus",
                    "label": "高优先级快充负荷 (P2)",
                    "role": "load_p2",
                    "priority": 2,
                    "rated_power_kw": self.config.loads.fast_ev_rated_kw,
                },
                {
                    "id": "Load_FlexEV_Bus",
                    "label": "可调节柔性充电负荷 (P3)",
                    "role": "load_p3",
                    "priority": 3,
                    "rated_power_kw": self.config.loads.flex_ev_rated_kw,
                },
            ],
            "branches": [
                {
                    "id": f"{b.from_bus}->{b.to_bus}",
                    "from_bus": b.from_bus,
                    "to_bus": b.to_bus,
                    "resistance_ohm": b.resistance_ohm,
                    "current_limit_a": b.current_limit_a or None,
                }
                for b in self.config.network.branches
            ],
            "base_voltage_kv": self.config.network.base_voltage_kv,
            "base_power_kw": self.config.network.base_power_kw,
            "z_base_ohm": self.dc_config.z_base_ohm,
            "voltage_limits_pu": [
                self.config.network.voltage_min_pu,
                self.config.network.voltage_max_pu,
            ],
        }

    def _safe_limit_bess(self, requested_kw: float, dt_hours: float) -> float:
        """在原仓 DCSOCState.limit_power 基础上增加极小浮点防越界裕量。"""
        c = self.soc_config
        if c.power_kw <= 1e-12 or c.capacity_kwh <= 1e-12:
            return 0.0
        p = self.soc_state.limit_power(requested_kw, dt_hours)
        # 防止 IEEE-754 极小舍入导致 advance() 突破 [soc_min, soc_max]
        eps = 1e-11
        if p > 0:
            max_safe = max(
                0.0,
                (self.soc_state.soc - c.soc_reserve - eps)
                * c.capacity_kwh
                * c.eta_discharge
                / dt_hours,
            )
            p = min(p, max_safe)
        elif p < 0:
            max_safe = max(
                0.0,
                (c.soc_max - self.soc_state.soc - eps)
                * c.capacity_kwh
                / (c.eta_charge * dt_hours),
            )
            p = max(p, -max_safe)
        return float(p)

    def _solve_flow(
        self,
        source_kw: float,
        base_kw: float,
        fast_kw: float,
        flex_kw: float,
    ) -> Dict[str, Any]:
        return self.power_flow.solve({
            "Source_Bus": source_kw,
            "Load_Base_Bus": -base_kw,
            "Load_FastEV_Bus": -fast_kw,
            "Load_FlexEV_Bus": -flex_kw,
        })

    def step(
        self,
        actual: ActualStep,
        action: ControlAction,
        forecast_snapshot: Tuple[float, float, float, float],
        dt_hours: float | None = None,
    ) -> StepRecord:
        """在真实源/荷输入下执行一个物理微网步长并返回完整遥测记录。

        Args:
            actual: 本步物理世界真实发生的源/荷功率。
            action: 调度控制器基于预测输出的动作指令。
            forecast_snapshot: ``(src_pred, base_pred, fast_pred, flex_pred)``，
                仅用于记录预测与实际对照。
            dt_hours: 时步长度（小时），默认读取配置。
        """
        dt = float(self.config.simulation.dt_hours if dt_hours is None else dt_hours)
        soc_start = self.soc_state.soc

        src_avail = max(0.0, float(actual.source_avail_kw))
        src_used = src_avail
        src_curt = 0.0

        # P1 基础刚性非 EV 负荷
        p_base_req = max(0.0, float(actual.load_base_kw))
        p_base = p_base_req
        base_shed = 0.0

        # P2 高优先级快充负荷（受装机上限约束）
        p_fast_req = max(0.0, float(actual.load_fast_kw))
        p_fast_cap = min(p_fast_req, float(self.config.loads.fast_ev_rated_kw))
        fast_cap_shed = max(0.0, p_fast_req - p_fast_cap)
        p_fast = p_fast_cap

        # P3 可调节柔性充电负荷（到达量 + 历史延迟积压）
        p_flex_arrival = max(0.0, float(actual.load_flex_kw))
        flex_total_avail_kwh = p_flex_arrival * dt + self.flex_backlog_kwh
        flex_rated_kw = float(self.config.loads.flex_ev_rated_kw)
        max_defer_ratio = float(self.config.loads.flex_max_defer_ratio)
        # 为防止无限拖延，本步至少需受理 (1 - max_defer_ratio) 的新到达负荷（受额定上限限制）
        flex_floor_kw = min(flex_rated_kw, p_flex_arrival * (1.0 - max_defer_ratio))
        flex_ceiling_kw = min(flex_rated_kw, flex_total_avail_kwh / dt)

        if action.flex_ev_target_kw is None:
            p_flex_req = flex_ceiling_kw
        else:
            p_flex_req = min(
                flex_ceiling_kw,
                max(flex_floor_kw, float(action.flex_ev_target_kw)),
            )

        # 主动推迟或因单步装机容量受限未即时受理的电量进入延迟队列
        deferred_kwh = max(0.0, flex_total_avail_kwh - p_flex_req * dt)
        max_backlog_kwh = flex_rated_kw * float(self.config.loads.flex_max_backlog_hours)
        backlog_overflow_kwh = max(0.0, deferred_kwh - max_backlog_kwh)
        new_backlog_kwh = deferred_kwh - backlog_overflow_kwh

        p_flex = p_flex_req
        flex_overflow_shed = backlog_overflow_kwh / dt

        # 追踪本步因供能不足被物理强制切掉的负荷（用于网损回落时按 P1->P2->P3 精确恢复）
        base_forced_shed = 0.0
        fast_forced_shed = 0.0
        flex_forced_shed = 0.0

        # 双层控制耦合：
        # - 无储能基线 (bess_enabled=False): 物理锁死 p_bess = 0
        # - 有储能策略 (bess_enabled=True): 尊重上层计划 p_bess_cmd_kw，
        #   底层仅自动叠加“实际净负荷与预测净负荷之实时误差 + 直流网损”，不越权推翻留仓/防老化计划。
        if not action.bess_enabled:
            p_bess = 0.0
            bess_base_target = 0.0
        else:
            pred_src, pred_base, pred_fast, pred_flex = forecast_snapshot
            pred_fast_cap = min(max(0.0, pred_fast), float(self.config.loads.fast_ev_rated_kw))
            pred_flex_avail_kwh = max(0.0, pred_flex) * dt + self.flex_backlog_kwh
            pred_flex_floor = min(flex_rated_kw, max(0.0, pred_flex) * (1.0 - max_defer_ratio))
            pred_flex_ceil = min(flex_rated_kw, pred_flex_avail_kwh / dt)
            pred_flex_eff = (
                pred_flex_ceil
                if action.flex_ev_target_kw is None
                else min(pred_flex_ceil, max(pred_flex_floor, float(action.flex_ev_target_kw)))
            )
            pred_net_deficit = (pred_base + pred_fast_cap + pred_flex_eff) - pred_src
            act_net_deficit_raw = (p_base_req + p_fast_cap + p_flex_req) - src_avail
            forecast_err_kw = act_net_deficit_raw - pred_net_deficit
            bess_base_target = float(action.p_bess_cmd_kw) + forecast_err_kw
            p_bess = self._safe_limit_bess(bess_base_target, dt)

        # 迭代直流潮流平衡: src_used + p_bess = p_base + p_fast + p_flex + losses
        flow = None
        residual = float("nan")
        bess_overridden = False
        for _ in range(16):
            flow = self._solve_flow(src_used, p_base, p_fast, p_flex)
            losses = flow["losses_kw"]

            # 尚未触发物理干预（切负荷/弃电/防反向冲突）前，底层同步按实时网损微调储能目标
            if (
                action.bess_enabled
                and not bess_overridden
                and base_forced_shed == 0.0
                and fast_forced_shed == 0.0
                and flex_forced_shed == 0.0
                and src_curt == 0.0
            ):
                p_bess = self._safe_limit_bess(bess_base_target + losses, dt)

            required_from_bess = p_base + p_fast + p_flex + losses - src_used
            residual = required_from_bess - p_bess
            if abs(residual) <= 1e-6:
                break

            if residual > 0:
                # 供能不足：
                # 1. 若此前因盈余执行过弃电，先按量恢复可用绿电
                if src_curt > 1e-9:
                    rec_src = min(src_curt, residual)
                    src_used += rec_src
                    src_curt -= rec_src
                    continue
                # 2. 若储能仍在充电（计划充电但物理缺电），先自动回调充电至 0，杜绝边充电边切负荷
                if action.bess_enabled and p_bess < -1e-9:
                    reduce_ch = min(-p_bess, residual)
                    p_bess = self._safe_limit_bess(p_bess + reduce_ch, dt)
                    bess_overridden = True
                    continue
                # 3. 严格按 P3 -> P2 -> P1 顺序执行物理切负荷
                rem = residual
                if p_flex > 1e-9 and rem > 1e-9:
                    cut = min(p_flex, rem)
                    p_flex -= cut
                    flex_forced_shed += cut
                    rem -= cut
                if p_fast > 1e-9 and rem > 1e-9:
                    cut = min(p_fast, rem)
                    p_fast -= cut
                    fast_forced_shed += cut
                    rem -= cut
                if p_base > 1e-9 and rem > 1e-9:
                    cut = min(p_base, rem)
                    p_base -= cut
                    base_forced_shed += cut
                    rem -= cut
            else:
                # 供能盈余或切负荷导致网损骤降后的回调余量：
                surplus = -residual
                # 1. 优先按 P1 -> P2 -> P3 恢复本步被过度削减的负载，绝不在切负荷时反手充电或弃电
                restored = False
                if base_forced_shed > 1e-9 and surplus > 1e-9:
                    rec = min(base_forced_shed, surplus)
                    p_base += rec
                    base_forced_shed -= rec
                    surplus -= rec
                    restored = True
                if fast_forced_shed > 1e-9 and surplus > 1e-9:
                    rec = min(fast_forced_shed, surplus)
                    p_fast += rec
                    fast_forced_shed -= rec
                    surplus -= rec
                    restored = True
                if flex_forced_shed > 1e-9 and surplus > 1e-9:
                    rec = min(flex_forced_shed, surplus)
                    p_flex += rec
                    flex_forced_shed -= rec
                    surplus -= rec
                    restored = True
                if restored:
                    continue

                # 2. 若储能正在强迫放电却出现多余功率，先回调放电至 0，杜绝边放电边弃电
                if action.bess_enabled and p_bess > 1e-9:
                    reduce_dis = min(p_bess, surplus)
                    p_bess = self._safe_limit_bess(p_bess - reduce_dis, dt)
                    bess_overridden = True
                    continue

                # 3. 剩余真正盈余执行绿电弃电
                if src_used > 1e-9:
                    cut = min(src_used, surplus)
                    src_used -= cut
                    src_curt += cut
                    surplus -= cut

        flow = self._solve_flow(src_used, p_base, p_fast, p_flex)
        losses = flow["losses_kw"]
        residual = (p_base + p_fast + p_flex + losses - src_used) - p_bess

        base_shed = base_forced_shed
        fast_shed = fast_cap_shed + fast_forced_shed
        flex_shed = flex_overflow_shed + flex_forced_shed

        # 推进储能 SOC 与柔性积压队列
        self.soc_state.advance(p_bess, dt)
        self.flex_backlog_kwh = new_backlog_kwh
        self.step_count += 1

        branch_currents = {
            f"{b['from_bus']}->{b['to_bus']}": float(b["current_a"])
            for b in flow["branches"]
        }
        branch_losses = {
            f"{b['from_bus']}->{b['to_bus']}": float(b["loss_kw"])
            for b in flow["branches"]
        }

        return StepRecord(
            step_idx=actual.step_idx,
            timestamp=actual.timestamp,
            hour_of_day=actual.hour_of_day,
            source_pred_kw=float(forecast_snapshot[0]),
            load_base_pred_kw=float(forecast_snapshot[1]),
            load_fast_pred_kw=float(forecast_snapshot[2]),
            load_flex_pred_kw=float(forecast_snapshot[3]),
            source_avail_kw=src_avail,
            load_base_req_kw=p_base_req,
            load_fast_req_kw=p_fast_req,
            load_flex_arrival_kw=p_flex_arrival,
            p_bess_cmd_kw=float(action.p_bess_cmd_kw),
            flex_ev_target_kw=action.flex_ev_target_kw,
            strategy_tag=action.strategy_tag,
            solve_time_ms=float(action.solve_time_ms),
            source_used_kw=src_used,
            source_curtailed_kw=src_curt,
            p_bess_act_kw=p_bess,
            load_base_served_kw=p_base,
            load_base_shed_kw=base_shed,
            load_fast_served_kw=p_fast,
            load_fast_shed_kw=fast_shed,
            load_flex_served_kw=p_flex,
            load_flex_deferred_kwh=deferred_kwh,
            load_flex_shed_kw=flex_shed,
            flex_backlog_end_kwh=self.flex_backlog_kwh,
            losses_kw=float(losses),
            power_residual_kw=float(residual),
            soc_start=soc_start,
            soc_end=self.soc_state.soc,
            soh=self.soh,
            voltage_pu=dict(flow["voltage_pu"]),
            vmin_pu=float(flow["vmin_pu"]),
            vmax_pu=float(flow["vmax_pu"]),
            voltage_feasible=bool(flow["voltage_feasible"]),
            branch_currents_a=branch_currents,
            branch_losses_kw=branch_losses,
            max_branch_current_a=max(branch_currents.values(), default=0.0),
        )

    def apply_daily_aging(
        self,
        soc_trajectory: List[float],
        power_trajectory_kw: List[float],
    ) -> Dict[str, float]:
        """调用原仓 SOH 日历+循环老化公式更新电池健康度与可用容量。"""
        aging = evaluate_soh(
            soc_traj=soc_trajectory,
            power_traj=power_trajectory_kw,
            c_new=float(self.config.storage.c_new_yuan),
            gamma=float(self.config.storage.gamma),
            alpha=float(self.config.storage.alpha),
            use_continuous=True,
        )
        self.soh = max(0.7, self.soh - float(aging["delta_soh_total"]))
        self.soc_config.capacity_kwh = self.base_capacity_kwh * self.soh
        return {**aging, "soh_end": self.soh}
