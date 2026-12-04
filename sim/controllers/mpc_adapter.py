"""包装调用原仓经济最优滚动 MPC（mpc_grid13_sb）及区间预测鲁棒增强版。

直接复用 ``power_plant_dispatching/src/strategy/mpc/economic_mpc.py`` 中的
``EconomicMPCStrategy``，实现：
1. ``EconomicMPCController``：点预测驱动的 13 档老化+不平衡滚动 MPC；
2. ``RobustIntervalMPCController``：引入源侧 95% 置信下界与荷侧预测上界的鲁棒 MPC，
   在预判未来 SOC 逼近备用底线时对 P3 可调节充电执行温和延迟平滑。
"""

from __future__ import annotations

import time
from typing import List, Optional

from sim.controllers.base import DispatchController
from sim.paths import ensure_dispatch_repo_on_path
from sim.schemas import ControlAction, ForecastSlice, MicrogridConfig, PlantState

ensure_dispatch_repo_on_path()

from src.strategy.mpc.economic_mpc import (  # noqa: E402
    EconomicMPCStrategy,
    _apply_power as _mpc_apply_power,
    _candidates as _mpc_candidates,
)


def _pad_to_24(values: List[float]) -> List[float]:
    if len(values) >= 24:
        return [float(v) for v in values[:24]]
    tail = float(values[-1]) if values else 0.0
    return [float(v) for v in values] + [tail] * (24 - len(values))


class EconomicMPCController(DispatchController):
    """策略 3：原仓 EconomicMPCStrategy（点预测滚动 24h 老化+经济优化）。"""

    name = "economic_mpc"
    label = "经济最优滚动 MPC (点预测)"
    description = "直接调用原仓 EconomicMPCStrategy (mpc_grid13_sb)：结合 24h 源荷点预测与电池日历/循环老化成本滚动决策。"
    uses_forecast = True
    uses_interval = False

    def _select_forecasts(self, forecast: ForecastSlice):
        src = _pad_to_24(forecast.source_pred_kw)
        load = _pad_to_24(forecast.load_total_pred_kw)
        return src, load

    def decide(self, state: PlantState, forecast: ForecastSlice) -> ControlAction:
        t0 = time.perf_counter()
        st = self.config.storage
        src_24, load_24 = self._select_forecasts(forecast)

        # 将滚动窗口起点对齐为 time_hour=0，确保每一步都前瞻完整 24h 而不受日末截断影响
        mpc = EconomicMPCStrategy(
            forecast_pv=src_24,
            forecast_wind=[0.0] * 24,
            forecast_load=load_24,
            group_mgr=None,
            eb_kwh=state.usable_capacity_kwh,
            c_new=float(st.c_new_yuan),
            gamma=float(st.gamma),
            alpha=float(st.alpha),
        )

        # 在原仓 13 档均匀候选之外，补充当前步精确净平衡点与半功率点，
        # 保留原仓 _evaluate_candidate() 核心老化+经济评估公式，同时消除粗网格台阶弃电毛刺
        soc_pct = state.soc * 100.0
        exact_bal = max(-st.power_kw, min(st.power_kw, load_24[0] - src_24[0]))
        cands = list(_mpc_candidates(st.power_kw)) + [exact_bal, 0.5 * exact_bal]
        best_kw = 0.0
        best_score = float("-inf")
        for cand in cands:
            kw, new_soc = _mpc_apply_power(
                cand,
                soc_pct,
                state.usable_capacity_kwh,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
                soc_min=st.soc_reserve * 100.0,
                soc_max=st.soc_max * 100.0,
            )
            score = mpc._evaluate_candidate(
                0,
                kw,
                new_soc,
                state.usable_capacity_kwh,
                st.power_kw,
            )
            if score > best_score:
                best_score = score
                best_kw = kw
        p_kw = best_kw

        # 遵守运行备用下限 soc_reserve
        if p_kw > 0:
            max_dis = max(
                0.0,
                (state.soc - st.soc_reserve)
                * state.usable_capacity_kwh
                * st.eta_discharge
                / self.config.simulation.dt_hours,
            )
            p_kw = min(p_kw, max_dis)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlAction(
            p_bess_cmd_kw=float(p_kw),
            flex_ev_target_kw=None,
            strategy_tag=self.name,
            solve_time_ms=elapsed_ms,
        )


class RobustIntervalMPCController(EconomicMPCController):
    """策略 4：利用源侧置信下界与荷侧上界的区间鲁棒 MPC + P3 柔性预警平滑。"""

    name = "robust_mpc"
    label = "置信区间鲁棒 MPC (区间预测)"
    description = "融合源侧 95% 置信下界与荷侧预测上界驱动 MPC，并在前瞻缺电预警时对 P3 柔性充电做温和限幅平滑。"
    uses_forecast = True
    uses_interval = True

    def _select_forecasts(self, forecast: ForecastSlice):
        alpha = float(self.config.simulation.robust_alpha)
        src_rob = [
            alpha * p + (1.0 - alpha) * lo
            for p, lo in zip(forecast.source_pred_kw, forecast.source_lower_kw)
        ]
        load_rob = [
            b + alpha * (f + x) + (1.0 - alpha) * ev_hi
            for b, f, x, ev_hi in zip(
                forecast.load_base_pred_kw,
                forecast.load_fast_pred_kw,
                forecast.load_flex_pred_kw,
                forecast.load_ev_upper_kw,
            )
        ]
        return _pad_to_24(src_rob), _pad_to_24(load_rob)

    def decide(self, state: PlantState, forecast: ForecastSlice) -> ControlAction:
        t0 = time.perf_counter()
        base_action = super().decide(state, forecast)
        st = self.config.storage
        src_rob, load_rob = self._select_forecasts(forecast)

        # 未来 6 小时保守净能量裕度预判：若预计触及备用底线，提前温和削减/推迟 P3 柔性充电
        lookahead = min(6, len(src_rob))
        avail_energy_kwh = max(
            0.0,
            (state.soc - st.soc_reserve) * state.usable_capacity_kwh * st.eta_discharge,
        )
        cum_deficit = 0.0
        peak_cum_deficit = 0.0
        for h in range(lookahead):
            cum_deficit += load_rob[h] - src_rob[h]
            if cum_deficit > peak_cum_deficit:
                peak_cum_deficit = cum_deficit

        flex_target: Optional[float] = None
        shortfall_risk = peak_cum_deficit - avail_energy_kwh
        cur_net_deficit = load_rob[0] - src_rob[0]
        if shortfall_risk > 1.0 and cur_net_deficit > 0.0:
            # 仅对 P3 柔性负荷温和限幅，保留至少 (1 - flex_max_defer_ratio) 比例，避免强硬切 P1/P2
            flex_pred0 = forecast.load_flex_pred_kw[0]
            defer_ratio = min(
                float(self.config.loads.flex_max_defer_ratio),
                shortfall_risk / max(flex_pred0 * lookahead, 1.0),
            )
            flex_target = max(0.0, flex_pred0 * (1.0 - defer_ratio))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlAction(
            p_bess_cmd_kw=base_action.p_bess_cmd_kw,
            flex_ev_target_kw=flex_target,
            strategy_tag="robust_mpc_throttle" if flex_target is not None else "robust_mpc",
            solve_time_ms=elapsed_ms,
            debug_info={
                "shortfall_risk_kwh": round(shortfall_risk, 2),
                "flex_throttled": flex_target is not None,
            },
        )
