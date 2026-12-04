"""包装调用原仓规则调度与场景条件流水线策略。

直接复用 ``power_plant_dispatching/src/strategy/storage_strategy.py``、
``conditions.py``、``dispatcher.py`` 中的策略类，按 400 V / 500 kW 级
单站微网尺度构造等效阈值。
"""

from __future__ import annotations

import time
from datetime import date
from typing import List

from sim.controllers.base import DispatchController
from sim.paths import ensure_dispatch_repo_on_path
from sim.schemas import ControlAction, ForecastSlice, MicrogridConfig, PlantState

ensure_dispatch_repo_on_path()

from src.strategy.conditions import (  # noqa: E402
    DispatchContext,
    hour_in_range,
    is_holiday,
    load_above,
    load_below,
    month_in_range,
    net_positive,
    renewable_ratio_above,
    renewable_ratio_below,
    soc_above,
    soc_below,
    soc_between,
    weather_equals,
)
from src.strategy.dispatcher import ScenarioDispatcher  # noqa: E402
from src.strategy.scenario_defs import ScenarioDef  # noqa: E402
from src.strategy.storage_strategy import (  # noqa: E402
    ConservativeStrategy,
    DeficitControl,
    HolidayStrategy,
    PeakShaving,
    RenewableAbsorb,
    SimpleBalancing,
    SoCSafety,
    StormStrategy,
    SummerPeakStrategy,
    ValleyFilling,
)


class SimpleBalancingController(DispatchController):
    """基线 1：直接调用原仓 SimpleBalancing 逐时供需平衡策略（无前瞻）。"""

    name = "simple_balancing"
    label = "简单供需平衡 (规则)"
    description = "直接调用原仓 SimpleBalancing：盈余充电、缺额放电，仅看当前步净功率，无未来前瞻。"
    uses_forecast = False
    uses_interval = False

    def __init__(self, config: MicrogridConfig):
        super().__init__(config)
        self._strategy = self._build_strategy()

    def _build_strategy(self) -> SimpleBalancing:
        st = self.config.storage
        return SimpleBalancing(
            soc_min=st.soc_reserve * 100.0,
            soc_max=st.soc_max * 100.0,
            charge_eff=st.eta_charge,
            discharge_eff=st.eta_discharge,
        )

    def reset(self, config: MicrogridConfig | None = None) -> None:
        super().reset(config)
        self._strategy = self._build_strategy()

    def decide(self, state: PlantState, forecast: ForecastSlice) -> ControlAction:
        t0 = time.perf_counter()
        src_kw = forecast.source_pred_kw[0]
        total_load_kw = forecast.load_total_pred_kw[0]
        p_kw, _ = self._strategy.compute(
            pv_kw=src_kw,
            wind_kw=0.0,
            load_kw=total_load_kw,
            soc_pct=state.soc * 100.0,
            rated_capacity_kwh=state.usable_capacity_kwh,
            rated_power_kw=self.config.storage.power_kw,
            time_hour=forecast.hour_of_day,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlAction(
            p_bess_cmd_kw=float(p_kw),
            flex_ev_target_kw=None,
            strategy_tag="simple_balancing",
            solve_time_ms=elapsed_ms,
        )


def _build_scaled_scenarios(config: MicrogridConfig) -> List[ScenarioDef]:
    """沿用原仓 scenario_defs.py 的优先级与规则流水线，但阈值按当前单站微网尺度对齐。"""
    st = config.storage
    soc_lo = st.soc_reserve * 100.0
    soc_hi = st.soc_max * 100.0
    peak_ref = (
        config.loads.base_mean_kw
        + config.loads.fast_ev_rated_kw
        + config.loads.flex_ev_rated_kw
    )
    peak_load_thr = peak_ref * 0.65    # 约 351 kW
    peak_limit_kw = peak_ref * 0.35    # 约 189 kW
    valley_load_thr = peak_ref * 0.30  # 约 162 kW

    scenarios: List[ScenarioDef] = [
        # 日级场景
        ScenarioDef(
            name="holiday",
            description="节假日: 宽幅平衡，降低充放电激进程度",
            conditions=is_holiday(),
            strategy=HolidayStrategy(
                soc_min=soc_lo,
                soc_max=soc_hi,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
                power_ratio=0.8,
            ),
            priority=30,
            switch_mode="daily",
            strategy_type="base",
        ),
        ScenarioDef(
            name="season_summer",
            description="夏季: 白天削峰放电，夜间标准平衡",
            conditions=month_in_range(6, 8),
            strategy=SummerPeakStrategy(
                peak_limit_kw=peak_limit_kw * 0.85,
                soc_min=soc_lo,
                soc_max=soc_hi,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
            ),
            priority=15,
            switch_mode="daily",
            strategy_type="base",
        ),
        ScenarioDef(
            name="season_winter",
            description="冬季: 适度保守，限制功率 80%，抬高 SOC 底线至 30%",
            conditions=month_in_range(12, 2),
            strategy=ConservativeStrategy(power_limit_ratio=0.8, soc_floor_pct=max(soc_lo, 30.0)),
            priority=16,
            switch_mode="daily",
            strategy_type="correction",
        ),
        ScenarioDef(
            name="transition_season",
            description="春秋过渡季: 标准供需平衡兜底",
            conditions=~month_in_range(6, 8) & ~month_in_range(12, 2) & ~is_holiday(),
            strategy=SimpleBalancing(
                soc_min=soc_lo,
                soc_max=soc_hi,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
            ),
            priority=0,
            switch_mode="daily",
            strategy_type="base",
        ),
        # 小时级修正策略
        ScenarioDef(
            name="storm_hour",
            description="极端天气: 储能退出运行",
            conditions=weather_equals("storm"),
            strategy=StormStrategy(),
            priority=200,
            switch_mode="hourly",
            strategy_type="correction",
        ),
        ScenarioDef(
            name="soc_critical_low",
            description="SoC 低于备用底线: 禁止放电",
            conditions=soc_below(soc_lo),
            strategy=SoCSafety(block_discharge=True),
            priority=100,
            switch_mode="hourly",
            strategy_type="correction",
        ),
        ScenarioDef(
            name="soc_critical_high",
            description="SoC 达到上限: 禁止充电",
            conditions=soc_above(soc_hi),
            strategy=SoCSafety(block_charge=True),
            priority=99,
            switch_mode="hourly",
            strategy_type="correction",
        ),
        ScenarioDef(
            name="soc_low",
            description="SoC 低水位 (20%-30%): 软限放电至 50%",
            conditions=soc_between(soc_lo, soc_lo + 10.0),
            strategy=SoCSafety(limit_discharge_ratio=0.5),
            priority=80,
            switch_mode="hourly",
            strategy_type="correction",
        ),
        ScenarioDef(
            name="soc_high",
            description="SoC 高水位 (80%-90%): 软限充电至 50%",
            conditions=soc_between(soc_hi - 10.0, soc_hi),
            strategy=SoCSafety(limit_charge_ratio=0.5),
            priority=79,
            switch_mode="hourly",
            strategy_type="correction",
        ),
        ScenarioDef(
            name="low_renewable",
            description="绿电严重不足 (<0.3x 负荷): 限制放电 60% 保留底仓",
            conditions=renewable_ratio_below(0.3),
            strategy=DeficitControl(limit_discharge_ratio=0.6),
            priority=60,
            switch_mode="hourly",
            strategy_type="correction",
        ),
        # 小时级基策略
        ScenarioDef(
            name="peak_load",
            description="高负荷削峰",
            conditions=load_above(peak_load_thr),
            strategy=PeakShaving(
                peak_limit_kw=peak_limit_kw,
                soc_min=soc_lo,
                soc_max=soc_hi,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
            ),
            priority=70,
            switch_mode="hourly",
            strategy_type="base",
        ),
        ScenarioDef(
            name="high_renewable",
            description="绿电大发 (>1.2x 负荷): 最大化充电消纳",
            conditions=renewable_ratio_above(1.2),
            strategy=RenewableAbsorb(charge_eff=st.eta_charge),
            priority=65,
            switch_mode="hourly",
            strategy_type="base",
        ),
        ScenarioDef(
            name="valley_load",
            description="负荷低谷且绿电盈余: 填谷充电",
            conditions=load_below(valley_load_thr) & net_positive(),
            strategy=ValleyFilling(
                soc_min=soc_lo,
                soc_max=soc_hi,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
            ),
            priority=50,
            switch_mode="hourly",
            strategy_type="base",
        ),
        ScenarioDef(
            name="peak_hours",
            description="典型峰时段 10-14 / 17-21: 削峰放电",
            conditions=hour_in_range(10, 14) | hour_in_range(17, 21),
            strategy=PeakShaving(
                peak_limit_kw=peak_limit_kw,
                soc_min=soc_lo,
                soc_max=soc_hi,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
            ),
            priority=45,
            switch_mode="hourly",
            strategy_type="base",
        ),
        ScenarioDef(
            name="valley_hours",
            description="夜间谷时段 23-6: 填谷充电",
            conditions=hour_in_range(23, 6),
            strategy=ValleyFilling(
                soc_min=soc_lo,
                soc_max=soc_hi,
                charge_eff=st.eta_charge,
                discharge_eff=st.eta_discharge,
            ),
            priority=40,
            switch_mode="hourly",
            strategy_type="base",
        ),
    ]
    return scenarios


class ScenarioRulesController(DispatchController):
    """策略 2：复用原仓 ScenarioDispatcher 场景条件 + 修正策略流水线。"""

    name = "scenario_rules"
    label = "场景规则流水线 (原仓)"
    description = "直接复用原仓 ScenarioDispatcher，含季节/节假日、峰谷、SOC 软硬限幅与低新能源保护。"
    uses_forecast = False
    uses_interval = False

    def __init__(self, config: MicrogridConfig):
        super().__init__(config)
        self._dispatcher = self._build_dispatcher()

    def _build_dispatcher(self) -> ScenarioDispatcher:
        st = self.config.storage
        default = SimpleBalancing(
            soc_min=st.soc_reserve * 100.0,
            soc_max=st.soc_max * 100.0,
            charge_eff=st.eta_charge,
            discharge_eff=st.eta_discharge,
        )
        return ScenarioDispatcher(
            scenarios=_build_scaled_scenarios(self.config),
            default_strategy=default,
        )

    def reset(self, config: MicrogridConfig | None = None) -> None:
        super().reset(config)
        self._dispatcher = self._build_dispatcher()

    def decide(self, state: PlantState, forecast: ForecastSlice) -> ControlAction:
        t0 = time.perf_counter()
        st = self.config.storage
        ctx = DispatchContext(
            hour=forecast.hour_of_day,
            date=date.fromisoformat(forecast.date_str),
            pv_kw=forecast.source_pred_kw[0],
            wind_kw=0.0,
            load_kw=forecast.load_total_pred_kw[0],
            soc_pct=state.soc * 100.0,
            temperature_c=forecast.temperature_c,
            weather_type=forecast.weather_type,
            is_holiday=forecast.is_holiday,
            rated_capacity_kwh=state.usable_capacity_kwh,
            rated_power_kw=st.power_kw,
            charge_eff=st.eta_charge,
            discharge_eff=st.eta_discharge,
            soc_min_hard=st.soc_reserve * 100.0,
            soc_max_hard=st.soc_max * 100.0,
        )
        active = self._dispatcher._evaluate_scenarios(ctx)
        p_kw, _ = self._dispatcher.dispatch(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        active_names = [s.name for s in active]
        return ControlAction(
            p_bess_cmd_kw=float(p_kw),
            flex_ev_target_kw=None,
            strategy_tag="scenario:" + ",".join(active_names[:3]),
            solve_time_ms=elapsed_ms,
            debug_info={"active_scenarios": active_names},
        )
