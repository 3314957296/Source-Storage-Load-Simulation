"""基线 0：无储能纯绿电直供控制器。"""

from __future__ import annotations

from sim.controllers.base import DispatchController
from sim.schemas import ControlAction, ForecastSlice, PlantState


class NoStorageController(DispatchController):
    """不使用储能且不对柔性充电主动限幅，作为评估储能与调度价值的基准。"""

    name = "no_storage"
    label = "无储能基线"
    description = "储能功率恒为 0，仅靠绿电直供三路负载，缺口按 P3→P2→P1 物理切负荷。"
    uses_forecast = False
    uses_interval = False

    def decide(self, state: PlantState, forecast: ForecastSlice) -> ControlAction:
        return ControlAction(
            p_bess_cmd_kw=0.0,
            flex_ev_target_kw=None,
            bess_enabled=False,
            strategy_tag="no_storage",
            solve_time_ms=0.0,
        )
