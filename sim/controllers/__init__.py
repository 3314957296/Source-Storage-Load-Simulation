"""非电价调度控制器注册表与工厂函数。"""

from __future__ import annotations

from typing import Dict, List, Type

from sim.controllers.base import DispatchController
from sim.controllers.mpc_adapter import EconomicMPCController, RobustIntervalMPCController
from sim.controllers.no_storage import NoStorageController
from sim.controllers.rolling_milp import RollingMILPController
from sim.controllers.rule_strategies import (
    ScenarioRulesController,
    SimpleBalancingController,
)
from sim.schemas import MicrogridConfig

CONTROLLER_REGISTRY: Dict[str, Type[DispatchController]] = {
    NoStorageController.name: NoStorageController,
    SimpleBalancingController.name: SimpleBalancingController,
    ScenarioRulesController.name: ScenarioRulesController,
    EconomicMPCController.name: EconomicMPCController,
    RobustIntervalMPCController.name: RobustIntervalMPCController,
    RollingMILPController.name: RollingMILPController,
}

DEFAULT_BENCHMARK_CONTROLLERS: List[str] = [
    "no_storage",
    "simple_balancing",
    "scenario_rules",
    "economic_mpc",
    "robust_mpc",
    "rolling_milp",
]


def create_controller(name: str, config: MicrogridConfig) -> DispatchController:
    """按注册名称创建调度控制器实例。"""
    if name not in CONTROLLER_REGISTRY:
        raise ValueError(
            f"未知控制器 '{name}'，可选: {list(CONTROLLER_REGISTRY.keys())}"
        )
    return CONTROLLER_REGISTRY[name](config)


def list_controllers_metadata(config: MicrogridConfig) -> List[Dict]:
    """返回所有已注册控制器的元数据列表（供网页工作台下拉框展示）。"""
    return [cls(config).metadata() for cls in CONTROLLER_REGISTRY.values()]
