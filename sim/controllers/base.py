"""调度控制器统一抽象基类（非电价功率/能量调度契约）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from sim.schemas import ControlAction, ForecastSlice, MicrogridConfig, PlantState


class DispatchController(ABC):
    """所有可对比调度算法的统一抽象基类。"""

    name: str = "base"
    label: str = "基类控制器"
    description: str = ""
    uses_forecast: bool = False
    uses_interval: bool = False

    def __init__(self, config: MicrogridConfig):
        self.config = config

    def reset(self, config: MicrogridConfig | None = None) -> None:
        """在每次仿真开始前重置内部状态。"""
        if config is not None:
            self.config = config

    @abstractmethod
    def decide(self, state: PlantState, forecast: ForecastSlice) -> ControlAction:
        """基于当前真实状态与未来预测窗口输出本步控制指令。"""

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "uses_forecast": self.uses_forecast,
            "uses_interval": self.uses_interval,
        }
