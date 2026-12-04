"""统一数据契约定义（兼顾仿真内核、算法注册表与网页工作台 JSON Schema）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class BranchSpec:
    """直流支路参数。"""

    from_bus: str
    to_bus: str
    resistance_ohm: float
    current_limit_a: float = 0.0


@dataclass
class NetworkSettings:
    """5 节点直流网络参数。"""

    base_voltage_kv: float = 0.4
    base_power_kw: float = 1000.0
    voltage_min_pu: float = 0.95
    voltage_max_pu: float = 1.05
    reference_bus: str = "Storage_Bus"
    branches: List[BranchSpec] = field(default_factory=lambda: [
        BranchSpec("Storage_Bus", "Source_Bus", 0.005, 0.0),
        BranchSpec("Storage_Bus", "Load_Base_Bus", 0.005, 0.0),
        BranchSpec("Storage_Bus", "Load_FastEV_Bus", 0.005, 0.0),
        BranchSpec("Storage_Bus", "Load_FlexEV_Bus", 0.005, 0.0),
    ])


@dataclass
class SourceSettings:
    """单绿电综合源参数。"""

    rated_kw: float = 800.0
    mode: str = "combined"  # "combined" (风光合并) | "solar_only" (纯光伏)
    grid_point: int = 1     # 浙江风光包服务区编号 1~5


@dataclass
class StorageSettings:
    """单储能系统参数（默认对齐原仓冻结口径）。"""

    capacity_kwh: float = 2000.0
    power_kw: float = 800.0
    soc_init: float = 0.50
    soh_init: float = 1.00
    soc_min: float = 0.10
    soc_reserve: float = 0.20
    soc_max: float = 0.90
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    c_new_yuan: float = 2_000_000.0
    gamma: float = 1.5e-8
    alpha: float = 1.5
    deg_cost_linear_yuan_per_kwh: float = 0.05


@dataclass
class LoadsSettings:
    """三路异质负载端参数（P1 基础非 EV、P2 高优先级快充、P3 可调节柔性充电）。"""

    base_mean_kw: float = 60.0
    base_profile_mode: str = "diurnal"  # "diurnal" | "constant"
    fast_ev_rated_kw: float = 240.0
    flex_ev_rated_kw: float = 240.0
    fast_ev_share: float = 0.55
    flex_max_defer_ratio: float = 0.50
    flex_max_backlog_hours: float = 3.0


@dataclass
class EconomicsSettings:
    """固定电价与物理代价权重（不含动态电价博弈）。"""

    fixed_ev_price_yuan_per_kwh: float = 1.5
    penalty_curt_yuan_per_kwh: float = 0.2
    penalty_shed_base_yuan_per_kwh: float = 100.0
    penalty_shed_fast_yuan_per_kwh: float = 20.0
    penalty_shed_flex_yuan_per_kwh: float = 4.0
    penalty_defer_flex_yuan_per_kwh: float = 0.3
    penalty_deficit_mpc_yuan_per_kwh: float = 0.8
    credit_surplus_mpc_yuan_per_kwh: float = 0.4


@dataclass
class SimulationSettings:
    """时序滚动与鲁棒参数。"""

    dt_hours: float = 1.0
    horizon_hours: int = 24
    robust_alpha: float = 0.6  # 鲁棒预测融合系数: alpha*pred + (1-alpha)*bound


@dataclass
class MicrogridConfig:
    """1 源 1 储 3 负载微网完整配置。"""

    schema_version: str = "1.0"
    name: str = "expressway_dc_1s1b3l_400v"
    description: str = ""
    network: NetworkSettings = field(default_factory=NetworkSettings)
    source: SourceSettings = field(default_factory=SourceSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    loads: LoadsSettings = field(default_factory=LoadsSettings)
    economics: EconomicsSettings = field(default_factory=EconomicsSettings)
    simulation: SimulationSettings = field(default_factory=SimulationSettings)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MicrogridConfig":
        net_raw = dict(data.get("network", {}))
        branches_raw = net_raw.pop("branches", None)
        branches = (
            [BranchSpec(**b) for b in branches_raw]
            if branches_raw is not None
            else NetworkSettings().branches
        )
        return cls(
            schema_version=data.get("schema_version", "1.0"),
            name=data.get("name", "expressway_dc_1s1b3l_400v"),
            description=data.get("description", ""),
            network=NetworkSettings(**net_raw, branches=branches),
            source=SourceSettings(**data.get("source", {})),
            storage=StorageSettings(**data.get("storage", {})),
            loads=LoadsSettings(**data.get("loads", {})),
            economics=EconomicsSettings(**data.get("economics", {})),
            simulation=SimulationSettings(**data.get("simulation", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "MicrogridConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlantState:
    """物理微网在 t 步决策前可被控制器观测到的真实状态。"""

    step_idx: int
    timestamp: str
    soc: float
    soh: float
    usable_capacity_kwh: float
    flex_backlog_kwh: float


@dataclass
class ForecastSlice:
    """时刻 t 控制器可见的未来 H 步预测窗口（严格不含未来真值）。"""

    timestamp: str
    hour_of_day: int
    date_str: str
    is_holiday: bool
    weather_type: str
    temperature_c: float
    horizon: int
    source_pred_kw: List[float]
    source_lower_kw: List[float]
    source_upper_kw: List[float]
    load_base_pred_kw: List[float]
    load_fast_pred_kw: List[float]
    load_flex_pred_kw: List[float]
    load_ev_upper_kw: List[float]
    load_ev_lower_kw: List[float]

    @property
    def load_total_pred_kw(self) -> List[float]:
        return [
            b + f + x
            for b, f, x in zip(
                self.load_base_pred_kw,
                self.load_fast_pred_kw,
                self.load_flex_pred_kw,
            )
        ]


@dataclass
class ActualStep:
    """时刻 t 物理微网实际发生的源/荷真值（对控制器隐藏，仅执行时生效）。"""

    step_idx: int
    timestamp: str
    hour_of_day: int
    date_str: str
    source_avail_kw: float
    load_base_kw: float
    load_fast_kw: float
    load_flex_kw: float
    is_holiday: bool = False
    weather_type: str = "sunny"
    temperature_c: float = 25.0

    @property
    def load_total_kw(self) -> float:
        return self.load_base_kw + self.load_fast_kw + self.load_flex_kw


@dataclass
class ControlAction:
    """调度控制器输出的单步指令（不含动态电价）。"""

    p_bess_cmd_kw: float                       # 正=放电, 负=充电
    flex_ev_target_kw: Optional[float] = None  # None 表示不主动限幅柔性充电
    bess_enabled: bool = True                  # False 用于无储能基线，物理禁用 BESS
    strategy_tag: str = ""
    solve_time_ms: float = 0.0
    debug_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StepRecord:
    """单小时闭环仿真完整物理记录。"""

    step_idx: int
    timestamp: str
    hour_of_day: int
    # 预测值（决策所见）
    source_pred_kw: float
    load_base_pred_kw: float
    load_fast_pred_kw: float
    load_flex_pred_kw: float
    # 真值（物理发生）
    source_avail_kw: float
    load_base_req_kw: float
    load_fast_req_kw: float
    load_flex_arrival_kw: float
    # 控制指令
    p_bess_cmd_kw: float
    flex_ev_target_kw: Optional[float]
    strategy_tag: str
    solve_time_ms: float
    # 物理执行结果
    source_used_kw: float
    source_curtailed_kw: float
    p_bess_act_kw: float
    load_base_served_kw: float
    load_base_shed_kw: float
    load_fast_served_kw: float
    load_fast_shed_kw: float
    load_flex_served_kw: float
    load_flex_deferred_kwh: float
    load_flex_shed_kw: float
    flex_backlog_end_kwh: float
    # 直流潮流与储能状态
    losses_kw: float
    power_residual_kw: float
    soc_start: float
    soc_end: float
    soh: float
    voltage_pu: Dict[str, float]
    vmin_pu: float
    vmax_pu: float
    voltage_feasible: bool
    branch_currents_a: Dict[str, float]
    branch_losses_kw: Dict[str, float]
    max_branch_current_a: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioDataset:
    """完整场景数据集（含源/荷真值、多模式预测、口径元数据与预测精度评估）。"""

    scenario_id: str
    label: str
    total_hours: int
    actuals: List[ActualStep]
    forecasts_by_mode: Dict[str, Dict[str, List[float]]]
    forecast_metrics: Dict[str, Dict[str, Any]]
    meta: Dict[str, Any]


@dataclass
class SimulationResult:
    """单次（算法 × 预测模式）完整闭环仿真结果。"""

    run_id: str
    controller_name: str
    controller_label: str
    forecast_mode: str
    scenario_id: str
    meta: Dict[str, Any]
    topology: Dict[str, Any]
    forecast_metrics: Dict[str, Any]
    steps: List[StepRecord]
    summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "controller_name": self.controller_name,
            "controller_label": self.controller_label,
            "forecast_mode": self.forecast_mode,
            "scenario_id": self.scenario_id,
            "meta": self.meta,
            "topology": self.topology,
            "forecast_metrics": self.forecast_metrics,
            "summary": self.summary,
            "steps": [s.to_dict() for s in self.steps],
        }
