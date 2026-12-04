"""面向网页工作台的轻量化 FastAPI 服务接口。

支持本地网页大屏/控制台实时查询可用场景与调度算法、在线调整微网与储能参数、
运行单次闭环仿真或同条件横向对比多套算法。
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from sim.controllers import (
    CONTROLLER_REGISTRY,
    DEFAULT_BENCHMARK_CONTROLLERS,
    list_controllers_metadata,
)
from sim.exporter import _steps_to_compact_timeseries, build_workbench_payload
from sim.forecast_adapter import load_scenario_dataset
from sim.paths import DEFAULT_CONFIG_PATH
from sim.plant import FiveBusDCMicrogridPlant
from sim.runner import run_benchmark_suite, run_simulation
from sim.schemas import MicrogridConfig

app = FastAPI(
    title="高速服务区 1 源 1 储 3 负载微网仿真工作台 API",
    version="1.0.0",
    description="提供非电价功率调度算法横向对比与预测误差闭环验证接口。",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConfigOverrides(BaseModel):
    """网页工作台允许实时覆写的常见微网参数。"""

    source_rated_kw: Optional[float] = Field(None, gt=0)
    source_mode: Optional[str] = Field(None, pattern="^(combined|solar_only)$")
    grid_point: Optional[int] = Field(None, ge=1, le=5)
    storage_capacity_kwh: Optional[float] = Field(None, gt=0)
    storage_power_kw: Optional[float] = Field(None, gt=0)
    soc_init: Optional[float] = Field(None, ge=0.1, le=0.9)
    soc_reserve: Optional[float] = Field(None, ge=0.1, le=0.5)
    fast_ev_share: Optional[float] = Field(None, ge=0.1, le=0.9)
    base_mean_kw: Optional[float] = Field(None, ge=0.0)


class SimulateRequest(BaseModel):
    controller_name: str = "rolling_milp"
    forecast_mode: str = Field("project", pattern="^(oracle|project|naive|stress_bias)$")
    load_source: str = Field("lgbm_synthetic", pattern="^(lgbm_synthetic|calibrated_real)$")
    days: int = Field(1, ge=1, le=7)
    source_start_date: Optional[str] = None
    load_start_date: Optional[str] = None
    overrides: Optional[ConfigOverrides] = None


class CompareRequest(BaseModel):
    controllers: List[str] = Field(default_factory=lambda: list(DEFAULT_BENCHMARK_CONTROLLERS))
    primary_forecast_mode: str = Field("project", pattern="^(oracle|project|naive|stress_bias)$")
    ablation_controllers: List[str] = Field(
        default_factory=lambda: ["economic_mpc", "robust_mpc", "rolling_milp"]
    )
    ablation_forecast_modes: List[str] = Field(
        default_factory=lambda: ["oracle", "project", "naive", "stress_bias"]
    )
    load_source: str = Field("lgbm_synthetic", pattern="^(lgbm_synthetic|calibrated_real)$")
    days: int = Field(1, ge=1, le=7)
    source_start_date: Optional[str] = None
    load_start_date: Optional[str] = None
    overrides: Optional[ConfigOverrides] = None


def _apply_overrides(base: MicrogridConfig, ov: Optional[ConfigOverrides]) -> MicrogridConfig:
    cfg = deepcopy(base)
    if ov is None:
        return cfg
    if ov.source_rated_kw is not None:
        cfg.source.rated_kw = ov.source_rated_kw
    if ov.source_mode is not None:
        cfg.source.mode = ov.source_mode
    if ov.grid_point is not None:
        cfg.source.grid_point = ov.grid_point
    if ov.storage_capacity_kwh is not None:
        cfg.storage.capacity_kwh = ov.storage_capacity_kwh
    if ov.storage_power_kw is not None:
        cfg.storage.power_kw = ov.storage_power_kw
    if ov.soc_init is not None:
        cfg.storage.soc_init = ov.soc_init
    if ov.soc_reserve is not None:
        cfg.storage.soc_reserve = ov.soc_reserve
    if ov.fast_ev_share is not None:
        cfg.loads.fast_ev_share = ov.fast_ev_share
    if ov.base_mean_kw is not None:
        cfg.loads.base_mean_kw = ov.base_mean_kw
    return cfg


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/catalog")
def catalog() -> Dict[str, Any]:
    cfg = MicrogridConfig.from_json(DEFAULT_CONFIG_PATH)
    plant = FiveBusDCMicrogridPlant(cfg)
    return {
        "default_config": cfg.to_dict(),
        "topology": plant.topology_metadata(),
        "controllers": list_controllers_metadata(cfg),
        "forecast_modes": [
            {"id": "oracle", "label": "完美预测 (理论上界)"},
            {"id": "project", "label": "项目预测模型 (源风光+荷LightGBM)"},
            {"id": "naive", "label": "朴素昨日同期基线 (Naive)"},
            {"id": "stress_bias", "label": "偏置压力场景 (+20%源/-15%荷)"},
        ],
        "load_sources": [
            {"id": "lgbm_synthetic", "label": "项目主轨: 广东30站测试集 + LightGBM"},
            {"id": "calibrated_real", "label": "外验轨: 真实高速服务区交易标定"},
        ],
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> Dict[str, Any]:
    if req.controller_name not in CONTROLLER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"未知控制器: {req.controller_name}")
    cfg = _apply_overrides(MicrogridConfig.from_json(DEFAULT_CONFIG_PATH), req.overrides)
    try:
        dataset = load_scenario_dataset(
            config=cfg,
            days=req.days,
            load_source=req.load_source,
            source_start_date=req.source_start_date,
            load_start_date=req.load_start_date,
        )
        res = run_simulation(cfg, dataset, req.controller_name, forecast_mode=req.forecast_mode)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "run_id": res.run_id,
        "controller_name": res.controller_name,
        "controller_label": res.controller_label,
        "forecast_mode": res.forecast_mode,
        "meta": res.meta,
        "topology": res.topology,
        "forecast_metrics": res.forecast_metrics,
        "summary": res.summary,
        "timeseries": _steps_to_compact_timeseries(res),
    }


@app.post("/api/compare")
def compare(req: CompareRequest) -> Dict[str, Any]:
    invalid = [c for c in req.controllers if c not in CONTROLLER_REGISTRY]
    if invalid:
        raise HTTPException(status_code=400, detail=f"存在未知控制器: {invalid}")
    cfg = _apply_overrides(MicrogridConfig.from_json(DEFAULT_CONFIG_PATH), req.overrides)
    try:
        dataset = load_scenario_dataset(
            config=cfg,
            days=req.days,
            load_source=req.load_source,
            source_start_date=req.source_start_date,
            load_start_date=req.load_start_date,
        )
        report = run_benchmark_suite(
            config=cfg,
            dataset=dataset,
            controller_names=req.controllers,
            primary_forecast_mode=req.primary_forecast_mode,
            ablation_controllers=req.ablation_controllers,
            ablation_forecast_modes=req.ablation_forecast_modes,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return build_workbench_payload(report, dataset)
