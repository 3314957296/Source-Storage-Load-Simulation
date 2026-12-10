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
from sim.corridor import (
    CorridorSettings,
    default_service_areas,
    simulate_corridor,
)
from sim.exporter import _steps_to_compact_timeseries, build_workbench_payload
from sim.forecast_adapter import load_scenario_dataset
from sim.paths import DEFAULT_CONFIG_PATH
from sim.plant import FiveBusDCMicrogridPlant
from sim.runner import run_benchmark_suite, run_simulation
from sim.schemas import MicrogridConfig
from sim.sil import get_session, start_session, status_payload, stop_session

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


class CorridorRequest(BaseModel):
    """走廊空间模型参数：充电桩规模、站间距离与联络线口径。"""

    piles: Optional[Dict[str, int]] = None
    km: Optional[Dict[str, float]] = None
    transfer_enabled: bool = True
    line_voltage_kv: float = Field(10.0, gt=0.0)
    resistance_ohm_per_km: float = Field(0.045, gt=0.0)
    line_rating_kw: float = Field(1200.0, gt=0.0)
    source_scale: float = Field(1.0, ge=0.0)
    storage_scale: float = Field(1.0, ge=0.0)
    ev_simultaneity: float = Field(0.35, ge=0.0, le=1.0)


class SilStartRequest(BaseModel):
    """启动一次软件在环（SIL）闭环会话。"""

    controller_name: str = "rolling_milp"
    forecast_mode: str = Field("project", pattern="^(oracle|project|naive|stress_bias)$")
    load_source: str = Field("lgbm_synthetic", pattern="^(lgbm_synthetic|calibrated_real)$")
    days: int = Field(1, ge=1, le=7)
    speed: float = Field(1800.0, gt=0.0, le=86400.0)
    modbus_port: int = Field(15020, ge=1024, le=65535)
    overrides: Optional[ConfigOverrides] = None


class SilModeRequest(BaseModel):
    external: bool = True


class SilCommandRequest(BaseModel):
    p_bess_kw: float = 0.0
    flex_target_kw: Optional[float] = None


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


def _run_corridor(req: CorridorRequest) -> Dict[str, Any]:
    """按请求参数装配走廊模型，并给出“无互济”基线用于对照。"""
    stations = default_service_areas()
    for st in stations:
        if req.piles and st.id in req.piles:
            st.piles = max(0, int(req.piles[st.id]))
        if req.km and st.id in req.km:
            st.km = float(req.km[st.id])
        st.source_kw = st.source_kw * req.source_scale
        st.storage_kwh = st.storage_kwh * req.storage_scale
        st.storage_kw = st.storage_kw * req.storage_scale

    settings = CorridorSettings(
        transfer_enabled=req.transfer_enabled,
        line_voltage_kv=req.line_voltage_kv,
        resistance_ohm_per_km=req.resistance_ohm_per_km,
        line_rating_kw=req.line_rating_kw,
        ev_simultaneity=req.ev_simultaneity,
    )
    result = simulate_corridor(stations, settings)

    baseline_settings = CorridorSettings(
        transfer_enabled=False,
        line_voltage_kv=req.line_voltage_kv,
        resistance_ohm_per_km=req.resistance_ohm_per_km,
        line_rating_kw=req.line_rating_kw,
        ev_simultaneity=req.ev_simultaneity,
    )
    baseline = simulate_corridor(stations, baseline_settings)
    result["baseline"] = baseline["totals"]

    with_unmet = result["totals"]["unmet_kwh"]
    without_unmet = baseline["totals"]["unmet_kwh"]
    result["improvement"] = {
        "unmet_reduction": round(
            1.0 - with_unmet / without_unmet, 4
        ) if without_unmet > 1e-9 else 0.0,
        "self_sufficiency_gain": round(
            result["totals"]["self_sufficiency"] - baseline["totals"]["self_sufficiency"], 4
        ),
        "loss_rate_on_transfer": round(
            result["totals"]["corridor_loss_kwh"]
            / (result["totals"]["transfer_kwh"] + 1e-9), 4
        ),
    }
    return result


@app.get("/api/corridor")
def corridor_default() -> Dict[str, Any]:
    return _run_corridor(CorridorRequest())


@app.post("/api/corridor/simulate")
def corridor_simulate(req: CorridorRequest) -> Dict[str, Any]:
    return _run_corridor(req)


@app.post("/api/sil/start")
def sil_start(req: SilStartRequest) -> Dict[str, Any]:
    if req.controller_name not in CONTROLLER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"未知控制器: {req.controller_name}")
    cfg = _apply_overrides(MicrogridConfig.from_json(DEFAULT_CONFIG_PATH), req.overrides)
    try:
        dataset = load_scenario_dataset(
            config=cfg,
            days=req.days,
            load_source=req.load_source,
        )
        session = start_session(
            config=cfg,
            dataset=dataset,
            controller_name=req.controller_name,
            forecast_mode=req.forecast_mode,
            speed=req.speed,
            modbus_port=req.modbus_port,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return session.snapshot()


@app.post("/api/sil/stop")
def sil_stop() -> Dict[str, Any]:
    stop_session()
    return {"active": False}


@app.get("/api/sil/status")
def sil_status() -> Dict[str, Any]:
    return status_payload()


@app.post("/api/sil/mode")
def sil_mode(req: SilModeRequest) -> Dict[str, Any]:
    session = get_session()
    if session is None:
        raise HTTPException(status_code=404, detail="当前没有运行中的 SIL 会话")
    session.set_mode(req.external)
    return session.snapshot()


@app.post("/api/sil/command")
def sil_command(req: SilCommandRequest) -> Dict[str, Any]:
    session = get_session()
    if session is None:
        raise HTTPException(status_code=404, detail="当前没有运行中的 SIL 会话")
    session.set_command(req.p_bess_kw, req.flex_target_kw)
    return session.snapshot()
