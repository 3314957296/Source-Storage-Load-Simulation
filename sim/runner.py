"""闭环仿真执行与多算法/多预测模式基准对比编排引擎。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from sim.controllers import DEFAULT_BENCHMARK_CONTROLLERS, create_controller
from sim.forecast_adapter import slice_forecast_window
from sim.metrics import summarize_simulation
from sim.plant import FiveBusDCMicrogridPlant
from sim.schemas import MicrogridConfig, ScenarioDataset, SimulationResult


@dataclass
class BenchmarkReport:
    """一次完整基准实验的聚合结果（算法横向对比 + 预测价值消融）。"""

    scenario_id: str
    scenario_label: str
    meta: Dict
    topology: Dict
    forecast_metrics: Dict
    algorithm_runs: List[SimulationResult]
    ablation_runs: List[SimulationResult]


def run_simulation(
    config: MicrogridConfig,
    dataset: ScenarioDataset,
    controller_name: str,
    forecast_mode: str = "project",
) -> SimulationResult:
    """在统一 5 节点直流微网底座上执行单次（预测驱动→真值执行）闭环仿真。"""
    plant = FiveBusDCMicrogridPlant(config)
    plant.reset()

    controller = create_controller(controller_name, config)
    controller.reset(config)

    horizon = int(config.simulation.horizon_hours)
    dt = float(config.simulation.dt_hours)
    steps = []
    daily_aging_records = []

    day_socs: List[float] = [plant.soc_state.soc]
    day_powers: List[float] = []

    for t in range(dataset.total_hours):
        actual = dataset.actuals[t]
        state = plant.get_state(actual.timestamp)
        forecast = slice_forecast_window(
            dataset=dataset,
            forecast_mode=forecast_mode,
            step_idx=t,
            horizon=horizon,
        )
        action = controller.decide(state, forecast)
        rec = plant.step(
            actual=actual,
            action=action,
            forecast_snapshot=(
                forecast.source_pred_kw[0],
                forecast.load_base_pred_kw[0],
                forecast.load_fast_pred_kw[0],
                forecast.load_flex_pred_kw[0],
            ),
            dt_hours=dt,
        )
        steps.append(rec)
        day_socs.append(rec.soc_end)
        day_powers.append(rec.p_bess_act_kw)

        # 每满 24h 或仿真结束时结算一次电池日老化并更新 SOH
        if (t + 1) % 24 == 0 or t == dataset.total_hours - 1:
            aging = plant.apply_daily_aging(day_socs, day_powers)
            daily_aging_records.append(aging)
            day_socs = [plant.soc_state.soc]
            day_powers = []

    summary = summarize_simulation(config, steps, daily_aging_records)
    run_id = f"{dataset.scenario_id}__{controller_name}__{forecast_mode}"
    return SimulationResult(
        run_id=run_id,
        controller_name=controller.name,
        controller_label=controller.label,
        forecast_mode=forecast_mode,
        scenario_id=dataset.scenario_id,
        meta={
            **dataset.meta,
            "controller": controller.metadata(),
            "forecast_mode": forecast_mode,
            "config_name": config.name,
        },
        topology=plant.topology_metadata(),
        forecast_metrics=dataset.forecast_metrics[forecast_mode],
        steps=steps,
        summary=summary,
    )


def run_benchmark_suite(
    config: MicrogridConfig,
    dataset: ScenarioDataset,
    controller_names: Optional[List[str]] = None,
    primary_forecast_mode: str = "project",
    ablation_controllers: Optional[List[str]] = None,
    ablation_forecast_modes: Optional[List[str]] = None,
) -> BenchmarkReport:
    """在完全一致的边界条件下执行多调度算法横向对比 + 预测误差消融对比。"""
    ctrls = controller_names or list(DEFAULT_BENCHMARK_CONTROLLERS)
    abl_ctrls = ablation_controllers or ["economic_mpc", "robust_mpc", "rolling_milp"]
    abl_modes = ablation_forecast_modes or ["oracle", "project", "naive", "stress_bias"]

    algorithm_runs: List[SimulationResult] = []
    cache: Dict[tuple, SimulationResult] = {}

    for cname in ctrls:
        res = run_simulation(config, dataset, cname, forecast_mode=primary_forecast_mode)
        algorithm_runs.append(res)
        cache[(cname, primary_forecast_mode)] = res

    ablation_runs: List[SimulationResult] = []
    for cname in abl_ctrls:
        for fmode in abl_modes:
            key = (cname, fmode)
            if key in cache:
                ablation_runs.append(cache[key])
            else:
                res = run_simulation(config, dataset, cname, forecast_mode=fmode)
                cache[key] = res
                ablation_runs.append(res)

    topology = algorithm_runs[0].topology if algorithm_runs else FiveBusDCMicrogridPlant(config).topology_metadata()
    return BenchmarkReport(
        scenario_id=dataset.scenario_id,
        scenario_label=dataset.label,
        meta=dataset.meta,
        topology=topology,
        forecast_metrics=dataset.forecast_metrics,
        algorithm_runs=algorithm_runs,
        ablation_runs=ablation_runs,
    )
