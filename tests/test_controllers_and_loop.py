"""测试 6 类非电价调度控制器闭环运行、预测消融合理性及 FastAPI 工作台接口。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sim.api import app
from sim.controllers import DEFAULT_BENCHMARK_CONTROLLERS
from sim.forecast_adapter import load_scenario_dataset
from sim.paths import DEFAULT_CONFIG_PATH
from sim.runner import run_benchmark_suite, run_simulation
from sim.schemas import MicrogridConfig


def test_all_six_controllers_run_feasible_24h_closed_loop():
    """验证 6 种控制器同条件下均能闭环求解且满足所有直流潮流与 SOC 物理约束。"""
    cfg = MicrogridConfig.from_json(DEFAULT_CONFIG_PATH)
    ds = load_scenario_dataset(cfg, days=1, load_source="lgbm_synthetic")

    report = run_benchmark_suite(
        config=cfg,
        dataset=ds,
        controller_names=DEFAULT_BENCHMARK_CONTROLLERS,
        primary_forecast_mode="project",
        ablation_controllers=["rolling_milp"],
        ablation_forecast_modes=["oracle", "project", "stress_bias"],
    )

    assert len(report.algorithm_runs) == 6
    by_name = {r.controller_name: r for r in report.algorithm_runs}

    for r in report.algorithm_runs:
        s = r.summary
        assert len(r.steps) == 24
        assert s["max_power_residual_kw"] < 1e-4
        assert s["soc_min_pct"] >= cfg.storage.soc_min * 100.0 - 1e-4
        assert s["soc_max_pct"] <= cfg.storage.soc_max * 100.0 + 1e-4
        assert s["voltage_violation_hours"] == 0

    # 无储能基线必须严格零吞吐
    assert by_name["no_storage"].summary["bess_throughput_kwh"] == 0.0
    assert by_name["no_storage"].summary["soc_end_pct"] == by_name["no_storage"].summary["soc_start_pct"]

    # 有储能的优化策略在供能满足率、失负荷与净效益上应显著优于无储能基线
    assert by_name["rolling_milp"].summary["total_unserved_kwh"] < by_name["no_storage"].summary["total_unserved_kwh"]
    assert by_name["rolling_milp"].summary["adjusted_net_benefit_yuan"] > by_name["no_storage"].summary["adjusted_net_benefit_yuan"]

    # 预测消融：完美预测下 MILP 效益不应差于严重偏置压力场景
    abl = {r.forecast_mode: r for r in report.ablation_runs}
    assert abl["oracle"].summary["adjusted_net_benefit_yuan"] >= abl["stress_bias"].summary["adjusted_net_benefit_yuan"] - 1e-3


def test_fastapi_workbench_endpoints():
    """验证面向网页工作台的 /api/health、/api/catalog、/api/simulate、/api/compare 接口。"""
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    cat = r_cat.json()
    assert len(cat["topology"]["buses"]) == 5
    assert len(cat["controllers"]) == 6

    r_sim = client.post(
        "/api/simulate",
        json={
            "controller_name": "economic_mpc",
            "forecast_mode": "project",
            "load_source": "lgbm_synthetic",
            "days": 1,
        },
    )
    assert r_sim.status_code == 200
    sim_data = r_sim.json()
    assert len(sim_data["timeseries"]["hour"]) == 24
    assert "adjusted_net_benefit_yuan" in sim_data["summary"]

    r_cmp = client.post(
        "/api/compare",
        json={
            "controllers": ["no_storage", "simple_balancing", "rolling_milp"],
            "primary_forecast_mode": "project",
            "ablation_controllers": ["rolling_milp"],
            "ablation_forecast_modes": ["oracle", "project"],
            "days": 1,
        },
    )
    assert r_cmp.status_code == 200
    cmp_data = r_cmp.json()
    assert len(cmp_data["algorithm_comparison"]) == 3
    assert len(cmp_data["forecast_ablation"]) == 2
