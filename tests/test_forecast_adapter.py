"""测试源荷预测与真值数据适配器（防泄漏、口径缩放元数据与双轨加载）。"""

from __future__ import annotations

import math

from sim.forecast_adapter import load_scenario_dataset, slice_forecast_window
from sim.paths import DEFAULT_CONFIG_PATH
from sim.schemas import MicrogridConfig


def test_lgbm_synthetic_scenario_loads_cleanly_without_leakage():
    """主轨：浙江风光预测包 + 广东测试集 LightGBM 预测完整对齐且存在真实误差。"""
    cfg = MicrogridConfig.from_json(DEFAULT_CONFIG_PATH)
    ds = load_scenario_dataset(cfg, days=1, load_source="lgbm_synthetic")

    assert ds.total_hours == 24
    assert len(ds.actuals) == 24
    assert set(ds.forecasts_by_mode.keys()) == {"oracle", "project", "naive", "stress_bias"}

    # 检查无 NaN/负值，且三路拆分守恒
    for a in ds.actuals:
        assert a.source_avail_kw >= 0.0
        assert a.load_base_kw >= 0.0
        assert a.load_fast_kw >= 0.0
        assert a.load_flex_kw >= 0.0

    # Oracle 误差应严格为 0；Project 应存在真实非零预测误差（防数据泄漏）
    assert ds.forecast_metrics["oracle"]["source"]["mae_kw"] == 0.0
    assert ds.forecast_metrics["oracle"]["ev_load"]["mae_kw"] == 0.0
    assert ds.forecast_metrics["project"]["source"]["mae_kw"] > 0.0
    assert ds.forecast_metrics["project"]["ev_load"]["mae_kw"] > 0.0

    # 校验口径披露与缩放系数元数据
    assert ds.meta["source_meta"]["source_scale_factor"] > 0.0
    assert ds.meta["load_meta"]["load_scale_factor"] > 0.0
    assert "浙江" in ds.meta["cross_region_disclosure"]

    # 滚动窗口切片长度严格等于 horizon
    sl = slice_forecast_window(ds, "project", step_idx=23, horizon=24)
    assert len(sl.source_pred_kw) == 24
    assert len(sl.load_total_pred_kw) == 24
    assert math.isclose(
        sl.load_total_pred_kw[0],
        sl.load_base_pred_kw[0] + sl.load_fast_pred_kw[0] + sl.load_flex_pred_kw[0],
        abs_tol=1e-9,
    )


def test_calibrated_real_ev_external_validation_track():
    """外验轨：真实高速服务区交易标定数据与滚动预测可正常加载。"""
    cfg = MicrogridConfig.from_json(DEFAULT_CONFIG_PATH)
    ds = load_scenario_dataset(cfg, days=1, load_source="calibrated_real")

    assert ds.total_hours == 24
    assert ds.forecast_metrics["project"]["ev_load"]["mae_kw"] > 0.0
    assert "Charging_Data.csv" in ds.meta["load_meta"]["load_dataset"]


def test_standalone_assets_resolve_inside_repo():
    """确保协作者独立克隆本仓库时，核心源码与数据全部解析自本仓库内部。"""
    from sim.paths import (
        SIM_ROOT,
        resolve_dispatch_root,
        resolve_load_synthetic_csv_path,
        resolve_models_dir,
        resolve_real_ev_prebuilt_paths,
        resolve_source_csv_path,
    )

    sim_root_resolved = SIM_ROOT.resolve()
    assert sim_root_resolved in resolve_dispatch_root().resolve().parents
    assert sim_root_resolved in resolve_source_csv_path().resolve().parents
    assert sim_root_resolved in resolve_load_synthetic_csv_path().resolve().parents
    models_dir = resolve_models_dir()
    assert models_dir is not None and sim_root_resolved in models_dir.resolve().parents
    real_csv, real_meta = resolve_real_ev_prebuilt_paths("expressway_service_district_c")
    assert real_csv.exists() and real_meta.exists()

