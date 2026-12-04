r"""一键运行 1 源 1 储 3 负载直流微网预测与调度闭环对比基准实验。

示例：
    .\microgrid_sim\.venv\Scripts\python.exe microgrid_sim\scripts\run_benchmark.py --days 1 --export-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from sim.controllers import DEFAULT_BENCHMARK_CONTROLLERS  # noqa: E402
from sim.exporter import export_benchmark_artifacts  # noqa: E402
from sim.forecast_adapter import load_scenario_dataset  # noqa: E402
from sim.paths import DEFAULT_CONFIG_PATH, OUTPUTS_DIR  # noqa: E402
from sim.runner import run_benchmark_suite  # noqa: E402
from sim.schemas import MicrogridConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="高速服务区 1 源 1 储 3 负载微网预测与调度算法闭环对比脚本"
    )
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--days", type=int, default=1, help="连续仿真天数（默认 1 天=24h）")
    parser.add_argument(
        "--load-source",
        type=str,
        default="lgbm_synthetic",
        choices=["lgbm_synthetic", "calibrated_real"],
        help="荷侧数据轨（项目主轨 lgbm_synthetic 或真实交易外验轨 calibrated_real）",
    )
    parser.add_argument(
        "--source-mode",
        type=str,
        default=None,
        choices=["combined", "solar_only"],
        help="覆盖配置中的绿电源模式（风光合并或纯光伏）",
    )
    parser.add_argument("--grid-point", type=int, default=None, help="浙江风光包服务区 1~5")
    parser.add_argument("--source-date", type=str, default=None, help="源侧起始日期 YYYY-MM-DD")
    parser.add_argument("--load-date", type=str, default=None, help="荷侧起始日期 YYYY-MM-DD")
    parser.add_argument("--soc-init", type=float, default=None, help="储能初始 SOC (0.1~0.9)")
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=list(DEFAULT_BENCHMARK_CONTROLLERS),
        help="参与横向对比的调度控制器列表",
    )
    parser.add_argument("--output", type=str, default=str(OUTPUTS_DIR))
    parser.add_argument("--export-plots", action="store_true", help="是否导出中文对比图表 PNG")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = MicrogridConfig.from_json(args.config)
    if args.source_mode is not None:
        cfg.source.mode = args.source_mode
    if args.grid_point is not None:
        cfg.source.grid_point = args.grid_point
    if args.soc_init is not None:
        cfg.storage.soc_init = args.soc_init

    scenario_id = f"{args.load_source}_{cfg.source.mode}_{args.days}d"
    dataset = load_scenario_dataset(
        config=cfg,
        days=args.days,
        load_source=args.load_source,
        source_start_date=args.source_date,
        load_start_date=args.load_date,
        scenario_id=scenario_id,
        label=f"{args.days}日高速服务区 1源1储3负载验证场景 ({args.load_source})",
    )

    print("=" * 86)
    print(f"场景: {dataset.label}")
    print(f"口径说明: {dataset.meta['cross_region_disclosure']}")
    print(
        f"源侧: {dataset.meta['source_meta']['service_area']} ({dataset.meta['source_meta']['source_start_date']}), "
        f"模型={dataset.meta['source_meta']['source_models']}, 缩放系数={dataset.meta['source_meta']['source_scale_factor']}"
    )
    print(
        f"荷侧: {dataset.meta['load_meta']['load_model']} ({dataset.meta['load_meta']['load_start_date']}), "
        f"来源={dataset.meta['load_meta']['load_model_source']}, 缩放系数={dataset.meta['load_meta']['load_scale_factor']}"
    )
    print("-" * 86)
    print("预测精度评估 (仿真主区间):")
    for fmode in ("project", "naive", "stress_bias"):
        fm = dataset.forecast_metrics[fmode]
        print(
            f"  [{fmode:<11}] 源侧 MAE={fm['source']['mae_kw']:6.2f} kW, nRMSE={fm['source']['nrmse_pct']:5.2f}%, R2={fm['source']['r2']:6.3f} | "
            f"EV荷侧 MAE={fm['ev_load']['mae_kw']:6.2f} kW, nRMSE={fm['ev_load']['nrmse_pct']:5.2f}%, R2={fm['ev_load']['r2']:6.3f}"
        )

    report = run_benchmark_suite(
        config=cfg,
        dataset=dataset,
        controller_names=args.controllers,
        primary_forecast_mode="project",
    )

    print("-" * 86)
    print("【一】6 类调度算法同条件闭环横向对比 (forecast_mode = project):")
    header = (
        f"{'算法':<18} {'满足率%':>7} {'P1/P2/P3%':>17} {'失负荷kWh':>9} "
        f"{'弃电kWh':>8} {'网损kWh':>7} {'老化元':>7} {'终SOC%':>7} {'校正净效元':>10}"
    )
    print(header)
    for r in report.algorithm_runs:
        s = r.summary
        p123 = f"{s['base_service_rate_pct']:.0f}/{s['fast_service_rate_pct']:.0f}/{s['flex_service_rate_pct']:.0f}"
        print(
            f"{r.controller_name:<18} {s['overall_service_rate_pct']:>7.2f} {p123:>17} "
            f"{s['total_unserved_kwh']:>9.2f} {s['source_curtailed_kwh']:>8.2f} "
            f"{s['total_losses_kwh']:>7.2f} {s['cost_battery_aging_yuan']:>7.1f} "
            f"{s['soc_end_pct']:>7.2f} {s['adjusted_net_benefit_yuan']:>10.1f}"
        )

    print("-" * 86)
    print("【二】预测模式消融对比 (Oracle vs Project vs Naive vs StressBias):")
    print(f"{'算法':<15} {'预测模式':<12} {'满足率%':>8} {'失负荷kWh':>10} {'弃电kWh':>9} {'老化元':>8} {'校正净效元':>11}")
    for r in report.ablation_runs:
        s = r.summary
        print(
            f"{r.controller_name:<15} {r.forecast_mode:<12} {s['overall_service_rate_pct']:>8.2f} "
            f"{s['total_unserved_kwh']:>10.2f} {s['source_curtailed_kwh']:>9.2f} "
            f"{s['cost_battery_aging_yuan']:>8.1f} {s['adjusted_net_benefit_yuan']:>11.1f}"
        )

    out_dir = Path(args.output) / scenario_id
    written = export_benchmark_artifacts(
        report=report,
        dataset=dataset,
        output_dir=out_dir,
        export_plots=args.export_plots,
    )
    print("=" * 86)
    print(f"产物已导出至: {out_dir}")
    for k, path in written.items():
        print(f"  - {k}: {path}")


if __name__ == "__main__":
    main()
