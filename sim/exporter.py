"""标准化结果导出器（面向网页工作台 JSON、复核 CSV 及中文对比图 PNG）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim.runner import BenchmarkReport
from sim.schemas import ScenarioDataset, SimulationResult

matplotlib.use("Agg")


def _configure_chinese_font() -> None:
    """配置 Windows/跨平台中文无乱码字体。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _steps_to_compact_timeseries(result: SimulationResult) -> Dict[str, Any]:
    """将逐时 StepRecord 压缩为前端 ECharts/Plotly 直接消费的列式数组。"""
    steps = result.steps
    buses = list(steps[0].voltage_pu.keys()) if steps else []
    branches = list(steps[0].branch_currents_a.keys()) if steps else []
    return {
        "step_idx": [s.step_idx for s in steps],
        "timestamp": [s.timestamp for s in steps],
        "hour": [s.hour_of_day for s in steps],
        "source_pred_kw": [round(s.source_pred_kw, 2) for s in steps],
        "source_avail_kw": [round(s.source_avail_kw, 2) for s in steps],
        "source_used_kw": [round(s.source_used_kw, 2) for s in steps],
        "source_curtailed_kw": [round(s.source_curtailed_kw, 2) for s in steps],
        "p_bess_cmd_kw": [round(s.p_bess_cmd_kw, 2) for s in steps],
        "p_bess_act_kw": [round(s.p_bess_act_kw, 2) for s in steps],
        "soc_pct": [round(s.soc_end * 100.0, 2) for s in steps],
        "load_base_req_kw": [round(s.load_base_req_kw, 2) for s in steps],
        "load_base_served_kw": [round(s.load_base_served_kw, 2) for s in steps],
        "load_base_shed_kw": [round(s.load_base_shed_kw, 2) for s in steps],
        "load_fast_req_kw": [round(s.load_fast_req_kw, 2) for s in steps],
        "load_fast_served_kw": [round(s.load_fast_served_kw, 2) for s in steps],
        "load_fast_shed_kw": [round(s.load_fast_shed_kw, 2) for s in steps],
        "load_flex_arrival_kw": [round(s.load_flex_arrival_kw, 2) for s in steps],
        "load_flex_served_kw": [round(s.load_flex_served_kw, 2) for s in steps],
        "load_flex_shed_kw": [round(s.load_flex_shed_kw, 2) for s in steps],
        "flex_backlog_end_kwh": [round(s.flex_backlog_end_kwh, 2) for s in steps],
        "losses_kw": [round(s.losses_kw, 3) for s in steps],
        "power_residual_kw": [round(s.power_residual_kw, 7) for s in steps],
        "vmin_pu": [round(s.vmin_pu, 5) for s in steps],
        "vmax_pu": [round(s.vmax_pu, 5) for s in steps],
        "voltage_by_bus_pu": {
            b: [round(s.voltage_pu[b], 5) for s in steps] for b in buses
        },
        "current_by_branch_a": {
            br: [round(s.branch_currents_a[br], 2) for s in steps] for br in branches
        },
        "strategy_tag": [s.strategy_tag for s in steps],
    }


def build_workbench_payload(
    report: BenchmarkReport,
    dataset: ScenarioDataset,
) -> Dict[str, Any]:
    """构建面向网页工作台的一体化 JSON 数据包。"""
    n = dataset.total_hours
    proj = dataset.forecasts_by_mode["project"]
    naive = dataset.forecasts_by_mode["naive"]
    actuals = dataset.actuals

    return {
        "schema_version": "1.0",
        "meta": report.meta,
        "topology": report.topology,
        "forecast_metrics": report.forecast_metrics,
        "forecast_series": {
            "timestamp": [a.timestamp for a in actuals],
            "hour": [a.hour_of_day for a in actuals],
            "source_actual_kw": [round(a.source_avail_kw, 2) for a in actuals],
            "source_project_pred_kw": [round(v, 2) for v in proj["source_pred_kw"][:n]],
            "source_project_lower_kw": [round(v, 2) for v in proj["source_lower_kw"][:n]],
            "source_project_upper_kw": [round(v, 2) for v in proj["source_upper_kw"][:n]],
            "source_naive_pred_kw": [round(v, 2) for v in naive["source_pred_kw"][:n]],
            "ev_actual_kw": [round(a.load_fast_kw + a.load_flex_kw, 2) for a in actuals],
            "ev_project_pred_kw": [
                round(proj["load_fast_pred_kw"][t] + proj["load_flex_pred_kw"][t], 2)
                for t in range(n)
            ],
            "ev_project_lower_kw": [round(v, 2) for v in proj["load_ev_lower_kw"][:n]],
            "ev_project_upper_kw": [round(v, 2) for v in proj["load_ev_upper_kw"][:n]],
            "ev_naive_pred_kw": [
                round(naive["load_fast_pred_kw"][t] + naive["load_flex_pred_kw"][t], 2)
                for t in range(n)
            ],
            "base_actual_kw": [round(a.load_base_kw, 2) for a in actuals],
            "fast_actual_kw": [round(a.load_fast_kw, 2) for a in actuals],
            "flex_actual_kw": [round(a.load_flex_kw, 2) for a in actuals],
        },
        "algorithm_comparison": [
            {
                "run_id": r.run_id,
                "controller_name": r.controller_name,
                "controller_label": r.controller_label,
                "forecast_mode": r.forecast_mode,
                "summary": r.summary,
                "timeseries": _steps_to_compact_timeseries(r),
            }
            for r in report.algorithm_runs
        ],
        "forecast_ablation": [
            {
                "run_id": r.run_id,
                "controller_name": r.controller_name,
                "controller_label": r.controller_label,
                "forecast_mode": r.forecast_mode,
                "summary": r.summary,
                "timeseries": _steps_to_compact_timeseries(r),
            }
            for r in report.ablation_runs
        ],
    }


def _runs_to_dataframe(runs: List[SimulationResult]) -> pd.DataFrame:
    rows = []
    for r in runs:
        row = {
            "run_id": r.run_id,
            "controller_name": r.controller_name,
            "controller_label": r.controller_label,
            "forecast_mode": r.forecast_mode,
        }
        for k, v in r.summary.items():
            if not isinstance(v, dict):
                row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_forecast_vs_actual(
    dataset: ScenarioDataset,
    out_path: Path,
) -> None:
    _configure_chinese_font()
    n = dataset.total_hours
    x = np.arange(n)
    proj = dataset.forecasts_by_mode["project"]
    naive = dataset.forecasts_by_mode["naive"]
    actuals = dataset.actuals

    src_act = [a.source_avail_kw for a in actuals]
    src_pred = proj["source_pred_kw"][:n]
    src_lo = proj["source_lower_kw"][:n]
    src_hi = proj["source_upper_kw"][:n]
    src_nv = naive["source_pred_kw"][:n]

    ev_act = [a.load_fast_kw + a.load_flex_kw for a in actuals]
    ev_pred = [proj["load_fast_pred_kw"][t] + proj["load_flex_pred_kw"][t] for t in range(n)]
    ev_lo = proj["load_ev_lower_kw"][:n]
    ev_hi = proj["load_ev_upper_kw"][:n]
    ev_nv = [naive["load_fast_pred_kw"][t] + naive["load_flex_pred_kw"][t] for t in range(n)]

    sm = dataset.forecast_metrics["project"]["source"]
    lm = dataset.forecast_metrics["project"]["ev_load"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)

    # 子图 1：源侧绿电预测 vs 真值
    ax = axes[0]
    ax.fill_between(x, src_lo, src_hi, color="#93c5fd", alpha=0.35, label="95% 预测置信区间")
    ax.plot(x, src_act, color="#0f172a", lw=2.2, label="源侧实际出力 (真值)")
    ax.plot(x, src_pred, color="#2563eb", lw=2.0, ls="--", label="项目预测 (Time-Transformer+LGBM)")
    ax.plot(x, src_nv, color="#94a3b8", lw=1.4, ls=":", label="朴素昨日同期基线 (Naive)")
    ax.set_ylabel("绿电功率 (kW)")
    ax.set_ylim(0, max(max(src_act), max(src_hi), max(src_nv)) * 1.22)
    ax.set_title(
        f"源侧综合绿电预测 vs 真值 | MAE={sm['mae_kw']:.1f} kW, "
        f"nRMSE={sm['nrmse_pct']:.2f}%, R²={sm['r2']:.3f}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=9)

    # 子图 2：EV 充电负荷预测 vs 真值 + P1 基础负荷参考
    ax = axes[1]
    ax.fill_between(x, ev_lo, ev_hi, color="#fde68a", alpha=0.45, label="P10-P90 残差预测区间")
    ax.plot(x, ev_act, color="#0f172a", lw=2.2, label="EV 充电总负荷 (P2+P3 真值)")
    ax.plot(x, ev_pred, color="#ea580c", lw=2.0, ls="--", label="项目预测 (LightGBM 1h)")
    ax.plot(x, ev_nv, color="#94a3b8", lw=1.4, ls=":", label="朴素昨日同期基线 (Naive)")
    ax.plot(
        x,
        [a.load_base_kw for a in actuals],
        color="#16a34a",
        lw=1.6,
        ls="-.",
        label="P1 基础非 EV 刚性负荷 (真值)",
    )
    ax.set_xlabel("仿真时刻 (小时)")
    ax.set_ylabel("负荷功率 (kW)")
    ax.set_ylim(0, max(max(ev_act), max(ev_hi), max(ev_nv)) * 1.24)
    ax.set_title(
        f"荷侧 EV 预测与基础负荷 vs 真值 | MAE={lm['mae_kw']:.1f} kW, "
        f"nRMSE={lm['nrmse_pct']:.2f}%, R²={lm['r2']:.3f}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_power_balance(
    result: SimulationResult,
    out_path: Path,
) -> None:
    _configure_chinese_font()
    steps = result.steps
    x = np.arange(len(steps))

    l1 = np.array([s.load_base_served_kw for s in steps])
    l2 = np.array([s.load_fast_served_kw for s in steps])
    l3 = np.array([s.load_flex_served_kw for s in steps])
    shed = np.array([s.load_base_shed_kw + s.load_fast_shed_kw + s.load_flex_shed_kw for s in steps])

    src_used = np.array([s.source_used_kw for s in steps])
    src_curt = np.array([s.source_curtailed_kw for s in steps])
    bess = np.array([s.p_bess_act_kw for s in steps])
    bess_dis = np.maximum(0.0, bess)
    bess_ch = np.maximum(0.0, -bess)
    soc = np.array([s.soc_end * 100.0 for s in steps])

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)

    # 上图：三路异质负载实供堆叠 vs 源+储供能
    ax = axes[0]
    ax.bar(x, l1, width=0.65, color="#475569", label="P1 基础非 EV 实供")
    ax.bar(x, l2, width=0.65, bottom=l1, color="#2563eb", label="P2 高优先级快充实供")
    ax.bar(x, l3, width=0.65, bottom=l1 + l2, color="#38bdf8", label="P3 柔性充电实供")
    if shed.sum() > 0.1:
        ax.bar(x, shed, width=0.65, bottom=l1 + l2 + l3, color="#ef4444", alpha=0.8, label="切负荷/失负荷")
    ax.plot(x, src_used + bess_dis, color="#15803d", lw=2.2, marker="o", ms=3.5, label="供能总出力 (绿电+储能放电)")
    ax.set_ylabel("功率 (kW)")
    ax.set_title(
        f"1 源 1 储 3 负载功率平衡 ({result.controller_label} | 预测模式: {result.forecast_mode})"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=3, fontsize=9)

    # 下图：绿电利用/弃电、储能充放电与 SOC 曲线
    ax = axes[1]
    ax.bar(x - 0.18, src_used, width=0.35, color="#22c55e", alpha=0.8, label="绿电实际利用")
    if src_curt.sum() > 0.1:
        ax.bar(x - 0.18, src_curt, width=0.35, bottom=src_used, color="#f59e0b", alpha=0.8, label="绿电弃电")
    ax.bar(x + 0.18, bess_dis, width=0.35, color="#dc2626", alpha=0.8, label="储能放电 (+)")
    ax.bar(x + 0.18, -bess_ch, width=0.35, color="#0284c7", alpha=0.8, label="储能充电 (-)")
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xlabel("仿真时刻 (小时)")
    ax.set_ylabel("源/储功率 (kW)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(x, soc, color="#7c3aed", lw=2.2, marker="s", ms=3.5, label="储能 SOC (%)")
    ax2.axhline(20.0, color="#ef4444", lw=1.0, ls="--", alpha=0.7, label="SOC 备用底线 (20%)")
    ax2.set_ylabel("SOC (%)")
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=3, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_algorithm_comparison(
    runs: List[SimulationResult],
    out_path: Path,
) -> None:
    _configure_chinese_font()
    labels = [r.controller_label for r in runs]
    short_names = [r.controller_name for r in runs]
    x = np.arange(len(runs))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # 1. 各算法 SOC 轨迹对比
    ax = axes[0, 0]
    for r in runs:
        if r.controller_name == "no_storage":
            continue
        t = np.arange(len(r.steps))
        ax.plot(t, [s.soc_end * 100.0 for s in r.steps], lw=2.0, label=r.controller_label)
    ax.axhline(20.0, color="#ef4444", ls="--", lw=1.0, label="备用下限 20%")
    ax.axhline(90.0, color="#64748b", ls=":", lw=1.0, label="SOC 上限 90%")
    ax.set_title("各调度算法储能 SOC 轨迹对比")
    ax.set_xlabel("时刻 (h)")
    ax.set_ylabel("SOC (%)")
    ax.set_ylim(10, 96)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # 2. 三路负载分级满足率对比
    ax = axes[0, 1]
    w = 0.25
    ax.bar(x - w, [r.summary["base_service_rate_pct"] for r in runs], width=w, color="#475569", label="P1 基础负荷")
    ax.bar(x, [r.summary["fast_service_rate_pct"] for r in runs], width=w, color="#2563eb", label="P2 快充负荷")
    ax.bar(x + w, [r.summary["flex_service_rate_pct"] for r in runs], width=w, color="#38bdf8", label="P3 柔性充电")
    ax.set_title("三路异质负载分级供电满足率 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("满足率 (%)")
    ax.set_ylim(0, 122)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=3, fontsize=8.5)

    # 3. 失负荷、弃电与电池老化折旧对比
    ax = axes[1, 0]
    w = 0.35
    unserved = [r.summary["total_unserved_kwh"] for r in runs]
    curt = [r.summary["source_curtailed_kwh"] for r in runs]
    ax.bar(x - w / 2, unserved, width=w, color="#ef4444", label="总失负荷/未满足 (kWh)")
    ax.bar(x + w / 2, curt, width=w, color="#f59e0b", label="绿电弃电量 (kWh)")
    ax.set_title("失负荷量与绿电弃电量对比 (越低越好)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("电量 (kWh)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # 4. 综合净效益（含 SOC 终态能量校正）
    ax = axes[1, 1]
    adj_benefit = [r.summary["adjusted_net_benefit_yuan"] for r in runs]
    aging_cost = [r.summary["cost_battery_aging_yuan"] for r in runs]
    colors = ["#94a3b8" if v < 0 else "#16a34a" for v in adj_benefit]
    y_lo = min(min(adj_benefit), 0.0)
    y_hi = max(max(adj_benefit), 0.0)
    span = max(y_hi - y_lo, 1000.0)
    ax.set_ylim(y_lo - 0.18 * span, y_hi + 0.18 * span)
    bars = ax.bar(x, adj_benefit, width=0.55, color=colors, alpha=0.85, label="SOC校正综合净效益 (元)")
    for bar, val in zip(bars, adj_benefit):
        offset = 0.03 * span if val >= 0 else -0.03 * span
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"{val:.0f}",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8,
        )
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_title("固定电价综合净效益对比（含初末 SOC 校正）")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("净效益 (元)")
    ax.grid(True, axis="y", alpha=0.3)

    ax_r = ax.twinx()
    ax_r.plot(x, aging_cost, color="#7c3aed", marker="o", lw=1.8, label="电池日老化折旧 (元)")
    ax_r.set_ylabel("老化成本 (元)")
    ax_r.set_ylim(0, max(aging_cost) * 1.25)
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, loc="lower right", fontsize=8)

    fig.suptitle("6 类非电价调度算法同条件闭环横向对比（1 源 1 储 3 负载）", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ablation_and_voltage(
    ablation_runs: List[SimulationResult],
    representative_run: SimulationResult,
    out_path: Path,
) -> None:
    _configure_chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # 左图：预测模式消融（Oracle / Project / Naive / StressBias）
    ax = axes[0]
    ctrls = list(dict.fromkeys(r.controller_name for r in ablation_runs))
    modes = list(dict.fromkeys(r.forecast_mode for r in ablation_runs))
    mode_labels = {
        "oracle": "完美预测 (Oracle)",
        "project": "项目预测 (Project)",
        "naive": "朴素基线 (Naive)",
        "stress_bias": "失准压力 (+30%滞后/-25%)",
    }
    lookup = {(r.controller_name, r.forecast_mode): r for r in ablation_runs}
    x = np.arange(len(ctrls))
    w = 0.8 / max(len(modes), 1)
    palette = ["#16a34a", "#2563eb", "#f59e0b", "#ef4444"]
    all_vals: List[float] = []
    for idx, fm in enumerate(modes):
        vals = [
            lookup[(c, fm)].summary["adjusted_net_benefit_yuan"]
            if (c, fm) in lookup else 0.0
            for c in ctrls
        ]
        all_vals.extend(vals)
        offset = (idx - (len(modes) - 1) / 2.0) * w
        ax.bar(
            x + offset,
            vals,
            width=w,
            color=palette[idx % len(palette)],
            label=mode_labels.get(fm, fm),
        )
    ymax = max(all_vals) if all_vals else 1000.0
    ymin = min(min(all_vals), 0.0) if all_vals else 0.0
    ax.set_ylim(ymin, ymax * 1.24)
    ax.set_title("预测精度消融：不同预测输入下的闭环净效益")
    ax.set_xticks(x)
    ax.set_xticklabels(ctrls, fontsize=9)
    ax.set_ylabel("SOC 校正综合净效益 (元)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)

    # 右图：5 节点直流电压标幺值分布
    ax = axes[1]
    t = np.arange(len(representative_run.steps))
    buses = list(representative_run.steps[0].voltage_pu.keys())
    bus_styles = {
        "Storage_Bus": ("#0f172a", "--", "Storage_Bus (参考 1.0)"),
        "Source_Bus": ("#16a34a", "-", "Source_Bus (1 绿电源)"),
        "Load_Base_Bus": ("#475569", "-", "Load_Base_Bus (P1)"),
        "Load_FastEV_Bus": ("#2563eb", "-", "Load_FastEV_Bus (P2)"),
        "Load_FlexEV_Bus": ("#ea580c", "-", "Load_FlexEV_Bus (P3)"),
    }
    for bus in buses:
        color, ls, lbl = bus_styles.get(bus, ("#64748b", "-", bus))
        ax.plot(
            t,
            [s.voltage_pu[bus] for s in representative_run.steps],
            color=color,
            ls=ls,
            lw=1.8,
            label=lbl,
        )
    ax.axhline(0.95, color="#ef4444", ls=":", lw=1.2, label="允许下限 0.95 pu")
    ax.axhline(1.05, color="#ef4444", ls=":", lw=1.2, label="允许上限 1.05 pu")
    ax.set_title(f"5 节点直流母线电压分布 ({representative_run.controller_label})")
    ax.set_xlabel("时刻 (h)")
    ax.set_ylabel("节点电压 (p.u.)")
    ax.set_ylim(0.945, 1.055)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_benchmark_artifacts(
    report: BenchmarkReport,
    dataset: ScenarioDataset,
    output_dir: str | Path,
    export_plots: bool = True,
) -> Dict[str, str]:
    """导出全部 JSON、CSV 和 PNG 产物并返回文件路径映射。"""
    out = Path(output_dir)
    hourly_dir = out / "hourly"
    plots_dir = out / "plots"
    hourly_dir.mkdir(parents=True, exist_ok=True)
    if export_plots:
        plots_dir.mkdir(parents=True, exist_ok=True)

    written: Dict[str, str] = {}

    # 1. 网页工作台一体化 JSON
    payload = build_workbench_payload(report, dataset)
    json_path = out / "workbench_bundle.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    written["workbench_bundle_json"] = str(json_path)

    # 2. 对比汇总 CSV
    alg_df = _runs_to_dataframe(report.algorithm_runs)
    alg_csv = out / "comparison_summary.csv"
    alg_df.to_csv(alg_csv, index=False, encoding="utf-8-sig")
    written["comparison_summary_csv"] = str(alg_csv)

    abl_df = _runs_to_dataframe(report.ablation_runs)
    abl_csv = out / "forecast_ablation_summary.csv"
    abl_df.to_csv(abl_csv, index=False, encoding="utf-8-sig")
    written["forecast_ablation_csv"] = str(abl_csv)

    # 3. 逐小时明细 CSV（按算法去重导出）
    exported_ids = set()
    for r in report.algorithm_runs + report.ablation_runs:
        if r.run_id in exported_ids:
            continue
        exported_ids.add(r.run_id)
        rows = []
        for s in r.steps:
            flat = {
                k: v for k, v in s.to_dict().items()
                if not isinstance(v, dict)
            }
            for b, vpu in s.voltage_pu.items():
                flat[f"vpu_{b}"] = vpu
            for br, amp in s.branch_currents_a.items():
                flat[f"curr_{br.replace('->', '_to_')}_a"] = amp
            rows.append(flat)
        pd.DataFrame(rows).to_csv(
            hourly_dir / f"{r.run_id}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    written["hourly_dir"] = str(hourly_dir)

    # 4. 4 张对比分析图
    if export_plots and report.algorithm_runs:
        p1 = plots_dir / "01_forecast_vs_actual.png"
        _plot_forecast_vs_actual(dataset, p1)
        written["plot_forecast_vs_actual"] = str(p1)

        # 选最优滚动算法或最后一个算法展示功率平衡和节点电压
        rep = next(
            (r for r in report.algorithm_runs if r.controller_name == "rolling_milp"),
            report.algorithm_runs[-1],
        )
        p2 = plots_dir / "02_power_balance_1s1b3l.png"
        _plot_power_balance(rep, p2)
        written["plot_power_balance"] = str(p2)

        p3 = plots_dir / "03_algorithm_comparison.png"
        _plot_algorithm_comparison(report.algorithm_runs, p3)
        written["plot_algorithm_comparison"] = str(p3)

        if report.ablation_runs:
            p4 = plots_dir / "04_forecast_ablation_and_voltage.png"
            _plot_ablation_and_voltage(report.ablation_runs, rep, p4)
            written["plot_ablation_and_voltage"] = str(p4)

    return written
