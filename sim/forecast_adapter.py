"""源侧风光与荷侧充电负荷预测/真值数据适配器。

职责：
1. 只读对接 ``green_power_dispatch_package/final_dispatch_table.csv``（源侧预测/区间/真值）；
2. 只读对接 ``能动/预测模型/ml_feature_dataset.csv`` 及已训练 LightGBM 模型（荷侧主轨），
   并支持 ``power_plant_dispatching/Dataset/Charging_Data.csv`` 真实交易标定（外部验证轨）；
3. 显式执行装机口径标幺缩放并完整记录元数据，绝不隐式混用口径；
4. 严格分离控制器可见的预测窗口（ForecastSlice）与物理微网实际真值（ActualStep），
   支持 ``oracle`` / ``project`` / ``naive`` / ``stress_bias`` 四类预测验证模式。
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from sim.paths import (
    CACHE_DIR,
    display_relative_path,
    resolve_load_synthetic_csv_path,
    resolve_models_dir,
    resolve_raw_charging_csv_path,
    resolve_real_ev_prebuilt_paths,
    resolve_source_csv_path,
)
from sim.schemas import ActualStep, ForecastSlice, MicrogridConfig, ScenarioDataset

logger = logging.getLogger(__name__)

# 服务区基础非 EV 负荷昼夜典型形状系数（24h 均值 = 1.0）
_DIURNAL_BASE_FACTORS: List[float] = [
    0.76, 0.72, 0.70, 0.70, 0.72, 0.78,
    0.88, 1.00, 1.12, 1.18, 1.22, 1.26,
    1.28, 1.25, 1.20, 1.16, 1.14, 1.18,
    1.22, 1.18, 1.08, 0.96, 0.86, 0.85,
]


def compute_forecast_metrics(
    actual: List[float],
    pred: List[float],
    rated_capacity_kw: float,
    lower: Optional[List[float]] = None,
    upper: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """计算预测精度核心指标（MAE / RMSE / nRMSE / R² / 偏差 / 区间覆盖率）。"""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(pred, dtype=float)
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    nrmse_pct = float(rmse / max(rated_capacity_kw, 1e-6) * 100.0)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else 1.0

    cov_pct: Optional[float] = None
    if lower is not None and upper is not None:
        lo = np.asarray(lower, dtype=float)
        hi = np.asarray(upper, dtype=float)
        cov_pct = float(np.mean((y >= lo - 1e-6) & (y <= hi + 1e-6)) * 100.0)

    return {
        "mae_kw": round(mae, 3),
        "rmse_kw": round(rmse, 3),
        "bias_kw": round(bias, 3),
        "nrmse_pct": round(nrmse_pct, 3),
        "r2": round(r2, 4),
        "interval_coverage_pct": round(cov_pct, 2) if cov_pct is not None else None,
    }


def _build_base_load_series(
    hours_of_day: List[int],
    mean_kw: float,
    mode: str = "diurnal",
    seed: int = 42,
) -> Tuple[List[float], List[float]]:
    """生成 P1 服务区基础非 EV 负荷的预测曲线与真实曲线（含 ±3% 轻度实测扰动）。"""
    rng = np.random.default_rng(seed)
    pred: List[float] = []
    actual: List[float] = []
    for h in hours_of_day:
        factor = _DIURNAL_BASE_FACTORS[h % 24] if mode == "diurnal" else 1.0
        p_val = max(0.0, mean_kw * factor)
        noise = float(rng.normal(0.0, 0.03 * p_val))
        a_val = max(0.0, p_val + noise)
        pred.append(round(p_val, 3))
        actual.append(round(a_val, 3))
    return pred, actual


def _load_green_power_series(
    config: MicrogridConfig,
    days: int,
    horizon: int,
    start_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """从浙江 5 站风光预测包加载连续 ``days*24 + horizon`` 小时的源侧预测与真值。"""
    csv_path = resolve_source_csv_path()

    df = pd.read_csv(csv_path)
    gp = int(config.source.grid_point)
    sub = df[df["grid_point"] == gp].copy()
    if sub.empty:
        raise ValueError(f"源侧预测包中不存在 grid_point={gp}")

    sub["dt"] = pd.to_datetime(sub["time_beijing"])
    sub = sub.sort_values("dt").reset_index(drop=True)
    sub["date_str"] = sub["dt"].dt.strftime("%Y-%m-%d")
    sub["hour"] = sub["dt"].dt.hour

    mode = config.source.mode
    if mode == "solar_only":
        pkg_cap = float(sub["solar_capacity_kw"].iloc[0])
        col_pred, col_lo, col_hi, col_act = (
            "pred_solar_kw",
            "pred_solar_lower",
            "pred_solar_upper",
            "actual_solar_kw",
        )
    else:
        pkg_cap = float(sub["total_capacity_kw"].iloc[0])
        col_pred, col_lo, col_hi, col_act = (
            "pred_total_kw",
            "pred_total_lower",
            "pred_total_upper",
            "actual_total_kw",
        )

    scale = float(config.source.rated_kw) / max(pkg_cap, 1e-6)
    needed = days * 24 + horizon

    # 需要提前 24h 用于构造 Naive 昨日同期预测基线
    if start_date is None:
        # 默认挑选连续两日风光充沛且有明显日内峰谷与预测误差的代表日
        candidate_dates = [
            "2021-07-20",
            "2021-05-02",
            "2021-05-04",
            "2021-03-06",
        ]
        chosen_idx = None
        for d_str in candidate_dates:
            matches = sub.index[(sub["date_str"] == d_str) & (sub["hour"] == 0)].tolist()
            if matches and matches[0] >= 24 and matches[0] + needed <= len(sub):
                chosen_idx = matches[0]
                start_date = d_str
                break
        if chosen_idx is None:
            midnight_indices = sub.index[sub["hour"] == 0].tolist()
            valid = [i for i in midnight_indices if i >= 24 and i + needed <= len(sub)]
            if not valid:
                raise ValueError("源侧预测数据长度不足以满足所请求的天数与滚动窗口")
            chosen_idx = valid[len(valid) // 3]
            start_date = str(sub.loc[chosen_idx, "date_str"])
    else:
        matches = sub.index[(sub["date_str"] == start_date) & (sub["hour"] == 0)].tolist()
        if not matches:
            raise ValueError(f"源侧预测包中未找到日期 {start_date} 的 00:00 记录")
        chosen_idx = matches[0]
        if chosen_idx < 24 or chosen_idx + needed > len(sub):
            raise ValueError(
                f"日期 {start_date} 前后数据不足（需前 24h 与后 {needed}h）"
            )

    window = sub.iloc[chosen_idx : chosen_idx + needed].copy().reset_index(drop=True)
    prev_day = sub.iloc[chosen_idx - 24 : chosen_idx + needed - 24].reset_index(drop=True)

    out = pd.DataFrame({
        "timestamp": window["dt"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "date_str": window["date_str"],
        "hour": window["hour"].astype(int),
        "actual_kw": np.maximum(0.0, window[col_act].to_numpy(float) * scale),
        "pred_kw": np.maximum(0.0, window[col_pred].to_numpy(float) * scale),
        "lower_kw": np.maximum(0.0, window[col_lo].to_numpy(float) * scale),
        "upper_kw": np.maximum(0.0, window[col_hi].to_numpy(float) * scale),
        "naive_kw": np.maximum(0.0, prev_day[col_act].to_numpy(float) * scale),
    })

    meta = {
        "source_dataset": display_relative_path(csv_path),
        "service_area": str(sub["service_area"].iloc[0]),
        "grid_point": gp,
        "source_mode": mode,
        "source_models": (
            "LightGBM (光伏)" if mode == "solar_only"
            else "Time-Transformer (风电) + LightGBM (光伏)"
        ),
        "source_start_date": start_date,
        "original_capacity_kw": pkg_cap,
        "scaled_rated_kw": float(config.source.rated_kw),
        "source_scale_factor": round(scale, 6),
    }
    return out, meta


def _load_or_fit_lgbm_hourly_predictions() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """对广东 30 站合成数据集留出测试集生成 1h 平均充电负荷的真实 LightGBM 预测。

    优先直接加载项目已有权重 ``lgb_1h_avg_output.pkl`` + ``scalerX/scalerY``；
    若因 scikit-learn / joblib 跨版本无法反序列化，则按 ``step1_lightgbm.py``
    完全一致的时间切分（80%/10%/10%）与超参在本地 ``.cache`` 自动复现拟合。
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_csv = CACHE_DIR / "lgb_1h_test_predictions.csv"
    cached_meta = CACHE_DIR / "lgb_1h_test_meta.json"
    if cached_csv.exists() and cached_meta.exists():
        return pd.read_csv(cached_csv), json.loads(cached_meta.read_text(encoding="utf-8"))

    dataset_path = resolve_load_synthetic_csv_path()

    df = pd.read_csv(dataset_path)
    exclude_cols = [
        "timestamp",
        "target_output_15min",
        "target_util_15min",
        "target_ev_flow_15min",
        "target_queue_15min",
        "target_charge_ratio_15min",
        "target_ev_need_charge_15min",
    ]
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    work = df.copy()
    for c in ["holiday_type", "price_period"]:
        work[c] = LabelEncoder().fit_transform(work[c].astype(str))
    work = work.ffill().bfill().fillna(0)
    feature_cols = [c for c in work.columns if c not in exclude_cols]

    n = len(work)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    y_raw = work["target_output_15min"].to_numpy(dtype=float)
    y_1h = pd.Series(y_raw).rolling(4, min_periods=1).mean().shift(-3).to_numpy(dtype=float)
    y_clean = np.nan_to_num(y_1h, nan=0.0)
    X_all = work[feature_cols].to_numpy(dtype=np.float32)

    X_tr, y_tr = X_all[:train_end], y_clean[:train_end]
    X_va, y_va = X_all[train_end:val_end], y_clean[train_end:val_end]
    X_te, y_te = X_all[val_end:], y_clean[val_end:]

    model_dir = resolve_models_dir()
    model_path = (model_dir / "lgb_1h_avg_output.pkl") if model_dir else None
    sx_path = (model_dir / "scalerX_1h_avg_output.pkl") if model_dir else None
    sy_path = (model_dir / "scalerY_1h_avg_output.pkl") if model_dir else None

    model_source = "pretrained_pkl"
    model = sX = sy = None
    if (
        model_path is not None
        and sx_path is not None
        and sy_path is not None
        and model_path.exists()
        and sx_path.exists()
        and sy_path.exists()
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = joblib.load(model_path)
                sX = joblib.load(sx_path)
                sy = joblib.load(sy_path)
            # 试跑一小批验证跨版本兼容性
            _ = sy.inverse_transform(model.predict(sX.transform(X_va[:8])).reshape(-1, 1))
        except Exception as exc:  # noqa: BLE001
            logger.warning("预训练 LightGBM 权重跨版本加载失败，将按原超参复训缓存: %s", exc)
            model = None

    if model is None:
        import lightgbm as lgb

        model_source = "retrained_same_split_and_hyperparams"
        sX, sy = StandardScaler(), StandardScaler()
        X_tr_s = sX.fit_transform(X_tr)
        X_va_s = sX.transform(X_va)
        y_tr_s = sy.fit_transform(y_tr.reshape(-1, 1)).flatten()
        y_va_s = sy.transform(y_va.reshape(-1, 1)).flatten()

        model = lgb.LGBMRegressor(
            num_leaves=255,
            max_depth=12,
            learning_rate=0.05,
            n_estimators=600,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            min_child_samples=50,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        model.fit(
            X_tr_s,
            y_tr_s,
            eval_set=[(X_va_s, y_va_s)],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        va_pred = sy.inverse_transform(
            model.predict(sX.transform(X_va)).reshape(-1, 1)
        ).flatten()
        te_pred = sy.inverse_transform(
            model.predict(sX.transform(X_te)).reshape(-1, 1)
        ).flatten()

    # 用验证集残差构造经验 10%/90% 误差分位区间，避免使用测试集信息
    va_resid = y_va - va_pred
    q10 = float(np.quantile(va_resid, 0.10))
    q90 = float(np.quantile(va_resid, 0.90))

    te_df = pd.DataFrame({
        "timestamp": df["timestamp"].iloc[val_end:].to_numpy(),
        "is_holiday": df["is_holiday"].iloc[val_end:].to_numpy(dtype=int),
        "actual_agg_kw": np.maximum(0.0, y_te),
        "pred_agg_kw": np.maximum(0.0, te_pred),
        "lower_agg_kw": np.maximum(0.0, te_pred + q10),
        "upper_agg_kw": np.maximum(0.0, te_pred + q90),
    })
    te_df["dt"] = pd.to_datetime(te_df["timestamp"])
    # 每小时整点（minute==0）的 y_1h 正好对应接下来 1 小时平均输出功率
    hourly = te_df[te_df["dt"].dt.minute == 0].copy().reset_index(drop=True)
    hourly["date_str"] = hourly["dt"].dt.strftime("%Y-%m-%d")
    hourly["hour"] = hourly["dt"].dt.hour.astype(int)
    hourly["naive_agg_kw"] = hourly["actual_agg_kw"].shift(24)

    # 去掉最后 1 行（shift(-3) 边界）及前 24 行无 naive 的记录
    hourly = hourly.iloc[24:-1].drop(columns=["dt"]).reset_index(drop=True)

    meta = {
        "load_dataset": f"{display_relative_path(dataset_path)} (30 站聚合仿真数据, 留出最后 10% 测试集)",
        "load_model": "LightGBM (1h_avg_output)",
        "load_model_source": model_source,
        "val_residual_q10_agg_kw": round(q10, 2),
        "val_residual_q90_agg_kw": round(q90, 2),
        "test_hours": int(len(hourly)),
        "test_date_range": [str(hourly["date_str"].iloc[0]), str(hourly["date_str"].iloc[-1])],
    }
    hourly.to_csv(cached_csv, index=False)
    cached_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return hourly, meta


def _load_or_fit_real_calibrated_ev_predictions(
    site: str = "Expressway Service District C",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """外部验证轨：只读加载真实充电交易数据，标定小时负荷并生成 LightGBM 滚动预测。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_site = site.replace(" ", "_").lower()

    # 优先使用仓库内置的已标定测试预测表（协作者无需下载 81.7 MB 原始交易大表即可运行）
    bundled_csv, bundled_meta = resolve_real_ev_prebuilt_paths(safe_site)
    if bundled_csv.exists() and bundled_meta.exists():
        return pd.read_csv(bundled_csv), json.loads(bundled_meta.read_text(encoding="utf-8"))

    cached_csv = CACHE_DIR / f"real_ev_test_predictions_{safe_site}.csv"
    cached_meta = CACHE_DIR / f"real_ev_test_meta_{safe_site}.json"
    if cached_csv.exists() and cached_meta.exists():
        return pd.read_csv(cached_csv), json.loads(cached_meta.read_text(encoding="utf-8"))

    raw_csv = resolve_raw_charging_csv_path()
    if raw_csv is None or not raw_csv.exists():
        raise FileNotFoundError(
            f"未找到内置真实标定表 ({bundled_csv}) 或原始交易数据集 Charging_Data.csv"
        )

    try:
        frame = pd.read_csv(raw_csv, low_memory=False, encoding="utf-8")
    except UnicodeDecodeError:
        frame = pd.read_csv(raw_csv, low_memory=False, encoding="gb18030")

    frame = frame[frame["Location Information"].astype(str) == site].copy()
    frame["start_time"] = pd.to_datetime(frame["Start Time"], errors="coerce")
    frame["end_time"] = pd.to_datetime(frame["End Time"], errors="coerce")
    frame["energy_kwh"] = pd.to_numeric(frame["Transaction power/kwh"], errors="coerce")
    frame["duration_hours"] = (frame["end_time"] - frame["start_time"]).dt.total_seconds() / 3600.0
    valid = (
        frame["start_time"].notna()
        & frame["end_time"].notna()
        & frame["duration_hours"].between(1 / 60, 24.0)
        & (frame["energy_kwh"] > 0)
    )
    frame = frame.loc[valid].copy()

    # 按小时重叠分摊电量
    rows: List[Dict[str, Any]] = []
    for row in frame[["start_time", "end_time", "energy_kwh"]].itertuples(index=False):
        s_dt = row.start_time.to_pydatetime()
        e_dt = row.end_time.to_pydatetime()
        total_s = (e_dt - s_dt).total_seconds()
        cur = s_dt.replace(minute=0, second=0, microsecond=0)
        while cur < e_dt:
            nxt = cur + timedelta(hours=1)
            ov = max(0.0, (min(e_dt, nxt) - max(s_dt, cur)).total_seconds())
            if ov > 0:
                rows.append({"dt": cur, "kw": float(row.energy_kwh) * ov / total_s})
            cur = nxt

    alloc = pd.DataFrame(rows).groupby("dt", as_index=False)["kw"].sum()
    full_idx = pd.date_range(alloc["dt"].min(), alloc["dt"].max(), freq="h")
    ts = pd.DataFrame({"dt": full_idx}).merge(alloc, on="dt", how="left").fillna({"kw": 0.0})
    ts["hour"] = ts["dt"].dt.hour
    ts["dow"] = ts["dt"].dt.day_of_week
    ts["sin_h"] = np.sin(2 * np.pi * ts["hour"] / 24.0)
    ts["cos_h"] = np.cos(2 * np.pi * ts["hour"] / 24.0)
    ts["lag1"] = ts["kw"].shift(1)
    ts["lag2"] = ts["kw"].shift(2)
    ts["lag24"] = ts["kw"].shift(24)
    ts["lag168"] = ts["kw"].shift(168)
    ts["roll24"] = ts["kw"].shift(1).rolling(24).mean()
    ts = ts.dropna().reset_index(drop=True)

    feat_cols = ["hour", "dow", "sin_h", "cos_h", "lag1", "lag2", "lag24", "lag168", "roll24"]
    n = len(ts)
    tr_end = int(n * 0.7)
    va_end = int(n * 0.85)

    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        num_leaves=31,
        learning_rate=0.05,
        n_estimators=400,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        ts[feat_cols].iloc[:tr_end],
        ts["kw"].iloc[:tr_end],
        eval_set=[(ts[feat_cols].iloc[tr_end:va_end], ts["kw"].iloc[tr_end:va_end])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    va_pred = np.maximum(0.0, model.predict(ts[feat_cols].iloc[tr_end:va_end]))
    te_pred = np.maximum(0.0, model.predict(ts[feat_cols].iloc[va_end:]))
    va_resid = ts["kw"].iloc[tr_end:va_end].to_numpy(float) - va_pred
    q10 = float(np.quantile(va_resid, 0.10))
    q90 = float(np.quantile(va_resid, 0.90))

    out = pd.DataFrame({
        "timestamp": ts["dt"].iloc[va_end:].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
        "date_str": ts["dt"].iloc[va_end:].dt.strftime("%Y-%m-%d").to_numpy(),
        "hour": ts["hour"].iloc[va_end:].to_numpy(dtype=int),
        "is_holiday": 0,
        "actual_agg_kw": ts["kw"].iloc[va_end:].to_numpy(dtype=float),
        "pred_agg_kw": te_pred,
        "lower_agg_kw": np.maximum(0.0, te_pred + q10),
        "upper_agg_kw": np.maximum(0.0, te_pred + q90),
        "naive_agg_kw": ts["lag24"].iloc[va_end:].to_numpy(dtype=float),
    })

    meta = {
        "load_dataset": f"Dataset/Charging_Data.csv 真实交易数据 ({site}, 留出后 15% 测试集)",
        "load_model": "LightGBM (滞后与周期特征滚动 1h 预测)",
        "load_model_source": "fitted_on_real_calibration_train_split",
        "test_hours": int(len(out)),
        "test_date_range": [str(out["date_str"].iloc[0]), str(out["date_str"].iloc[-1])],
    }
    out.to_csv(cached_csv, index=False)
    cached_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, meta


def load_scenario_dataset(
    config: MicrogridConfig,
    days: int = 1,
    load_source: str = "lgbm_synthetic",
    source_start_date: Optional[str] = None,
    load_start_date: Optional[str] = None,
    scenario_id: str = "default_typical",
    label: str = "典型高速服务区场景",
    weather_type: str = "sunny",
    temperature_c: float = 25.0,
) -> ScenarioDataset:
    """组装 1 源 1 储 3 负载闭环验证所需的完整场景数据集。

    Args:
        config: 微网配置。
        days: 仿真天数（每日 24 小时）。
        load_source: ``"lgbm_synthetic"``（项目广东数据+LightGBM 主轨）或
            ``"calibrated_real"``（真实公开交易数据外验轨）。
        source_start_date: 源侧风光包起始日期（YYYY-MM-DD），默认自动选典型日。
        load_start_date: 荷侧测试集起始日期（YYYY-MM-DD），默认自动选代表日。
        scenario_id: 场景标识。
        label: 场景中文名称。
    """
    horizon = int(config.simulation.horizon_hours)
    total_hours = int(days) * 24
    needed = total_hours + horizon

    src_df, src_meta = _load_green_power_series(
        config=config,
        days=days,
        horizon=horizon,
        start_date=source_start_date,
    )

    if load_source == "calibrated_real":
        ev_df, load_meta = _load_or_fit_real_calibrated_ev_predictions()
        # 真实单站交易数据直接为单站功率尺度（若偏低则按目标站峰值温和对齐，保持自然尺度优先）
        peak_raw = float(ev_df["actual_agg_kw"].max())
        ev_cap = float(config.loads.fast_ev_rated_kw + config.loads.flex_ev_rated_kw)
        # 若原始站峰值已接近观测尺度（如 >120 kW），保持 1.0 不缩放；否则显式放大到 260 kW 峰值级
        if peak_raw >= 120.0:
            load_scale = 1.0
        else:
            load_scale = min(ev_cap * 0.75 / max(peak_raw, 1e-6), 4.0)
    elif load_source == "lgbm_synthetic":
        ev_df, load_meta = _load_or_fit_lgbm_hourly_predictions()
        # 30 站聚合负荷 -> 单站等效尺度：对齐原仓 model_freeze.md 冻结的观测小时峰值 226 kW
        # 使用全测试集 95 分位数确定固定缩放系数，绝不使用单日未来信息
        p95_agg = float(np.quantile(ev_df["actual_agg_kw"].to_numpy(float), 0.95))
        target_p95_kw = 226.0
        load_scale = target_p95_kw / max(p95_agg, 1e-6)
    else:
        raise ValueError(f"不支持的 load_source: {load_source}")

    # 在荷侧测试集中定位完整连续窗口（起点为 00:00）
    midnight_idx = ev_df.index[ev_df["hour"] == 0].tolist()
    valid_starts = [i for i in midnight_idx if i + needed <= len(ev_df)]
    if not valid_starts:
        raise ValueError(f"荷侧测试集长度不足，无法切出 {needed} 小时连续窗口")

    if load_start_date is not None:
        matched = [i for i in valid_starts if str(ev_df.loc[i, "date_str"]) == load_start_date]
        if not matched:
            raise ValueError(f"荷侧测试集中未找到可用起始日期: {load_start_date}")
        ev_start_idx = matched[0]
    else:
        # 挑选日负荷总电量处于 75 分位左右的高负荷代表日，最能检验储能与调度算法差异
        daily_sums = [
            (i, float(ev_df["actual_agg_kw"].iloc[i : i + total_hours].sum()))
            for i in valid_starts
        ]
        daily_sums.sort(key=lambda item: item[1])
        ev_start_idx = daily_sums[int(len(daily_sums) * 0.75)][0]
        load_start_date = str(ev_df.loc[ev_start_idx, "date_str"])

    ev_win = ev_df.iloc[ev_start_idx : ev_start_idx + needed].copy().reset_index(drop=True)

    # 显式缩放并拆分为 P2 高优先级快充 & P3 可调节柔性充电
    fast_share = float(config.loads.fast_ev_share)
    flex_share = 1.0 - fast_share

    ev_actual = np.maximum(0.0, ev_win["actual_agg_kw"].to_numpy(float) * load_scale)
    ev_pred = np.maximum(0.0, ev_win["pred_agg_kw"].to_numpy(float) * load_scale)
    ev_lower = np.maximum(0.0, ev_win["lower_agg_kw"].to_numpy(float) * load_scale)
    ev_upper = np.maximum(0.0, ev_win["upper_agg_kw"].to_numpy(float) * load_scale)
    ev_naive = np.maximum(0.0, ev_win["naive_agg_kw"].to_numpy(float) * load_scale)

    hours_list = [int(h) for h in src_df["hour"].tolist()]
    base_pred, base_actual = _build_base_load_series(
        hours_of_day=hours_list,
        mean_kw=float(config.loads.base_mean_kw),
        mode=config.loads.base_profile_mode,
        seed=42,
    )

    src_actual = src_df["actual_kw"].to_numpy(float)
    src_pred = src_df["pred_kw"].to_numpy(float)
    src_lower = src_df["lower_kw"].to_numpy(float)
    src_upper = src_df["upper_kw"].to_numpy(float)
    src_naive = src_df["naive_kw"].to_numpy(float)

    # 构造 4 类预测模式（全部保留长度 needed，满足每步滚动窗口）
    # stress_bias: 在项目预测基础上叠加恶劣气象相位滞后 (+2h) + 乐观源高估 (+30%) + 荷低估 (-25%)，
    # 用于极端失准条件下的鲁棒调度压力测试（误差严格大于 project）
    src_shifted = np.roll(src_pred, 2)
    src_shifted[:2] = src_pred[:2]
    src_stress = np.minimum(float(config.source.rated_kw), src_shifted * 1.30 + 35.0)
    ev_shifted = np.roll(ev_pred, -2)
    ev_shifted[-2:] = ev_pred[-2:]
    ev_stress = np.maximum(0.0, ev_shifted * 0.75)

    def _pack_mode(
        s_p: np.ndarray,
        s_lo: np.ndarray,
        s_hi: np.ndarray,
        b_p: List[float],
        e_p: np.ndarray,
        e_lo: np.ndarray,
        e_hi: np.ndarray,
    ) -> Dict[str, List[float]]:
        return {
            "source_pred_kw": [round(float(v), 4) for v in s_p],
            "source_lower_kw": [round(float(v), 4) for v in s_lo],
            "source_upper_kw": [round(float(v), 4) for v in s_hi],
            "load_base_pred_kw": [round(float(v), 4) for v in b_p],
            "load_fast_pred_kw": [round(float(v * fast_share), 4) for v in e_p],
            "load_flex_pred_kw": [round(float(v * flex_share), 4) for v in e_p],
            "load_ev_lower_kw": [round(float(v), 4) for v in e_lo],
            "load_ev_upper_kw": [round(float(v), 4) for v in e_hi],
        }

    forecasts_by_mode = {
        "oracle": _pack_mode(
            src_actual, src_actual, src_actual,
            base_actual, ev_actual, ev_actual, ev_actual,
        ),
        "project": _pack_mode(
            src_pred, src_lower, src_upper,
            base_pred, ev_pred, ev_lower, ev_upper,
        ),
        "naive": _pack_mode(
            src_naive,
            np.maximum(0.0, src_naive * 0.80),
            src_naive * 1.20,
            base_pred,
            ev_naive,
            np.maximum(0.0, ev_naive * 0.80),
            ev_naive * 1.20,
        ),
        "stress_bias": _pack_mode(
            src_stress,
            np.maximum(0.0, src_stress * 0.70),
            src_stress * 1.10,
            base_pred,
            ev_stress,
            np.maximum(0.0, ev_stress * 0.85),
            ev_stress * 1.30,
        ),
    }

    # 组装仿真主区间（前 total_hours 步）的真值对象
    actuals: List[ActualStep] = []
    for t in range(total_hours):
        actuals.append(ActualStep(
            step_idx=t,
            timestamp=str(src_df.loc[t, "timestamp"]),
            hour_of_day=int(src_df.loc[t, "hour"]),
            date_str=str(src_df.loc[t, "date_str"]),
            source_avail_kw=round(float(src_actual[t]), 4),
            load_base_kw=round(float(base_actual[t]), 4),
            load_fast_kw=round(float(ev_actual[t] * fast_share), 4),
            load_flex_kw=round(float(ev_actual[t] * flex_share), 4),
            is_holiday=bool(int(ev_win.loc[t, "is_holiday"])),
            weather_type=weather_type,
            temperature_c=float(temperature_c),
        ))

    # 仅在仿真主区间（0..total_hours-1）计算预测精度评估指标
    ev_rated = float(config.loads.fast_ev_rated_kw + config.loads.flex_ev_rated_kw)
    forecast_metrics: Dict[str, Dict[str, Any]] = {}
    for f_mode, f_dict in forecasts_by_mode.items():
        ev_pred_slice = [
            f_dict["load_fast_pred_kw"][t] + f_dict["load_flex_pred_kw"][t]
            for t in range(total_hours)
        ]
        forecast_metrics[f_mode] = {
            "source": compute_forecast_metrics(
                actual=src_actual[:total_hours].tolist(),
                pred=f_dict["source_pred_kw"][:total_hours],
                rated_capacity_kw=float(config.source.rated_kw),
                lower=f_dict["source_lower_kw"][:total_hours],
                upper=f_dict["source_upper_kw"][:total_hours],
            ),
            "ev_load": compute_forecast_metrics(
                actual=ev_actual[:total_hours].tolist(),
                pred=ev_pred_slice,
                rated_capacity_kw=ev_rated,
                lower=f_dict["load_ev_lower_kw"][:total_hours],
                upper=f_dict["load_ev_upper_kw"][:total_hours],
            ),
            "base_load": compute_forecast_metrics(
                actual=base_actual[:total_hours],
                pred=f_dict["load_base_pred_kw"][:total_hours],
                rated_capacity_kw=float(config.loads.base_mean_kw),
            ),
        }

    meta = {
        "scenario_id": scenario_id,
        "label": label,
        "days": int(days),
        "total_hours": total_hours,
        "horizon_hours": horizon,
        "cross_region_disclosure": (
            "本仿真组合使用了浙江 5 站风光预测包（源侧）与"
            + ("广东 30 站合成负荷预测链路（荷侧）" if load_source == "lgbm_synthetic"
               else "真实公开高速服务区交易标定数据（荷侧）")
            + "，均已按装机容量显式标幺缩放至 400V 单站微网口径。"
        ),
        "source_meta": src_meta,
        "load_meta": {
            **load_meta,
            "load_source": load_source,
            "load_start_date": load_start_date,
            "load_scale_factor": round(load_scale, 6),
            "fast_ev_share": fast_share,
            "flex_ev_share": flex_share,
            "base_load_mode": config.loads.base_profile_mode,
            "base_load_mean_kw": float(config.loads.base_mean_kw),
        },
    }

    return ScenarioDataset(
        scenario_id=scenario_id,
        label=label,
        total_hours=total_hours,
        actuals=actuals,
        forecasts_by_mode=forecasts_by_mode,
        forecast_metrics=forecast_metrics,
        meta=meta,
    )


def slice_forecast_window(
    dataset: ScenarioDataset,
    forecast_mode: str,
    step_idx: int,
    horizon: int,
) -> ForecastSlice:
    """提取时刻 ``step_idx`` 控制器可见的未来 ``horizon`` 小时预测切片。"""
    if forecast_mode not in dataset.forecasts_by_mode:
        raise ValueError(
            f"未知预测模式 '{forecast_mode}'，可选: {list(dataset.forecasts_by_mode.keys())}"
        )
    f = dataset.forecasts_by_mode[forecast_mode]
    actual = dataset.actuals[step_idx]
    end = step_idx + horizon

    def _get(key: str) -> List[float]:
        arr = f[key]
        chunk = list(arr[step_idx:end])
        if len(chunk) < horizon:
            chunk.extend([chunk[-1] if chunk else 0.0] * (horizon - len(chunk)))
        return chunk

    return ForecastSlice(
        timestamp=actual.timestamp,
        hour_of_day=actual.hour_of_day,
        date_str=actual.date_str,
        is_holiday=actual.is_holiday,
        weather_type=actual.weather_type,
        temperature_c=actual.temperature_c,
        horizon=horizon,
        source_pred_kw=_get("source_pred_kw"),
        source_lower_kw=_get("source_lower_kw"),
        source_upper_kw=_get("source_upper_kw"),
        load_base_pred_kw=_get("load_base_pred_kw"),
        load_fast_pred_kw=_get("load_fast_pred_kw"),
        load_flex_pred_kw=_get("load_flex_pred_kw"),
        load_ev_lower_kw=_get("load_ev_lower_kw"),
        load_ev_upper_kw=_get("load_ev_upper_kw"),
    )


def build_preset_scenarios(config: MicrogridConfig, days: int = 1) -> Dict[str, ScenarioDataset]:
    """构建供 CLI 与网页工作台一键选择的内置验证场景集。"""
    presets = {
        "typical_combined": load_scenario_dataset(
            config=config,
            days=days,
            load_source="lgbm_synthetic",
            scenario_id="typical_combined",
            label="典型高速服务区场景（风光合并 + LightGBM 荷侧预测）",
        ),
        "real_ev_validation": load_scenario_dataset(
            config=config,
            days=days,
            load_source="calibrated_real",
            scenario_id="real_ev_validation",
            label="真实公开充电交易外验场景（风光合并 + 真实服务区 C 站）",
        ),
    }
    return presets
