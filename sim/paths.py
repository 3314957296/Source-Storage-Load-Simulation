"""仓库内自包含路径解析（支持独立克隆运行与外部路径覆写）。

路径查找优先级：
1. 环境变量覆写（``MICROGRID_*``）；
2. 本仓库内置的 ``vendor/`` 与 ``data/`` 目录（协作者克隆即用，无外部依赖）；
3. 历史工作区父目录资产（兼容本地一体化开发目录）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

SIM_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SIM_ROOT.parent

VENDOR_DISPATCH_ROOT = SIM_ROOT / "vendor" / "power_plant_dispatching"
DATA_ROOT = SIM_ROOT / "data"
DEFAULT_CONFIG_PATH = SIM_ROOT / "config" / "default_microgrid.json"
CACHE_DIR = SIM_ROOT / ".cache"
OUTPUTS_DIR = SIM_ROOT / "outputs"

# 外部父目录历史路径（仅作后备）
DISPATCH_REPO_ROOT = WORKSPACE_ROOT / "power_plant_dispatching"
GREEN_POWER_PKG_ROOT = WORKSPACE_ROOT / "green_power_dispatch_package"
ENERGY_PRED_ROOT = WORKSPACE_ROOT / "能动" / "预测模型"


def _first_existing(candidates: list[Optional[Path]]) -> Optional[Path]:
    for item in candidates:
        if item is not None and item.exists():
            return item
    return None


def resolve_dispatch_root() -> Path:
    """解析上游调度算法源码根目录（优先使用仓内 vendor/ 快照）。"""
    env_dir = os.environ.get("MICROGRID_DISPATCH_ROOT")
    found = _first_existing([
        Path(env_dir) if env_dir else None,
        VENDOR_DISPATCH_ROOT,
        DISPATCH_REPO_ROOT,
    ])
    if found is None:
        raise FileNotFoundError(
            f"未找到上游调度核心代码目录，请确认 {VENDOR_DISPATCH_ROOT} 存在"
        )
    return found


def ensure_dispatch_repo_on_path() -> Path:
    """将上游核心调度代码根目录加入 sys.path（幂等，优先仓内 vendor/）。"""
    root = resolve_dispatch_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def resolve_source_csv_path() -> Path:
    """解析源侧风光预测表路径。"""
    env_p = os.environ.get("MICROGRID_SOURCE_CSV")
    found = _first_existing([
        Path(env_p) if env_p else None,
        DATA_ROOT / "source" / "final_dispatch_table.csv",
        GREEN_POWER_PKG_ROOT / "final_dispatch_table.csv",
    ])
    if found is None:
        raise FileNotFoundError(
            "未找到源侧预测文件 final_dispatch_table.csv，"
            f"请检查 {DATA_ROOT / 'source'} 或设置环境变量 MICROGRID_SOURCE_CSV"
        )
    return found


def resolve_load_synthetic_csv_path() -> Path:
    """解析荷侧主轨特征数据集路径。"""
    env_p = os.environ.get("MICROGRID_LOAD_CSV")
    found = _first_existing([
        Path(env_p) if env_p else None,
        DATA_ROOT / "load_synthetic" / "ml_feature_dataset.csv",
        ENERGY_PRED_ROOT / "ml_feature_dataset.csv",
    ])
    if found is None:
        raise FileNotFoundError(
            "未找到荷侧特征数据集 ml_feature_dataset.csv，"
            f"请检查 {DATA_ROOT / 'load_synthetic'} 或设置环境变量 MICROGRID_LOAD_CSV"
        )
    return found


def resolve_models_dir() -> Optional[Path]:
    """解析荷侧预训练 LightGBM 权重目录。"""
    env_p = os.environ.get("MICROGRID_MODELS_DIR")
    return _first_existing([
        Path(env_p) if env_p else None,
        DATA_ROOT / "models",
        DISPATCH_REPO_ROOT / "prediction" / "cv" / "models" / "models",
    ])


def resolve_real_ev_prebuilt_paths(site_slug: str) -> tuple[Path, Path]:
    """返回仓内预构建的真实交易标定预测 CSV 与元数据路径。"""
    return (
        DATA_ROOT / "load_real" / f"real_ev_test_predictions_{site_slug}.csv",
        DATA_ROOT / "load_real" / f"real_ev_test_meta_{site_slug}.json",
    )


def resolve_raw_charging_csv_path() -> Optional[Path]:
    """解析可选的原始真实交易大表路径（仅当用户从头重跑标定时需要）。"""
    env_p = os.environ.get("MICROGRID_RAW_CHARGING_CSV")
    return _first_existing([
        Path(env_p) if env_p else None,
        DATA_ROOT / "load_real" / "Charging_Data.csv",
        DISPATCH_REPO_ROOT / "Dataset" / "Charging_Data.csv",
    ])


def display_relative_path(path: Path) -> str:
    """将绝对路径转为便于日志与 JSON 元数据展示的相对路径。"""
    for base in (SIM_ROOT, WORKSPACE_ROOT):
        try:
            return str(path.resolve().relative_to(base.resolve())).replace("\\", "/")
        except ValueError:
            continue
    return path.name
