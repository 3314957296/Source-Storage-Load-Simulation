#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/4] 创建 Python 虚拟环境 .venv ..."
  python3 -m venv .venv
fi

echo "[2/4] 安装项目依赖 ..."
.venv/bin/python -m pip install -r requirements.txt

echo "[3/4] 运行自动化单元测试 ..."
.venv/bin/pytest tests -v

echo "[4/4] 运行默认 24h 闭环基准对比仿真并导出图表 ..."
.venv/bin/python scripts/run_benchmark.py --days 1 --export-plots

echo "全部完成！结果已输出至 outputs/lgbm_synthetic_combined_1d/"
