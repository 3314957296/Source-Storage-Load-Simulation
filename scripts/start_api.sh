#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -x ".venv/bin/python" ]; then
  echo "未检测到 .venv，请先运行 bash scripts/setup_and_run.sh 完成环境初始化。"
  exit 1
fi

echo "启动微网仿真工作台后端: http://127.0.0.1:8010/docs"
.venv/bin/python scripts/serve_api.py
