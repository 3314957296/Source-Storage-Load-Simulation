# Windows PowerShell 一键初始化环境、运行单元测试并生成对比仿真结果
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "[1/4] 创建 Python 虚拟环境 .venv ..." -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "[2/4] 安装项目依赖 ..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "[3/4] 运行自动化单元测试 ..." -ForegroundColor Cyan
.\.venv\Scripts\pytest.exe tests -v

Write-Host "[4/4] 运行默认 24h 闭环基准对比仿真并导出图表 ..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe scripts\run_benchmark.py --days 1 --export-plots

Write-Host "`n全部完成！结果已输出至 outputs\lgbm_synthetic_combined_1d\" -ForegroundColor Green
