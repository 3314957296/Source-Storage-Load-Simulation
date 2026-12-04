# Windows PowerShell 一键启动网页工作台 FastAPI 后端服务
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "未检测到 .venv，请先运行 .\scripts\setup_and_run.ps1 完成环境初始化。" -ForegroundColor Red
    exit 1
}

Write-Host "启动微网仿真工作台后端: http://127.0.0.1:8010/docs" -ForegroundColor Green
.\.venv\Scripts\python.exe scripts\serve_api.py
