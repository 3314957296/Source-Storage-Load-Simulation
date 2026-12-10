# Source-Storage-Load Simulation｜1 源 1 储 3 负载直流微网闭环仿真与算法验证平台

面向高速公路服务区离网直流微电网的**纯 Python 模块化闭环仿真与算法对比平台**。本仓库为**完全自包含版本**（内嵌核心上游潮流/老化/调度源码、源侧风光预测包、荷侧特征集与 LightGBM 预训练模型及真实交易标定外验数据），协作者 `git clone` 后即可直接运行全部单元测试、多算法同条件对比实验与网页工作台后端 API。平台同时提供多服务区走廊空间能量流建模，以及基于 Modbus TCP 的控制器在环（SIL）验证接口。

---

## 一、系统拓扑与核心参数（1 源 + 1 储 + 3 异质负载）

系统采用全尺度高速服务区 400 V 直流微网星形拓扑，暂不引入动态电价博弈，聚焦**预测误差闭环验证**与**多策略功率/能量协同调度对比**：

```text
                        ┌───────────────────────────────┐
                        │  Source_Bus (1 绿电综合源)     │
                        │  额定 800 kW (风光合并/纯光伏) │
                        └───────────────┬───────────────┘
                                        │ R = 0.005 Ω
              ┌─────────────────────────┴─────────────────────────┐
              │       Storage_Bus (直流参考母线, 400 V / 1.0 pu)    │
              │  1 储能: 2000 kWh / 800 kW, SOC 10%~90%, 备用 20%  │
              └──────────┬─────────────────────┬──────────────────┘
                 R=0.005Ω│             R=0.005Ω│          R=0.005Ω│
       ┌─────────────────┴─┐     ┌─────────────┴───────┐   ┌──────┴────────────────┐
       │ Load_Base_Bus (P1)│     │ Load_FastEV_Bus (P2)│   │ Load_FlexEV_Bus (P3)  │
       │ 基础非 EV 刚性负荷 │     │ 高优先级快充 ≤240kW │   │ 可调节柔性充电 ≤240kW │
       │ 均值 60 kW (最高权)│     │ 优先全额保障         │   │ 支持限幅与延迟队列     │
       └───────────────────┘     └─────────────────────┘   └───────────────────────┘
```

- **物理底座**：复用标幺电导矩阵直流潮流（$Z_{\text{base}} = 0.16\,\Omega$，含 4 条直流支路真实 $I^2R$ 损耗与 5 节点电压校核）+ 电池日历/循环老化 SOH 退化模型。
- **预测—真值闭环**：控制器在每小时 $t$ 仅观测当前真实 $(\text{SOC}_t, \text{SOH}_t, \text{backlog}_t)$ 与未来 24h **预测窗口**；物理底座用当步**真实值**执行直流潮流平衡，底层仅自动追踪预测偏差与网损，严守物理边界并按 **P3 → P2 → P1** 优先级切负荷。

---

## 二、快速开始（支持 Python 3.10 – 3.14）

### 方式 A：一键安装并运行基准对比

**Windows（PowerShell）**：
```powershell
git clone https://github.com/3314957296/Source-Storage-Load-Simulation.git
cd Source-Storage-Load-Simulation
.\scripts\setup_and_run.ps1
```

**Linux / macOS（Bash）**：
```bash
git clone https://github.com/3314957296/Source-Storage-Load-Simulation.git
cd Source-Storage-Load-Simulation
bash scripts/setup_and_run.sh
```

### 方式 B：手动分步运行

```powershell
# 1. 创建独立虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 运行全部自动化单元测试（8 项核心物理/预测/控制器/API 校验）
.\.venv\Scripts\pytest.exe tests -v

# 3. 运行主轨 24h 闭环横向对比与预测消融并导出图表（输出至 outputs/）
.\.venv\Scripts\python.exe scripts\run_benchmark.py --days 1 --export-plots

# 4. 可选：运行真实公开充电交易外验轨（支持 --days 3 / --source-mode solar_only 等参数）
.\.venv\Scripts\python.exe scripts\run_benchmark.py --days 1 --load-source calibrated_real --export-plots
```

> 提示：Linux/macOS 请将上述 `.\.venv\Scripts\python.exe` 与 `pytest.exe` 替换为 `.venv/bin/python` 和 `.venv/bin/pytest`。

---

## 三、已接入的调度算法与预测验证模式

### 6 类非电价调度算法（统一插拔接口）

| 注册名 | 中文名 | 是否用预测 | 核心机理 |
|---|---|:-:|---|
| `no_storage` | 无储能基线 | 否 | 物理禁用 BESS，纯绿电直供 + P3→P2→P1 切负荷，量化储能本身价值 |
| `simple_balancing` | 简单供需平衡 | 否 | 调用原仓 `SimpleBalancing`，盈余充电、缺额放电，无未来前瞻 |
| `scenario_rules` | 场景规则流水线 | 否 | 复用原仓 `ScenarioDispatcher`（季节/节假日/峰谷 + SOC 软硬保护），按单站尺度适配阈值 |
| `economic_mpc` | 经济最优滚动 MPC | 点预测 | 复用原仓 `EconomicMPCStrategy`，结合 24h 预测与日历/循环老化成本滚动决策 |
| `robust_mpc` | 置信区间鲁棒 MPC | 区间预测 | 融合源侧 95% 置信下界与荷侧预测上界，在缺电预警时对 P3 柔性充电温和限幅 |
| `rolling_milp` | 滚动最优功率规划 | 点预测 | 基于 Pyomo + 开源 HiGHS 联合优化 24h 储能充放电、三路优先级负荷与 P3 延迟队列 |

### 4 档预测精度消融模式

- `oracle`：完美预测（$\hat{P} = P^{\text{act}}$，给出调度性能理论上限）
- `project`：项目真实预测模型（源侧 Time-Transformer + LightGBM，荷侧 LightGBM 预训练模型实时推理）
- `naive`：朴素昨日同期基线（24h 持久性预测，量化项目预测算法带来的闭环增量收益）
- `stress_bias`：失准压力场景（在项目预测上叠加 +30% 源高估/相位滞后与 -25% 荷低估，测试鲁棒性）

---

## 四、默认场景实测基准结果预览

以下为主轨默认场景（浙江德清站 `2021-07-20` + 广东测试集 LightGBM `2025-12-27`）的实测输出，完整示例数据已保留在 `examples/sample_outputs/`：

| 算法 (`project` 预测) | 总满足率 (%) | P1 / P2 / P3 (%) | 总未满足 (kWh) | 弃电 (kWh) | 电池老化 (元) | 终态 SOC (%) | SOC 校正净效益 (元) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_storage` | 82.57 | 99 / 89 / 60 | 896.04 | 846.46 | 182.7 | 50.00 | -5043.8 |
| `simple_balancing` | 98.00 | 100 / 100 / 94 | 102.93 | 0.00 | 279.7 | 47.58 | 4630.1 |
| `scenario_rules` | 87.06 | 100 / 98 / 63 | 665.31 | 0.00 | 266.9 | 77.24 | 1284.4 |
| `economic_mpc` | 98.00 | 100 / 100 / 94 | 102.93 | 473.49 | 246.3 | 25.60 | 4217.2 |
| `robust_mpc` | 96.74 | 100 / 100 / 90 | 167.60 | 244.00 | **238.2** | 40.05 | 3538.9 |
| `rolling_milp` | 97.85 | 100 / 100 / 93 | 110.36 | 27.24 | 278.0 | 46.37 | 4275.5 |

在预测消融中（以 `rolling_milp` 为例）：`oracle`（+4761.2 元） > `project`（+4275.5 元） > `naive`（+3909.8 元） > `stress_bias`（+3722.7 元），项目预测模型单日单站相对朴素基线带来 **+365.7 元/日** 的闭环净增效。

| 源荷预测 vs 真值 | 1 源 1 储 3 负载功率平衡 |
| :---: | :---: |
| ![源荷预测对比](examples/sample_outputs/plots/01_forecast_vs_actual.png) | ![功率平衡与SOC](examples/sample_outputs/plots/02_power_balance_1s1b3l.png) |

| 6 类调度算法横向对比 | 预测精度消融与 5 节点直流电压 |
| :---: | :---: |
| ![算法对比](examples/sample_outputs/plots/03_algorithm_comparison.png) | ![预测消融与电压](examples/sample_outputs/plots/04_forecast_ablation_and_voltage.png) |

---

## 五、对接网页工作台指南

前端协作者有两种零摩擦对接方式：

1. **静态离线演示（免装 Python）**：直接读取仓库自带的 [`examples/sample_outputs/workbench_bundle.json`](examples/sample_outputs/workbench_bundle.json)，内含 5 节点拓扑描述（`topology`）、预测与真值序列（`forecast_series`）、6 算法逐时数组（`algorithm_comparison`）和预测消融结果（`forecast_ablation`）。
2. **在线实时调参与多算法对比（FastAPI 后端）**：
   ```powershell
   # Windows
   .\scripts\start_api.ps1
   # 或 Linux / macOS
   bash scripts/start_api.sh
   ```
   服务默认启动在 `http://127.0.0.1:8010`（已开启 CORS，访问 `/docs` 查看 Swagger 在线调试文档）：
   - `GET /api/catalog`：获取默认配置、5 节点拓扑、已注册算法与预测模式清单
   - `POST /api/simulate`：指定算法、预测模式与微网参数覆写，实时返回单次闭环结果
   - `POST /api/compare`：一次性对比多算法与预测消融，返回与 `workbench_bundle.json` 完全一致的数据结构
   - `GET /api/corridor`、`POST /api/corridor/simulate`：走廊里程、充电桩规模、联络线参数与跨站能量流仿真
   - `POST /api/sil/start`、`GET /api/sil/status`、`POST /api/sil/mode`：控制器在环会话管理与外部控制器接管

3. **三个可直接操作的网页工作台**：另开一个终端，在仓库根目录运行：
   ```powershell
   python -m http.server 8088 --bind 127.0.0.1
   ```
   然后访问：
   - `http://127.0.0.1:8088/web/workbench.html`：六类算法横向对比与预测消融
   - `http://127.0.0.1:8088/web/corridor.html`：充电桩距离、源荷储位置与走廊空间能量流
   - `http://127.0.0.1:8088/web/sil.html`：Modbus TCP 控制器在环实时闭环

   外部控制器示例：先启动 SIL 会话，再运行 `python scripts/sil_demo_controller.py --port 15020`。

系统集成图位于 [`docs/figures/fig11_system_integration.png`](docs/figures/fig11_system_integration.png)，同时提供可编辑 SVG 版本。

---

## 六、如何新增自定义调度算法

只需 3 步即可将新算法接入同一套 5 节点物理微网并参与同条件横向对比：

1. 在 `sim/controllers/` 下新建模块，继承 `DispatchController` 并实现 `decide(state: PlantState, forecast: ForecastSlice) -> ControlAction`；
2. 在 `sim/controllers/__init__.py` 的 `CONTROLLER_REGISTRY` 中注册你的控制器类；
3. 运行 `python scripts/run_benchmark.py --controllers simple_balancing rolling_milp <你的算法名> --export-plots` 即可自动生成对比表与图表。

---

## 七、目录结构与数据口径说明

```text
.
├── config/default_microgrid.json   # 微网拓扑、储能、三路负载与代价权重配置
├── data/                           # 仓内自包含源/荷数据与预训练 LightGBM 模型
│   ├── source/                     # 浙江 5 站风光日前 24h 预测与真值表
│   ├── load_synthetic/             # 广东 30 站合成特征数据集（用于测试集实时推理）
│   ├── models/                     # 预训练 LightGBM 1h 模型与 Scaler（跨版本异常时自动同参复训缓存）
│   └── load_real/                  # 真实公开充电交易数据（Service District C）标定测试预测表
├── vendor/power_plant_dispatching/ # 上游调度仓最小必要只读源码快照（详见内附 UPSTREAM.md）
├── sim/                            # 仿真核心包（plant / forecast_adapter / controllers / runner / corridor / sil / api）
├── scripts/                        # CLI 对比、API 启动、外部 SIL 控制器与跨平台一键脚本
├── web/                            # 单站算法对比、走廊空间模型与 SIL 三个网页工作台
├── docs/figures/                   # 系统集成图 PNG / SVG
├── tests/                          # Pytest 自动化单元测试套件
└── examples/sample_outputs/        # 预生成的对比结果与示例图表（前端联调与文档预览用）
```

> **数据口径透明披露**：
> - 源侧数据来自浙江 5 站风光日前预测包（原装机 3400 kW），荷侧主轨来自基于广东高速运行统计校准的 30 站全年合成数据集留出测试集，外验轨来自 Zhang et al. 公开发布的真实高速服务区充电交易数据集（Service District C）。
> - 在单站 400 V 直流微网仿真中，源侧与荷侧均采用**显式标幺容量缩放**，具体缩放系数与跨区域组合说明均自动写入结果 `meta` 字段；若需替换为自定义本地数据，可通过环境变量 `MICROGRID_SOURCE_CSV`、`MICROGRID_LOAD_CSV`、`MICROGRID_MODELS_DIR`、`MICROGRID_DISPATCH_ROOT` 覆写。
