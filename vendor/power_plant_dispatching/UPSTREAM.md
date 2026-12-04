# 上游只读核心源码说明

本目录内嵌了上游调度仓库中本仿真平台直接调用的最小必要核心模块快照，以便协作者克隆本仓库后无需额外配置父目录路径即可直接运行。

- **上游仓库**：`https://github.com/khazix101/power_plant_dispatching`
- **同步分支与提交**：`master` @ `d24ff75` (`Merge pull request #1 from khazix101/research/dc-microgrid-dynamic-soc`)
- **内嵌范围**：完整保留 `src/` 核心源码包（含 `battery/`、`data/`、`game/`、`strategy/`、`utils/`，合计不足 250 KB），主要直接调用：
  - `src/game/dc_microgrid.py`：标幺电导矩阵直流微网潮流（`DCMicrogridPowerFlow`）与动态储能状态（`DCSOCState`）
  - `src/game/soh.py`、`src/battery/asset_eval.py`、`src/battery/group.py`：电池日历老化与循环老化 SOH 模型
  - `src/game/solvers.py`：Pyomo 求解器工厂（优先 Gurobi / 开源 HiGHS）
  - `src/strategy/storage_strategy.py`、`conditions.py`、`scenario_defs.py`、`dispatcher.py`：规则与场景调度流水线
  - `src/strategy/mpc/economic_mpc.py`：经济最优滚动 MPC（`EconomicMPCStrategy`）

> 若上游算法更新，可通过设置环境变量 `MICROGRID_DISPATCH_ROOT` 指向本地最新版 `power_plant_dispatching` 仓库，或同步更新本目录对应文件。
