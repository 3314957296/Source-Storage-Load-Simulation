"""软件在环（SIL）实时闭环服务。

把现有“算法内置”的离线仿真改造成可被外部控制器接入的实时闭环：

- 仿真对象（1 源 1 储 3 负载微网）按可配置加速比逐步推进；
- 通过 Modbus TCP 从站（默认 127.0.0.1:15020）实时暴露源/荷/储状态，
  外部控制器写入储能功率与柔性充电目标，形成“控制器—对象”闭环；
- 无外部控制器时自动回落到内置算法，保证演示不中断。

寄存器映射（保持寄存器，FC3 读 / FC6、FC16 写）::

    0  步号                        1  当前小时
    2  SOC ×1000                   3  绿电可用 kW ×10
    4  基础负荷 kW ×10             5  快充需求 kW ×10
    6  柔性充电需求 kW ×10         7  储能实际功率 kW ×10（有符号）
    8  外部指令：储能功率 kW ×10   9  外部指令：柔性目标 kW ×10（0xFFFF=不限）
    10 控制模式（0=内置，1=外部）  11 运行标志（0=暂停，1=运行）
    12 绿电预测 kW ×10             13 总负荷预测 kW ×10
    14 最低电压 p.u. ×1000         15 最大支路电流 A ×10
    16 日累计未满足 kWh ×10        17 日累计弃电 kWh ×10
    18 加速比                       19 心跳计数
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from pymodbus.datastore import (
    ModbusSequentialDataBlock,
    ModbusServerContext,
    ModbusSlaveContext,
)
from pymodbus.server.sync import ModbusTcpServer

from sim.controllers import create_controller
from sim.forecast_adapter import slice_forecast_window
from sim.plant import FiveBusDCMicrogridPlant
from sim.schemas import ControlAction, MicrogridConfig, ScenarioDataset

REG_STEP = 0
REG_HOUR = 1
REG_SOC = 2
REG_SOURCE = 3
REG_LOAD_BASE = 4
REG_LOAD_FAST = 5
REG_LOAD_FLEX = 6
REG_P_BESS = 7
REG_CMD_P = 8
REG_CMD_FLEX = 9
REG_MODE = 10
REG_RUN = 11
REG_SRC_PRED = 12
REG_LOAD_PRED = 13
REG_VMIN = 14
REG_IMAX = 15
REG_UNMET = 16
REG_CURT = 17
REG_SPEED = 18
REG_HEARTBEAT = 19


def _enc_i16(value: float) -> int:
    return int(round(value)) & 0xFFFF


def _dec_i16(raw: int) -> int:
    raw = int(raw) & 0xFFFF
    return raw - 65536 if raw >= 32768 else raw


class _WritableBlock(ModbusSequentialDataBlock):
    """带写回调的保持寄存器块，用于捕获外部控制器的指令。"""

    def __init__(self, address: int, values: List[int], on_write) -> None:
        super().__init__(address, values)
        self._on_write = on_write

    def setValues(self, address, values):  # noqa: N802
        super().setValues(address, values)
        try:
            self._on_write(int(address), list(values) if isinstance(values, list) else [values])
        except Exception:  # noqa: BLE001
            pass


class SilSession:
    """一次可运行的软件在环会话。"""

    def __init__(
        self,
        config: MicrogridConfig,
        dataset: ScenarioDataset,
        controller_name: str,
        forecast_mode: str,
        speed: float,
        modbus_port: int,
    ) -> None:
        self.config = config
        self.dataset = dataset
        self.controller_name = controller_name
        self.forecast_mode = forecast_mode
        self.speed = float(speed)
        self.modbus_port = int(modbus_port)

        self.plant = FiveBusDCMicrogridPlant(config)
        self.plant.reset()
        self.controller = create_controller(controller_name, config)
        self.controller.reset(config)
        self.horizon = int(config.simulation.horizon_hours)
        self.dt = float(config.simulation.dt_hours)
        self.total_steps = len(dataset.actuals)

        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None  # type: Optional[threading.Thread]
        self.server = None  # type: Optional[ModbusTcpServer]
        self.context = None  # type: Optional[ModbusServerContext]

        self.step = 0
        self.soc = float(config.storage.soc_init)
        self.running = True
        self.external = False
        self.modbus_error = ""
        self.cmd_p_bess = 0.0
        self.cmd_flex = None  # type: Optional[float]
        self.last_write_wall = 0.0
        self.cum_unmet = 0.0
        self.cum_curt = 0.0
        self.cum_served = 0.0
        self.heartbeat = 0
        self.last: Dict[str, Any] = {}
        self.history = []  # type: List[Dict[str, Any]]

    # ------------------------------------------------------------------ Modbus
    def _on_write(self, address: int, values: List[int]) -> None:
        with self.lock:
            for offset, raw in enumerate(values):
                reg = address + offset
                if reg == REG_CMD_P:
                    self.cmd_p_bess = _dec_i16(raw) / 10.0
                elif reg == REG_CMD_FLEX:
                    self.cmd_flex = None if int(raw) == 0xFFFF else int(raw) / 10.0
                elif reg == REG_MODE:
                    self.external = bool(int(raw))
                elif reg == REG_RUN:
                    self.running = bool(int(raw))
            self.last_write_wall = time.time()

    def _start_modbus(self) -> None:
        block = _WritableBlock(0, [0] * 64, self._on_write)
        store = ModbusSlaveContext(hr=block, zero_mode=True)
        self.context = ModbusServerContext(slaves=store, single=True)
        try:
            self.server = ModbusTcpServer(
                self.context,
                address=("127.0.0.1", self.modbus_port),
                allow_reuse_address=True,
            )
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            self._write_regs({REG_SPEED: int(round(self.speed)), REG_RUN: 1, REG_MODE: 0})
        except Exception as exc:  # noqa: BLE001
            self.modbus_error = str(exc)
            self.server = None

    def _write_regs(self, mapping: Dict[int, int]) -> None:
        if self.context is None:
            return
        for reg, value in mapping.items():
            try:
                self.context[0].setValues(3, reg, [int(value) & 0xFFFF])
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------- 控制
    def set_mode(self, external: bool) -> None:
        with self.lock:
            self.external = bool(external)
        self._write_regs({REG_MODE: 1 if external else 0})

    def set_command(self, p_bess_kw: float, flex_target_kw: Optional[float]) -> None:
        with self.lock:
            self.cmd_p_bess = float(p_bess_kw)
            self.cmd_flex = None if flex_target_kw is None else float(flex_target_kw)
            self.last_write_wall = time.time()
        self._write_regs({
            REG_CMD_P: _enc_i16(self.cmd_p_bess * 10.0),
            REG_CMD_FLEX: 0xFFFF if self.cmd_flex is None else _enc_i16(self.cmd_flex * 10.0),
        })

    # ------------------------------------------------------------------- 主循环
    def start(self) -> None:
        self._start_modbus()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        # 给外部控制器留出连接、切模式的时间
        self.stop_event.wait(1.5)
        wall_per_step = 3600.0 / max(1.0, self.speed)

        while not self.stop_event.is_set() and self.step < self.total_steps:
            if not self.running:
                self.stop_event.wait(0.2)
                continue

            t0 = time.time()
            idx = self.step
            actual = self.dataset.actuals[idx]
            state = self.plant.get_state(actual.timestamp)
            forecast = slice_forecast_window(
                dataset=self.dataset,
                forecast_mode=self.forecast_mode,
                step_idx=idx,
                horizon=self.horizon,
            )

            with self.lock:
                external = self.external
                cmd_p = self.cmd_p_bess
                cmd_flex = self.cmd_flex
                fresh = (time.time() - self.last_write_wall) < max(2.0, wall_per_step * 2.0)

            if external and fresh:
                action = ControlAction(
                    p_bess_cmd_kw=cmd_p,
                    flex_ev_target_kw=cmd_flex,
                    bess_enabled=True,
                    strategy_tag="SIL-外部控制器",
                    solve_time_ms=0.0,
                )
                source = "外部控制器"
            else:
                action = self.controller.decide(state, forecast)
                source = "内置算法回落" if external else "内置算法"

            rec = self.plant.step(
                actual=actual,
                action=action,
                forecast_snapshot=(
                    forecast.source_pred_kw[0],
                    forecast.load_base_pred_kw[0],
                    forecast.load_fast_pred_kw[0],
                    forecast.load_flex_pred_kw[0],
                ),
                dt_hours=self.dt,
            )

            unmet = (
                rec.load_base_shed_kw + rec.load_fast_shed_kw + rec.load_flex_shed_kw
            ) * self.dt
            curt = rec.source_curtailed_kw * self.dt
            load = rec.load_base_req_kw + rec.load_fast_req_kw + rec.load_flex_arrival_kw
            served = rec.load_base_served_kw + rec.load_fast_served_kw + rec.load_flex_served_kw

            with self.lock:
                self.step = idx + 1
                self.soc = rec.soc_end
                self.cum_unmet += unmet
                self.cum_curt += curt
                self.cum_served += served * self.dt
                self.heartbeat += 1
                self.last = {
                    "step": idx + 1,
                    "hour": rec.hour_of_day,
                    "soc": round(rec.soc_end, 4),
                    "source_kw": round(rec.source_avail_kw, 2),
                    "load_kw": round(load, 2),
                    "p_bess_kw": round(rec.p_bess_act_kw, 2),
                    "voltage_pu": round(rec.vmin_pu, 4),
                    "unmet_kwh": round(unmet, 3),
                    "curtailed_kwh": round(curt, 3),
                    "action_source": source,
                    "external_stale": bool(external and not fresh),
                }
                self.history.append(dict(self.last))
                if len(self.history) > 288:
                    self.history = self.history[-288:]

            self._write_regs({
                REG_STEP: self.step,
                REG_HOUR: rec.hour_of_day,
                REG_SOC: int(round(rec.soc_end * 1000)),
                REG_SOURCE: _enc_i16(rec.source_avail_kw * 10),
                REG_LOAD_BASE: _enc_i16(rec.load_base_req_kw * 10),
                REG_LOAD_FAST: _enc_i16(rec.load_fast_req_kw * 10),
                REG_LOAD_FLEX: _enc_i16(rec.load_flex_arrival_kw * 10),
                REG_P_BESS: _enc_i16(rec.p_bess_act_kw * 10),
                REG_SRC_PRED: _enc_i16(rec.source_pred_kw * 10),
                REG_LOAD_PRED: _enc_i16(
                    (rec.load_base_pred_kw + rec.load_fast_pred_kw + rec.load_flex_pred_kw) * 10
                ),
                REG_VMIN: int(round(rec.vmin_pu * 1000)),
                REG_IMAX: _enc_i16(rec.max_branch_current_a * 10),
                REG_UNMET: _enc_i16(self.cum_unmet * 10),
                REG_CURT: _enc_i16(self.cum_curt * 10),
                REG_SPEED: int(round(self.speed)),
                REG_HEARTBEAT: self.heartbeat,
            })

            elapsed = time.time() - t0
            self.stop_event.wait(max(0.0, wall_per_step - elapsed))

        with self.lock:
            self.running = False
        self._write_regs({REG_RUN: 0})

    # ------------------------------------------------------------------- 输出
    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            last = dict(self.last)
            history = list(self.history[-72:])
            return {
                "active": True,
                "running": self.running,
                "step": self.step,
                "total_steps": self.total_steps,
                "speed": self.speed,
                "controller_name": self.controller_name,
                "forecast_mode": self.forecast_mode,
                "external": self.external,
                "modbus_port": self.modbus_port,
                "modbus_error": self.modbus_error,
                "totals": {
                    "unmet_kwh": round(self.cum_unmet, 3),
                    "curtailed_kwh": round(self.cum_curt, 3),
                    "served_kwh": round(self.cum_served, 3),
                },
                "last": last,
                "history": history,
            }

    def stop(self) -> None:
        with self.lock:
            self.running = False
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        if self.server is not None:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:  # noqa: BLE001
                pass


_MANAGER_LOCK = threading.Lock()
_SESSION = None  # type: Optional[SilSession]


def get_session() -> Optional[SilSession]:
    with _MANAGER_LOCK:
        return _SESSION


def start_session(
    config: MicrogridConfig,
    dataset: ScenarioDataset,
    controller_name: str,
    forecast_mode: str,
    speed: float,
    modbus_port: int,
) -> SilSession:
    global _SESSION
    with _MANAGER_LOCK:
        if _SESSION is not None:
            _SESSION.stop()
        session = SilSession(
            config=config,
            dataset=dataset,
            controller_name=controller_name,
            forecast_mode=forecast_mode,
            speed=speed,
            modbus_port=modbus_port,
        )
        _SESSION = session
        session.start()
        return session


def stop_session() -> None:
    global _SESSION
    with _MANAGER_LOCK:
        if _SESSION is not None:
            _SESSION.stop()
            _SESSION = None


def status_payload() -> Dict[str, Any]:
    session = get_session()
    if session is None:
        return {"active": False}
    return session.snapshot()
