"""外部控制器示例：通过 Modbus TCP 接入 SIL 仿真对象。

用法（先在网页或 API 启动 SIL 会话）：
    python scripts/sil_demo_controller.py --port 15020

控制器按当前净功率与 SOC 给出储能功率指令，演示“控制器—对象”闭环。
"""

from __future__ import annotations

import argparse
import time

from pymodbus.client.sync import ModbusTcpClient


def _s16(raw: int) -> int:
    raw = int(raw) & 0xFFFF
    return raw - 65536 if raw >= 32768 else raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=15020)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--limit", type=float, default=300.0)
    args = parser.parse_args()

    client = ModbusTcpClient(args.host, port=args.port)
    if not client.connect():
        print("无法连接 Modbus 从站，请先启动 SIL 会话")
        return
    print("已连接 %s:%d，切换为外部控制模式" % (args.host, args.port))
    client.write_register(10, 1, unit=1)  # 外部控制
    client.write_register(11, 1, unit=1)  # 运行

    try:
        while True:
            rr = client.read_holding_registers(0, 20, unit=1)
            if rr.isError():
                print("读取失败:", rr)
                time.sleep(args.interval)
                continue
            r = rr.registers
            step, hour, soc = r[0], r[1], r[2] / 1000.0
            source = r[3] / 10.0
            load = (r[4] + r[5] + r[6]) / 10.0
            net = source - load

            if net > 5.0 and soc < 0.85:
                cmd = -min(net, args.limit)   # 盈余充电
            elif net < -5.0 and soc > 0.22:
                cmd = min(-net, args.limit)   # 缺额放电
            else:
                cmd = 0.0

            client.write_register(8, int(round(cmd * 10)) & 0xFFFF, unit=1)
            client.write_register(9, 0xFFFF, unit=1)  # 柔性负荷不额外限幅
            print(
                "step=%2d %02d:00 SOC=%5.1f%% 源=%6.1f kW 荷=%6.1f kW 指令=%+7.1f kW"
                % (step, hour, soc * 100, source, load, cmd)
            )
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n退出外部控制器")
    finally:
        client.close()


if __name__ == "__main__":
    main()
