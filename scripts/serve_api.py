"""启动本地网页工作台后端 API 服务（默认监听 127.0.0.1:8010）。"""

from __future__ import annotations

import sys
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

import uvicorn  # noqa: E402


def main() -> None:
    uvicorn.run("sim.api:app", host="127.0.0.1", port=8010, reload=False)


if __name__ == "__main__":
    main()
