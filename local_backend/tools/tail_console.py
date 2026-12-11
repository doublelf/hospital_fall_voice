"""
实时查看本地后端 storage/ 接收到的数据。

- tail -f detections.jsonl, 格式化打印每帧摘要
- 告警另起高亮输出

运行:
    python3 tools/tail_console.py
    python3 tools/tail_console.py --storage ../storage
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

RED = "\033[31m"
GRN = "\033[32m"
YEL = "\033[33m"
DIM = "\033[2m"
RST = "\033[0m"


def fmt_track(d: dict) -> str:
    color = GRN
    s = d.get("state", "?")
    if s in ("falling", "fallen"):
        color = RED
    elif s in ("crouching",):
        color = YEL
    return f"{color}id{d.get('track_id')}/{s}{RST}"


def follow(path: Path, is_alert: bool, poll: float = 0.3):
    if not path.exists():
        print(f"[waiting] {path} not yet created by server...", flush=True)
    pos = 0
    last_size = 0
    while True:
        try:
            cur = path.stat().st_size if path.exists() else 0
        except FileNotFoundError:
            time.sleep(poll)
            continue
        if cur > pos:
            with open(path, "r", encoding="utf-8") as f:
                f.seek(pos)
                chunk = f.read(cur - pos)
            pos = cur
            for line in chunk.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    print(f"{DIM}[bad-json] {line[:80]}{RST}")
                    continue
                ts = time.strftime("%H:%M:%S", time.localtime(rec.get("ts", time.time())))
                if is_alert:
                    state = rec.get("state", "?")
                    color = RED if state == "fallen" else YEL
                    print(f"{DIM}{ts}{RST} {color}[ALERT]{RST} "
                          f"frame={rec.get('frame_id')} track={rec.get('track_id')} "
                          f"state={state} reason={rec.get('reason')} "
                          f"box={rec.get('box')}", flush=True)
                else:
                    dets = rec.get("detections", [])
                    tracks = " ".join(fmt_track(d) for d in dets) or "-"
                    print(f"{DIM}{ts}{RST} frame={rec.get('frame_id'):>5}  "
                          f"loop={rec.get('fps_loop', 0):5.1f}  "
                          f"npu={rec.get('fps_npu', 0):6.1f}  "
                          f"det={len(dets):>2}  {tracks}", flush=True)
        elif cur < last_size:
            pos = 0
            last_size = 0
            print(f"{YEL}[rotated]{RST} {path} truncated, restarting from 0", flush=True)
        last_size = cur
        time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description="mefall receiver tail")
    parser.add_argument("--storage", type=str, default="./storage",
                        help="storage dir (default: ./storage = ../local_backend/storage when run from tools/)")
    parser.add_argument("--mode", choices=["detections", "alerts", "both"],
                        default="both")
    args = parser.parse_args()
    storage = Path(args.storage).resolve()
    print(f"[info] tailing {storage} (mode={args.mode}), Ctrl+C to stop\n",
          file=sys.stderr, flush=True)

    if args.mode == "both":
        from threading import Thread
        workers = []
        if (storage / "detections.jsonl").exists() or True:
            t1 = Thread(target=follow,
                        args=(storage / "detections.jsonl", False),
                        daemon=True)
            t1.start(); workers.append(t1)
        if (storage / "alerts.jsonl").exists() or True:
            t2 = Thread(target=follow,
                        args=(storage / "alerts.jsonl", True),
                        daemon=True)
            t2.start(); workers.append(t2)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[bye]", flush=True)
            sys.exit(0)
    elif args.mode == "alerts":
        follow(storage / "alerts.jsonl", True)
    else:
        follow(storage / "detections.jsonl", False)


if __name__ == "__main__":
    main()
