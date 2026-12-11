"""
asyncio 文件监听器 — 监控 storage/*.jsonl 的新行 → 解析 → 回调。

与 ingest 写入路径解耦：仅读 storage/，不持锁，与 FastAPI handler 无竞争。

实现细节:
    阻塞 I/O (open/read) 跑在 thread executor 里, 不阻塞 event loop。
    每行回调用 create_task 派发, 让 on_line 也异步执行。

用法:
    tail = FileTail(storage_dir, on_line=lambda kind, rec: ...)
    await tail.start()       # 启动后台 task
    await tail.stop()
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Awaitable, Callable, Optional


LineCallback = Callable[[str, dict], Awaitable[None]]


def _read_new_chunk(path: Path, pos: int) -> tuple[str, int]:
    cur = path.stat().st_size if path.exists() else 0
    if cur <= pos:
        return "", cur
    with open(path, "r", encoding="utf-8") as f:
        f.seek(pos)
        chunk = f.read(cur - pos)
    return chunk, cur


class FileTail:
    def __init__(self, storage_dir: Path,
                 on_line: LineCallback,
                 poll_interval: float = 0.2):
        self.storage_dir = storage_dir
        self.on_line = on_line
        self.poll_interval = poll_interval
        self._tasks: list[asyncio.Task] = []
        self._stop = asyncio.Event()

    def paths(self) -> dict[str, Path]:
        return {
            "detection": self.storage_dir / "detections.jsonl",
            "alert": self.storage_dir / "alerts.jsonl",
        }

    async def start(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        for kind in self.paths():
            self._tasks.append(asyncio.create_task(self._tail_file(kind)))

    async def stop(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks.clear()

    async def _tail_file(self, kind: str) -> None:
        path = self.paths()[kind]
        pos = 0
        last_size = 0
        while not self._stop.is_set():
            try:
                chunk, cur = await asyncio.to_thread(_read_new_chunk, path, pos)
            except Exception as e:
                print(f"[FileTail] {kind} read err: {e}", flush=True)
                await asyncio.sleep(self.poll_interval)
                continue

            if chunk:
                pos = cur
                for line in chunk.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    try:
                        await self.on_line(kind, rec)
                    except Exception as e:
                        print(f"[FileTail] on_line err: {e}", flush=True)
            elif cur < last_size:
                pos = 0
                print(f"[FileTail] {path} rotated, restart from 0", flush=True)

            last_size = cur
            await asyncio.sleep(self.poll_interval)