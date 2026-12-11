"""
视频流 WebSocket 广播 hub (v2).
与 ws_hub.py 平行, 独立连接集, 避免告警链路阻塞.

消息格式 (binary frame):
    直接发 JPEG bytes (浏览器用 <img> 或 canvas decode)

消息格式 (text frame, JSON):
    {"type": "frame_meta", "ts": ..., "size": N}  (可选, 当前未启用)
"""
from __future__ import annotations

import asyncio
from typing import Any


class VideoHub:
    def __init__(self, max_clients: int = 4):
        self._clients: set[Any] = set()
        self._lock = asyncio.Lock()
        self.max_clients = max_clients

    async def connect(self, ws) -> bool:
        await ws.accept()
        async with self._lock:
            if len(self._clients) >= self.max_clients:
                await ws.close(code=1013, reason="too many viewers")
                return False
            self._clients.add(ws)
            return True

    async def disconnect(self, ws) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, payload: bytes) -> int:
        if not self._clients:
            return 0
        dead = []
        async with self._lock:
            clients = list(self._clients)
        for ws in clients:
            try:
                await ws.send_bytes(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)
        return len(clients) - len(dead)

    @property
    def client_count(self) -> int:
        return len(self._clients)