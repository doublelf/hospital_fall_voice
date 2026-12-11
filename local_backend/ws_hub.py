"""
WebSocket 连接管理 — 维护当前连接集合 + 广播 JSON 消息。
"""
from __future__ import annotations

import asyncio
import json
from typing import Any


class WSHub:
    def __init__(self):
        self._clients: set[Any] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, msg: dict) -> int:
        text = json.dumps(msg, ensure_ascii=False)
        dead = []
        async with self._lock:
            clients = list(self._clients)
        for ws in clients:
            try:
                await ws.send_text(text)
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