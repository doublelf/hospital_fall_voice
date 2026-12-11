"""
实时语音通话 WebSocket 中继 (v5).

与 video_hub.py / ws_hub.py 平行, 但这是 *双向* 中继:
    role=edge    端侧 (reComputer)   -- 麦克风上行 / 扬声器下行
    role=client  浏览器 (监护端)      -- 麦克风上行 / 扬声器下行

消息格式 (binary frame):
    PCM S16LE / 16kHz / mono, 4000 字节 = 125ms 一块.

消息格式 (text frame, JSON):
    {"type": "hello",       "role": "edge", "edge_online": true, "sample_rate": 16000}
    {"type": "edge_status", "online": true}
    {"type": "call_begin",  "ts": 1791700000.0}
    {"type": "call_end",    "ts": ..., "duration": 83.0}
    {"type": "stats",       "rx_bytes": N, "tx_bytes": M, "frames": K}
    {"type": "vad",         "speaking": true}
    {"type": "ping"}

重要: 每个连接带一把 asyncio.Lock.
    同一时刻可能有多个任务往同一个 socket 写 (端侧上行转发 + 浏览器上行转发
    + 控制消息广播), 而 Starlette 的 WebSocket.send() **不是并发安全的** ——
    并发写会破坏底层 SSL transport 的写缓冲, 表现为
    "Fatal error on SSL protocol / IndexError: deque index out of range",
    连接直接被杀掉. 所以所有写操作必须串行化.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Optional


class CallConn:
    """一条通话连接 — WebSocket + 写锁."""

    __slots__ = ("ws", "lock", "role")

    def __init__(self, ws, role: str):
        self.ws = ws
        self.role = role
        self.lock = asyncio.Lock()

    async def send_bytes(self, payload: bytes) -> bool:
        async with self.lock:
            try:
                await self.ws.send_bytes(payload)
                return True
            except Exception:
                return False

    async def send_text(self, text: str) -> bool:
        async with self.lock:
            try:
                await self.ws.send_text(text)
                return True
            except Exception:
                return False

    async def send_json(self, msg: dict) -> bool:
        return await self.send_text(json.dumps(msg, ensure_ascii=False))


class CallHub:
    """通话连接管理 — 维护 edge / client 两个连接集合 + 双向转发."""

    def __init__(self, max_edges: int = 2, max_clients: int = 4):
        self._edges: dict[int, CallConn] = {}
        self._clients: dict[int, CallConn] = {}
        self._lock = asyncio.Lock()
        self.max_edges = max_edges
        self.max_clients = max_clients

        self._stats = {
            "rx_bytes": 0,       # 端侧 -> 服务端 (edge 上行)
            "tx_bytes": 0,       # 服务端 -> 端侧 (下发到板端)
            "cli_rx_bytes": 0,   # 浏览器 -> 服务端
            "cli_tx_bytes": 0,   # 服务端 -> 浏览器
            "frames": 0,         # 端侧上行帧数
            "cli_frames": 0,     # 浏览器上行帧数
            "dropped": 0,        # 转发时对方不在线而丢弃的字节
        }
        self._started_at = time.time()

    # ------------------------------------------------------------ 连接管理
    async def connect(self, ws, role: str) -> Optional[CallConn]:
        await ws.accept()
        async with self._lock:
            if role == "edge":
                if len(self._edges) >= self.max_edges:
                    await ws.close(code=1013, reason="too many edges")
                    return None
                conn = CallConn(ws, role)
                self._edges[id(conn)] = conn
            else:
                if len(self._clients) >= self.max_clients:
                    await ws.close(code=1013, reason="too many clients")
                    return None
                conn = CallConn(ws, role)
                self._clients[id(conn)] = conn
        return conn

    async def disconnect(self, conn: Optional[CallConn]) -> None:
        if conn is None:
            return
        async with self._lock:
            self._edges.pop(id(conn), None)
            self._clients.pop(id(conn), None)
        if conn.role == "edge":
            # 端侧掉线 -> 通知所有浏览器
            await self.notify_clients({"type": "edge_status", "online": self.edge_online})

    # ------------------------------------------------------------ 音频转发
    async def to_edge(self, payload: bytes) -> int:
        """浏览器上行 -> 端侧扬声器."""
        async with self._lock:
            edges = list(self._edges.values())
        if not edges:
            self._stats["dropped"] += len(payload)
            return 0
        ok = 0
        for c in edges:
            if await c.send_bytes(payload):
                ok += 1
        self._stats["tx_bytes"] += len(payload) * ok
        return ok

    async def to_clients(self, payload: bytes) -> int:
        """端侧上行 -> 所有浏览器扬声器."""
        # 无论有没有客户端在线, 都统计接收到的字节 (真实上行码率)
        self._stats["rx_bytes"] += len(payload)
        self._stats["frames"] += 1
        async with self._lock:
            clients = list(self._clients.values())
        if not clients:
            self._stats["dropped"] += len(payload)
            return 0
        ok = 0
        for c in clients:
            if await c.send_bytes(payload):
                ok += 1
        self._stats["cli_tx_bytes"] += len(payload) * ok
        return ok

    def count_client_up(self, payload: bytes) -> None:
        """统计浏览器上行字节."""
        self._stats["cli_rx_bytes"] += len(payload)
        self._stats["cli_frames"] += 1

    # ------------------------------------------------------------ 控制消息
    async def notify_clients(self, msg: dict) -> int:
        """给所有浏览器推一条 JSON 控制消息."""
        async with self._lock:
            clients = list(self._clients.values())
        ok = 0
        for c in clients:
            if await c.send_json(msg):
                ok += 1
        return ok

    async def notify_edges(self, msg: dict) -> int:
        async with self._lock:
            edges = list(self._edges.values())
        ok = 0
        for c in edges:
            if await c.send_json(msg):
                ok += 1
        return ok

    # ------------------------------------------------------------ 状态
    @property
    def edge_online(self) -> bool:
        return len(self._edges) > 0

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def snapshot(self) -> dict:
        s = dict(self._stats)
        s.update({
            "edge_online": self.edge_online,
            "edge_count": self.edge_count,
            "client_count": self.client_count,
            "uptime_s": round(time.time() - self._started_at, 1),
        })
        return s
