"""
mefall / 本地电脑后端 — FastAPI ingest + WebSocket + dashboard (v2 双链路)

接收边缘 (reComputer) POST:
    /ingest/detections  单帧检测 (JSON)
    /ingest/alerts      单条告警 v1 (JSON) [legacy]
    /ingest/alerts_v2   告警 v2: alert JSON + before/current/after 3 JPEG (multipart)
    /ingest/video       原始视频单帧 JPEG (multipart file=)  [v2 视频流链路]

查询 / 控制:
    GET  /api/detections?limit=N
    GET  /api/alerts?limit=N
    GET  /api/persons                                  [v2]
    GET  /api/persons/{pid}/events                     [v2]
    GET  /api/persons/{pid}/events/{eid}               [v2]
    GET  /api/persons/{pid}/frames/{eid}/{kind}        [v2: before|current|after]
    GET  /api/fall_config
    POST /api/fall_config
    WS   /ws/live     告警链路实时推送
    WS   /ws/video    原始视频链路二进制 JPEG 推送     [v2]
    WS   /ws/call     实时语音通话 (role=edge|client)  [v5]
    GET  /api/calls   通话记录                        [v5]
    GET  /api/call_stats                             [v5]
    GET  /            dashboard 页面

存储:
    storage/detections.jsonl
    storage/alerts.jsonl
    storage/fall_alarm/{person_id}/{event_id}/{before|current|after}.jpg
    storage/fall_config.json
    storage/calls/{call_id}/{edge,client}.{pcm,wav}
    storage/calls.jsonl

运行:
    python3 server.py --host 0.0.0.0 --port 8000
    # 额外启用 HTTPS (浏览器麦克风需要安全上下文):
    python3 server.py --ssl-certfile certs/cert.pem --ssl-keyfile certs/key.pem
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config_store import DEFAULTS, ConfigStore
from file_tail import FileTail
from video_hub import VideoHub
from ws_hub import WSHub
from call_hub import CallHub
from asyncio_ssl_patch import apply_sslproto_fix

# CPython asyncio TLS 写缓冲竞态补丁 (通话音频走 wss 时会随机打断连接)
apply_sslproto_fix()


_storage_dir: Path = Path("./storage")
_alarm_dir: Path = Path("./storage/fall_alarm")
_voice_dir: Path = Path("./storage/voice_alerts")
_voice_path: Path = Path("./storage/voice_alerts.jsonl")
_call_dir: Path = Path("./storage/calls")
_call_path: Path = Path("./storage/calls.jsonl")
_file_lock = threading.Lock()
_voice_lock = threading.Lock()
_call_lock = threading.Lock()
_stats = {
    "detections_lines": 0,
    "alerts_lines": 0,
    "events_count": 0,
    "voice_alerts_lines": 0,
    "last_frame_id": None,
    "last_alert_ts": None,
    "last_voice_ts": None,
    "started_at": time.time(),
}


def _open_append(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "a", encoding="utf-8", buffering=1)


def _scan_history(det_path: Path, alert_path: Path):
    with _file_lock:
        try:
            with open(det_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    _stats["detections_lines"] += 1
                    try:
                        _stats["last_frame_id"] = json.loads(line).get("frame_id")
                    except Exception:
                        pass
        except FileNotFoundError:
            pass
        try:
            with open(alert_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    _stats["alerts_lines"] += 1
                    try:
                        _stats["last_alert_ts"] = json.loads(line).get("ts")
                    except Exception:
                        pass
        except FileNotFoundError:
            pass


def _scan_history_voice(voice_path: Path):
    """扫描 voice_alerts.jsonl, 累加计数 + 取最后时间戳."""
    with _voice_lock:
        try:
            with open(voice_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    _stats["voice_alerts_lines"] = _stats.get("voice_alerts_lines", 0) + 1
                    try:
                        _stats["last_voice_ts"] = json.loads(line).get("ts")
                    except Exception:
                        pass
        except FileNotFoundError:
            pass


async def _broadcast_line(kind: str, rec: dict):
    """FileTail 回调 — 新行 → 广播给所有 WebSocket 客户端。"""
    msg_type = "detection" if kind == "detection" else "alert"
    if hub:
        await hub.broadcast({"type": msg_type, "data": rec})


async def _broadcast_alert_v2(alert_rec: dict, pid: str, eid: str, kinds: list[str]):
    """v2 告警事件 → 推送到 /ws/live, 含 person_id / event_id / 3 张图 URL."""
    if hub:
        await hub.broadcast({
            "type": "alert_v2",
            "data": {
                **alert_rec,
                "person_id": pid,
                "event_id": eid,
                "frame_kinds": kinds,
                "frame_urls": {
                    k: f"/api/persons/{pid}/frames/{eid}/{k}" for k in kinds
                },
            },
        })


@asynccontextmanager
async def lifespan(app: FastAPI):
    _storage_dir.mkdir(parents=True, exist_ok=True)
    _alarm_dir.mkdir(parents=True, exist_ok=True)
    _voice_dir.mkdir(parents=True, exist_ok=True)
    _call_dir.mkdir(parents=True, exist_ok=True)
    app.state.det_f = _open_append(_storage_dir / "detections.jsonl")
    app.state.alert_f = _open_append(_storage_dir / "alerts.jsonl")
    app.state.voice_f = _open_append(_voice_path)
    app.state.call_f = _open_append(_call_path)
    _scan_history(_storage_dir / "detections.jsonl", _storage_dir / "alerts.jsonl")
    _scan_history_voice(_voice_path)
    app.state.config_store = ConfigStore(_storage_dir / "fall_config.json")

    global hub, video_hub, call_hub
    hub = WSHub()
    video_hub = VideoHub(max_clients=4)
    call_hub = CallHub(max_edges=2, max_clients=4)
    app.state.tail = FileTail(_storage_dir, on_line=_broadcast_line)
    await app.state.tail.start()
    print(f"[INFO] FileTail started -> {_storage_dir}", flush=True)
    print(f"[INFO] VideoHub started (max_clients=4)", flush=True)
    print(f"[INFO] CallHub started (max_edges=2, max_clients=4)", flush=True)
    # 通知 HTTPS 实例可以启动了 (双端口共用同一套 hub)
    app.state.ready.set()

    try:
        yield
    finally:
        await app.state.tail.stop()
        app.state.det_f.close()
        app.state.alert_f.close()
        app.state.voice_f.close()
        app.state.call_f.close()


app = FastAPI(title="mefall local backend", version="0.4.0", lifespan=lifespan)
app.state.ready = asyncio.Event()
hub: WSHub = None
video_hub: VideoHub = None
call_hub: CallHub = None


# ---------------------------------------------------------------- Ingest
@app.post("/ingest/detections")
async def ingest_detections(request: Request):
    try:
        record = await request.json()
    except Exception as e:
        return JSONResponse({"status": "error", "msg": f"bad json: {e}"}, status_code=400)
    if not isinstance(record, dict) or "frame_id" not in record:
        return JSONResponse({"status": "error", "msg": "missing frame_id"}, status_code=400)
    line = json.dumps(record, ensure_ascii=False)
    with _file_lock:
        app.state.det_f.write(line + "\n")
        _stats["detections_lines"] += 1
        _stats["last_frame_id"] = record.get("frame_id")
    return {"status": "ok", "frame_id": record.get("frame_id")}


@app.post("/ingest/alerts")
async def ingest_alerts(request: Request):
    try:
        record = await request.json()
    except Exception as e:
        return JSONResponse({"status": "error", "msg": f"bad json: {e}"}, status_code=400)
    if not isinstance(record, dict) or "track_id" not in record:
        return JSONResponse({"status": "error", "msg": "missing track_id"}, status_code=400)
    line = json.dumps(record, ensure_ascii=False)
    with _file_lock:
        app.state.alert_f.write(line + "\n")
        _stats["alerts_lines"] += 1
        _stats["last_alert_ts"] = record.get("ts")
    return {"status": "ok", "track_id": record.get("track_id")}


@app.post("/ingest/alerts_v2")
async def ingest_alerts_v2(
    alert: str = Form(...),
    file_before: UploadFile = File(...),
    file_current: UploadFile = File(...),
    file_after: UploadFile = File(...),
):
    try:
        rec = json.loads(alert)
    except Exception as e:
        return JSONResponse({"status": "error", "msg": f"bad alert json: {e}"}, status_code=400)
    pid = str(rec.get("person_id", rec.get("track_id", "?")))
    eid = str(rec.get("event_id", f"evt_{int(time.time())}_{pid}"))
    person_dir = _alarm_dir / pid / eid
    person_dir.mkdir(parents=True, exist_ok=True)

    saved_kinds = []
    for kind, upload in (("before", file_before), ("current", file_current), ("after", file_after)):
        dst = person_dir / f"{kind}.jpg"
        with open(dst, "wb") as f:
            shutil.copyfileobj(upload.file, f)
        saved_kinds.append(kind)

    enriched = {
        **rec,
        "person_id": pid,
        "event_id": eid,
        "frame_kinds": saved_kinds,
    }
    line = json.dumps(enriched, ensure_ascii=False)
    with _file_lock:
        app.state.alert_f.write(line + "\n")
        _stats["alerts_lines"] += 1
        _stats["events_count"] += 1
        _stats["last_alert_ts"] = rec.get("ts")

    await _broadcast_alert_v2(rec, pid, eid, saved_kinds)
    return {"status": "ok", "person_id": pid, "event_id": eid,
            "saved_kinds": saved_kinds, "dir": str(person_dir)}


@app.post("/ingest/video")
async def ingest_video(file: UploadFile = File(...)):
    jpeg_bytes = await file.read()
    if not jpeg_bytes:
        return JSONResponse({"status": "error", "msg": "empty file"}, status_code=400)
    if video_hub:
        await video_hub.broadcast(jpeg_bytes)
    return {"status": "ok", "size": len(jpeg_bytes)}


# ===== v4: Voice alerts =====
@app.post("/ingest/audio_voice")
async def ingest_audio_voice(meta: str = Form(...), file: UploadFile = File(...)):
    """接收边缘 audio_recognizer 子进程 POST 的语音告警 + WAV 片段."""
    try:
        rec = json.loads(meta)
    except Exception as e:
        return JSONResponse({"status": "error", "msg": f"bad meta json: {e}"}, status_code=400)
    if not isinstance(rec, dict) or "keyword" not in rec:
        return JSONResponse({"status": "error", "msg": "missing keyword in meta"}, status_code=400)

    ts = rec.get("ts") or time.time()
    voice_id = f"voice_evt_{int(ts)}"
    person_dir = _voice_dir / voice_id
    person_dir.mkdir(parents=True, exist_ok=True)
    wav_path = person_dir / "audio.wav"
    with open(wav_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    enriched = {
        **rec,
        "voice_id": voice_id,
        "audio_url": f"/api/voice_alerts/{voice_id}/audio",
        "ts": ts,
    }
    line = json.dumps(enriched, ensure_ascii=False)
    with _voice_lock:
        app.state.voice_f.write(line + "\n")
        _stats["voice_alerts_lines"] = _stats.get("voice_alerts_lines", 0) + 1
        _stats["last_voice_ts"] = ts

    if hub:
        await hub.broadcast({"type": "voice", "data": enriched})
    return {"status": "ok", "voice_id": voice_id, "saved": wav_path.name}


@app.get("/api/voice_alerts")
def api_voice_alerts(limit: int = 50):
    limit = max(1, min(limit, 500))
    out = []
    p = _voice_path
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
        for line in lines:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return {"count": len(out), "alerts": out}


@app.get("/api/voice_alerts/{voice_id}/audio")
def api_voice_alert_audio(voice_id: str):
    wav = _voice_dir / voice_id / "audio.wav"
    if not wav.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(wav, media_type="audio/wav")


# ---------------------------------------------------------------- Query (alerts v2)
@app.get("/api/persons")
def api_persons():
    """列出所有 person_id 及每个的最新事件."""
    out = []
    if not _alarm_dir.exists():
        return {"count": 0, "persons": []}
    for pid_dir in sorted(_alarm_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
        if not pid_dir.is_dir():
            continue
        events = []
        for eid_dir in sorted(pid_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not eid_dir.is_dir():
                continue
            kinds = sorted([p.stem for p in eid_dir.glob("*.jpg")])
            events.append({"event_id": eid_dir.name, "kinds": kinds})
        if events:
            out.append({"person_id": pid_dir.name, "event_count": len(events),
                        "events": events})
    return {"count": len(out), "persons": out}


@app.get("/api/persons/{pid}/events")
def api_person_events(pid: str):
    person_dir = _alarm_dir / pid
    if not person_dir.exists():
        return {"count": 0, "events": []}
    events = []
    for eid_dir in sorted(person_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not eid_dir.is_dir():
            continue
        kinds = sorted([p.stem for p in eid_dir.glob("*.jpg")])
        events.append({"event_id": eid_dir.name, "kinds": kinds})
    return {"count": len(events), "events": events}


@app.get("/api/persons/{pid}/events/{eid}")
def api_person_event(pid: str, eid: str):
    p = _alarm_dir / pid / eid
    if not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    files = {}
    for f in p.glob("*.jpg"):
        files[f.stem] = {
            "filename": f.name,
            "size": f.stat().st_size,
            "url": f"/api/persons/{pid}/frames/{eid}/{f.stem}",
        }
    return {"person_id": pid, "event_id": eid, "frames": files}


@app.get("/api/persons/{pid}/frames/{eid}/{kind}")
def api_person_frame(pid: str, eid: str, kind: str):
    if kind not in ("before", "current", "after"):
        return JSONResponse({"error": "kind must be before/current/after"}, status_code=400)
    p = _alarm_dir / pid / eid / f"{kind}.jpg"
    if not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p, media_type="image/jpeg")


# ---------------------------------------------------------------- Status / Query (legacy)
def _alert_key(rec: dict) -> str:
    eid = rec.get("event_id")
    if eid:
        return "e:" + str(eid)
    return f"f:{rec.get('frame_id')}:{rec.get('track_id') or rec.get('person_id')}"


def _dedupe_alerts(records: list) -> list:
    """同一 event_id 在 alerts.jsonl 中可能有 v1/v2 两行, 保留信息更完整的一条."""
    seen = {}
    for rec in records:
        key = _alert_key(rec)
        prev = seen.get(key)
        if prev is None:
            seen[key] = rec
            continue
        score = lambda x: (1 if x.get("frame_kinds") else 0) + (1 if x.get("frame_urls") else 0)
        if score(rec) > score(prev):
            seen[key] = rec
    return list(seen.values())


def _count_unique_events() -> int:
    """统计 alerts.jsonl 中唯一 event_id 数量。

    边缘端同一事件会先后写两行 (v1 JSON + v2 multipart),
    因此 alerts_lines 会是真实事件数的约 2 倍。
    """
    path = _storage_dir / "alerts.jsonl"
    if not path.exists():
        return 0
    seen = set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                eid = rec.get("event_id")
                if eid:
                    seen.add(str(eid))
                else:
                    seen.add(f"{rec.get('person_id')}|{rec.get('frame_id')}")
    except OSError:
        return 0
    return len(seen)


@app.get("/status")
def status():
    return {
        "ok": True,
        "uptime_s": round(time.time() - _stats["started_at"], 1),
        "storage_dir": str(_storage_dir.resolve()),
        "alarm_dir": str(_alarm_dir.resolve()),
        "voice_dir": str(_voice_dir.resolve()),
        "detections_lines": _stats["detections_lines"],
        "alerts_lines": _stats["alerts_lines"],
        "alerts_events": _count_unique_events(),
        "events_count": _stats["events_count"],
        "voice_alerts_lines": _stats.get("voice_alerts_lines", 0),
        "last_frame_id": _stats["last_frame_id"],
        "last_alert_ts": _stats["last_alert_ts"],
        "last_voice_ts": _stats.get("last_voice_ts"),
        "ws_alert_clients": hub.client_count if hub else 0,
        "ws_video_clients": video_hub.client_count if video_hub else 0,
    }


def _tail_lines(path: Path, limit: int):
    if not path.exists():
        return []
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        buf = f.readlines()
    for line in buf[-limit:]:
        line = line.strip()
        if line:
            try:
                lines.append(json.loads(line))
            except Exception:
                pass
    return lines


@app.get("/api/detections")
def api_detections(limit: int = 50):
    limit = max(1, min(limit, 1000))
    out = _tail_lines(_storage_dir / "detections.jsonl", limit)
    return {"count": len(out), "detections": out}


@app.get("/api/alerts")
def api_alerts(limit: int = 50):
    limit = max(1, min(limit, 1000))
    out = _dedupe_alerts(_tail_lines(_storage_dir / "alerts.jsonl", limit * 2))
    return {"count": len(out), "alerts": out[-limit:]}


# ---------------------------------------------------------------- Config
@app.get("/api/fall_config")
def get_fall_config():
    meta = app.state.config_store.get_with_meta()
    return {
        "config": meta["config"],
        "defaults": DEFAULTS,
        "modified_ts": meta["modified_ts"],
    }


@app.post("/api/fall_config")
async def post_fall_config(request: Request):
    try:
        patch = await request.json()
    except Exception as e:
        return JSONResponse({"status": "error", "msg": f"bad json: {e}"}, status_code=400)
    if not isinstance(patch, dict):
        return JSONResponse({"status": "error", "msg": "patch must be dict"}, status_code=400)
    meta = app.state.config_store.update(patch)
    if hub:
        await hub.broadcast({"type": "config", "data": meta})
    return {"status": "ok", **meta}


# ---------------------------------------------------------------- WebSocket (alert + video)
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await hub.connect(ws)
    try:
        persons = api_persons()["persons"]
        backfill = {
            "type": "backfill",
            "alerts": _dedupe_alerts(_tail_lines(_storage_dir / "alerts.jsonl", 100)),
            "detections": _tail_lines(_storage_dir / "detections.jsonl", 50),
            "voice_alerts": _tail_lines(_voice_path, 50),
            "config": app.state.config_store.get(),
            "config_modified_ts": app.state.config_store.get_with_meta()["modified_ts"],
            "persons": persons,
        }
        await ws.send_text(json.dumps(backfill, ensure_ascii=False))
        while True:
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                try:
                    await ws.send_text(json.dumps({"type": "ping"}))
                except Exception:
                    break
    except WebSocketDisconnect:
        pass
    finally:
        await hub.disconnect(ws)


@app.websocket("/ws/video")
async def ws_video(ws: WebSocket):
    ok = await video_hub.connect(ws)
    if not ok:
        return
    try:
        while True:
            try:
                await asyncio.wait_for(ws.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                try:
                    await ws.send_text(json.dumps({"type": "ping"}))
                except Exception:
                    break
    except WebSocketDisconnect:
        pass
    finally:
        await video_hub.disconnect(ws)


# ---------------------------------------------------------------- 语音通话 (v5)
CALL_SAMPLE_RATE = 16000
CALL_CHANNELS = 1
CALL_SAMPLE_WIDTH = 2          # S16LE
CALL_BLOCK_MS = 125            # 一帧 125ms


def _wav_header(data_len: int, sample_rate: int = CALL_SAMPLE_RATE,
                channels: int = CALL_CHANNELS, sample_width: int = CALL_SAMPLE_WIDTH) -> bytes:
    """生成 44 字节 WAV 头 (RIFF/WAVE PCM)."""
    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width
    return b"".join([
        b"RIFF", (36 + data_len).to_bytes(4, "little"), b"WAVE",
        b"fmt ", (16).to_bytes(4, "little"), (1).to_bytes(2, "little"),
        channels.to_bytes(2, "little"), sample_rate.to_bytes(4, "little"),
        byte_rate.to_bytes(4, "little"), block_align.to_bytes(2, "little"),
        (sample_width * 8).to_bytes(2, "little"),
        b"data", data_len.to_bytes(4, "little"),
    ])


class CallRecorder:
    """通话录音 — 边收 PCM 边落盘, 结束时转 WAV."""

    def __init__(self, root: Path, call_id: str, sample_rate: int = CALL_SAMPLE_RATE):
        self.call_id = call_id
        self.sample_rate = sample_rate
        self.dir = root / call_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, Any] = {}
        self._bytes: dict[str, int] = {}
        self.started_at = time.time()

    def _fh(self, tag: str):
        if tag not in self._files:
            p = self.dir / f"{tag}.pcm"
            self._files[tag] = open(p, "wb")
            self._bytes[tag] = 0
        return self._files[tag]

    def write(self, tag: str, data: bytes) -> None:
        try:
            fh = self._fh(tag)
            fh.write(data)
            self._bytes[tag] = self._bytes.get(tag, 0) + len(data)
        except Exception:
            pass

    def finish(self) -> dict:
        result = {"call_id": self.call_id, "dir": str(self.dir), "files": {}}
        for tag, fh in list(self._files.items()):
            try:
                fh.close()
            except Exception:
                pass
            n = self._bytes.get(tag, 0)
            if n > 0:
                pcm = self.dir / f"{tag}.pcm"
                wav = self.dir / f"{tag}.wav"
                try:
                    with open(pcm, "rb") as src, open(wav, "wb") as dst:
                        dst.write(_wav_header(n, self.sample_rate))
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            dst.write(chunk)
                    result["files"][tag] = {"bytes": n, "wav": wav.name,
                                            "seconds": round(n / (self.sample_rate * 2), 2)}
                except Exception as e:
                    result["files"][tag] = {"bytes": n, "error": str(e)}
        self._files.clear()
        return result


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket):
    """实时语音通话中继.

    role=edge   端侧 (板端) — 上行麦克风, 下行扬声器
    role=client 浏览器 (监护) — 上行麦克风, 下行扬声器

    binary frame = PCM S16LE 16k mono;  text frame = JSON 控制消息.
    """
    role = ws.query_params.get("role", "client")
    if role not in ("edge", "client"):
        await ws.close(code=1008, reason="role must be edge|client")
        return
    conn = await call_hub.connect(ws, role)
    if conn is None:
        return

    recorder = CallRecorder(_call_dir,
                            f"call_{time.strftime('%Y%m%d_%H%M%S')}_{role}_{uuid.uuid4().hex[:6]}")
    started = time.time()
    print(f"[CALL] {role} connected (edges={call_hub.edge_count} clients={call_hub.client_count})",
          flush=True)

    try:
        await conn.send_json({
            "type": "hello",
            "role": role,
            "edge_online": call_hub.edge_online,
            "sample_rate": CALL_SAMPLE_RATE,
            "channels": CALL_CHANNELS,
            "block_ms": CALL_BLOCK_MS,
        })
        if role == "edge":
            # 端侧接入 -> 通知浏览器端侧已上线
            await call_hub.notify_clients({"type": "edge_status", "online": True})
            await call_hub.notify_clients({"type": "call_begin", "ts": started})

        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                print(f"[CALL] {role} peer disconnected code={msg.get('code')} "
                      f"reason={msg.get('reason')!r}", flush=True)
                break
            data = msg.get("bytes")
            if data is not None:
                # ---- binary: PCM 音频 ----
                if role == "edge":
                    recorder.write("edge", data)
                    await call_hub.to_clients(data)
                else:
                    recorder.write("client", data)
                    call_hub.count_client_up(data)
                    await call_hub.to_edge(data)
                continue
            # ---- text: JSON 控制消息 ----
            text = msg.get("text")
            if not text:
                continue
            try:
                ctl = json.loads(text)
            except Exception:
                continue
            ctype = ctl.get("type")
            if ctype == "ping":
                await conn.send_json({"type": "pong"})
            elif ctype in ("vad", "stats", "call_end"):
                await call_hub.notify_clients(ctl)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[CALL] {role} error: {e}", flush=True)
    finally:
        duration = round(time.time() - started, 2)
        info = recorder.finish()
        info.update({"role": role, "duration": duration,
                     "started_at": started, "ended_at": time.time()})
        try:
            with _call_lock:
                app.state.call_f.write(json.dumps(info, ensure_ascii=False) + "\n")
        except Exception:
            pass
        await call_hub.disconnect(conn)
        if role == "edge":
            await call_hub.notify_clients({"type": "call_end", "ts": time.time(),
                                           "duration": duration})
        print(f"[CALL] {role} disconnected after {duration}s  {info.get('files')}", flush=True)


@app.get("/api/calls")
def api_calls(limit: int = 50):
    """通话记录列表."""
    return {"calls": _tail_lines(_call_path, limit)}


@app.get("/api/call_stats")
def api_call_stats():
    return call_hub.snapshot() if call_hub else {}


@app.get("/api/calls/{call_id}/audio")
def api_call_audio(call_id: str, tag: str = "edge"):
    """下载某次通话的录音 (tag=edge|client)."""
    if tag not in ("edge", "client"):
        return JSONResponse({"error": "tag must be edge|client"}, status_code=400)
    p = _call_dir / call_id / f"{tag}.wav"
    if not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p, media_type="audio/wav")


# ---------------------------------------------------------------- Static
app.mount("/static", StaticFiles(directory="./static"), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    p = Path("./static/index.html")
    if p.exists():
        return HTMLResponse(p.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>mefall backend</h1><p>static/index.html not found</p>")


class _NoSignalServer(uvicorn.Server):
    """uvicorn.Server 子类 — 不接管信号处理.

    双端口同 loop 时, HTTP 实例已经装好了信号处理器, HTTPS 实例再装一遍会
    覆盖掉 (退出时恢复顺序也可能错乱). 所以第二个实例不碰信号.
    """

    @contextmanager
    def capture_signals(self):
        yield


async def _wait_ready():
    """等待 lifespan 完成 (hub / call_hub 已初始化)."""
    await app.state.ready.wait()


def _install_asyncio_noise_filter(loop=None) -> None:
    """抑制 Windows Proactor 上客户端异常复位 TCP 时的噪音报错.

    现象:
        Exception in callback _ProactorBasePipeTransport._call_connection_lost
        ConnectionResetError: [WinError 10054] 远程主机强迫关闭了一个现有的连接
    成因: 浏览器 WS / 边缘 HTTP keep-alive 被对端 RST (刷新页面、边缘重启等),
         Windows Proactor 在 transport 清理阶段 shutdown() 抛 ConnectionResetError.
    影响: 无害 (连接本就要关), 仅日志噪音. 在给定事件循环上装异常处理器过滤掉它.
    """
    import sys
    if not sys.platform.startswith("win"):
        return
    try:
        if loop is None:
            loop = asyncio.get_event_loop()

        def _handler(lp, context):
            exc = context.get("exception")
            msg = context.get("message", "")
            if isinstance(exc, ConnectionResetError):
                return  # 静默吞掉连接复位
            if "ConnectionResetError" in msg or "_call_connection_lost" in msg:
                return
            lp.default_exception_handler(context)

        loop.set_exception_handler(_handler)
        print("[INFO] asyncio ConnectionResetError 噪音过滤器已启用 (Windows)", flush=True)
    except Exception as e:
        print(f"[WARN] asyncio noise filter setup failed: {e}", flush=True)


def main():
    global _storage_dir, _alarm_dir, _voice_dir, _voice_path, _call_dir, _call_path
    parser = argparse.ArgumentParser(description="mefall local ingest + dashboard backend")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--storage-dir", type=str, default="./storage")
    parser.add_argument("--ssl-certfile", type=str, default="",
                        help="HTTPS 自签证书路径 (启用后额外监听 --ssl-port)")
    parser.add_argument("--ssl-keyfile", type=str, default="",
                        help="HTTPS 私钥路径")
    parser.add_argument("--ssl-port", type=int, default=8443,
                        help="HTTPS 端口 (浏览器麦克风需要安全上下文)")
    parser.add_argument("--no-http", action="store_true",
                        help="只启 HTTPS, 不监听明文 HTTP 端口")
    args = parser.parse_args()
    _storage_dir = Path(args.storage_dir)
    _alarm_dir = _storage_dir / "fall_alarm"
    _voice_dir = _storage_dir / "voice_alerts"
    _voice_path = _voice_dir.with_name("voice_alerts.jsonl")
    _call_dir = _storage_dir / "calls"
    _call_path = _call_dir.with_name("calls.jsonl")
    print(f"[INFO] storage dir: {_storage_dir.resolve()}", flush=True)
    print(f"[INFO] alarm dir:   {_alarm_dir.resolve()}", flush=True)
    print(f"[INFO] voice dir:   {_voice_dir.resolve()}", flush=True)
    print(f"[INFO] call dir:    {_call_dir.resolve()}", flush=True)

    import uvicorn

    _install_asyncio_noise_filter()

    have_ssl = bool(args.ssl_certfile and args.ssl_keyfile)

    if have_ssl and not args.no_http:
        # 双端口跑在 *同一个事件循环* 里.
        #
        # 关键: call_hub / ws_hub / video_hub 都是模块级全局对象, 里面的
        # asyncio.Lock / Future 是绑定到事件循环的. 如果 HTTP 和 HTTPS 各起
        # 一个 uvicorn (两个线程 = 两个事件循环), 就会出现"在 A 循环创建的
        # 连接, 被 B 循环的 task 拿去 send" —— 跨循环 await Future 会直接
        # 毁掉那条连接 (表现为 wss 通话随机断开, code 1005/1006).
        # 所以这里用 asyncio.gather 让两个 Server 共享同一个 loop.
        print(f"[INFO] starting uvicorn HTTP  {args.host}:{args.port}", flush=True)
        print(f"[INFO] starting uvicorn HTTPS {args.host}:{args.ssl_port} "
              f"(cert={args.ssl_certfile})", flush=True)
        print(f"[INFO] 浏览器麦克风需要安全上下文, 通话请用 "
              f"https://<本机IP>:{args.ssl_port}", flush=True)

        async def _serve_both():
            _install_asyncio_noise_filter(asyncio.get_running_loop())
            http_cfg = uvicorn.Config(app, host=args.host, port=args.port,
                                      log_level="info")
            http_srv = uvicorn.Server(http_cfg)
            # lifespan="off": 避免第二个实例重复跑 lifespan (会起第二个
            #                   FileTail -> 告警重复推送)
            ssl_cfg = uvicorn.Config(app, host=args.host, port=args.ssl_port,
                                     log_level="info",
                                     ssl_certfile=args.ssl_certfile,
                                     ssl_keyfile=args.ssl_keyfile,
                                     lifespan="off")
            ssl_srv = _NoSignalServer(ssl_cfg)
            http_task = asyncio.create_task(http_srv.serve())
            # 等 HTTP 实例的 lifespan 完成 (hub/call_hub 已初始化) 再开 HTTPS
            try:
                await asyncio.wait_for(_wait_ready(), timeout=30.0)
            except asyncio.TimeoutError:
                print("[WARN] lifespan ready 超时, 仍然启动 HTTPS", flush=True)
            ssl_task = asyncio.create_task(ssl_srv.serve())
            await asyncio.gather(http_task, ssl_task)

        asyncio.run(_serve_both())
        return

    if have_ssl:
        print(f"[INFO] starting uvicorn HTTPS {args.host}:{args.ssl_port} "
              f"(cert={args.ssl_certfile})", flush=True)
        cfg = uvicorn.Config(app, host=args.host, port=args.ssl_port, log_level="info",
                             ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile)
        _run_uvicorn(cfg)
        return

    print(f"[INFO] starting uvicorn on {args.host}:{args.port}", flush=True)
    cfg = uvicorn.Config(app, host=args.host, port=args.port, log_level="info")
    _run_uvicorn(cfg)


def _run_uvicorn(cfg) -> None:
    """单服务器运行 — 自建事件循环并先装噪音过滤器 (Windows ConnectionResetError)."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _install_asyncio_noise_filter(loop)
    srv = uvicorn.Server(cfg)
    try:
        loop.run_until_complete(srv.serve())
    finally:
        try:
            loop.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()