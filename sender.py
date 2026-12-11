"""
边缘端 → 本地后端的异步发送器 (v3 独立通道).

相对 v2 的关键改动 (解决告警延迟):
- **告警走独立队列 + 独立线程** (alert_queue), 不再排在逐帧检测后面,
  告警送达延迟从"秒~分钟级"降到"一个 RTT".            <-- 方案 A
- **检测并发发送** (num_det_workers 个线程各用独立 Session), 提升吞吐,
  从串行 ~13 条/s 提升到数十条/s, 避免队列无限积压.   <-- 方案 C
- 视频流仍为独立队列 + 独立线程 (满则丢最旧).

设计:
- det 队列:   有界 (默认 1000), 满则丢弃并计数, 不阻塞推理主循环
- alert 队列: 有界 (默认 128), 满则丢弃最旧(告警频次低, 仅防极端)
- video 队列: 有界 (默认 250), 满则丢最旧帧
- 失败: 3 次重试 + 指数退避, 仍失败计数 (本地 JSONL 兜底)

队列消息:
    ("det", dict)                       -> POST /ingest/detections (JSON)
    ("alert", dict)                     -> POST /ingest/alerts (JSON)  [v1, legacy]
    ("alert_v2", (dict, str, str, str)) -> POST /ingest/alerts_v2 (multipart: alert + 3 jpeg)  [v2]
    ("video", bytes)                    -> POST /ingest/video (multipart: file=<jpeg bytes>)
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Optional

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


class _VideoQueue:
    """固定容量队列, 满时丢最旧帧 (LIFO 替换)."""

    def __init__(self, capacity: int = 250):
        self.capacity = capacity
        self._lock = threading.Lock()
        self._buf: list[bytes] = []
        self.dropped = 0

    def put(self, item: bytes) -> None:
        with self._lock:
            if len(self._buf) >= self.capacity:
                self._buf.pop(0)
                self.dropped += 1
            self._buf.append(item)

    def get(self, timeout: float = 0.5) -> Optional[bytes]:
        with self._lock:
            if not self._buf:
                return None
            return self._buf.pop(0)

    def qsize(self) -> int:
        with self._lock:
            return len(self._buf)


class RemoteSender:
    def __init__(self, base_url: str, queue_size: int = 1000,
                 timeout: float = 2.0, retry: int = 3,
                 video_queue_size: int = 250, num_det_workers: int = 3,
                 alert_queue_size: int = 128):
        if not REQUESTS_AVAILABLE:
            raise ImportError("requests not installed; pip install requests")
        base = base_url.rstrip("/")
        self.det_url = f"{base}/ingest/detections"
        self.alert_url = f"{base}/ingest/alerts"
        self.alert_v2_url = f"{base}/ingest/alerts_v2"
        self.video_url = f"{base}/ingest/video"

        # 独立通道
        self.queue: queue.Queue = queue.Queue(maxsize=queue_size)        # detections
        self.alert_queue: queue.Queue = queue.Queue(maxsize=alert_queue_size)
        self.video_queue = _VideoQueue(capacity=video_queue_size)

        self.timeout = timeout
        self.retry = retry
        self.num_det_workers = max(1, int(num_det_workers))

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

        self._stat_lock = threading.Lock()
        self._sent = 0
        self._failed = 0
        self._dropped = 0
        self._alert_sent = 0
        self._alert_failed = 0

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._threads:
            return
        for i in range(self.num_det_workers):
            t = threading.Thread(target=self._det_worker, name=f"det-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        t = threading.Thread(target=self._alert_worker, name="alert", daemon=True)
        t.start()
        self._threads.append(t)
        t = threading.Thread(target=self._video_worker, name="video", daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=timeout)
        self._threads = []

    # ---------------------------------------------------------------- enqueue API
    def send_frame(self, record: dict) -> bool:
        return self._enqueue(self.queue, ("det", record))

    def send_alert(self, record: dict) -> bool:
        """v1: 兼容旧接口, 只发 JSON (独立告警通道)."""
        return self._enqueue(self.alert_queue, ("alert", record))

    def send_alert_3frames(self, record: dict, before: str, current: str, after: str) -> bool:
        """v2: multipart 上传 alert JSON + 3 张 JPEG (独立告警通道, 高优先级)."""
        import os
        for p in (before, current, after):
            if not os.path.exists(p):
                self._inc("dropped")
                return False
        return self._enqueue(self.alert_queue, ("alert_v2", (record, before, current, after)))

    def send_video_frame(self, jpeg_bytes: bytes) -> bool:
        if not jpeg_bytes:
            return False
        self.video_queue.put(jpeg_bytes)
        return True

    def send_voice_alert(self, meta: dict, wav_path: str) -> bool:
        """v4: 语音告警 → /ingest/audio_voice (直传, 绕过所有队列)."""
        import os
        if not os.path.exists(wav_path):
            self._inc("dropped")
            return False
        url = f"{self.det_url.rsplit('/', 1)[0]}/audio_voice"
        try:
            import requests as _req
            with open(wav_path, "rb") as f:
                files = {"file": (os.path.basename(wav_path), f, "audio/wav")}
                data = {"meta": json.dumps(meta, ensure_ascii=False)}
                r = _req.post(url, files=files, data=data, timeout=self.timeout * 3)
            if r.status_code == 200:
                self._inc("sent")
                return True
        except Exception:
            pass
        self._inc("failed")
        return False

    def _enqueue(self, q: queue.Queue, item) -> bool:
        try:
            q.put_nowait(item)
            return True
        except queue.Full:
            self._inc("dropped")
            return False

    # ---------------------------------------------------------------- stats
    def _inc(self, key: str, n: int = 1) -> None:
        with self._stat_lock:
            if key == "sent":
                self._sent += n
            elif key == "failed":
                self._failed += n
            elif key == "dropped":
                self._dropped += n
            elif key == "alert_sent":
                self._alert_sent += n
            elif key == "alert_failed":
                self._alert_failed += n

    def stats(self) -> dict:
        with self._stat_lock:
            return {
                "sent": self._sent,
                "failed": self._failed,
                "dropped": self._dropped,
                "alert_sent": self._alert_sent,
                "alert_failed": self._alert_failed,
                "video_dropped": self.video_queue.dropped,
                "queue_size": self.queue.qsize(),
                "alert_queue_size": self.alert_queue.qsize(),
                "video_queue_size": self.video_queue.qsize(),
            }

    # ---------------------------------------------------------------- workers
    def _det_worker(self) -> None:
        session = requests.Session()
        while not self._stop.is_set():
            try:
                kind, rec = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            ok = self._post_json(session, self.det_url, rec)
            self._inc("sent" if ok else "failed")

    def _alert_worker(self) -> None:
        session = requests.Session()
        while not self._stop.is_set():
            try:
                item = self.alert_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            kind = item[0]
            if kind == "alert_v2":
                _, (rec, before, current, after) = item
                ok = self._post_alert_v2(session, rec, before, current, after)
            else:
                _, rec = item
                ok = self._post_json(session, self.alert_url, rec)
            self._inc("alert_sent" if ok else "alert_failed")

    def _video_worker(self) -> None:
        session = requests.Session()
        while not self._stop.is_set():
            jpeg = self.video_queue.get(timeout=0.1)
            if jpeg is None:
                time.sleep(0.005)
                continue
            ok = self._post_video(session, jpeg)
            self._inc("sent" if ok else "failed")

    # ---------------------------------------------------------------- HTTP
    def _post_json(self, session, url: str, rec: dict) -> bool:
        for attempt in range(self.retry):
            try:
                r = session.post(url, json=rec, timeout=self.timeout)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.2 * (2 ** attempt))
        return False

    def _post_alert_v2(self, session, alert_rec: dict,
                       before: str, current: str, after: str) -> bool:
        for attempt in range(self.retry):
            try:
                with open(before, "rb") as fb, \
                     open(current, "rb") as fc, \
                     open(after, "rb") as fa:
                    files = {
                        "file_before": (Path(before).name, fb, "image/jpeg"),
                        "file_current": (Path(current).name, fc, "image/jpeg"),
                        "file_after": (Path(after).name, fa, "image/jpeg"),
                    }
                    data = {"alert": json.dumps(alert_rec, ensure_ascii=False)}
                    r = session.post(self.alert_v2_url, files=files, data=data,
                                     timeout=self.timeout * 3)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.2 * (2 ** attempt))
        return False

    def _post_video(self, session, jpeg_bytes: bytes) -> bool:
        for attempt in range(2):
            try:
                files = {"file": ("frame.jpg", jpeg_bytes, "image/jpeg")}
                r = session.post(self.video_url, files=files,
                                 timeout=self.timeout * 2)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.05 * (2 ** attempt))
        return False
