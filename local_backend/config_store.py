"""
阈值持久化 — 内存 dict + JSONL 文件双向同步。
边缘 GET /api/fall_config 时返回这里的内容。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional


DEFAULTS = {
    "KPT_CONF_MIN": 0.25,
    "BBOX_ASPECT_LYING": 1.25,
    "BBOX_ASPECT_SITTING_MAX": 0.95,
    "TORSO_ANGLE_LYING": 50.0,
    "TORSO_ANGLE_CROUCH": 25.0,
    "HEAD_HIP_NORM_LYING": 0.30,
    "FALL_VELOCITY_THRESH": 22.0,
    "STATE_SMOOTH_WINDOW": 6,
    "FALLEN_ALERT_FRAMES": 25,
    "FALLING_ALERT_FRAMES": 10,
    "MAX_TRACK_GAP": 30,
    "IOU_MATCH_THRESH": 0.18,
    "SITTING_TORSO_MAX": 40.0,
    "SITTING_KNEE_ANGLE_MAX": 150,
    "STANDING_KNEE_ANGLE_MIN": 150,
    "REID_COS_THRESH": 0.90,
    "REID_HISTORY_LEN": 8,
    "FALL_PEAK_VELOCITY": 18.0,
    "PEAK_VELOCITY_WINDOW": 30,
    "REID_MIN_IOU": 0.02,
    "STANDING_TORSO_MAX": 20.0,
    "CROUCHING_KNEE_ANGLE_MAX": 160,
    "CROUCHING_ANKLE_REL_MIN": -1.5,
    "CROUCHING_TORSO_MIN": 25.0,
}


class ConfigStore:
    def __init__(self, path):
        self.path = Path(path) if not isinstance(path, Path) else path
        self._lock = threading.RLock()
        self._data: dict = {}
        self._last_modified_ts: float = 0.0
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict) and "config" in obj:
                    self._data = dict(obj["config"])
                    self._last_modified_ts = float(obj.get("modified_ts", 0.0))
            except Exception:
                pass
        if not self._data:
            self._data = dict(DEFAULTS)
            self._last_modified_ts = time.time()
            self._persist()

    def _persist(self):
        obj = {
            "config": self._data,
            "modified_ts": self._last_modified_ts,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        tmp.replace(self.path)

    def get(self) -> dict:
        with self._lock:
            return dict(self._data)

    def get_with_meta(self) -> dict:
        with self._lock:
            return {
                "config": dict(self._data),
                "modified_ts": self._last_modified_ts,
            }

    def update(self, patch: dict) -> dict:
        with self._lock:
            for k, v in patch.items():
                if k in DEFAULTS:
                    self._data[k] = v
            self._last_modified_ts = time.time()
            self._persist()
            return self.get_with_meta()