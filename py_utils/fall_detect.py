from __future__ import annotations

import math
import threading
from collections import Counter, deque
from enum import Enum

import cv2
import numpy as np


NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16


class PostureState(str, Enum):
    STANDING = "standing"
    SITTING = "sitting"
    CROUCHING = "crouching"
    FALLING = "falling"
    FALLEN = "fallen"
    LYING = "lying"          # 主动躺下（峰值速度低，不告警）
    UNKNOWN = "unknown"


class Config:
    KPT_CONF_MIN = 0.25
    BBOX_ASPECT_LYING = 1.25
    BBOX_ASPECT_SITTING_MAX = 0.95
    TORSO_ANGLE_LYING = 50.0
    TORSO_ANGLE_CROUCH = 25.0
    HEAD_HIP_NORM_LYING = 0.30
    FALL_VELOCITY_THRESH = 22.0
    STATE_SMOOTH_WINDOW = 6
    FALLEN_ALERT_FRAMES = 25
    FALLING_ALERT_FRAMES = 10
    MAX_TRACK_GAP = 30
    IOU_MATCH_THRESH = 0.18
    # === 新增：坐/蹲判定阈值 ===
    SITTING_TORSO_MAX = 40.0      # 坐姿允许的最大躯干前倾角
    SITTING_KNEE_ANGLE_MAX = 150  # 坐姿膝盖弯曲角度上限（度，180=直腿）
    STANDING_KNEE_ANGLE_MIN = 150 # 站姿膝盖弯曲角度下限
    STANDING_TORSO_MAX = 20.0     # 站姿躯干前倾上限
    CROUCHING_KNEE_ANGLE_MAX = 160  # 蹲姿膝盖弯曲角度上限（适度放宽）
    CROUCHING_ANKLE_REL_MIN = -1.5  # 蹲姿脚踝相对髋的最低 y（越接近 0 越蹲）
    CROUCHING_TORSO_MIN = 25.0    # 蹲姿躯干最小前倾角
    # === v3 新增：多人 ID 稳定 + 跌倒/躺床区分 ===
    REID_COS_THRESH = 0.90        # 骨骼几何 ReID 余弦阈值
    REID_HISTORY_LEN = 8          # ReID 特征滑动窗口
    FALL_PEAK_VELOCITY = 18.0     # 真摔 vs 主动躺下的峰值速度分界 (px/帧)
    PEAK_VELOCITY_WINDOW = 30     # peak_velocity 滑动窗口 (约 1 秒)
    REID_MIN_IOU = 0.02           # ReID 匹配要求 IoU 至少>此值, 防止远距离乱匹配


_cfg_lock = threading.Lock()


def get_cfg_dict():
    """线程安全地读取 Config 当前所有字段"""
    with _cfg_lock:
        return {k: v for k, v in vars(Config).items()
                if not k.startswith("_") and k.isupper()}


def set_cfg(**kwargs):
    """线程安全地更新 Config；只接受已存在的字段。
       key 大小写不敏感，传 fall_velocity_thresh 也能命中 FALL_VELOCITY_THRESH"""
    with _cfg_lock:
        upper_map = {k.upper(): k for k in vars(Config).keys()
                     if k.isupper()}
        for k, v in kwargs.items():
            target = upper_map.get(k.upper())
            if target is None:
                raise KeyError(f"unknown config field: {k}")
            setattr(Config, target, v)


STATE_COLORS = {
    "standing":  (60, 220, 60),
    "sitting":   (60, 200, 220),
    "crouching": (220, 200, 60),
    "falling":   (40, 90, 255),
    "fallen":    (30, 30, 230),
    "lying":     (200, 100, 200),  # v3: 主动躺下（峰值速度低，不告警）
    "unknown":   (140, 140, 140),
}


def get_kpt(kpts, idx, conf_min=None):
    if conf_min is None:
        conf_min = Config.KPT_CONF_MIN
    if idx >= len(kpts):
        return None
    x, y, c = kpts[idx]
    if c < conf_min:
        return None
    return (x, y, c)


def midpoint(kpts, i1, i2, conf_min=None):
    a = get_kpt(kpts, i1, conf_min)
    b = get_kpt(kpts, i2, conf_min)
    if a is None or b is None:
        return None
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, min(a[2], b[2]))


def _angle_at(a, b, c):
    """在 b 点处由 a-b-c 形成的夹角（度）。
       180 = 完全伸直（一条直线），0 = 完全折回。
       任一关键点为 None 时返回 None。"""
    if a is None or b is None or c is None:
        return None
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    cos = (v1x * v2x + v1y * v2y) / (n1 * n2)
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def extract_features(kpts, box, prev_nose_y=None):
    feats = {"_kpts": kpts, "_box": box}
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    feats["bbox_w"] = float(w)
    feats["bbox_h"] = float(h)
    feats["bbox_aspect"] = w / max(h, 1)        # W/H：躺姿 > 1.25
    feats["bbox_extent"] = h / max(w, 1)        # H/W：站姿 >> 1，蹲/坐 << 2
    feats["bbox_area"] = float(w * h)

    sh_mid = midpoint(kpts, L_SHOULDER, R_SHOULDER)
    hip_mid = midpoint(kpts, L_HIP, R_HIP)
    nose = get_kpt(kpts, NOSE)
    knee_mid = midpoint(kpts, L_KNEE, R_KNEE)
    ankle_mid = midpoint(kpts, L_ANKLE, R_ANKLE)

    torso_len = 0.0
    if sh_mid and hip_mid:
        dx = sh_mid[0] - hip_mid[0]
        dy = sh_mid[1] - hip_mid[1]
        torso_len = math.hypot(dx, dy)
        feats["torso_len"] = torso_len
        feats["torso_angle"] = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
    else:
        feats["torso_len"] = 0.0
        feats["torso_angle"] = None

    if nose and hip_mid and torso_len > 1:
        feats["head_hip_vert"] = abs(nose[1] - hip_mid[1]) / torso_len
    else:
        feats["head_hip_vert"] = None

    if knee_mid and hip_mid and torso_len > 1:
        feats["knee_rel_y"] = (knee_mid[1] - hip_mid[1]) / torso_len
    else:
        feats["knee_rel_y"] = None

    if ankle_mid and hip_mid and torso_len > 1:
        feats["ankle_rel_y"] = (ankle_mid[1] - hip_mid[1]) / torso_len
    else:
        feats["ankle_rel_y"] = None

    # 膝盖弯曲角：取左右两侧平均
    # 站立 ≈ 175°，正常走路 ≈ 165°，蹲 ≈ 90-130°，坐椅子 ≈ 90°，盘腿 ≈ 30-60°
    knee_angles = []
    for h_pt, k_pt, a_pt in [
        (get_kpt(kpts, L_HIP), get_kpt(kpts, L_KNEE), get_kpt(kpts, L_ANKLE)),
        (get_kpt(kpts, R_HIP), get_kpt(kpts, R_KNEE), get_kpt(kpts, R_ANKLE)),
    ]:
        ang = _angle_at(h_pt, k_pt, a_pt)
        if ang is not None:
            knee_angles.append(ang)
    if knee_angles:
        feats["knee_angle"] = sum(knee_angles) / len(knee_angles)
    else:
        feats["knee_angle"] = None

    if nose and prev_nose_y is not None:
        feats["nose_velocity"] = nose[1] - prev_nose_y
    else:
        feats["nose_velocity"] = None

    if nose:
        feats["nose_y"] = nose[1]
        feats["nose_x"] = nose[0]
    return feats


def classify_posture(feats):
    angle     = feats.get("torso_angle")       # 0=垂直站立, 90=水平躺
    aspect    = feats.get("bbox_aspect")       # W/H，>1.25 倾向横向
    extent    = feats.get("bbox_extent")       # H/W
    head_hip  = feats.get("head_hip_vert")     # |nose-hip|/torso_len
    knee_rel  = feats.get("knee_rel_y")        # (knee-hip)/torso_len
    ankle_rel = feats.get("ankle_rel_y")       # (ankle-hip)/torso_len，0 表示与髋同高
    knee_ang  = feats.get("knee_angle")        # 度，180=直腿
    velocity  = feats.get("nose_velocity")

    # ---- 1) FALLING：下跌中的速度信号 ----
    if (
        velocity is not None
        and velocity > Config.FALL_VELOCITY_THRESH
        and angle is not None
        and angle > 20
    ):
        return PostureState.FALLING

    # ---- 2) FALLEN：倒地 ----
    # 三个 OR 条件任一满足即判定
    if angle is not None and angle > Config.TORSO_ANGLE_LYING:
        return PostureState.FALLEN
    if aspect is not None and aspect > Config.BBOX_ASPECT_LYING:
        return PostureState.FALLEN
    if (
        head_hip is not None
        and head_hip < Config.HEAD_HIP_NORM_LYING
        and angle is not None
        and angle > 30
    ):
        return PostureState.FALLEN

    # ---- 3) CROUCHING（蹲） ----
    # 必要条件：躯干前倾 25°–50° + 膝盖弯曲（< 160°）
    # 这一步强制要求膝盖弯曲，避免"弯腰捡物"被误判为蹲
    if (
        angle is not None
        and Config.CROUCHING_TORSO_MIN < angle <= Config.TORSO_ANGLE_LYING
        and knee_ang is not None
        and knee_ang < Config.CROUCHING_KNEE_ANGLE_MAX
    ):
        return PostureState.CROUCHING

    # ---- 4) SITTING（坐姿：椅子上、地上、盘腿） ----
    # 躯干相对直立（≤40°）+ 膝盖明显弯曲（≤130°）
    # 允许踝部高于站立水平（椅子上坐）或与髋同高（地上坐）
    if (
        angle is not None
        and angle <= Config.SITTING_TORSO_MAX
        and knee_ang is not None
        and knee_ang < Config.SITTING_KNEE_ANGLE_MAX
    ):
        # 排除"垂直站立但关键点错乱"的情况：要求 bbox 横向比例不像站立
        if extent is None or extent < 2.5:
            return PostureState.SITTING

    # ---- 5) STANDING（站立） ----
    if (
        angle is not None
        and angle < Config.STANDING_TORSO_MAX
        and (knee_ang is None or knee_ang > Config.STANDING_KNEE_ANGLE_MIN)
    ):
        return PostureState.STANDING

    return PostureState.UNKNOWN


def iou(a, b):
    if a is None or b is None:
        return 0.0
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1, (a[2] - a[0])) * max(1, (a[3] - a[1]))
    areaB = max(1, (b[2] - b[0])) * max(1, (b[3] - b[1]))
    return inter / (areaA + areaB - inter + 1e-5)


class Track:
    _next_id = 1
    _id_lock = threading.Lock()

    def __init__(self, box, raw_state, frame_id, feats=None, reid_feat=None):
        with Track._id_lock:
            self.id = Track._next_id
            Track._next_id += 1
        self.box = box
        self.state = raw_state
        self.state_history = deque(maxlen=Config.STATE_SMOOTH_WINDOW * 3)
        self.state_history.append(raw_state)
        self.state_start_frame = frame_id
        self.frame_id = frame_id
        self.frames_since_update = 0
        self.alerted = False
        self.prev_nose_y = None
        self.feats = feats
        # v3: peak velocity (滑动窗口内的鼻点速度最大值, 用于区分真摔 vs 主动躺)
        self.peak_velocity = 0.0
        self.peak_velocity_history = deque(maxlen=Config.PEAK_VELOCITY_WINDOW)
        # v3: ReID 特征 (基于 17 关键点的骨骼几何, L2 归一化 34 维)
        self.reid_feature = reid_feat
        self.reid_history = deque(maxlen=Config.REID_HISTORY_LEN)
        if reid_feat is not None and np.any(reid_feat):
            self.reid_history.append(reid_feat.copy())
        self.reid_mean = (reid_feat.copy() if reid_feat is not None and np.any(reid_feat)
                          else np.zeros(34, dtype=np.float32))
        if feats is not None and feats.get("nose_y") is not None:
            self.prev_nose_y = feats["nose_y"]

    def update(self, box, raw_state, feats, frame_id, reid_feat=None):
        self.box = box
        self.frame_id = frame_id
        self.frames_since_update = 0
        self.state_history.append(raw_state)
        self.feats = feats

        if feats.get("nose_velocity") is not None and feats.get("nose_y") is not None:
            v = abs(float(feats["nose_velocity"]))
            self.peak_velocity_history.append(v)
            if v > self.peak_velocity:
                self.peak_velocity = v
            self.prev_nose_y = feats["nose_y"]
        else:
            self.peak_velocity_history.append(0.0)

        if reid_feat is not None and np.any(reid_feat):
            self.reid_history.append(reid_feat.copy())
            if self.reid_history:
                stacked = np.stack(list(self.reid_history), axis=0)
                m = stacked.mean(axis=0)
                n = float(np.linalg.norm(m))
                if n > 1e-6:
                    m /= n
                self.reid_mean = m
            self.reid_feature = reid_feat

        counter = Counter(self.state_history)
        new_state, _ = counter.most_common(1)[0]

        # v3: 跌倒 vs 主动躺下后处理
        # 当短窗内主流状态是 FALLEN, 但本窗口 peak_velocity 很低 → 主动躺
        if new_state == PostureState.FALLEN and self.peak_velocity < Config.FALL_PEAK_VELOCITY:
            new_state = PostureState.LYING

        if new_state != self.state:
            self.state = new_state
            self.state_start_frame = frame_id
            if new_state not in (PostureState.FALLEN, PostureState.FALLING, PostureState.LYING):
                self.alerted = False

        return self.state

    def tick(self):
        self.frames_since_update += 1

    @property
    def is_alive(self):
        return self.frames_since_update < Config.MAX_TRACK_GAP

    @property
    def time_in_state(self):
        return self.frame_id - self.state_start_frame


class Tracker:
    def __init__(self):
        self.tracks = []

    def __init__(self):
        self.tracks = []
        # v3: 统计本次运行期间 ID 复用 (ReID 命中) 次数
        self.reid_match_count = 0

    def update(self, detections, frame_id):
        for t in self.tracks:
            t.tick()

        n_d = len(detections)
        if n_d == 0:
            self.tracks = [t for t in self.tracks if t.is_alive]
            return []

        n_t = len(self.tracks)

        if n_t == 0:
            for det in detections:
                trk = Track(det["box"], det["raw_state"], frame_id,
                            det["feats"], det.get("reid_feat"))
                self.tracks.append(trk)
                det["track_id"] = trk.id
                det["state"] = trk.state
            return detections

        det_boxes = np.array([d["box"] for d in detections], dtype=np.float32)
        trk_boxes = np.array([t.box for t in self.tracks], dtype=np.float32)
        iou_matrix = _iou_matrix(det_boxes, trk_boxes)

        used_d, used_t, pairs = set(), set(), []
        # === Stage 1: IoU-first matching (保留 v2 逻辑) ===
        if iou_matrix.size:
            order = np.dstack(
                np.unravel_index(
                    np.argsort(-iou_matrix.ravel()), iou_matrix.shape
                )
            )[0]
            for di, ti in order:
                if iou_matrix[di, ti] < Config.IOU_MATCH_THRESH:
                    break
                if di in used_d or ti in used_t:
                    continue
                used_d.add(di)
                used_t.add(ti)
                pairs.append((di, ti))

        # === Stage 2: ReID fallback (v3 新增, 对剩余 unmatched) ===
        unmatched_d = [i for i in range(n_d) if i not in used_d]
        unmatched_t = [j for j in range(n_t) if j not in used_t]
        reid_pairs = []
        if unmatched_d and unmatched_t:
            cos_matrix = np.zeros((len(unmatched_d), len(unmatched_t)), dtype=np.float32)
            for ii, di in enumerate(unmatched_d):
                rf = detections[di].get("reid_feat")
                if rf is None or not np.any(rf):
                    continue
                for jj, ti in enumerate(unmatched_t):
                    rm = self.tracks[ti].reid_mean
                    if rm is None or not np.any(rm):
                        continue
                    if iou_matrix[di, ti] < Config.REID_MIN_IOU:
                        continue
                    cos_matrix[ii, jj] = float(np.dot(rf, rm))
            if cos_matrix.size:
                order = np.dstack(
                    np.unravel_index(
                        np.argsort(-cos_matrix.ravel()), cos_matrix.shape
                    )
                )[0]
                for ii, jj in order:
                    if cos_matrix[ii, jj] < Config.REID_COS_THRESH:
                        break
                    di = unmatched_d[ii]
                    ti = unmatched_t[jj]
                    if di in used_d or ti in used_t:
                        continue
                    used_d.add(di)
                    used_t.add(ti)
                    reid_pairs.append((di, ti))
                    self.reid_match_count += 1

        # === Stage 3: update matched tracks ===
        for di, ti in pairs + reid_pairs:
            trk = self.tracks[ti]
            det = detections[di]
            trk.update(det["box"], det["raw_state"], det["feats"], frame_id,
                       det.get("reid_feat"))
            det["track_id"] = trk.id
            det["state"] = trk.state

        # === Stage 4: new tracks for unmatched detections ===
        for i, det in enumerate(detections):
            if i not in used_d:
                trk = Track(det["box"], det["raw_state"], frame_id,
                            det["feats"], det.get("reid_feat"))
                self.tracks.append(trk)
                det["track_id"] = trk.id
                det["state"] = trk.state

        self.tracks = [t for t in self.tracks if t.is_alive]
        return detections

    def get_track(self, track_id):
        for t in self.tracks:
            if t.id == track_id:
                return t
        return None


def _iou_matrix(det_boxes, trk_boxes):
    """向量化：det_boxes (N,4) vs trk_boxes (M,4) → (N,M) IoU 矩阵"""
    if det_boxes.size == 0 or trk_boxes.size == 0:
        return np.zeros((det_boxes.shape[0], trk_boxes.shape[0]), dtype=np.float32)

    d_x1, d_y1, d_x2, d_y2 = det_boxes[:, 0], det_boxes[:, 1], det_boxes[:, 2], det_boxes[:, 3]
    t_x1, t_y1, t_x2, t_y2 = trk_boxes[:, 0], trk_boxes[:, 1], trk_boxes[:, 2], trk_boxes[:, 3]

    xA = np.maximum(d_x1[:, None], t_x1[None, :])
    yA = np.maximum(d_y1[:, None], t_y1[None, :])
    xB = np.minimum(d_x2[:, None], t_x2[None, :])
    yB = np.minimum(d_y2[:, None], t_y2[None, :])
    inter_w = np.maximum(0.0, xB - xA)
    inter_h = np.maximum(0.0, yB - yA)
    inter = inter_w * inter_h

    area_d = np.maximum(1.0, (d_x2 - d_x1)) * np.maximum(1.0, (d_y2 - d_y1))
    area_t = np.maximum(1.0, (t_x2 - t_x1)) * np.maximum(1.0, (t_y2 - t_y1))
    union = area_d[:, None] + area_t[None, :] - inter
    return inter / (union + 1e-5)


def should_alert(track):
    if track.alerted:
        return False, None
    if (
        track.state == PostureState.FALLEN
        and track.time_in_state >= Config.FALLEN_ALERT_FRAMES
    ):
        return True, "fallen"
    if (
        track.state == PostureState.FALLING
        and track.time_in_state >= Config.FALLING_ALERT_FRAMES
    ):
        return True, "falling"
    return False, None


def draw_state_overlay(image, tracks, x=10, y_top=70, line_h=22):
    """在图像左上角画 tracks 状态面板；不影响视频流分辨率"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, t in enumerate(tracks):
        color = STATE_COLORS.get(t.state.value, (140, 140, 140))
        y = y_top + i * line_h
        cv2.rectangle(image, (x, y - 14), (x + 18, y + 4), color, -1)
        text = f"ID {t.id:>2} | {t.state.value.upper():<9} | {t.time_in_state}f"
        if t.alerted:
            text += " [ALERT]"
        cv2.putText(image, text, (x + 24, y), font, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (x + 24, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)