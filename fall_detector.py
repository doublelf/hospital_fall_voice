"""
mefall / 边缘端 — 跌倒检测算法推理入口 (v2 双链路)

仅保留 RKNN 推理 + 后处理 + 跌倒检测 + Tracker + 告警 + 数据落盘 + 可选远端发送。
不包含 FastAPI / MJPEG / Web UI / 0.0.0.0 监听等参考项目中的 web 部分。

输出:
    output/detections.jsonl         每帧一行（所有检测）
    output/alerts.jsonl             每个告警一行 (v2 含 person_id + event_id)
    output/fall_alarm/{pid}/{eid}/  告警 3 张图: before / current / after (按 person_id 二级目录)
    (已废弃) output/frames/*.jpg    不再写盘 (v1 行为)

可选 (--remote-url):
    通过 sender.RemoteSender 后台异步 POST 到本地后端
    后端端点: POST /ingest/detections  POST /ingest/alerts_v2  POST /ingest/video

可选 (--enable-stream-relay, 默认 True):
    启动独立子进程 stream_relay.py 持续传输原始视频流 (不经推理).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from py_utils.pose_utils import (
    PoseHelper,
    post_process_pose_fast,
    draw_pose_fast_states,
    extract_reid_feature,
)
from py_utils.fall_detect import (
    Tracker as FallTracker,
    PostureState,
    STATE_COLORS,
    extract_features,
    classify_posture,
    should_alert,
    draw_state_overlay,
)
from sender import RemoteSender

try:
    from py_utils.fall_detect import Config, set_cfg
    CONFIG_AVAILABLE = True
except Exception:
    CONFIG_AVAILABLE = False

try:
    from rknnlite.api import RKNNLite
    RKNN_LITE_AVAILABLE = True
except ImportError:
    RKNN_LITE_AVAILABLE = False


OBJ_THRESH = 0.25
NMS_THRESH = 0.45


class RKNNLiteModel:
    def __init__(self, model_path: str):
        if not RKNN_LITE_AVAILABLE:
            raise ImportError("RKNN-Toolkit-Lite2 not available; install it on reComputer")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"RKNN model file not found: {model_path}")
        self.rknn_lite = RKNNLite()
        print(f"[INFO] Loading RKNN model from {model_path}", flush=True)
        ret = self.rknn_lite.load_rknn(model_path)
        if ret != 0:
            raise Exception(f"Load RKNN model failed: {ret}")
        ret = self.rknn_lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
        if ret != 0:
            raise Exception(f"Init runtime failed: {ret}")
        print("[INFO] RKNN model loaded", flush=True)

    def run(self, inputs: np.ndarray):
        if inputs.dtype != np.uint8:
            inputs = inputs.astype(np.uint8)
        return self.rknn_lite.inference(inputs=[inputs])

    def release(self):
        if hasattr(self, "rknn_lite"):
            self.rknn_lite.release()


def preprocess_frame(frame, co_helper, dst=None):
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if dst is not None:
        co_helper.letterbox_resize_into(rgb_img, dst)
        return dst
    return co_helper.letterbox_resize(rgb_img, bg_color=56)


def open_capture(video_path, camera_id, loop_video):
    if video_path:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        if loop_video:
            print(f"[INFO] video source: {video_path} (loop)", flush=True)
        else:
            print(f"[INFO] video source: {video_path} (single)", flush=True)
        return cap
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    print(f"[INFO] camera source: /dev/video{camera_id}", flush=True)
    return cap


def kpts_to_json(kpts):
    return [[float(x), float(y), float(c)] for (x, y, c) in kpts]


def draw_alert_banner(frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 200), -1)
    cv2.putText(frame, "!! FALL DETECTED !!",
                (w // 2 - 160, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)


def annotate_frame(frame, boxes, co_helper, detections, tracks, fps_label):
    states = [d["state"] for d in detections]
    draw_pose_fast_states(frame, boxes, co_helper, states)
    draw_state_overlay(frame, tracks, x=10, y_top=70, line_h=22)
    cv2.putText(frame, fps_label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def _start_stream_relay(args) -> multiprocessing.Process | None:
    """启动独立子进程 stream_relay.py 持续传输原始视频流 (不经推理)."""
    from stream_relay import stream_loop
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=stream_loop,
        args=(
            _StopEvent(),
            args.video_path,
            args.camera_id,
            args.remote_url,
            args.stream_jpeg_quality,
            args.stream_target_width,
            args.stream_target_fps,
            [int(x) for x in args.stream_cpu_list.split(",") if x.strip()],
            10,
        ),
        daemon=True,
    )
    proc.start()
    print(f"[STREAM] subprocess started pid={proc.pid}", flush=True)
    return proc


class _StopEvent:
    """简易 multiprocessing-safe stop 事件占位 (实际 stream_relay 用 KeyboardInterrupt 退出)."""
    def is_set(self) -> bool:
        return False


def _make_audio_sender(url):
    """模块级函数, 给 spawn 子进程用 (不可 pickle 局部函数)."""
    try:
        from sender import RemoteSender
        return RemoteSender(url)
    except Exception as e:
        print(f"[AUDIO] sender factory failed: {e}", flush=True)
        return None


def _start_audio_recognizer(args) -> multiprocessing.Process | None:
    """启动独立子进程 audio_recognizer.py 做音频(视频音轨/实时麦克风) → whisper → 关键词."""
    from audio_recognizer import audio_loop, CONF_THRESHOLD
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=audio_loop,
        args=(
            _StopEvent(),
            args.video_path,
            args.remote_url,
            _make_audio_sender,
            [int(x) for x in args.audio_cpu_list.split(",") if x.strip()],
            10,
            args.audio_chunk_seconds,
            CONF_THRESHOLD,
            args.audio_source,
            args.audio_device,
            not args.audio_no_vad,
            args.audio_vad_threshold,
            args.loop_video,
            args.audio_window_seconds,
        ),
        daemon=True,
    )
    proc.start()
    print(f"[AUDIO] subprocess started pid={proc.pid}", flush=True)
    return proc


def _start_call_client(args) -> multiprocessing.Process | None:
    """启动独立子进程 call_client.py 做实时语音通话 (麦克风<->扬声器)."""
    from call_client import call_loop
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=call_loop,
        args=(
            args.call_ws_url,
            args.call_device,
            args.call_vad_threshold,
            args.call_vad_hangover_ms,
            not args.call_no_speaker,
            [int(x) for x in args.call_cpu_list.split(",") if x.strip()],
            10,
            _StopEvent(),
            False,
            440.0,
            False,
        ),
        daemon=True,
    )
    proc.start()
    print(f"[CALL] subprocess started pid={proc.pid}  url={args.call_ws_url}", flush=True)
    return proc


class _ConfigPoller:
    """后台线程 — 每 N 秒 GET 后端 /api/fall_config, 调用 set_cfg 应用 diff."""

    def __init__(self, url: str, interval: float = 5.0, timeout: float = 2.0):
        self.url = url
        self.interval = interval
        self.timeout = timeout
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _worker(self):
        import requests as _req
        session = _req.Session()
        last_seen_ts = 0.0
        while not self._stop.is_set():
            try:
                r = session.get(self.url, timeout=self.timeout)
                if r.status_code == 200:
                    obj = r.json()
                    cfg = obj.get("config", {}) if isinstance(obj, dict) else {}
                    ts = float(obj.get("modified_ts", 0)) if isinstance(obj, dict) else 0
                    if ts > last_seen_ts:
                        diff = {k: v for k, v in cfg.items()
                                if hasattr(Config, k) and getattr(Config, k) != v}
                        if diff:
                            set_cfg(**diff)
                            print(f"[CONFIG] applied {list(diff.keys())}", flush=True)
                        last_seen_ts = ts
            except Exception as e:
                print(f"[CONFIG] poll failed: {e}", flush=True)
            self._stop.wait(self.interval)


def main():
    parser = argparse.ArgumentParser(
        description="mefall edge fall detection (RKNN, no web/MJPEG)"
    )
    parser.add_argument("--model_path", type=str, default="",
                        help="RKNN model path (e.g. model/yolov8n_pose.rknn; --infer-backend rknn 时必需)")
    # ---- 推理后端: RKNN(NPU) 或 Hailo-8 ----
    parser.add_argument("--infer-backend", choices=["rknn", "hailo"], default="rknn",
                        help="推理后端: rknn(RK3576 NPU, 默认) 或 hailo(Hailo-8 .hef)")
    parser.add_argument("--hailo-hef", type=str, default="",
                        help="Hailo pose .hef 路径 (--infer-backend hailo 时必需)")
    parser.add_argument("--hailo-score-thresh", type=float, default=0.25,
                        help="Hailo 检测置信度阈值")
    parser.add_argument("--hailo-nms", type=float, default=0.45,
                        help="Hailo NMS IoU 阈值")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video_path", type=str, help="video file path")
    src.add_argument("--camera_id", type=int, help="V4L2 camera device id (e.g. 0)")
    parser.add_argument("--np-size", type=int, default=512,
                        help="NPU input edge (square); 320/416/512/640")
    parser.add_argument("--skip-frames", type=int, default=0,
                        help="run inference every N+1 frames; 0 = every frame")
    parser.add_argument("--source-fps", type=float, default=0.0,
                        help="limit source fps (>0 for cameras, 0 for videos)")
    parser.add_argument("--loop-video", action="store_true",
                        help="loop video file at EOF (default: exit)")
    parser.add_argument("--obj-thresh", type=float, default=OBJ_THRESH,
                        help="object confidence threshold")
    parser.add_argument("--nms-thresh", type=float, default=NMS_THRESH,
                        help="NMS IoU threshold")
    parser.add_argument("--output-dir", type=str, default="./output",
                        help="output directory for JSONL")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after N frames (0 = unlimited); useful for tests")
    parser.add_argument("--remote-url", type=str, default="",
                        help="base URL of local backend (e.g. http://192.168.14.100:8000). "
                             "Empty = no remote forwarding (local files only)")
    parser.add_argument("--remote-timeout", type=float, default=2.0,
                        help="HTTP POST timeout in seconds")
    parser.add_argument("--send-det-every", type=int, default=3,
                        help="每 N 帧发送一条检测到后端 (默认 3, 降低洪流避免队列积压; 1=全量)")
    parser.add_argument("--send-workers", type=int, default=3,
                        help="检测并发发送线程数 (默认 3, 提升后端吞吐)")
    parser.add_argument("--config-poll-url", type=str, default="",
                        help="if set, poll this URL for fall_config updates "
                             "(e.g. http://192.168.14.100:8000/api/fall_config)")
    parser.add_argument("--config-poll-interval", type=float, default=5.0,
                        help="config poll interval seconds")
    parser.add_argument("--alarm-dir", type=str, default="./output/fall_alarm",
                        help="alert frames directory: {pid}/{eid}/{before|current|after}.jpg")
    parser.add_argument("--alert-window-frames", type=int, default=30,
                        help="frames kept in pre-alert ring buffer (~30 = 1s @30fps)")
    parser.add_argument("--no-stream-relay", action="store_true",
                        help="disable independent video stream subprocess")
    parser.add_argument("--stream-target-width", type=int, default=640)
    parser.add_argument("--stream-target-fps", type=float, default=15.0)
    parser.add_argument("--stream-jpeg-quality", type=int, default=60)
    parser.add_argument("--stream-cpu-list", type=str, default="4,5,6,7")
    parser.add_argument("--no-audio", action="store_true",
                        help="disable voice/audio recognition subprocess (v4)")
    parser.add_argument("--audio-source", choices=["video", "mic"], default="video",
                        help="语音告警音频源: video(视频音轨, 默认) 或 mic(实时麦克风)")
    parser.add_argument("--audio-device", type=str, default="hw:0,0",
                        help="实时麦克风采集 ALSA 设备 (--audio-source mic 时用)")
    parser.add_argument("--audio-no-vad", action="store_true",
                        help="mic 模式关闭 RMS 静音门控 (默认开启, 跳过静音块以省算力)")
    parser.add_argument("--audio-vad-threshold", type=float, default=50.0,
                        help="mic 模式静音门控 RMS 阈值 (默认 50)")
    parser.add_argument("--audio-allow-call", action="store_true",
                        help="--audio-source mic 时仍启动实时通话 (会与麦克风采集争用 ALSA)")
    parser.add_argument("--audio-chunk-seconds", type=float, default=18.0,
                        help="audio chunk length for whisper (default 18s, < 20s)")
    parser.add_argument("--audio-window-seconds", type=float, default=5.0,
                        help="video 模式按视频时间轴切窗处理, 每窗时长秒 (默认 5, 与画面节奏对齐)")
    parser.add_argument("--audio-cpu-list", type=str, default="4,5,6,7",
                        help="CPU affinity for audio subprocess")

    # ---- v5 实时语音通话 ----
    parser.add_argument("--no-call", action="store_true",
                        help="disable real-time voice call subprocess (v5)")
    parser.add_argument("--call-ws-url", type=str, default="",
                        help="后端通话 WS 地址, 例如 ws://192.168.14.91:8000/ws/call?role=edge "
                             "(留空则由 --remote-url 推导)")
    parser.add_argument("--call-device", type=str, default="hw:0,0",
                        help="ALSA 设备 (麦克风+扬声器)")
    parser.add_argument("--call-vad-threshold", type=int, default=50,
                        help="VAD RMS 阈值下限 (实际阈值自适应)")
    parser.add_argument("--call-vad-hangover-ms", type=int, default=1500,
                        help="VAD 静音保持时长 (ms)")
    parser.add_argument("--call-no-speaker", action="store_true",
                        help="不打开板端扬声器 (只收不发)")
    parser.add_argument("--call-cpu-list", type=str, default="4,5,6,7",
                        help="CPU affinity for call subprocess")
    args = parser.parse_args()

    # ---- 推理后端参数校验 ----
    if args.infer_backend == "hailo":
        if not args.hailo_hef:
            parser.error("--infer-backend hailo 需要 --hailo-hef <path.hef>")
        if not os.path.exists(args.hailo_hef):
            parser.error(f"--hailo-hef 不存在: {args.hailo_hef}")
        if args.np_size != 640:
            print(f"[WARN] Hailo pose 模型输入为 640, 覆盖 --np-size {args.np_size} -> 640",
                  flush=True)
            args.np_size = 640
    else:
        if not args.model_path:
            parser.error("--infer-backend rknn 需要 --model_path <path.rknn>")

    # 通话 WS 地址推导: 显式 > remote_url 推导
    if not args.call_ws_url and args.remote_url and not args.no_call:
        base = args.remote_url.rstrip("/")
        if base.startswith("https://"):
            base = "wss://" + base[len("https://"):]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://"):]
        elif not (base.startswith("ws://") or base.startswith("wss://")):
            base = "ws://" + base
        args.call_ws_url = f"{base}/ws/call?role=edge"
        print(f"[CALL] ws url derived from --remote-url -> {args.call_ws_url}", flush=True)

    if not RKNN_LITE_AVAILABLE:
        print("Error: RKNN-Toolkit-Lite2 not available.", flush=True)
        sys.exit(1)

    sender = None
    if args.remote_url:
        sender = RemoteSender(args.remote_url, queue_size=1000,
                              timeout=args.remote_timeout,
                              num_det_workers=args.send_workers)
        sender.start()
        print(f"[SENDER] started -> {args.remote_url} "
              f"(det_workers={args.send_workers}, det_every={args.send_det_every})",
              flush=True)
    else:
        print("[SENDER] disabled (no --remote-url); local files only", flush=True)

    config_poller = None
    if args.config_poll_url:
        if not CONFIG_AVAILABLE:
            print("[CONFIG] warn: py_utils.fall_detect.Config not importable", flush=True)
        else:
            config_poller = _ConfigPoller(args.config_poll_url,
                                          interval=args.config_poll_interval)
            config_poller.start()
            print(f"[CONFIG] polling -> {args.config_poll_url} every {args.config_poll_interval}s", flush=True)
    else:
        print("[CONFIG] disabled (no --config-poll-url)", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alarm_dir = Path(args.alarm_dir)
    alarm_dir.mkdir(parents=True, exist_ok=True)

    det_path = out_dir / "detections.jsonl"
    alert_path = out_dir / "alerts.jsonl"
    det_f = open(det_path, "w", encoding="utf-8", buffering=1)
    alert_f = open(alert_path, "w", encoding="utf-8", buffering=1)
    print(f"[INFO] detections -> {det_path}", flush=True)
    print(f"[INFO] alerts     -> {alert_path}", flush=True)
    print(f"[INFO] fall_alarm -> {alarm_dir}/{{person_id}}/{{event_id}}/", flush=True)

    stream_proc = None
    if (not args.no_stream_relay) and args.remote_url:
        stream_proc = _start_stream_relay(args)
    else:
        print("[STREAM] relay disabled (--no-stream-relay or no --remote-url)",
              flush=True)

    audio_proc = None
    if args.audio_source == "mic":
        audio_ready = bool(args.remote_url)
        why = "--no-audio / no --remote-url"
    else:
        audio_ready = bool(args.remote_url and args.video_path)
        why = "--no-audio / no --remote-url / no --video-path"
    if (not args.no_audio) and audio_ready:
        audio_proc = _start_audio_recognizer(args)
    else:
        print(f"[AUDIO] disabled ({why} / audio-source={args.audio_source})",
              flush=True)

    call_proc = None
    mic_owns_alsa = (args.audio_source == "mic") and (audio_proc is not None) \
        and (not args.audio_allow_call)
    if mic_owns_alsa and (not args.no_call) and args.call_ws_url:
        print("[CALL] disabled (audio-source=mic 占用 ALSA 采集; "
              "如需同时启用加 --audio-allow-call)", flush=True)
    elif (not args.no_call) and args.call_ws_url:
        call_proc = _start_call_client(args)
    else:
        print("[CALL] disabled (--no-call / no --call-ws-url)", flush=True)

    infer_backend = args.infer_backend
    if infer_backend == "hailo":
        from hailo_infer import HailoPoseModel
        model = HailoPoseModel(
            args.hailo_hef,
            score_threshold=args.hailo_score_thresh,
            nms_iou=args.hailo_nms,
        )
        print(f"[INFO] inference backend: Hailo-8 ({args.hailo_hef})", flush=True)
    else:
        model = RKNNLiteModel(args.model_path)
        print(f"[INFO] inference backend: RKNN ({args.model_path})", flush=True)
    co_helper = PoseHelper(img_size=(args.np_size, args.np_size))
    tracker = FallTracker()

    cap = open_capture(args.video_path, args.camera_id, args.loop_video)
    if not cap.isOpened():
        print("Error: cannot open video source", flush=True)
        sys.exit(1)

    np_size = args.np_size
    NPU_INPUT_BUF = np.empty((1, np_size, np_size, 3), dtype=np.uint8)
    window = deque(maxlen=max(args.alert_window_frames, 30))
    save_after_alert = 0
    print(f"[INFO] NPU input size: {np_size}x{np_size}", flush=True)

    frame_id = 0
    last_source_ts = 0.0
    source_interval = 1.0 / args.source_fps if args.source_fps > 0 else 0.0
    loop_npu_fps = 0.0
    loop_main_fps = 0.0
    alert_count = 0
    t_run_start = time.perf_counter()
    is_video = bool(args.video_path)

    try:
        while True:
            t_loop_start = time.perf_counter()

            if args.source_fps > 0 and not is_video:
                now = time.perf_counter()
                if now - last_source_ts < source_interval:
                    time.sleep(0.001)
                    continue
                last_source_ts = now

            ret, frame = cap.read()
            if not ret:
                if is_video and args.loop_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            frame_id += 1

            if args.skip_frames > 0 and (frame_id % (args.skip_frames + 1)) != 0:
                continue

            if args.max_frames > 0 and frame_id > args.max_frames:
                break

            preprocess_frame(frame, co_helper, dst=NPU_INPUT_BUF[0])
            t_inf0 = time.perf_counter()
            boxes = []
            if infer_backend == "hailo":
                # Hailo 后端直接返回 DetectBox 列表 (已在模型坐标)
                boxes = model.run(NPU_INPUT_BUF) or []
            else:
                outputs = model.run(NPU_INPUT_BUF)
                if outputs is not None:
                    boxes = post_process_pose_fast(
                        outputs, obj_thresh=args.obj_thresh, nms_thresh=args.nms_thresh
                    )
            inference_time = time.perf_counter() - t_inf0

            detections = []
            if boxes:
                for box in boxes:
                    rb = co_helper.get_real_box(box)
                    rk = co_helper.get_real_keypoint(box.keypoint)
                    kpts = [(float(rk[i, 0]), float(rk[i, 1]), float(rk[i, 2]))
                            for i in range(17)]
                    # v3: 用现有 track 的 prev_nose_y 算速度, 供 peak_velocity 用
                    prev_nose_y = None
                    if tracker.tracks:
                        from py_utils.fall_detect import _iou_matrix  # noqa
                        prev_box_arr = np.array([t.box for t in tracker.tracks], dtype=np.float32)
                        cur_box_arr = np.array([rb], dtype=np.float32)
                        iou = _iou_matrix(cur_box_arr, prev_box_arr)[0]
                        best_i = int(np.argmax(iou)) if iou.size else -1
                        if best_i >= 0 and iou[best_i] >= 0.18:
                            prev_nose_y = tracker.tracks[best_i].prev_nose_y
                    feats = extract_features(kpts, rb, prev_nose_y=prev_nose_y)
                    raw_state = classify_posture(feats)
                    reid_feat = extract_reid_feature(kpts, rb)
                    detections.append({
                        "box": rb,
                        "kpts": kpts,
                        "feats": feats,
                        "raw_state": raw_state,
                        "reid_feat": reid_feat,
                        "score": float(box.score),
                    })
            detections = tracker.update(detections, frame_id)

            alerts_this_frame = []
            for det in detections:
                trk = tracker.get_track(det["track_id"])
                if trk is None:
                    continue
                alert, reason = should_alert(trk)
                if alert:
                    trk.alerted = True
                    event_id = f"evt_{int(time.time())}_{trk.id}_{frame_id}"
                    alerts_this_frame.append({
                        "ts": time.time(),
                        "frame_id": frame_id,
                        "track_id": trk.id,
                        "person_id": trk.id,
                        "event_id": event_id,
                        "state": trk.state.value,
                        "reason": reason,
                        "box": [int(v) for v in det["box"]],
                        "time_in_state": trk.time_in_state,
                        "peak_velocity": round(trk.peak_velocity, 2),
                    })

            inf_fps = 1.0 / inference_time if inference_time > 0 else 0.0
            loop_npu_fps = 0.9 * loop_npu_fps + 0.1 * inf_fps if loop_npu_fps > 0 else inf_fps
            loop_elapsed = time.perf_counter() - t_loop_start
            main_fps = 1.0 / loop_elapsed if loop_elapsed > 0 else 0.0
            loop_main_fps = 0.9 * loop_main_fps + 0.1 * main_fps if loop_main_fps > 0 else main_fps

            frame_record = {
                "ts": time.time(),
                "frame_id": frame_id,
                "fps_loop": round(loop_main_fps, 2),
                "fps_npu": round(loop_npu_fps, 2),
                "active_tracks": len(tracker.tracks),
                "reid_matches_total": tracker.reid_match_count,
                "detections": [
                    {
                        "track_id": d.get("track_id"),
                        "state": d["state"].value if hasattr(d["state"], "value") else str(d["state"]),
                        "time_in_state": tracker.get_track(d["track_id"]).time_in_state
                            if tracker.get_track(d["track_id"]) else None,
                        "alerted": tracker.get_track(d["track_id"]).alerted
                            if tracker.get_track(d["track_id"]) else False,
                        "peak_velocity": round(tracker.get_track(d["track_id"]).peak_velocity, 2)
                            if tracker.get_track(d["track_id"]) else 0.0,
                        "score": d.get("score", 0.0),
                        "box": [int(v) for v in d["box"]],
                        "keypoints": kpts_to_json(d["kpts"]),
                    }
                    for d in detections
                ],
            }
            det_f.write(json.dumps(frame_record, ensure_ascii=False) + "\n")
            # 方案 C: 检测抽样发送 (降低洪流), 告警不受影响(走独立通道)
            if sender is not None and (frame_id % args.send_det_every == 0):
                sender.send_frame(frame_record)

            pending_alerts = list(alerts_this_frame)
            for a in pending_alerts:
                alert_f.write(json.dumps(a, ensure_ascii=False) + "\n")
                # 方案 B: 仅发 v2(含图), 不再双发 v1, 告警负载减半
                alert_count += 1
                save_after_alert = max(save_after_alert, args.alert_window_frames)
                print(f"[ALERT] frame={a['frame_id']} person={a['person_id']} "
                      f"event={a['event_id']} state={a['state']} reason={a['reason']}",
                      flush=True)

            fall_active = any(
                t.state in (PostureState.FALLING, PostureState.FALLEN)
                for t in tracker.tracks
            )

            annotated = frame
            if boxes or fall_active or save_after_alert > 0:
                annotated = frame.copy()
                fps_label = f"Loop: {loop_main_fps:5.1f}  NPU: {loop_npu_fps:5.1f}"
                annotate_frame(annotated, boxes, co_helper, detections,
                               tracker.tracks, fps_label)

                for a in pending_alerts:
                    pid = a["person_id"]
                    eid = a["event_id"]
                    person_dir = alarm_dir / str(pid) / eid
                    person_dir.mkdir(parents=True, exist_ok=True)

                    current_jpg = person_dir / "current.jpg"
                    after_jpg = person_dir / "after.jpg"
                    cv2.imwrite(str(current_jpg), annotated)
                    cv2.imwrite(str(after_jpg), annotated)

                    before_jpg = current_jpg
                    if window:
                        prev_fid, prev_annot = window[-1]
                        if prev_fid < a["frame_id"]:
                            before_jpg = person_dir / "before.jpg"
                            cv2.imwrite(str(before_jpg), prev_annot)

                    if sender is not None:
                        sender.send_alert_3frames(
                            a,
                            str(before_jpg),
                            str(current_jpg),
                            str(after_jpg),
                        )

            if save_after_alert > 0:
                save_after_alert -= 1
                if fall_active or alerts_this_frame:
                    draw_alert_banner(annotated)

            window.append((frame_id, annotated))

            if frame_id % 60 == 0:
                sender_info = ""
                if sender is not None:
                    s = sender.stats()
                    sender_info = (f"  sent={s['sent']} fail={s['failed']} "
                                   f"drop={s['dropped']} q={s['queue_size']}"
                                   f" alert_q={s.get('alert_queue_size', 0)}"
                                   f" a_sent={s.get('alert_sent', 0)}")
                print(f"[FPS] Loop={loop_main_fps:5.1f}  NPU={loop_npu_fps:5.1f}  "
                      f"frame_id={frame_id}  alerts={alert_count}{sender_info}", flush=True)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user", flush=True)
    finally:
        t_run = time.perf_counter() - t_run_start
        det_f.close()
        alert_f.close()
        cap.release()
        model.release()
        print(f"[INFO] done: {frame_id} frames in {t_run:.1f}s "
              f"({frame_id / t_run if t_run > 0 else 0:.1f} FPS), "
              f"{alert_count} alerts", flush=True)
        if sender is not None:
            sender.stop(timeout=3.0)
            s = sender.stats()
            print(f"[SENDER] stats: sent={s['sent']} failed={s['failed']} "
                  f"dropped={s['dropped']} vdrop={s['video_dropped']} "
                  f"q_remaining={s['queue_size']} vq={s['video_queue_size']}", flush=True)
        if config_poller is not None:
            config_poller.stop()
        if stream_proc is not None and stream_proc.is_alive():
            stream_proc.terminate()
            stream_proc.join(timeout=2)
            print(f"[STREAM] subprocess joined (alive={stream_proc.is_alive()})",
                  flush=True)
        if audio_proc is not None and audio_proc.is_alive():
            audio_proc.terminate()
            audio_proc.join(timeout=2)
            print(f"[AUDIO] subprocess joined (alive={audio_proc.is_alive()})",
                  flush=True)
        if call_proc is not None and call_proc.is_alive():
            call_proc.terminate()
            call_proc.join(timeout=2)
            print(f"[CALL] subprocess joined (alive={call_proc.is_alive()})",
                  flush=True)


if __name__ == "__main__":
    main()
