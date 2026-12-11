"""
独立原始视频流传输子进程 (v2).

约束 (来自 daily.txt):
- 不跑 AI 推理, 不做图像算法处理
- 仅持续按帧对外传输原始视频画面
- 不占用推理算力 (CPU affinity + nice)

数据流:
    cv2.VideoCapture -> resize -> JPEG encode -> sender.send_video_frame

通过 multiprocessing 启动, 与推理主进程独立 GIL, 真正的 CPU 并行.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time

import cv2

try:
    from sender import RemoteSender
    SENDER_AVAILABLE = True
except ImportError:
    SENDER_AVAILABLE = False


def _bind_cpu(cpus: list[int] | None, nice_val: int):
    """限制 CPU 亲和度 + 降低优先级, 不抢推理资源."""
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
            print(f"[STREAM] cpu affinity -> {cpus}", flush=True)
        except (OSError, PermissionError) as e:
            print(f"[STREAM] cpu affinity set failed: {e}", flush=True)
    if nice_val:
        try:
            os.nice(nice_val)
            print(f"[STREAM] nice +{nice_val}", flush=True)
        except OSError as e:
            print(f"[STREAM] nice failed: {e}", flush=True)


def _open_capture(video_path: str | None, camera_id: int | None):
    if video_path:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        print(f"[STREAM] video source: {video_path} (loop)", flush=True)
        return cap
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
    print(f"[STREAM] camera source: /dev/video{camera_id}", flush=True)
    return cap


def stream_loop(stop_event, video_path: str | None, camera_id: int | None,
                remote_url: str, jpeg_quality: int = 60,
                target_width: int = 640, target_fps: float = 15.0,
                cpu_list: list[int] | None = None, nice_val: int = 10):
    """子进程入口."""
    _bind_cpu(cpu_list, nice_val)

    if not SENDER_AVAILABLE:
        print("[STREAM] FATAL: sender not importable", flush=True)
        return

    sender = RemoteSender(remote_url)
    sender.start()
    print(f"[STREAM] sender started -> {remote_url}", flush=True)

    cap = _open_capture(video_path, camera_id)
    if not cap.isOpened():
        print("[STREAM] FATAL: cannot open video source", flush=True)
        return

    print(f"[STREAM] target: {target_width}px @ {target_fps}fps, jpeg q={jpeg_quality}",
          flush=True)

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    interval = 1.0 / max(target_fps, 1.0)
    last_ts = 0.0
    frames_sent = 0

    try:
        while not stop_event.is_set():
            now = time.perf_counter()
            if now - last_ts < interval:
                time.sleep(0.005)
                continue
            last_ts = now

            ret, frame = cap.read()
            if not ret:
                if video_path:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            h, w = frame.shape[:2]
            if w > target_width:
                scale = target_width / w
                small = cv2.resize(frame, (target_width, int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = frame

            ok, buf = cv2.imencode(".jpg", small, encode_params)
            if not ok:
                continue

            sender.send_video_frame(buf.tobytes())
            frames_sent += 1
            if frames_sent % 60 == 0:
                s = sender.stats()
                print(f"[STREAM] frames={frames_sent}  sent={s['sent']} "
                      f"failed={s['failed']} vdrop={s['video_dropped']}",
                      flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        sender.stop(timeout=2.0)
        cap.release()
        s = sender.stats()
        print(f"[STREAM] done: {frames_sent} frames, sent={s['sent']} "
              f"failed={s['failed']} vdrop={s['video_dropped']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="mefall v2 video stream relay")
    parser.add_argument("--remote-url", type=str, required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video_path", type=str)
    src.add_argument("--camera_id", type=int)
    parser.add_argument("--target-width", type=int, default=640)
    parser.add_argument("--target-fps", type=float, default=15.0)
    parser.add_argument("--jpeg-quality", type=int, default=60)
    parser.add_argument("--cpu-list", type=str, default="4,5,6,7",
                        help="comma-separated CPU ids for affinity (avoid interfering with main process)")
    parser.add_argument("--nice", type=int, default=10,
                        help="increase process nice value to lower priority")
    args = parser.parse_args()

    cpus = None
    if args.cpu_list:
        try:
            cpus = [int(x) for x in args.cpu_list.split(",") if x.strip()]
        except ValueError:
            pass

    stop = type("StopEvent", (), {"is_set": staticmethod(lambda: False)})()
    try:
        stream_loop(stop, args.video_path, args.camera_id, args.remote_url,
                    args.jpeg_quality, args.target_width, args.target_fps,
                    cpus, args.nice)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()