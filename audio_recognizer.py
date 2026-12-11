"""
音频识别子进程 (v4).

职责:
    1. 从视频源解音轨 (16kHz mono WAV)
    2. 分块 POST 到容器内 whisper 服务 /api/models/whisper/predict
    3. 关键词命中 -> 调 sender.send_voice_alert() 推到后端
    4. 独立子进程 (multiprocessing.Process), 与推理主进程并行

约束:
    - 不使用 NPU (留给推理主进程)
    - 仅使用 CPU (绑亲和)
    - 视频无音轨时静默退出 (无错误)
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional


KEYWORDS = ["help", "help me", "pain", "救命", "医生", "护士", "doctor", "nurse", "emergency"]
CONF_THRESHOLD = 0.65
CHUNK_SECONDS = 18              # < 20s (whisper /predict 上限)
MIC_CHUNK_SECONDS = 8           # 实时麦克风默认段长 (更短以降低告警延迟)
VIDEO_WINDOW_SECONDS = 5.0      # 视频音轨按视频时间轴切窗处理, 每窗实时节流 (对齐画面)
WHISPER_URL = "http://localhost:8000/api/models/whisper/predict"
WHISPER_TIMEOUT = 120.0         # whisper base 在 RK3576 NPU 推理 ~50s, 留 2x buffer
LANGUAGE = "en"                 # talk.txt → 英文优先

MIC_SAMPLE_RATE = 16000
MIC_SAMPLE_WIDTH = 2            # S16LE
MIC_CHANNELS = 1
MIC_QUEUE_SIZE = 4              # 待转写分块队列长度 (满则丢最旧)
MIC_VAD_THRESHOLD = 50.0        # RMS 静音门控默认阈值 (S16LE)
VOICE_ALERT_MIN_INTERVAL = 5.0  # 同一关键词告警最小间隔秒: 播报后5s内不再播报, 满5s恢复可播报


def _bind_cpu(cpus: list[int] | None, nice_val: int):
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
            print(f"[AUDIO] cpu affinity -> {cpus}", flush=True)
        except (OSError, PermissionError) as e:
            print(f"[AUDIO] cpu affinity set failed: {e}", flush=True)
    if nice_val:
        try:
            os.nice(nice_val)
            print(f"[AUDIO] nice +{nice_val}", flush=True)
        except OSError as e:
            print(f"[AUDIO] nice failed: {e}", flush=True)


def _extract_audio_to_wav(video_path: str, out_wav: str, start_sec: float, dur_sec: float) -> bool:
    """用 ffmpeg 抽 16kHz mono WAV. 失败返回 False."""
    if shutil.which("ffmpeg") is None:
        print("[AUDIO] ffmpeg not in PATH", flush=True)
        return False
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start_sec:.2f}",
        "-i", video_path,
        "-t", f"{dur_sec:.2f}",
        "-ac", "1", "-ar", "16000",
        "-f", "wav",
        out_wav,
    ]
    try:
        subprocess.run(cmd, timeout=30, check=True)
        return os.path.getsize(out_wav) > 1000
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"[AUDIO] ffmpeg extract failed: {e}", flush=True)
        return False


def _rms(data: bytes) -> float:
    """S16LE PCM 的 RMS (纯 stdlib, 不依赖 numpy)."""
    n = len(data) // 2
    if n == 0:
        return 0.0
    import array
    a = array.array("h")
    a.frombytes(data[:n * 2])
    s = sum(v * v for v in a) / n
    return float(s ** 0.5)


def _write_wav(path: str, raw: bytes) -> None:
    """把 S16LE raw PCM 封装成 16k/mono WAV."""
    with wave.open(path, "wb") as w:
        w.setnchannels(MIC_CHANNELS)
        w.setsampwidth(MIC_SAMPLE_WIDTH)
        w.setframerate(MIC_SAMPLE_RATE)
        w.writeframes(raw)


class _MicChunkProducer:
    """arecord 持续采集 → 按 chunk_seconds 切块 → WAV 入队.

    生产者线程读 arecord stdout 的 raw PCM, 攒满一块(16k*2*chunk 字节)后:
      - 可选 RMS 静音门控: 能量过低(无人说话)直接丢弃, 不送 whisper;
      - 否则封装成 WAV 放入有界队列 (满则丢最旧, 不阻塞采集).
    """

    def __init__(self, device: str, chunk_seconds: float, tmpdir: str,
                 out_q: "queue.Queue", vad_gate: bool, vad_threshold: float,
                 stop_event):
        self.device = device
        self.chunk_seconds = chunk_seconds
        self.tmpdir = tmpdir
        self.out_q = out_q
        self.vad_gate = vad_gate
        self.vad_threshold = vad_threshold
        self.stop_event = stop_event
        self.proc: Optional[subprocess.Popen] = None
        self.thread: Optional[threading.Thread] = None
        self.dropped = 0
        self.skipped_silence = 0

    def start(self) -> bool:
        if shutil.which("arecord") is None:
            print("[AUDIO] arecord not in PATH (需要 alsa-utils)", flush=True)
            return False
        cmd = ["arecord", "-D", self.device, "-f", "S16_LE",
               "-r", str(MIC_SAMPLE_RATE), "-c", str(MIC_CHANNELS),
               "-t", "raw", "-"]
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        except Exception as e:
            print(f"[AUDIO] arecord start failed: {e}", flush=True)
            return False
        print(f"[AUDIO] mic started: {' '.join(cmd)}", flush=True)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return True

    def _read_exact(self, nbytes: int) -> bytes:
        buf = b""
        try:
            while len(buf) < nbytes and not self.stop_event.is_set():
                chunk = self.proc.stdout.read(nbytes - len(buf))
                if not chunk:
                    break
                buf += chunk
        except Exception:
            pass
        return buf

    def _run(self) -> None:
        block_bytes = int(MIC_SAMPLE_RATE * MIC_SAMPLE_WIDTH
                          * MIC_CHANNELS * self.chunk_seconds)
        idx = 0
        while not self.stop_event.is_set():
            data = self._read_exact(block_bytes)
            if len(data) < block_bytes:
                break
            idx += 1
            if self.vad_gate and _rms(data) < self.vad_threshold:
                self.skipped_silence += 1
                continue
            path = os.path.join(
                self.tmpdir, f"mic_{int(time.time() * 1000)}_{idx:06d}.wav")
            try:
                _write_wav(path, data)
            except Exception as e:
                print(f"[AUDIO] write wav failed: {e}", flush=True)
                continue
            item = (path, idx, time.time())
            try:
                self.out_q.put_nowait(item)
            except queue.Full:
                try:
                    old = self.out_q.get_nowait()
                    os.remove(old[0])
                except Exception:
                    pass
                self.dropped += 1
                try:
                    self.out_q.put_nowait(item)
                except Exception:
                    pass

    def stop(self) -> None:
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def _get_duration(video_path: str) -> float:
    if shutil.which("ffprobe") is not None:
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", video_path],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0 and r.stdout.strip():
                return float(r.stdout.strip())
        except Exception:
            pass
    if shutil.which("ffmpeg") is not None:
        try:
            r = subprocess.run(
                ["ffmpeg", "-i", video_path],
                capture_output=True, text=True, timeout=10,
            )
            for line in (r.stderr or "").splitlines():
                if "Duration:" in line:
                    t = line.split("Duration:")[1].split(",")[0].strip()
                    h, m, s = t.split(":")
                    return int(h) * 3600 + int(m) * 60 + float(s)
        except Exception:
            pass
    return 0.0


def _match_keyword(text: str) -> tuple[Optional[str], Optional[str]]:
    """返回 (matched_keyword, matched_substring). 多个关键词命中取最长."""
    if not text:
        return None, None
    t = text.lower()
    best = None
    best_len = 0
    for kw in KEYWORDS:
        idx = t.find(kw.lower())
        if idx >= 0 and len(kw) > best_len:
            best = kw
            best_len = len(kw)
    if best:
        return best, text[max(0, t.find(best.lower()) - 5):][:80]
    return None, None


def _post_whisper(wav_path: str, timeout: float = WHISPER_TIMEOUT) -> Optional[dict]:
    """POST 一段 WAV 到容器内 whisper 服务. 失败返回 None."""
    try:
        import requests  # noqa
    except ImportError:
        return None
    if not os.path.exists(wav_path):
        return None
    try:
        with open(wav_path, "rb") as f:
            r = requests.post(
                WHISPER_URL,
                files={"file": ("chunk.wav", f, "audio/wav")},
                data={"language": LANGUAGE},
                timeout=timeout,
            )
        if r.status_code == 200:
            return r.json()
        else:
            print(f"[AUDIO] whisper HTTP {r.status_code}: {r.text[:200]}", flush=True)
    except Exception as e:
        print(f"[AUDIO] whisper POST failed: {e}", flush=True)
    return None


def _process_wav(sender, wav_path: str, cur_start: float,
                 extra_meta: dict, conf_threshold: float,
                 alert_state: dict) -> int:
    """一段 WAV -> whisper -> 关键词 -> 告警. 返回本轮告警增量.

    alert_state: 跨调用共享的 {"last_alert_ts": float} —— 改成"时间冷却"去重:
        同一时刻只按最小间隔 VOICE_ALERT_MIN_INTERVAL 报警, 不再因"文本重复"
        永久吞掉后续告警 (视频循环时每次跌倒都能重报).
    """
    alerts = 0
    resp = _post_whisper(wav_path)
    if resp is None:
        print(f"[AUDIO] chunk {cur_start:.1f}s: whisper returned None", flush=True)
        return alerts
    if resp.get("status") != "success":
        print(f"[AUDIO] chunk {cur_start:.1f}s: whisper status={resp.get('status')} "
              f"msg={resp.get('message', '')[:80]}", flush=True)
        return alerts

    data = resp.get("data", {})
    text = (data.get("text") or "").strip()
    conf = float(data.get("confidence") or 1.0)
    lang = data.get("language", LANGUAGE)
    inf_time = data.get("inference_time")
    inf_str = f" infer={inf_time}s" if inf_time is not None else ""
    print(f"[AUDIO] chunk {cur_start:.1f}s: text={text[:60]!r} conf={conf}{inf_str}", flush=True)
    if not text:
        return alerts

    kw, snippet = _match_keyword(text)
    if kw and conf >= conf_threshold:
        now = time.time()
        last = alert_state.get("last_alert_ts", 0.0)
        if now - last < VOICE_ALERT_MIN_INTERVAL:
            print(f"[VOICE] {kw} matched but in cooldown "
                  f"({now - last:.1f}s < {VOICE_ALERT_MIN_INTERVAL:.0f}s), skip", flush=True)
            return alerts
        alert_state["last_alert_ts"] = now
        meta = {
            "ts": now,
            "keyword": kw,
            "confidence": round(conf, 3),
            "text": text[:500],
            "language": lang,
            "chunk_start_sec": round(cur_start, 2),
        }
        meta.update(extra_meta)
        if sender.send_voice_alert(meta, wav_path):
            alerts += 1
            print(f"[VOICE] {kw} detected (conf={conf:.2f}) at {cur_start:.1f}s: "
                  f"{text[:80]!r}", flush=True)
        else:
            print(f"[VOICE] {kw} detected but sender failed", flush=True)
    return alerts


def _audio_loop_video(stop_event, sender, video_path: str,
                      chunk_seconds: float, conf_threshold: float,
                      loop_video: bool = False,
                      window_seconds: float = VIDEO_WINDOW_SECONDS) -> None:
    """视频文件音轨源: 按视频时间轴切窗 (默认 5s) -> 实时节流 -> whisper.

    关键: 每个窗口等到它"在真实时间轴上该发生的时刻"才处理, 使语音识别与
    视频画面节奏对齐; 而不是以 whisper 速度把整段反复狂奔 (旧行为, 导致
    实际告警间隔被冷却值主导).

    loop_video=True: 分析到结尾后, 下一轮锚点前移一个视频时长, 继续 (随视频循环).
    """
    duration = _get_duration(video_path)
    if duration <= 0:
        print("[AUDIO] cannot probe duration; audio disabled", flush=True)
        return

    # 窗口不长于视频时长
    window = min(window_seconds, duration) if window_seconds > 0 else duration
    n_windows = max(1, int(round(duration / window)))
    print(f"[AUDIO] source: video {video_path}  duration={duration:.1f}s  "
          f"window={window:.1f}s ({n_windows}窗/轮)  loop={loop_video}  lang={LANGUAGE}",
          flush=True)

    tmpdir = tempfile.mkdtemp(prefix="audio_")
    chunks_seen = 0
    alerts_sent = 0
    alert_state = {"last_alert_ts": 0.0}
    loop_start = time.time()        # 本轮 t=0 对应的墙钟时刻

    try:
        while not stop_event.is_set():
            for wi in range(n_windows):
                if stop_event.is_set():
                    break
                win_start = wi * window
                # 实时节流: 等到窗口在时间轴上该发生的时刻
                target = loop_start + win_start
                now = time.time()
                if now < target:
                    time.sleep(min(target - now, 1.0))
                    # 分段 sleep, 便于及时响应 stop
                    while time.time() < target and not stop_event.is_set():
                        time.sleep(min(target - time.time(), 0.2))
                win_dur = min(window, duration - win_start)

                tmp_wav = os.path.join(tmpdir, f"win_{int(win_start*1000):010d}.wav")
                ok = _extract_audio_to_wav(video_path, tmp_wav, win_start, win_dur)
                if not ok:
                    print(f"[AUDIO] no audio in [{win_start:.1f}, {win_start+win_dur:.1f}] "
                          f"(may be silent)", flush=True)
                    continue
                chunks_seen += 1

                alerts_sent += _process_wav(
                    sender, tmp_wav, win_start, {"source": "video"},
                    conf_threshold, alert_state)

                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass
                if chunks_seen % 6 == 0:
                    s = sender.stats()
                    print(f"[AUDIO] windows={chunks_seen} voice_alerts_sent={alerts_sent} "
                          f"q={s['sent']} fail={s['failed']} drop={s['dropped']}", flush=True)

            if stop_event.is_set():
                break
            if not loop_video:
                break
            # 下一轮锚点前移一个视频时长; 若处理超时(落后)则从当前时刻重新对齐
            loop_start += duration
            if loop_start < time.time():
                loop_start = time.time()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"[AUDIO] done: windows={chunks_seen} voice_alerts_sent={alerts_sent}", flush=True)


def _audio_loop_mic(stop_event, sender, audio_device: str,
                    chunk_seconds: float, conf_threshold: float,
                    vad_gate: bool, vad_threshold: float) -> None:
    """实时麦克风源: arecord 持续采集 -> 分块 -> whisper -> 关键词."""
    print(f"[AUDIO] source: mic device={audio_device}  chunk={chunk_seconds}s  "
          f"vad={vad_gate}(thr={vad_threshold})  lang={LANGUAGE}", flush=True)

    tmpdir = tempfile.mkdtemp(prefix="audio_mic_")
    out_q: "queue.Queue" = queue.Queue(maxsize=MIC_QUEUE_SIZE)
    producer = _MicChunkProducer(audio_device, chunk_seconds, tmpdir,
                                 out_q, vad_gate, vad_threshold, stop_event)
    if not producer.start():
        print("[AUDIO] mic unavailable; audio disabled", flush=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
        return

    chunks_seen = 0
    alerts_sent = 0
    alert_state = {"last_alert_ts": 0.0}
    try:
        while not stop_event.is_set():
            try:
                wav_path, idx, ts = out_q.get(timeout=0.5)
            except queue.Empty:
                continue
            chunks_seen += 1
            cur_start = idx * chunk_seconds
            alerts_sent += _process_wav(
                sender, wav_path, cur_start, {"source": "mic"},
                conf_threshold, alert_state)
            try:
                os.remove(wav_path)
            except OSError:
                pass
            if chunks_seen % 6 == 0:
                s = sender.stats()
                print(f"[AUDIO] chunks={chunks_seen} voice_alerts_sent={alerts_sent} "
                      f"skipped_silence={producer.skipped_silence} mic_dropped={producer.dropped} "
                      f"q={s['sent']} fail={s['failed']} drop={s['dropped']}", flush=True)
    finally:
        producer.stop()
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"[AUDIO] done: chunks={chunks_seen} voice_alerts_sent={alerts_sent} "
              f"skipped_silence={producer.skipped_silence}", flush=True)


def audio_loop(stop_event, video_path: Optional[str], remote_url: str,
               sender_factory, cpu_list, nice_val,
               chunk_seconds: float = CHUNK_SECONDS,
               conf_threshold: float = CONF_THRESHOLD,
               audio_source: str = "video",
               audio_device: str = "hw:0,0",
               vad_gate: bool = True,
               vad_threshold: float = MIC_VAD_THRESHOLD,
               loop_video: bool = False,
               window_seconds: float = VIDEO_WINDOW_SECONDS):
    """audio_recognizer 子进程入口.

    Args:
        stop_event: multiprocessing.Event-like (has is_set())
        video_path: 视频文件路径 (audio_source=video 时必需)
        remote_url: 后端 base URL (给 sender 用)
        sender_factory: 调一次构造 sender 实例 (避免循环依赖)
        cpu_list: CPU 亲和列表
        nice_val: 优先级
        chunk_seconds: 单段音频长度
        conf_threshold: 关键词匹配的最低置信度
        audio_source: "video"(默认, 视频音轨) | "mic"(实时麦克风)
        audio_device: ALSA 采集设备 (mic 模式用, 默认 hw:0,0)
        vad_gate: mic 模式是否启用 RMS 静音门控
        vad_threshold: 静音门控 RMS 阈值
        loop_video: video 模式是否随视频循环重复分析 (与 --loop-video 对齐)
    """
    _bind_cpu(cpu_list, nice_val)

    if audio_source not in ("video", "mic"):
        print(f"[AUDIO] unknown audio_source={audio_source!r}; fallback to video", flush=True)
        audio_source = "video"

    if audio_source == "video":
        if not video_path or not os.path.exists(video_path):
            print(f"[AUDIO] no video_path ({video_path!r}); audio disabled", flush=True)
            return
    else:
        chunk_seconds = chunk_seconds if chunk_seconds and chunk_seconds < CHUNK_SECONDS \
            else MIC_CHUNK_SECONDS

    sender = sender_factory(remote_url)
    if sender is None:
        print("[AUDIO] sender unavailable; audio disabled", flush=True)
        return
    sender.start()

    try:
        if audio_source == "mic":
            _audio_loop_mic(stop_event, sender, audio_device,
                            chunk_seconds, conf_threshold, vad_gate, vad_threshold)
        else:
            _audio_loop_video(stop_event, sender, video_path,
                              chunk_seconds, conf_threshold, loop_video, window_seconds)
    finally:
        try:
            sender.stop(timeout=2.0)
        except Exception:
            pass


def main():
    import argparse
    parser = argparse.ArgumentParser(description="mefall v4 audio recognizer")
    parser.add_argument("--video-path", type=str, default="")
    parser.add_argument("--remote-url", type=str, required=True)
    parser.add_argument("--chunk-seconds", type=float, default=CHUNK_SECONDS)
    parser.add_argument("--audio-source", choices=["video", "mic"], default="video",
                        help="音频源: video(视频音轨, 默认) 或 mic(实时麦克风)")
    parser.add_argument("--audio-device", type=str, default="hw:0,0",
                        help="ALSA 采集设备 (mic 模式用)")
    parser.add_argument("--no-vad", action="store_true",
                        help="mic 模式关闭 RMS 静音门控")
    parser.add_argument("--vad-threshold", type=float, default=MIC_VAD_THRESHOLD,
                        help="mic 模式静音门控 RMS 阈值")
    parser.add_argument("--cpu-list", type=str, default="4,5,6,7")
    parser.add_argument("--nice", type=int, default=10)
    parser.add_argument("--loop-video", action="store_true",
                        help="video 模式随视频循环重复分析")
    parser.add_argument("--window-seconds", type=float, default=VIDEO_WINDOW_SECONDS,
                        help="video 模式按视频时间轴切窗处理, 每窗时长秒 (默认 5)")
    args = parser.parse_args()

    cpu_list = [int(x) for x in args.cpu_list.split(",") if x.strip()]

    from sender import RemoteSender

    def factory(url):
        try:
            return RemoteSender(url)
        except Exception as e:
            print(f"[AUDIO] sender factory failed: {e}", flush=True)
            return None

    class _StopEvent:
        def is_set(self): return False

    audio_loop(
        _StopEvent(),
        video_path=args.video_path or None,
        remote_url=args.remote_url,
        sender_factory=factory,
        cpu_list=cpu_list,
        nice_val=args.nice,
        chunk_seconds=args.chunk_seconds,
        audio_source=args.audio_source,
        audio_device=args.audio_device,
        vad_gate=not args.no_vad,
        vad_threshold=args.vad_threshold,
        loop_video=args.loop_video,
        window_seconds=args.window_seconds,
    )


if __name__ == "__main__":
    main()