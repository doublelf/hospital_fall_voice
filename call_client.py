"""
实时语音通话客户端 (v5) — 端侧 (reComputer RK3576).

职责:
    1. 连后端 WebSocket /ws/call?role=edge (常驻, 断线指数退避重连)
    2. ALSA 麦克风 (arecord) 采 PCM -> RMS VAD 门控 -> 推给后端
    3. 后端下发的 PCM -> ALSA 扬声器 (aplay) 播放

数据格式:
    PCM S16LE / 16kHz / mono, 与后端 call_hub / 浏览器端完全一致.

约束:
    - 不占 NPU (推理主进程用), 绑 CPU 亲和 + nice
    - 麦克风采集与扬声器播放用不同 ALSA 设备节点 (pcmC0D0c / pcmC0D0p), 可并发
    - VAD 门控: 静音时不推音频, 只发心跳, 省带宽

用法:
    python3 call_client.py --ws-url ws://192.168.14.91:8000/ws/call?role=edge
"""
from __future__ import annotations

import argparse
import array
import asyncio
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from typing import Optional

try:
    import numpy as np
    NUMPY_OK = True
except Exception:
    NUMPY_OK = False

try:
    import websockets
    WEBSOCKETS_OK = True
except Exception:
    WEBSOCKETS_OK = False


SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SAMPLES = 2048          # 128ms 一块
DEFAULT_VAD_THRESHOLD = 50    # RMS 阈值 (S16LE) — 固定下限
NOISE_FACTOR = 4.0            # 自适应: 阈值 = max(fixed, 噪声底 * factor)
DEFAULT_VAD_HANGOVER_MS = 1500


def _bind_cpu(cpus: list[int] | None, nice_val: int):
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
            print(f"[CALL] cpu affinity -> {cpus}", flush=True)
        except (OSError, PermissionError) as e:
            print(f"[CALL] cpu affinity set failed: {e}", flush=True)
    if nice_val:
        try:
            os.nice(nice_val)
            print(f"[CALL] nice +{nice_val}", flush=True)
        except OSError as e:
            print(f"[CALL] nice failed: {e}", flush=True)


def _rms(data: bytes) -> float:
    """S16LE PCM 的 RMS."""
    if not data:
        return 0.0
    if NUMPY_OK:
        a = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        return float(np.sqrt((a * a).mean()))
    # 纯 python 回退 (慢但够用)
    n = len(data) // 2
    if n == 0:
        return 0.0
    import array
    a = array.array("h")
    a.frombytes(data[:n * 2])
    s = sum(v * v for v in a) / n
    return float(s ** 0.5)


class MicReader:
    """arecord 子进程 — stdout 持续输出 raw PCM."""

    def __init__(self, device: str = "hw:0,0", sample_rate: int = SAMPLE_RATE):
        self.device = device
        self.sample_rate = sample_rate
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> bool:
        if shutil.which("arecord") is None:
            print("[CALL] arecord not in PATH (需要 alsa-utils)", flush=True)
            return False
        cmd = ["arecord", "-D", self.device, "-f", "S16_LE",
               "-r", str(self.sample_rate), "-c", str(CHANNELS),
               "-t", "raw", "-"]
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        except Exception as e:
            print(f"[CALL] arecord start failed: {e}", flush=True)
            return False
        print(f"[CALL] mic started: {' '.join(cmd)}", flush=True)
        return True

    def read(self, nbytes: int) -> bytes:
        if not self.proc or not self.proc.stdout:
            return b""
        buf = b""
        try:
            while len(buf) < nbytes:
                chunk = self.proc.stdout.read(nbytes - len(buf))
                if not chunk:
                    break
                buf += chunk
        except Exception:
            pass
        return buf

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


class SpeakerPlayer:
    """aplay 子进程 — 从 stdin 读 raw PCM 播放."""

    def __init__(self, device: str = "hw:0,0", sample_rate: int = SAMPLE_RATE):
        self.device = device
        self.sample_rate = sample_rate
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> bool:
        if shutil.which("aplay") is None:
            print("[CALL] aplay not in PATH (需要 alsa-utils)", flush=True)
            return False
        cmd = ["aplay", "-D", self.device, "-f", "S16_LE",
               "-r", str(self.sample_rate), "-c", str(CHANNELS), "-q", "-"]
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, bufsize=0)
        except Exception as e:
            print(f"[CALL] aplay start failed: {e}", flush=True)
            return False
        print(f"[CALL] speaker started: {' '.join(cmd)}", flush=True)
        return True

    def write(self, data: bytes) -> None:
        if not self.proc or not self.proc.stdin:
            return
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except Exception:
            pass

    def stop(self) -> None:
        if self.proc:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


class ToneSource:
    """测试音源 — 生成正弦波代替麦克风, 用于验证上行链路 (不依赖真实麦克风).

    按真实时间节奏输出 (block_bytes 字节 / (sample_rate*2) 秒), 与麦克风速率一致.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, freq: float = 440.0,
                 block_bytes: int = 4096):
        self.sample_rate = sample_rate
        self.freq = freq
        self.block_bytes = block_bytes
        self._phase = 0.0
        self._next_ts = 0.0

    def start(self) -> bool:
        self._next_ts = time.perf_counter()
        print(f"[CALL] tone source: {self.freq}Hz @ {self.sample_rate}Hz "
              f"(real-time pacing)", flush=True)
        return True

    def read(self, nbytes: int) -> bytes:
        import math
        n = nbytes // 2
        if n <= 0:
            return b""
        # 实时节流: 保证输出速率 = 采样率
        dur = n / self.sample_rate
        target = self._next_ts + dur
        now = time.perf_counter()
        if now < target:
            time.sleep(target - now)
        self._next_ts = max(now, target)
        a = array.array("h")
        step = 2.0 * math.pi * self.freq / self.sample_rate
        for _ in range(n):
            a.append(int(8000.0 * math.sin(self._phase)))
            self._phase += step
            if self._phase > 2.0 * math.pi:
                self._phase -= 2.0 * math.pi
        return a.tobytes()

    def stop(self) -> None:
        pass


async def _pump_mic(ws, mic, vad_threshold: int, hangover_ms: int,
                    stop_event, force_send: bool = False) -> None:
    """麦克风 -> VAD 门控 -> WebSocket.

    VAD 自适应噪声底:
        阈值 = max(vad_threshold, 噪声底 * NOISE_FACTOR)
        噪声底只在"判定为噪声"的块上快速下拉, 在语音块上极慢上拉
        (应对恒定环境噪声), 语音/静音之间有真实间歇时非常稳.
    """
    block_bytes = BLOCK_SAMPLES * 2
    speaking = False
    above_count = 0
    last_voice_ts = 0.0
    hangover = hangover_ms / 1000.0
    frames_sent = 0
    frames_skipped = 0
    noise_floor = float(vad_threshold)   # 初始按固定阈值估计
    eff_threshold = float(vad_threshold)

    while not stop_event.is_set():
        data = await asyncio.get_event_loop().run_in_executor(
            None, mic.read, block_bytes)
        if not data:
            await asyncio.sleep(0.05)
            continue
        level = _rms(data)
        now = time.time()

        # --- 噪声底跟踪 ---
        if level < eff_threshold:
            noise_floor = noise_floor * 0.97 + level * 0.03       # 快下拉
        else:
            noise_floor = noise_floor * 0.999 + level * 0.001     # 极慢上拉
        eff_threshold = max(float(vad_threshold), noise_floor * NOISE_FACTOR)

        # --- 判决 (带起始去抖: 连续 3 块超标才算说话) ---
        if force_send:
            speaking = True
        elif level >= eff_threshold:
            above_count += 1
            if above_count >= 3:
                speaking = True
                last_voice_ts = now
        else:
            above_count = 0
            if now - last_voice_ts > hangover:
                speaking = False

        if speaking:
            try:
                await ws.send(data)
                frames_sent += 1
            except Exception:
                break
            try:
                await ws.send(json.dumps({"type": "vad", "speaking": True,
                                          "level": round(level, 1),
                                          "threshold": round(eff_threshold, 1)}))
            except Exception:
                break
        else:
            frames_skipped += 1
            if frames_skipped % 16 == 1:
                try:
                    await ws.send(json.dumps({"type": "vad", "speaking": False,
                                              "level": round(level, 1),
                                              "threshold": round(eff_threshold, 1)}))
                except Exception:
                    break
        if (frames_sent + frames_skipped) % 50 == 0:
            print(f"[CALL] sent={frames_sent} skipped={frames_skipped} "
                  f"rms={level:.0f} thr={eff_threshold:.0f} floor={noise_floor:.0f} "
                  f"speaking={speaking}", flush=True)


async def _pump_speaker(ws, player: SpeakerPlayer, stop_event) -> None:
    """WebSocket -> 扬声器."""
    while not stop_event.is_set():
        try:
            msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
        except asyncio.TimeoutError:
            continue
        except Exception:
            break
        if isinstance(msg, (bytes, bytearray)):
            player.write(bytes(msg))
        elif isinstance(msg, str):
            try:
                ctl = json.loads(msg)
            except Exception:
                continue
            if ctl.get("type") == "hello":
                print(f"[CALL] hello from server: {ctl}", flush=True)


async def call_loop(ws_url: str, device: str, vad_threshold: int,
                    hangover_ms: int, enable_speaker: bool,
                    cpu_list: list[int] | None, nice_val: int,
                    stop_event, test_tone: bool = False,
                    tone_freq: float = 440.0,
                    force_send: bool = False) -> None:
    """端侧通话主循环 — 断线指数退避重连."""
    _bind_cpu(cpu_list, nice_val)

    if not WEBSOCKETS_OK:
        print("[CALL] FATAL: websockets not installed", flush=True)
        return

    mic = ToneSource(freq=tone_freq) if test_tone else MicReader(device)
    if test_tone:
        force_send = True   # 测试音是连续信号, VAD 无法判定, 直接强推
    player = SpeakerPlayer(device)
    delay = 1.0

    while not stop_event.is_set():
        mic_started = mic.start()
        if enable_speaker and not test_tone:
            player.start()
        if not mic_started:
            print("[CALL] FATAL: mic unavailable, abort", flush=True)
            return

        try:
            async with websockets.connect(ws_url, open_timeout=10,
                                         ping_interval=20, ping_timeout=20,
                                         max_size=None) as ws:
                print(f"[CALL] connected -> {ws_url}", flush=True)
                delay = 1.0
                hello = await ws.recv()
                print(f"[CALL] {hello}", flush=True)

                mic_task = asyncio.create_task(
                    _pump_mic(ws, mic, vad_threshold, hangover_ms, stop_event,
                              force_send=force_send))
                spk_task = asyncio.create_task(
                    _pump_speaker(ws, player, stop_event))

                done, pending = await asyncio.wait(
                    {mic_task, spk_task}, return_when=asyncio.FIRST_EXCEPTION)
                for t in pending:
                    t.cancel()
                for t in done:
                    exc = t.exception()
                    if exc:
                        print(f"[CALL] task error: {exc}", flush=True)
        except Exception as e:
            print(f"[CALL] connection error: {e}", flush=True)
        finally:
            mic.stop()
            player.stop()

        if stop_event.is_set():
            break
        print(f"[CALL] reconnecting in {delay:.1f}s ...", flush=True)
        await asyncio.sleep(delay)
        delay = min(delay * 2, 15.0)


def main():
    parser = argparse.ArgumentParser(description="mefall v5 call client (edge side)")
    parser.add_argument("--ws-url", type=str, required=True,
                        help="后端地址, 例如 ws://192.168.14.91:8000/ws/call?role=edge")
    parser.add_argument("--device", type=str, default="hw:0,0",
                        help="ALSA 设备 (录音+播放)")
    parser.add_argument("--vad-threshold", type=int, default=DEFAULT_VAD_THRESHOLD,
                        help="RMS 阈值, 超过视为有人说话")
    parser.add_argument("--vad-hangover-ms", type=int, default=DEFAULT_VAD_HANGOVER_MS,
                        help="静音保持时长 (ms), 避免说话停顿被切断")
    parser.add_argument("--no-speaker", action="store_true",
                        help="不打开扬声器 (只收不发)")
    parser.add_argument("--test-tone", action="store_true",
                        help="用正弦波代替麦克风 (验证上行链路, 不占用 ALSA)")
    parser.add_argument("--force-send", action="store_true",
                        help="跳过 VAD 门控, 始终推流 (调试/链路验证用)")
    parser.add_argument("--tone-freq", type=float, default=440.0,
                        help="测试音频率 (Hz)")
    parser.add_argument("--cpu-list", type=str, default="4,5,6,7")
    parser.add_argument("--nice", type=int, default=10)
    args = parser.parse_args()

    cpus = None
    if args.cpu_list:
        try:
            cpus = [int(x) for x in args.cpu_list.split(",") if x.strip()]
        except ValueError:
            pass

    class _StopEvent:
        def is_set(self):
            return False

    try:
        asyncio.run(call_loop(
            ws_url=args.ws_url,
            device=args.device,
            vad_threshold=args.vad_threshold,
            hangover_ms=args.vad_hangover_ms,
            enable_speaker=not args.no_speaker,
            cpu_list=cpus,
            nice_val=args.nice,
            stop_event=_StopEvent(),
            test_tone=args.test_tone,
            tone_freq=args.tone_freq,
            force_send=args.force_send,
        ))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
