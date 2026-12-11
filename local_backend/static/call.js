/* =====================================================================
 * 实时语音通话客户端 (v5)
 *
 * 浏览器 <-> 本地后端 /ws/call?role=client <-> 端侧 (板端) /ws/call?role=edge
 *
 * 音频格式: PCM S16LE / 16kHz / mono / 4000B (125ms) 一帧
 *
 * 注意: 浏览器麦克风 (getUserMedia) 只在 *安全上下文* 可用:
 *   - http://localhost:8000  -> 可用
 *   - http://<局域网IP>:8000  -> 不可用 (navigator.mediaDevices 不存在)
 *   - https://<局域网IP>:8443 -> 可用 (自签证书, 需手动信任)
 * 因此下面有 isSecureContext 守卫 + 引导提示.
 * ===================================================================== */

const CALL_SAMPLE_RATE = 16000;
const CALL_BLOCK_MS = 125;

const call = {
  ws: null,
  stream: null,
  ctx: null,
  worklet: null,
  fallbackNode: null,
  analyser: null,
  micSource: null,
  speakerOn: true,
  muted: false,
  connected: false,
  edgeOnline: false,
  startedAt: 0,
  // 统计
  txFrames: 0,
  rxFrames: 0,
  rxBytes: 0,
  speaking: false,
  // 播放队列
  playHead: 0,
  nextPlayAt: 0,
  levelRaf: 0,
};

const callEl = (id) => document.getElementById(id);

function callLog(msg, cls) {
  const box = callEl("call-log-list");
  if (!box) return;
  const row = document.createElement("div");
  row.className = "call-log-row" + (cls ? " " + cls : "");
  const now = new Date().toLocaleTimeString();
  row.innerHTML = `<span class="ts">${now}</span><span class="txt">${msg}</span>`;
  box.insertBefore(row, box.firstChild);
  while (box.children.length > 30) box.removeChild(box.lastChild);
}

// ------------------------------------------------------------ 状态显示
function setCallState(text, cls) {
  const el = callEl("call-state");
  if (!el) return;
  el.textContent = text;
  el.className = "tag " + (cls || "");
}

function setCallText(text) {
  const el = callEl("call-status-text");
  if (el) el.textContent = text;
}

function setEdgeStatus(online) {
  call.edgeOnline = !!online;
  const el = callEl("edge-status");
  if (!el) return;
  el.textContent = online ? "端侧在线" : "端侧离线";
  el.className = "edge-status" + (online ? " online" : " offline");
  const dot = callEl("edge-dot");
  if (dot) dot.className = "dot" + (online ? " connected" : " error");
}

// ------------------------------------------------------------ 安全上下文守卫
function secureContextOk() {
  return (window.isSecureContext !== false) &&
         !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

function showHttpsHint() {
  const box = callEl("call-secure-hint");
  if (!box) return;
  const host = location.hostname || "127.0.0.1";
  const httpsUrl = `https://${host}:8443${location.pathname}${location.hash}`;
  box.classList.remove("hidden");
  box.innerHTML = `
    <div class="hint-title">&#9888; 浏览器麦克风需要安全上下文 (HTTPS)</div>
    <div class="hint-body">
      当前地址 <code>${location.protocol}//${location.host}</code> 不是安全上下文，
      浏览器不提供 <code>navigator.mediaDevices</code>，无法采集麦克风。<br>
      请改用 <a href="${httpsUrl}" target="_blank">${httpsUrl}</a>
      （自签证书首次需在浏览器里点"高级 → 继续访问"）。<br>
      <span class="muted">端侧音频接收不受影响 — 即使没有麦克风也能听到板端。</span>
    </div>`;
}

// ------------------------------------------------------------ 音频采集
async function startMicCapture() {
  if (!secureContextOk()) {
    showHttpsHint();
    throw new Error("insecure context: getUserMedia unavailable");
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  call.stream = stream;

  // AudioContext 指定 16k -> 浏览器自动把 48k 麦克风重采样到 16k
  call.ctx = new (window.AudioContext || window.webkitAudioContext)({
    sampleRate: CALL_SAMPLE_RATE,
  });
  await call.ctx.resume();

  call.micSource = call.ctx.createMediaStreamSource(stream);

  // 电平表
  call.analyser = call.ctx.createAnalyser();
  call.analyser.fftSize = 512;
  call.micSource.connect(call.analyser);

  const hasWorklet = !!(call.ctx.audioWorklet && window.AudioWorkletNode);
  if (hasWorklet) {
    try {
      await call.ctx.audioWorklet.addModule("/static/pcm-worklet.js");
      call.worklet = new AudioWorkletNode(call.ctx, "pcm-tap", {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        processorOptions: { frameSize: 320 },   // 20ms @16k
      });
      call.worklet.port.onmessage = (e) => {
        if (!(e.data instanceof ArrayBuffer)) return;
        if (call.muted) return;
        sendPcm(new Int16Array(e.data));
      };
      call.micSource.connect(call.worklet);
    } catch (e) {
      console.warn("[CALL] AudioWorklet 失败, 降级 ScriptProcessor:", e);
      call.worklet = null;
    }
  }
  if (!call.worklet) {
    // 降级: ScriptProcessorNode
    const sp = call.ctx.createScriptProcessor(4096, 1, 1);
    sp.onaudioprocess = (e) => {
      if (call.muted) return;
      const f = e.inputBuffer.getChannelData(0);
      const out = new Int16Array(f.length);
      for (let i = 0; i < f.length; i++) {
        let s = f[i];
        if (s > 1) s = 1; else if (s < -1) s = -1;
        out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      sendPcm(out);
    };
    call.fallbackNode = sp;
    call.micSource.connect(sp);
    // ScriptProcessor 需要连到 destination 才会被调度, 用静音增益避免回授
    const mute = call.ctx.createGain();
    mute.gain.value = 0;
    sp.connect(mute);
    mute.connect(call.ctx.destination);
  }

  callLog("麦克风已开启", "ok");
  startLevelMeter();
}

function sendPcm(int16) {
  if (!call.ws || call.ws.readyState !== WebSocket.OPEN) return;
  const buf = int16.buffer.slice(int16.byteOffset, int16.byteOffset + int16.byteLength);
  call.ws.send(buf);
  call.txFrames++;
}

// ------------------------------------------------------------ 音频播放
function schedulePlayback(int16) {
  if (!call.ctx) return;
  const ctx = call.ctx;
  const buf = ctx.createBuffer(1, int16.length, CALL_SAMPLE_RATE);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < int16.length; i++) ch[i] = int16[i] / 32768;
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);

  // 简单抖动缓冲: 保证播放不早于当前时间 + 1 块
  const now = ctx.currentTime;
  const blockDur = int16.length / CALL_SAMPLE_RATE;
  if (call.nextPlayAt < now) call.nextPlayAt = now + blockDur;
  src.start(call.nextPlayAt);
  call.nextPlayAt += blockDur;
}

function startLevelMeter() {
  if (call.levelRaf) return;
  const buf = new Uint8Array(call.analyser ? call.analyser.frequencyBinCount : 256);
  const bars = document.querySelectorAll("#call-level .bar");
  const tick = () => {
    if (call.analyser) {
      call.analyser.getByteTimeDomainData(buf);
      let peak = 0;
      for (let i = 0; i < buf.length; i++) {
        const v = Math.abs(buf[i] - 128) / 128;
        if (v > peak) peak = v;
      }
      const n = bars.length;
      const lit = Math.round(Math.min(1, peak * 1.6) * n);
      bars.forEach((b, i) => {
        b.style.opacity = i < lit ? "1" : "0.22";
        b.style.background = i < lit
          ? (i < n * 0.6 ? "#3fb950" : i < n * 0.85 ? "#d29922" : "#f85149")
          : "var(--gray)";
      });
    }
    call.levelRaf = requestAnimationFrame(tick);
  };
  call.levelRaf = requestAnimationFrame(tick);
}

// ------------------------------------------------------------ 连接管理
function callWsUrl() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  return `${scheme}://${location.host}/ws/call?role=client`;
}

async function startCall() {
  if (call.ws && (call.ws.readyState === WebSocket.OPEN || call.ws.readyState === WebSocket.CONNECTING)) {
    return;
  }
  setCallState("连接中…", "connecting");
  setCallText("正在连接通话服务…");
  callLog("正在连接通话服务…");

  const ws = new WebSocket(callWsUrl());
  ws.binaryType = "arraybuffer";
  call.ws = ws;

  ws.onopen = async () => {
    call.connected = true;
    call.startedAt = Date.now();
    setCallState("已连接", "connected");
    setCallText("已连接通话服务");
    callEl("call-connect").disabled = true;
    callEl("call-hangup").disabled = false;
    callEl("call-mic").disabled = false;
    callEl("call-speaker").disabled = false;
    callLog("通话服务已连接", "ok");
    try {
      await startMicCapture();
      setCallText("通话进行中");
    } catch (e) {
      console.warn("[CALL] 麦克风不可用:", e);
      setCallState("已连接 (无麦克风)", "warn");
      setCallText("仅接收端侧音频 (无麦克风权限)");
      callLog("麦克风不可用: " + (e.message || e), "warn");
    }
  };

  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      let m = null;
      try { m = JSON.parse(ev.data); } catch (e) { return; }
      handleCallControl(m);
      return;
    }
    // binary -> PCM 音频
    if (!call.speakerOn) return;
    const i16 = new Int16Array(ev.data);
    call.rxFrames++;
    call.rxBytes += ev.data.byteLength;
    schedulePlayback(i16);
  };

  ws.onclose = () => {
    call.connected = false;
    setCallState("已断开", "error");
    setCallText("通话服务已断开");
    callEl("call-connect").disabled = false;
    callEl("call-hangup").disabled = true;
    callEl("call-mic").disabled = true;
    callEl("call-speaker").disabled = true;
    callLog("通话服务已断开", "warn");
    stopMicCapture();
  };

  ws.onerror = () => {
    callLog("通话连接错误", "warn");
  };
}

function handleCallControl(m) {
  switch (m.type) {
    case "hello":
      setEdgeStatus(m.edge_online);
      callLog(`通话服务就绪 (PCM ${m.sample_rate}Hz/${m.channels}ch, ${m.block_ms}ms/块)`);
      break;
    case "edge_status":
      setEdgeStatus(m.online);
      callLog(m.online ? "端侧已上线" : "端侧已离线", m.online ? "ok" : "warn");
      break;
    case "vad":
      call.speaking = !!m.speaking;
      const vs = callEl("call-voice-state");
      if (vs) {
        vs.textContent = m.speaking ? "端侧正在说话" : "端侧静音";
        vs.className = "voice-state" + (m.speaking ? " speaking" : "");
      }
      break;
    case "call_begin":
      callLog("通话开始", "ok");
      break;
    case "call_end":
      callLog(`通话结束 (${m.duration ?? "?"}s)`);
      break;
    case "stats":
      callEl("call-rx-kb").textContent = ((m.rx_bytes || 0) / 1024).toFixed(1);
      break;
    case "pong":
      break;
  }
}

function stopMicCapture() {
  if (call.levelRaf) { cancelAnimationFrame(call.levelRaf); call.levelRaf = 0; }
  if (call.worklet) { try { call.worklet.port.postMessage("stop"); } catch (e) {} call.worklet = null; }
  if (call.fallbackNode) { try { call.fallbackNode.disconnect(); } catch (e) {} call.fallbackNode = null; }
  if (call.micSource) { try { call.micSource.disconnect(); } catch (e) {} call.micSource = null; }
  if (call.analyser) { try { call.analyser.disconnect(); } catch (e) {} call.analyser = null; }
  if (call.stream) {
    call.stream.getTracks().forEach(t => t.stop());
    call.stream = null;
  }
  if (call.ctx) { try { call.ctx.close(); } catch (e) {} call.ctx = null; }
}

function hangUp() {
  callLog("挂断");
  stopMicCapture();
  if (call.ws) { try { call.ws.close(); } catch (e) {} }
  call.ws = null;
  call.connected = false;
  setCallState("已断开", "error");
  setCallText("已挂断");
  callEl("call-connect").disabled = false;
  callEl("call-hangup").disabled = true;
  callEl("call-mic").disabled = true;
  callEl("call-speaker").disabled = true;
}

function toggleMic() {
  call.muted = !call.muted;
  if (call.stream) {
    call.stream.getAudioTracks().forEach(t => (t.enabled = !call.muted));
  }
  const b = callEl("call-mic");
  if (b) b.textContent = call.muted ? "麦克风: 关" : "麦克风: 开";
  callLog(call.muted ? "麦克风已静音" : "麦克风已开启");
}

function toggleSpeaker() {
  call.speakerOn = !call.speakerOn;
  const b = callEl("call-speaker");
  if (b) b.textContent = call.speakerOn ? "扬声器: 开" : "扬声器: 关";
  callLog(call.speakerOn ? "扬声器已打开" : "扬声器已静音");
}

// ------------------------------------------------------------ 端侧状态轮询
// 浏览器未连接 /ws/call 时收不到 edge_status, 所以单独轮询后端得知端侧是否在线.
let callEdgePollTimer = 0;

async function pollEdgeStatus() {
  try {
    const r = await fetch("/api/call_stats", { cache: "no-store" });
    if (!r.ok) return;
    const d = await r.json();
    setEdgeStatus(!!d.edge_online);
  } catch (e) {
    /* 后端未就绪时忽略 */
  }
}

function startEdgePolling() {
  if (callEdgePollTimer) return;
  pollEdgeStatus();
  callEdgePollTimer = setInterval(pollEdgeStatus, 3000);
}

function stopEdgePolling() {
  if (callEdgePollTimer) {
    clearInterval(callEdgePollTimer);
    callEdgePollTimer = 0;
  }
}

// ------------------------------------------------------------ 初始化
function initCall() {
  const connect = callEl("call-connect");
  const hangup = callEl("call-hangup");
  const mic = callEl("call-mic");
  const speaker = callEl("call-speaker");
  if (connect) connect.onclick = startCall;
  if (hangup) hangup.onclick = hangUp;
  if (mic) mic.onclick = toggleMic;
  if (speaker) speaker.onclick = toggleSpeaker;

  setCallState("未连接", "idle");
  setCallText("点击下方\"开始通话\"建立与端侧的双向语音");
  setEdgeStatus(false);
  startEdgePolling();

  if (!secureContextOk()) {
    showHttpsHint();
    callLog("当前非安全上下文, 麦克风不可用 (端侧音频仍可接收)", "warn");
  }
}

// 页面切到视频页时才建立通话连接 (避免无谓占用麦克风)
function callPageActive() {
  const p = document.querySelector('.page[data-page="video"]');
  return p && !p.hidden;
}
