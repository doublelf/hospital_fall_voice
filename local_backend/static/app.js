// mefall dashboard v2 — vanilla JS + WebSocket + Chart.js + 视频流 + persons 分组

const STATE_COLORS = {
  standing:  "standing",
  sitting:   "sitting",
  crouching: "crouching",
  falling:   "falling",
  fallen:    "fallen",
  lying:     "lying",
  unknown:   "unknown",
};

const MAX_ALERTS = 200;
const MAX_FRAMES = 100;

const state = {
  alerts: [],
  frames: [],
  tracks: [],
  config: {},
  configDefaults: {},
  configModifiedTs: 0,
  configPending: null,
  // persons 分组: { person_id: { events: [ {event_id, kinds, alert_data, thumb_urls}, ... ] } }
  persons: {},
  // v3.1: 当前选中的 person_id, "all" 表示全部
  selectedPersonId: "all",
  // v4: 语音告警列表
  voiceAlerts: [],
  // v4: 横幅超时 timestamp (5s 后自动隐藏)
  voiceBannerUntil: 0,
  // 告警去重集合 (同 event_id 只保留一条)
  alertKeys: new Set(),
};

const wsScheme = location.protocol === "https:" ? "wss" : "ws";
let ws = null;
let wsReconnectDelay = 1000;
let chart = null;

// ===== WebSocket =====
function connectWS() {
  const url = `${wsScheme}://${location.host}/ws/live`;
  setStatus("connecting");
  ws = new WebSocket(url);
  ws.onopen = () => { setStatus("connected"); wsReconnectDelay = 1000; };
  ws.onmessage = (ev) => {
    let msg; try { msg = JSON.parse(ev.data); } catch { return; }
    handleMessage(msg);
  };
  ws.onerror = () => setStatus("error");
  ws.onclose = () => {
    setStatus("disconnected");
    setTimeout(connectWS, wsReconnectDelay);
    wsReconnectDelay = Math.min(wsReconnectDelay * 2, 15000);
  };
}

function setStatus(s) {
  const dot = document.getElementById("ws-dot");
  const txt = document.getElementById("ws-status");
  dot.className = "dot";
  if (s === "connected") dot.classList.add("connected");
  if (s === "error") dot.classList.add("error");
  txt.textContent = s;
}

function handleMessage(msg) {
  switch (msg.type) {
    case "backfill":
      state.alerts = dedupeAlerts((msg.alerts || []).slice().reverse());
      state.alertKeys = new Set(state.alerts.map(alertKey).filter(Boolean));
      state.frames = (msg.detections || []).slice().reverse();
      state.voiceAlerts = (msg.voice_alerts || []).slice().reverse();
      if (msg.config) {
        state.config = msg.config;
        state.configModifiedTs = msg.config_modified_ts || 0;
        renderConfig();
      }
      if (msg.persons) {
        rebuildPersonsFromBackfill(msg.persons);
      }
      renderVoiceAlerts();
      render();
      fetch("/status").then(r => r.json()).then(updateStatusBar);
      break;
    case "detection":
      state.frames.unshift(msg.data);
      if (state.frames.length > MAX_FRAMES) state.frames.pop();
      state.tracks = msg.data.detections || [];
      updateStatusBarFromFrame(msg.data);
      renderFrames();
      renderTracks();
      break;
    case "alert":
      pushAlert(msg.data);
      renderAlerts();
      updateChart();
      break;
    case "alert_v2":
      pushAlert(msg.data);
      addPersonEvent(msg.data);
      renderAlerts();
      renderPersons();
      updateChart();
      updateStatusBar();
      break;
    case "frame":
      state.alerts.forEach(a => {
        if (a.frame_id === msg.data.frame_id) a._hasFrame = true;
      });
      renderAlerts();
      break;
    case "voice":
      state.voiceAlerts.unshift(msg.data);
      if (state.voiceAlerts.length > 50) state.voiceAlerts.pop();
      showVoiceBanner(msg.data);
      renderVoiceAlerts();
      break;
    case "config":
      state.config = msg.data.config;
      state.configModifiedTs = msg.data.modified_ts;
      renderConfig();
      setConfigStatus("applied");
      break;
    case "ping":
      break;
  }
}

function updateStatusBarFromFrame(d) {
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  set("fps-loop", d.fps_loop?.toFixed(1) ?? "--");
  set("fps-npu", d.fps_npu?.toFixed(1) ?? "--");
  set("last-frame", d.frame_id ?? "--");
  if (d.active_tracks !== undefined) {
    set("active-tracks", d.active_tracks);
  }
  if (d.reid_matches_total !== undefined) {
    set("reid-matches", d.reid_matches_total);
  }
  // lyings 计数: 累加 frame 中 state==lying 的检测
  const lyingNow = (d.detections || []).filter(x => x.state === "lying").length;
  if (lyingNow > 0) {
    const el = document.getElementById("lying-count");
    if (el) el.textContent = (parseInt(el.textContent) || 0) + lyingNow;
  }
}

function updateStatusBar(s) {
  if (!s) return;
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  // alerts_events = 唯一 event_id 数 (alerts_lines 含 v1/v2 双写, 会翻倍)
  set("alert-count", s.alerts_events ?? s.alerts_lines);
  set("last-frame", s.last_frame_id ?? "--");
  set("video-clients", s.ws_video_clients ?? 0);
  set("voice-count", s.voice_alerts_lines ?? 0);
}

// ===== Persons =====
function rebuildPersonsFromBackfill(persons) {
  state.persons = {};
  for (const p of persons || []) {
    state.persons[p.person_id] = { events: p.events || [] };
  }
  renderPersons();
}

function addPersonEvent(alertData) {
  const pid = String(alertData.person_id || "?");
  const eid = String(alertData.event_id || `evt_${Date.now()}`);
  if (!state.persons[pid]) state.persons[pid] = { events: [] };
  // 同一 event_id 只保留一条 (alert / alert_v2 双通道可能重复到达)
  if (state.persons[pid].events.some(e => e.event_id === eid)) return;
  const event = {
    event_id: eid,
    kinds: alertData.frame_kinds || ["before", "current", "after"],
    alert: alertData,
    ts: alertData.ts,
    state: alertData.state,
    frame_id: alertData.frame_id,
    box: alertData.box,
  };
  state.persons[pid].events.unshift(event);
  renderPersons();
}

function renderPersons() {
  const pids = Object.keys(state.persons);
  if (!pids.length) {
    document.getElementById("persons-nav").innerHTML = "";
    document.getElementById("persons-list").innerHTML =
      `<em style="color:var(--muted)">(no persons yet)</em>`;
    document.getElementById("person-count").textContent = "0";
    return;
  }
  pids.sort((a, b) => Number(a) - Number(b));

  // ===== Nav 渲染 =====
  const allCount = pids.reduce((s, p) => s + state.persons[p].events.length, 0);
  const navRoot = document.getElementById("persons-nav");
  navRoot.innerHTML = `
    <button class="nav-pill ${state.selectedPersonId === "all" ? "active" : ""}"
            data-person-id="all">All <span class="count">${allCount}</span></button>
    ${pids.map(pid => {
      const evs = state.persons[pid].events;
      const hasFallen = evs.some(e => e.state === "fallen");
      const hasLying  = evs.some(e => e.state === "lying");
      const cls = [
        state.selectedPersonId === pid ? "active" : "",
        hasFallen ? "has-fallen" : "",
        hasLying  ? "has-lying"  : "",
      ].filter(Boolean).join(" ");
      return `<button class="nav-pill ${cls}" data-person-id="${pid}">
        Person ${pid} <span class="count">${evs.length}</span>
      </button>`;
    }).join("")}
  `;
  navRoot.querySelectorAll(".nav-pill").forEach(btn => {
    btn.onclick = () => {
      const pid = btn.dataset.personId;
      state.selectedPersonId = (state.selectedPersonId === pid) ? "all" : pid;
      renderPersons();
    };
  });

  // ===== 列表渲染 (按 selectedPersonId 过滤) =====
  const visiblePids = state.selectedPersonId === "all"
                       ? pids
                       : [state.selectedPersonId];
  const listRoot = document.getElementById("persons-list");
  listRoot.innerHTML = visiblePids.map(pid => {
    const p = state.persons[pid];
    return `<div class="person-section" id="person-${pid}">
      <div class="person-header">
        <span class="person-id">Person ${pid}</span>
        <span class="person-meta">${p.events.length} event(s)</span>
      </div>
      <div class="person-events">
        ${p.events.slice(0, 20).map(e => renderEventRow(pid, e)).join("")}
      </div>
    </div>`;
  }).join("");

  // ===== 计数 =====
  document.getElementById("person-count").textContent =
    state.selectedPersonId === "all" ? pids.length : `1/${pids.length}`;
  document.getElementById("event-count").textContent = allCount;
}

function renderEventRow(pid, e) {
  const ts = new Date((e.ts || 0) * 1000).toLocaleTimeString();
  const kinds = ["before", "current", "after"];
  const thumbs = kinds.map(k => {
    if (!e.kinds.includes(k)) {
      return `<div class="thumb missing">${k}</div>`;
    }
    const url = `/api/persons/${pid}/frames/${e.event_id}/${k}?t=${Date.now()}`;
    return `<img class="thumb" src="${url}" alt="${k}" loading="lazy"
                 onclick="openModalImg('${url}', '${e.event_id} - ${k}')">`;
  }).join("");
  return `<div class="event-row">
    <div class="event-meta">
      <b>${e.event_id}</b><br>
      ${ts}<br>
      frame=<b>${e.frame_id ?? "?"}</b><br>
      <span class="badge ${e.state}">${(e.state || "?").toUpperCase()}</span><br>
      box=[${(e.box || []).join(",")}]
    </div>
    <div class="event-thumbs">${thumbs}</div>
  </div>`;
}

// ===== Voice alerts (v4) =====
function renderVoiceAlerts() {
  const root = document.getElementById("voice-list");
  if (!state.voiceAlerts.length) {
    root.innerHTML = `<em style="color:var(--muted)">(no voice alerts yet)</em>`;
    renderHeroVoice();
    return;
  }
  root.innerHTML = state.voiceAlerts.slice(0, 50).map(v => {
    const ts = new Date((v.ts || 0) * 1000).toLocaleTimeString();
    const kw = v.keyword || "?";
    const text = v.text || "";
    const conf = (v.confidence ?? 1).toFixed(2);
    const lang = v.language || "en";
    const audioUrl = v.audio_url || `/api/voice_alerts/${v.voice_id}/audio`;
    return `<div class="voice-item">
      <span class="ts">${ts}</span>
      <span class="keyword">${kw.toUpperCase()}</span>
      <span class="text">"${escapeHtml(text)}"
        <div class="meta">conf=${conf} · lang=${lang}${v.chunk_start_sec != null ? " · @${v.chunk_start_sec}s" : ""}</div>
      </span>
      <audio controls preload="none" src="${audioUrl}"></audio>
    </div>`;
  }).join("");
  renderHeroVoice();
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

function showVoiceBanner(v) {
  const banner = document.getElementById("voice-banner");
  document.getElementById("voice-banner-text").textContent =
    `VOICE ALERT: "${v.keyword?.toUpperCase() || "?"}" — ${v.text?.slice(0, 60) || ""}`;
  banner.classList.remove("hidden");
  state.voiceBannerUntil = Date.now() + 5000;
  setTimeout(() => {
    if (Date.now() >= state.voiceBannerUntil) {
      dismissVoiceBanner();
    }
  }, 5100);
}

function dismissVoiceBanner() {
  document.getElementById("voice-banner").classList.add("hidden");
}

// ===== Render (legacy alerts/frames) =====
// 同一条告警会经两条通道到达 (FileTail "alert" + REST "alert_v2"),
// 用 event_id 去重, 缺失时退化为 frame_id+track_id。
function alertKey(a) {
  if (!a) return "";
  if (a.event_id) return "e:" + a.event_id;
  return "f:" + (a.frame_id ?? "-") + ":" + (a.track_id ?? a.person_id ?? "-");
}

function pushAlert(data) {
  const key = alertKey(data);
  if (key) {
    if (state.alertKeys.has(key)) return false;
    state.alertKeys.add(key);
  }
  state.alerts.unshift(data);
  if (state.alerts.length > MAX_ALERTS) {
    const dropped = state.alerts.pop();
    const dk = alertKey(dropped);
    if (dk) state.alertKeys.delete(dk);
  }
  return true;
}

// 同一事件在 alerts.jsonl 中可能出现多行 (v1 / v2 两个 ingest 端点各写一行),
// 保留信息更完整的一条 (含 frame_kinds)。
function dedupeAlerts(list) {
  const seen = new Map();
  for (const a of list) {
    const key = alertKey(a);
    if (!key) { seen.set(`__raw_${Math.random()}`, a); continue; }
    const prev = seen.get(key);
    if (!prev) { seen.set(key, a); continue; }
    const score = x => (x.frame_kinds ? 2 : 0) + (x.frame_urls ? 1 : 0);
    if (score(a) > score(prev)) seen.set(key, a);
  }
  return Array.from(seen.values());
}

function render() {
  renderAlerts();
  renderFrames();
}

function renderAlerts() {
  const root = document.getElementById("alerts-list");
  if (!state.alerts.length) {
    root.innerHTML = `<em style="color:var(--muted)">(no alerts yet)</em>`;
    renderHeroFall();
    return;
  }
  root.innerHTML = state.alerts.slice(0, MAX_ALERTS).map(a => {
    const ts = new Date((a.ts || 0) * 1000).toLocaleTimeString();
    const s = a.state || "unknown";
    return `<div class="alert-item">
      <span class="ts">${ts}</span>
      <span class="badge ${s}">${s.toUpperCase()}</span>
      <span>frame=<b>${a.frame_id}</b>&nbsp;track=${a.track_id ?? a.person_id ?? "?"}
            &nbsp;reason=${a.reason || "-"}
            ${a.person_id ? `&nbsp;<span style="color:var(--muted)">person=${a.person_id}</span>` : ""}
      </span>
    </div>`;
  }).join("");
  renderHeroFall();
}

function renderFrames() {
  const root = document.getElementById("frames-list");
  if (!state.frames.length) {
    root.innerHTML = `<em style="color:var(--muted)">(no frames yet)</em>`;
    return;
  }
  root.innerHTML = state.frames.slice(0, MAX_FRAMES).map(f => {
    const tracks = (f.detections || []).map(d =>
      `<span class="badge ${d.state}">${d.state}</span>`
    ).join(" ") || `<span style="color:var(--muted)">-</span>`;
    return `<div class="frame-item">
      <span class="fid">#${f.frame_id}</span>
      <span class="tracks">${tracks}</span>
      <span>${(f.detections || []).length} det</span>
    </div>`;
  }).join("");
}

function renderTracks() {
  const root = document.getElementById("tracks-list");
  if (!state.tracks.length) {
    root.innerHTML = `<em style="color:var(--muted)">(no tracks)</em>`;
    return;
  }
  root.innerHTML = state.tracks.map(t => {
    const st = t.state || "unknown";
    return `<div class="track-row">
      <span class="id">#${t.track_id}</span>
      <span><span class="badge ${st}">${st.toUpperCase()}</span>
            &nbsp;${t.time_in_state ?? "-"}f
            ${t.alerted ? '<span style="color:var(--red)"> [ALERT]</span>' : ''}</span>
    </div>`;
  }).join("");
}

// ===== Config =====
function renderConfig() {
  const root = document.getElementById("config-fields");
  root.innerHTML = "";
  const keys = Object.keys(state.configDefaults);
  keys.forEach(k => {
    const v = state.config[k] ?? state.configDefaults[k];
    const field = document.createElement("div");
    field.className = "cfg-field";
    field.innerHTML = `
      <label for="cfg-${k}">${k}</label>
      <input id="cfg-${k}" data-key="${k}" type="text" value="${v}">
    `;
    root.appendChild(field);
  });
  document.getElementById("config-mtime").textContent =
    new Date(state.configModifiedTs * 1000).toLocaleTimeString();
}

function setConfigStatus(s) {
  const el = document.getElementById("config-status");
  el.className = "status-tag " + s;
  el.textContent = s;
}

function readConfigForm() {
  const patch = {};
  document.querySelectorAll("#config-fields input").forEach(inp => {
    const k = inp.dataset.key;
    const def = state.configDefaults[k];
    const raw = inp.value;
    const parsed = (typeof def === "number") ? Number(raw) : parseInt(raw, 10);
    if (!Number.isNaN(parsed)) patch[k] = parsed;
  });
  return patch;
}

document.getElementById("config-apply").onclick = () => {
  const patch = readConfigForm();
  setConfigStatus("pending");
  fetch("/api/fall_config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  })
  .then(r => r.json())
  .then(d => {
    if (d.status === "ok") {
      state.config = d.config;
      state.configModifiedTs = d.modified_ts;
      renderConfig();
      setConfigStatus("applied");
    } else {
      setConfigStatus("error");
      alert("Error: " + (d.msg || "unknown"));
    }
  })
  .catch(e => { setConfigStatus("error"); alert(String(e)); });
};

document.getElementById("config-reset").onclick = () => {
  document.querySelectorAll("#config-fields input").forEach(inp => {
    inp.value = state.configDefaults[inp.dataset.key];
  });
};

// ===== Video Stream =====
let videoWs = null;
const canvas = document.getElementById("live-video");
const ctx = canvas.getContext("2d");

function connectVideo() {
  if (videoWs && videoWs.readyState <= 1) return;
  const url = `${wsScheme}://${location.host}/ws/video`;
  document.getElementById("video-status").textContent = "connecting";
  document.getElementById("video-status").className = "";
  videoWs = new WebSocket(url);
  videoWs.binaryType = "arraybuffer";

  videoWs.onopen = () => {
    document.getElementById("video-status").textContent = "connected";
    document.getElementById("video-status").className = "connected";
    document.getElementById("video-connect").disabled = true;
    document.getElementById("video-disconnect").disabled = false;
  };
  videoWs.onmessage = (ev) => {
    const blob = new Blob([ev.data], { type: "image/jpeg" });
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(url);
    };
    img.src = url;
  };
  videoWs.onerror = () => {
    document.getElementById("video-status").textContent = "error";
    document.getElementById("video-status").className = "error";
  };
  videoWs.onclose = () => {
    document.getElementById("video-status").textContent = "disconnected";
    document.getElementById("video-status").className = "";
    document.getElementById("video-connect").disabled = false;
    document.getElementById("video-disconnect").disabled = true;
    videoWs = null;
  };
}

function disconnectVideo() {
  if (videoWs) videoWs.close();
}

document.getElementById("video-connect").onclick = connectVideo;
document.getElementById("video-disconnect").onclick = disconnectVideo;

// ===== Modal =====
function openModalImg(url, caption) {
  const m = document.getElementById("modal");
  document.getElementById("modal-img").src = url;
  document.getElementById("modal-caption").textContent = caption || "";
  m.classList.remove("hidden");
}
function openModal(frameId) {
  openModalImg(`/api/persons/_lookup/frames/${frameId}`, `frame ${frameId}`);
}
function closeModal() {
  document.getElementById("modal").classList.add("hidden");
}
window.onclick = (e) => { if (e.target.id === "modal") closeModal(); };
window.onkeydown = (e) => { if (e.key === "Escape") closeModal(); };

// ===== Chart =====
let _chartInitTried = false;
function initChart() {
  const cvs = document.getElementById("alert-chart");
  if (!cvs || _chartInitTried) return;
  _chartInitTried = true;
  const ctx = cvs.getContext("2d");
  chart = new Chart(ctx, {
    type: "scatter",
    data: { datasets: [{
      label: "alerts",
      data: [],
      pointBackgroundColor: [],
      pointRadius: 5,
    }]},
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { type: "linear", title: { display: true, text: "frame_id" }, ticks: { color: "#8b949e" }, grid: { color: "#30363d" } },
        y: { type: "category", labels: ["standing","sitting","crouching","falling","fallen","lying"],
             title: { display: true, text: "state" }, ticks: { color: "#8b949e" }, grid: { color: "#30363d" }, offset: true },
      },
      plugins: { legend: { display: false } },
    },
  });
  // 初始化时补上已有的历史数据
  updateChart();
}

function updateChart() {
  if (!chart) return;
  const recent = state.alerts.slice(0, 200);
  chart.data.datasets[0].data = recent.map(a => ({ x: a.frame_id, y: a.state || "unknown" }));
  chart.data.datasets[0].pointBackgroundColor = recent.map(a => colorFor(a.state));
  chart.update();
}

function colorFor(s) {
  switch (s) {
    case "fallen": return "#f85149";
    case "falling": return "#f0883e";
    case "lying": return "#bc8cff";
    case "sitting": return "#d29922";
    case "crouching": return "#39c5cf";
    case "standing": return "#3fb950";
    default: return "#6e7681";
  }
}

// ============================================================
// v5: 双页面 — 页面切换 / 折叠区 / 主告警 hero 区
// ============================================================

const PAGES = ["inference", "video"];
let currentPage = "inference";

function switchPage(name) {
  if (!PAGES.includes(name)) name = "inference";
  currentPage = name;
  document.querySelectorAll(".page").forEach(el => {
    el.hidden = (el.dataset.page !== name);
  });
  document.querySelectorAll(".nav-tabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.page === name);
  });
  if (window.location.hash.slice(1) !== name) {
    window.location.hash = name;
  }
  if (name === "video") {
    connectVideoIfIdle();
  } else {
    // 回到推理页时若 chart 处于隐藏容器, 恢复尺寸
    setTimeout(() => { if (chart) chart.resize(); }, 60);
  }
}

function initPageSwitch() {
  document.querySelectorAll(".nav-tabs button").forEach(b => {
    b.onclick = () => switchPage(b.dataset.page);
  });
  window.addEventListener("hashchange", () => {
    switchPage(window.location.hash.slice(1) || "inference");
  });
  switchPage(window.location.hash.slice(1) || "inference");
}

function initCollapse() {
  document.querySelectorAll(".collapse-head").forEach(head => {
    head.onclick = () => {
      const target = document.getElementById(head.dataset.target);
      if (!target) return;
      const willOpen = target.hidden;
      target.hidden = !willOpen;
      head.classList.toggle("open", willOpen);
      const marker = willOpen ? "\u25be " : "\u25b8 ";
      head.childNodes[0].nodeValue = marker + head.childNodes[0].nodeValue.slice(2);
      if (head.dataset.target === "chart-card" && willOpen) {
        // Chart.js 在 hidden 容器里无法正确测量尺寸 -> 展开后再初始化 + resize
        if (!chart) initChart();
        setTimeout(() => { if (chart) chart.resize(); }, 80);
      }
    };
  });
}

// ---- 主告警区渲染 (顶部双列) ----
function renderHero() {
  renderHeroFall();
  renderHeroVoice();
}

function renderHeroFall() {
  const list = document.getElementById("hero-fall-list");
  const cnt = document.getElementById("hero-fall-count");
  if (!list) return;
  const falls = state.alerts
    .filter(a => ["fallen", "falling"].includes(a.state))
    .slice(0, 3);
  cnt.textContent = state.alerts.filter(a => ["fallen", "falling"].includes(a.state)).length;
  if (!falls.length) {
    list.innerHTML = `<div class="hero-empty">(暂无跌倒告警)</div>`;
    return;
  }
  list.innerHTML = falls.map(a => {
    const ts = new Date((a.ts || 0) * 1000).toLocaleTimeString();
    const pid = a.person_id ?? a.track_id ?? "?";
    const eid = a.event_id || "";
    let thumbs = "";
    if (eid) {
      const urls = a.frame_urls || {};
      thumbs = ["before", "current", "after"].map(k => {
        const u = urls[k] || `/api/persons/${pid}/frames/${eid}/${k}`;
        return `<img src="${u}" alt="${k}" loading="lazy"
                     onerror="this.style.display='none'"
                     onclick="openModalImg('${u}','${pid}/${eid} - ${k}')">`;
      }).join("");
    }
    return `<div class="hero-item">
      <span class="hero-badge-lg">${(a.state || "?").toUpperCase()}</span>
      <div class="hero-meta">
        <b>Person ${pid}</b> · frame <b>${a.frame_id ?? "-"}</b> · ${ts}<br>
        box=[${(a.box || []).join(",")}]${a.peak_velocity != null ? " · peak_v=" + a.peak_velocity : ""}
        <div class="hero-text">${escapeHtml(a.reason || "")}</div>
      </div>
      ${thumbs ? `<div class="hero-thumbs">${thumbs}</div>` : ""}
    </div>`;
  }).join("");
}

function renderHeroVoice() {
  const list = document.getElementById("hero-voice-list");
  const cnt = document.getElementById("voice-count");
  if (!list) return;
  const voices = state.voiceAlerts.slice(0, 3);
  if (cnt) cnt.textContent = state.voiceAlerts.length;
  const heroCnt = document.getElementById("hero-voice-count");
  if (heroCnt) heroCnt.textContent = state.voiceAlerts.length;
  if (!voices.length) {
    list.innerHTML = `<div class="hero-empty">(暂无语音告警)</div>`;
    return;
  }
  list.innerHTML = voices.map(v => {
    const ts = new Date((v.ts || 0) * 1000).toLocaleTimeString();
    const url = v.audio_url || `/api/voice_alerts/${v.voice_id}/audio`;
    return `<div class="hero-item">
      <span class="hero-badge-lg">${escapeHtml((v.keyword || "?").toUpperCase())}</span>
      <div class="hero-meta">
        <b>${ts}</b> · conf=<b>${(v.confidence ?? 1).toFixed(2)}</b> · lang=${v.language || "en"}
        ${v.chunk_start_sec != null ? " · @" + v.chunk_start_sec + "s" : ""}
        <div class="hero-text">"${escapeHtml(v.text || "")}"</div>
      </div>
      <div class="hero-audio"><audio controls preload="none" src="${url}"></audio></div>
    </div>`;
  }).join("");
}

// ---- 视频页自动连接 ----
function connectVideoIfIdle() {
  if (currentPage !== "video") return;
  if (videoWs && videoWs.readyState <= 1) return;  // 已连接或连接中
  connectVideo();
}

// ===== Init =====
// app.js 与 call.js 都在 </body> 前按顺序加载, 用 DOMContentLoaded 保证
// 两个文件都解析完后再启动 (否则 call.js 里的 initCall 还没定义).
function boot() {
  initPageSwitch();
  initCollapse();
  if (typeof initCall === "function") initCall();
  connectWS();
  renderHero();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}

// 补齐阈值默认值 (backfill 只带 config, 不带 defaults)
fetch("/api/fall_config")
  .then(r => r.json())
  .then(d => {
    if (d && d.defaults) {
      state.configDefaults = d.defaults;
      state.config = d.config || state.config;
      state.configModifiedTs = d.modified_ts || state.configModifiedTs;
      renderConfig();
    }
  })
  .catch(() => {});