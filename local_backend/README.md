# mefall / 本地电脑后端

运行在本地电脑（192.168.14.100）。接收边缘设备（reComputer 192.168.14.241）通过 HTTP POST 推送过来的检测和告警事件，追加写入 `storage/*.jsonl`，并通过 WebSocket 实时推送给浏览器前端。

> 前端（`static/`）与后端同源，`http://192.168.14.100:8000/` 直接访问。

## 架构

```
reComputer (192.168.14.241)                       本地电脑 (192.168.14.100)
┌─────────────────────────────┐                   ┌──────────────────────────────┐
│ fall_detector.py            │   HTTP POST       │ server.py (FastAPI)          │
│  ├─ 推理 → 本地 JSONL 落盘  │ ────────────────► │  ├─ /ingest/detections        │
│  └─ RemoteSender (daemon)   │  per-frame        │  ├─ /ingest/alerts_v2 (3图)   │
│     有界 queue 1000         │                   │  ├─ /status                   │
│     3 次重试 + 指数退避      │                   │  └─ /api/alerts?limit=N       │
├─────────────────────────────┤                   ├──────────────────────────────┤
│ audio_recognizer.py         │   multipart       │ ws_hub.py    → /ws/live      │
│  (Whisper 语音识别)          │ ────────────────► │ video_hub.py → /ws/video     │
└─────────────────────────────┘                   │ 存储 storage/*.jsonl         │
                                                  └──────────────────────────────┘
```

## 前端：双页面监控后台

`static/index.html` 为单文件双页面，Hash 路由切换，顶部状态条两页共用。

| Hash | 页面 | 内容 |
|---|---|---|
| `#inference` | 实时推理结果 | 顶部双列主告警区（跌倒 / 语音，各取最新 3 条）+ Active Tracks + Threshold Config；下方「数据分析详情」5 个折叠面板默认收起（人员详情 / 事件流 / 语音历史 / 帧日志 / Chart.js 趋势） |
| `#video` | 实时视频与通话 | 主区实时视频流（原始画面，无 AI 标注），右侧语音通话占位面板（未实现，控件禁用） |

- 切换方式：点击顶部 tab，或直接访问 `http://192.168.14.100:8000/#video`，刷新保持当前页。
- 视频页进入时自动连接 `/ws/video`（二进制 JPEG 帧），断线可手动重连。

## 安装 & 启动

```bash
cd /home/seeed/mefall/local_backend
pip install -r requirements.txt

python3 server.py --host 0.0.0.0 --port 8000
```

终端输出：
```
[INFO] storage dir: /home/seeed/mefall/local_backend/storage
INFO:     Uvicorn running on http://0.0.0.0:8000
```

健康检查：
```bash
curl http://192.168.14.100:8000/status
```

## 端点

| 方法 | 路径 | 用途 |
|---|---|---|
| POST | `/ingest/detections` | 接收单帧检测记录；append 一行到 `storage/detections.jsonl` |
| POST | `/ingest/alerts` | 接收单条告警事件 (v1, JSON)；append 一行到 `storage/alerts.jsonl` |
| POST | `/ingest/alerts_v2` | 告警 v2：alert JSON + before/current/after 三张 JPEG (multipart) |
| POST | `/ingest/video` | 接收视频流单帧 JPEG |
| POST | `/ingest/audio_voice` | 接收语音告警元数据 + WAV 片段 |
| GET | `/status` | 运行统计，含 `alerts_lines`（原始行数）与 `alerts_events`（唯一事件数） |
| GET | `/api/alerts?limit=50` | 最近 N 条告警 JSON（已按 event_id 去重） |
| GET | `/api/detections?limit=50` | 最近 N 条检测记录 |
| GET | `/api/persons` | 人员目录及各自事件 |
| GET | `/api/persons/{pid}/frames/{eid}/{kind}` | 取告警三图之一 (`before`/`current`/`after`) |
| GET | `/api/voice_alerts?limit=50` | 语音告警列表（含 `audio_url`） |
| GET | `/api/voice_alerts/{voice_id}/audio` | 语音告警 WAV 回放 |
| GET | `/api/fall_config` | 阈值配置 `{config, defaults, modified_ts}` |
| POST | `/api/fall_config` | 更新阈值配置 |
| WS | `/ws/live` | 实时事件流：`backfill` / `detection` / `alert` / `alert_v2` / `voice` / `config` / `ping` |
| WS | `/ws/video` | 视频帧流（二进制 JPEG） |
| GET | `/` | 前端双页面监控后台 |

> **注意**：`alerts_lines` 是 `storage/alerts.jsonl` 的原始行数。边缘端同一事件会先后写两行（v1 JSON + v2 multipart），因此 `alerts_lines` 约为真实事件数的 2 倍；真实事件数请看 `alerts_events`。

## 数据 Schema

与边缘端 `output/*.jsonl` 完全一致，每行一条 JSON。

`detections.jsonl`：
```json
{
  "ts": 1789543943.66,
  "frame_id": 1,
  "fps_loop": 7.21,
  "fps_npu": 24.95,
  "detections": [
    {"track_id": 1, "state": "standing", "time_in_state": 0,
     "alerted": false, "score": 0.87, "box": [948, 326, 1152, 938],
     "keypoints": [[x, y, c], ...]}
  ]
}
```

`alerts.jsonl`：
```json
{
  "ts": 1789543949.47,
  "frame_id": 126,
  "track_id": 1,
  "person_id": "1",
  "event_id": "evt_1789543949_1_126",
  "state": "fallen",
  "reason": "fallen",
  "box": [681, 475, 1060, 893],
  "time_in_state": 25,
  "peak_velocity": 334.5,
  "frame_kinds": ["before", "current", "after"]
}
```

同一事件在文件中会出现两行：v1 行（无 `frame_kinds`）与 v2 行（含 `frame_kinds`）。
按 `event_id` 去重后即为唯一事件。

## 实时观察（终端）

```bash
# 看告警 + 检测摘要
python3 tools/tail_console.py

# 只看告警
python3 tools/tail_console.py --mode alerts

# 只看检测
python3 tools/tail_console.py --mode detections
```

## 边缘端如何连接

在 reComputer 上跑：

```bash
docker run --rm --privileged \
    -e PYTHONUNBUFFERED=1 \
    --device /dev/dri/renderD129:/dev/dri/renderD129 \
    -v /proc/device-tree/compatible:/proc/device-tree/compatible \
    -v $(pwd)/model:/app/model:ro \
    -v $(pwd)/video:/app/video:ro \
    -v $(pwd)/output:/app/output \
    mefall/detector:local \
    python3 fall_detector.py \
        --model_path /app/model/yolov8n_pose.rknn \
        --video_path /app/video/falldown_test.mp4 \
        --np-size 640 \
        --loop-video \
        --remote-url http://192.168.14.100:8000
```

边缘 stdout 会显示：
```
[SENDER] started -> http://192.168.14.100:8000
[FPS] Loop=25.0  NPU=42.0  frame_id=60  alerts=0  sent=60 fail=0 drop=0 q=0
...
[SENDER] stats: sent=900 failed=0 dropped=0 queue_remaining=0
```

## 故障行为

| 场景 | 行为 |
|---|---|
| 后端未启动 | 边缘 POST 失败 → 重试 3 次 → 计数 `failed++`；推理不卡 |
| 网络断开 | 同上；恢复后 `sent` 继续涨（队列满之前） |
| 后端慢 / 卡顿 | 边缘队列堆积到 1000 → 丢弃 + 计数 `dropped++`；推理仍不卡 |
| 本地后端重启 | 边缘 POST 失败 → 重试；后端启动后恢复；本地 storage 从头追加（边缘 frame_id 可能重复，但每条都自带 frame_id，无副作用） |

## 文件清单

```
local_backend/
├── README.md
├── requirements.txt           # fastapi, uvicorn
├── server.py                  # FastAPI app (REST + WS 挂载)
├── ws_hub.py                  # /ws/live 事件广播
├── video_hub.py               # /ws/video 帧广播
├── config_store.py            # 阈值配置读写
├── file_tail.py               # JSONL 尾随监听 → WS 推送
├── static/                    # 双页面前端
│   ├── index.html             # 双页结构 + Hash 路由
│   ├── style.css              # v5 布局样式
│   └── app.js                 # 页面切换 / 折叠 / hero 渲染 / WS 客户端
├── storage/                   # 运行后生成
│   ├── detections.jsonl
│   ├── alerts.jsonl
│   ├── voice_alerts.jsonl
│   ├── fall_alarm/            # {person_id}/{event_id}/{before,current,after}.jpg
│   └── voice_alerts/          # {voice_id}/audio.wav
└── tools/
    └── tail_console.py        # 实时观察脚本
```
