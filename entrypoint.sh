#!/bin/bash
# v4 entrypoint: 启动 whisper web_service 后台 + fall_detector 前台
# 用法: docker run ... mefall/detector:v4 python3 fall_detector.py [args]
#       (env 后会被 fall_detector 接住)
#
# 当前镜像把 CMD 改到 ENTRYPOINT 后, 用法:
#   docker run ... mefall/detector:v4 \
#     --model_path /app/model/yolov8n_pose.rknn \
#     --video_path /app/video/falldown_test.mp4 ...

set -e

WHISPER_LOG="${WHISPER_LOG:-/tmp/whisper.log}"
WHISPER_PID_FILE="${WHISPER_PID_FILE:-/tmp/whisper.pid}"

# 启动 whisper web_service 后台 (容器内 8000 端口)
echo "[entrypoint] starting whisper web_service (--default_model base) ..."
nohup python3 /app/web_service.py --default_model base > "$WHISPER_LOG" 2>&1 &
WHISPER_PID=$!
echo "$WHISPER_PID" > "$WHISPER_PID_FILE"
echo "[entrypoint] whisper pid=$WHISPER_PID  log=$WHISPER_LOG"

# 等 whisper 就绪 + 模型加载完成 (最长 180s)
# v4 修复: 不仅检查端口 200, 还要等 model_size != None
# 否则 audio_recognizer.predict 会拿到 400 "model not loaded"
# RK3576 RKNN 加载 base whisper ~ 30-60s (初始化 + 加载权重)
echo "[entrypoint] waiting for whisper to be ready + model loaded ..."
for i in $(seq 1 180); do
    MODEL_OK=$(python3 -c "
import urllib.request, json
try:
    r = urllib.request.urlopen('http://localhost:8000/api/system/status', timeout=2)
    d = json.loads(r.read())
    print('1' if d.get('data', {}).get('model_size') else '0')
except Exception:
    print('0')
" 2>/dev/null)
    if [ "$MODEL_OK" = "1" ]; then
        echo "[entrypoint] whisper ready + model loaded after ${i}s"
        break
    fi
    if [ "$i" = "180" ]; then
        echo "[entrypoint] WARNING: whisper not ready after 180s, continuing anyway"
        echo "[entrypoint] tail of whisper log:"
        tail -20 "$WHISPER_LOG" 2>/dev/null || true
    fi
    sleep 1
done

# trap: 容器退出时顺手杀 whisper
cleanup() {
    if [ -f "$WHISPER_PID_FILE" ]; then
        WPID=$(cat "$WHISPER_PID_FILE")
        if kill -0 "$WPID" 2>/dev/null; then
            echo "[entrypoint] stopping whisper pid=$WPID"
            kill "$WPID" 2>/dev/null || true
        fi
        rm -f "$WHISPER_PID_FILE"
    fi
}
trap cleanup EXIT INT TERM

# 把传入 fall_detector 的 args 转发
echo "[entrypoint] starting fall_detector: python3 /app/fall_detector.py $*"
exec python3 /app/fall_detector.py "$@"
