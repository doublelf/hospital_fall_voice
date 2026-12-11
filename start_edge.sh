#!/bin/bash
# 边缘端 (RK3576) 一键启动 v5 全功能推理容器.
#
# 用法:
#   ./start_edge.sh                          # 默认 RKNN(NPU) 推理, 连 192.168.15.100:8000
#   BACKEND=192.168.15.178 ./start_edge.sh   # 临时换后端 IP
#   INFER_BACKEND=hailo ./start_edge.sh      # 用 Hailo-8 做姿态推理 (需 mefall/detector:hailo 镜像)
#   AUDIO_SOURCE=mic ./start_edge.sh         # 实时麦克风做语音告警 (自动关通话)
#
# 资源分工: Hailo-8=姿态推理 | RK3576 NPU=whisper | CPU=视频流/音频/通话/跟踪
set -euo pipefail

BACKEND="${BACKEND:-192.168.15.100}"
PORT="${PORT:-8000}"
VIDEO="${VIDEO:-vs.mp4}"
AUDIO_SOURCE="${AUDIO_SOURCE:-video}"     # video(视频音轨,默认) | mic(实时麦克风)
AUDIO_DEVICE="${AUDIO_DEVICE:-hw:0,0}"    # 实时麦克风 ALSA 设备

INFER_BACKEND="${INFER_BACKEND:-rknn}"    # rknn(NPU, 默认) | hailo(Hailo-8)
if [ "$INFER_BACKEND" = "hailo" ]; then
  IMAGE="${IMAGE:-mefall/detector:hailo}"
  HAILO_HEF="${HAILO_HEF:-/app/model_hailo/yolov8s_pose.hef}"
  MODEL_RKNN="${MODEL_RKNN:-/app/model_pose/yolov8n_pose.rknn}"
else
  IMAGE="${IMAGE:-mefall/detector:v5}"
  MODEL_RKNN="${MODEL_RKNN:-/app/model_pose/yolov8n_pose.rknn}"
  HAILO_HEF=""
fi

cd "$(dirname "$0")"

echo "[EDGE] backend    = http://${BACKEND}:${PORT}"
echo "[EDGE] image      = ${IMAGE}"
echo "[EDGE] video      = ${VIDEO}  (audio-source=${AUDIO_SOURCE})"
echo "[EDGE] infer      = ${INFER_BACKEND}"

EXTRA_ARGS=()
EXTRA_MOUNTS=()
if [ "$INFER_BACKEND" = "hailo" ]; then
  EXTRA_MOUNTS+=(--device /dev/hailo0)
  EXTRA_MOUNTS+=(-v "$(pwd)/model_hailo:/app/model_hailo:ro")
  EXTRA_ARGS+=(--infer-backend hailo --hailo-hef "${HAILO_HEF}")
else
  EXTRA_ARGS+=(--model_path "${MODEL_RKNN}")
fi

exec docker run --rm --privileged --net=host \
  -e PYTHONUNBUFFERED=1 \
  --device /dev/dri/renderD129:/dev/dri/renderD129 \
  "${EXTRA_MOUNTS[@]}" \
  -v /proc/device-tree/compatible:/proc/device-tree/compatible \
  -v "$(pwd)/model:/app/model_pose:ro" \
  -v "$(pwd)/video:/app/video:ro" \
  -v "$(pwd)/output:/app/output" \
  -v "$(pwd)/data:/data" \
  -v "$(pwd)/fall_detector.py:/app/fall_detector.py:ro" \
  -v "$(pwd)/sender.py:/app/sender.py:ro" \
  -v "$(pwd)/stream_relay.py:/app/stream_relay.py:ro" \
  -v "$(pwd)/audio_recognizer.py:/app/audio_recognizer.py:ro" \
  -v "$(pwd)/call_client.py:/app/call_client.py:ro" \
  -v "$(pwd)/hailo_infer.py:/app/hailo_infer.py:ro" \
  -v "$(pwd)/py_utils/pose_utils.py:/app/py_utils/pose_utils.py:ro" \
  -v "$(pwd)/py_utils/fall_detect.py:/app/py_utils/fall_detect.py:ro" \
  "$IMAGE" \
  --video_path "/app/video/${VIDEO}" \
  --np-size 640 --loop-video \
  --output-dir /app/output \
  --alarm-dir /data/fall_alarm \
  --audio-source "${AUDIO_SOURCE}" \
  --audio-device "${AUDIO_DEVICE}" \
  "${EXTRA_ARGS[@]}" \
  --config-poll-url "http://${BACKEND}:${PORT}/api/fall_config" \
  --remote-url "http://${BACKEND}:${PORT}"
