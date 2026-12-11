# v4: 以 whisper RKNN 镜像为基础, 叠加 pose 检测 + mefall 业务代码.
# whisper web_service.py 监听 8000 (容器内), pose + 业务跑在同容器.
# 容器内: fall_detector.py 通过 http://localhost:8000/api/models/whisper/predict 调 ASR.
FROM ghcr.io/seeed-projects/recomputer-rk-cv/rk3576-whisper:latest

# 容器内既有 web_service.py + whisper 模型; 不重复 COPY

# ffmpeg 用于 audio_recognizer 解视频音轨
# alsa-utils 提供 arecord/aplay, call_client.py 需要它们做麦克风采集与扬声器播放
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg alsa-utils \
    && rm -rf /var/lib/apt/lists/*

# mefall 业务依赖 (基础镜像已自带 requests / numpy / websockets, 缺 opencv)
# pip 默认 15s 超时对 40MB 的 opencv wheel 不够 (内网慢), 这里用国内镜像 + 长超时
RUN python3 -c "import requests, cv2, numpy, websockets; \
      print('deps ok:', requests.__version__, cv2.__version__, numpy.__version__, websockets.__version__)" \
    || pip install --no-cache-dir --timeout 600 --retries 10 \
         -i https://pypi.tuna.tsinghua.edu.cn/simple \
         requests opencv-python-headless numpy websockets

# mefall 代码 + 模型
COPY py_utils/             /app/py_utils/
COPY sender.py             /app/sender.py
COPY stream_relay.py       /app/stream_relay.py
COPY audio_recognizer.py   /app/audio_recognizer.py
COPY call_client.py        /app/call_client.py
COPY fall_detector.py      /app/fall_detector.py

# v4 fix: 把 host 的 pose 模型 mount 到子目录, 不再覆盖 whisper 模型
# COPY pose model 到 build 时子目录; 运行时可通过 -v $(pwd)/model:/app/model_pose:ro 覆盖
COPY model/                /app/model_pose/

# 创建 /app/model 软链指向 /app/model_pose (fall_detector 默认路径)
# 这样 -v $(pwd)/model:/app/model:ro 可以照常工作
# (运行 mount 时如果覆盖了 /app/model, 此软链就坏了, 需要用户自己注意)
RUN ln -sf /app/model_pose /app/model

# 兼容说明:
# - docker run -v $(pwd)/model:/app/model:ro  -> 覆盖 /app/model, whisper 模型丢失
# - 建议改用:   -v $(pwd)/model:/app/model_pose:ro  (不覆盖软链)

# v4 入口脚本: 后台启 whisper web_service, 前台跑 fall_detector
# whisper 监听容器内 8000, fall_detector 调 http://localhost:8000/api/...
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

VOLUME ["/data"]

ENTRYPOINT ["/entrypoint.sh"]
