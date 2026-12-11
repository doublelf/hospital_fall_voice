# PyHailoRT wheel 说明

构建 `Dockerfile.hailo` 需要 **PyHailoRT python 绑定 wheel**:

  hailort-4.23.0-cp311-cp311-linux_aarch64.whl

当前放在 **仓库根目录** (`mefall/hailort-4.23.0-cp311-cp311-linux_aarch64.whl`),
`Dockerfile.hailo` 从根目录 COPY。也可移到本目录并同步改 Dockerfile 的 COPY 路径。

## 获取方式 (需注册, 免费)
1. https://hailo.ai/developer-zone/software-downloads/
2. 选择 HailoRT **v4.23.0** (与板载固件/驱动 4.23.0 一致)
3. 平台 **aarch64**, Python **3.11** (cp311), 下载 `.whl`

## 重要: numpy 版本
`hailo_platform` 4.23 与 **numpy>=2 ABI 不兼容** (现象: 推理报 "Input buffer size 0")。
镜像内已固定 `numpy<2` (1.26.x)。已验证 opencv 5.0 在 numpy 1.26 下可正常使用。
