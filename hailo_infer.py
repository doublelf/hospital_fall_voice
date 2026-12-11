"""
Hailo-8 姿态推理后端 (yolov8-pose .hef).

设计目标:
    - 与 fall_detector.py 现有 RKNN 路径**完全兼容**: run() 返回与
      py_utils.pose_utils.post_process_pose_fast 相同的 DetectBox 列表
      (score / xmin,ymin,xmax,ymax / keypoint 17x3 im model-letterbox 坐标).
    - 这样 fall_detector 里的 co_helper.get_real_box / get_real_keypoint /
      extract_features / classify_posture / tracker **零改动**即可复用.

用法:
    from hailo_infer import HailoPoseModel
    m = HailoPoseModel("/app/model_hailo/yolov8s_pose.hef")
    boxes = m.run(NPU_INPUT_BUF)        # NPU_INPUT_BUF: (1,640,640,3) uint8 RGB
    m.release()

依赖: hailo_platform (PyHailoRT 4.23, aarch64), numpy.
"""
from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

try:
    from py_utils.pose_utils import DetectBox
except Exception:  # pragma: no cover
    class DetectBox:  # 兜底, 便于单测
        def __init__(self, classId, score, xmin, ymin, xmax, ymax, keypoint):
            self.classId = classId
            self.score = score
            self.xmin = xmin
            self.ymin = ymin
            self.xmax = xmax
            self.ymax = ymax
            self.keypoint = keypoint


try:
    from hailo_platform import (HEF, VDevice, FormatType, HailoSchedulingAlgorithm)
    HAILO_AVAILABLE = True
except Exception:
    HAILO_AVAILABLE = False


class PosePostProcess:
    """yolov8-pose 后处理 — 精简自 hailo-apps PoseEstPostProcessing (自包含, 无 PIL 依赖).

    输入 raw_detections: {name: ndarray(1,H,W,C)}, 3 个尺度 × (bbox_reg, cls, kpts).
    输出: DetectBox 列表, 坐标均在模型输入 (letterbox) 空间, keypoint 为 (17,3) (x,y,conf).
    """

    def __init__(self, max_detections: int = 100, score_threshold: float = 0.25,
                 nms_iou_thresh: float = 0.45, regression_length: int = 15,
                 strides: Optional[List[int]] = None):
        self.max_detections = max_detections
        self.score_threshold = score_threshold
        self.nms_iou_thresh = nms_iou_thresh
        self.regression_length = regression_length
        self.strides = strides or [8, 16, 32]
        self._reg_range = np.arange(self.regression_length + 1)
        self._center_cache = {}   # (stride, H, W) -> (center, grid_shape)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def _softmax(self, x):
        return np.exp(x) / np.expand_dims(np.sum(np.exp(x), axis=-1), axis=-1)

    def _nms(self, dets, thresh):
        x1, y1, x2, y2 = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
        scores = dets[:, 4]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        suppressed = np.zeros(dets.shape[0], dtype=int)
        for i in range(len(order)):
            idx_i = order[i]
            if suppressed[idx_i] == 1:
                continue
            for j in range(i + 1, len(order)):
                idx_j = order[j]
                if suppressed[idx_j] == 1:
                    continue
                xx1 = max(x1[idx_i], x1[idx_j])
                yy1 = max(y1[idx_i], y1[idx_j])
                xx2 = min(x2[idx_i], x2[idx_j])
                yy2 = min(y2[idx_i], y2[idx_j])
                w = max(0.0, xx2 - xx1 + 1)
                h = max(0.0, yy2 - yy1 + 1)
                inter = w * h
                ovr = inter / (areas[idx_i] + areas[idx_j] - inter)
                if ovr >= thresh:
                    suppressed[idx_j] = 1
        return np.where(suppressed == 0)[0]

    def _xywh2xyxy(self, x):
        y = np.copy(x)
        y[:, 0] = x[:, 0] - x[:, 2] / 2
        y[:, 1] = x[:, 1] - x[:, 3] / 2
        y[:, 2] = x[:, 0] + x[:, 2] / 2
        y[:, 3] = x[:, 1] + x[:, 3] / 2
        return y

    def _decoder(self, raw_boxes, raw_kpts, strides, image_dims, reg_max):
        boxes = None
        decoded_kpts = None
        reg_range = self._reg_range
        for box_distribute, kpts, stride in zip(raw_boxes, raw_kpts, strides):
            shape = [int(x / stride) for x in image_dims]
            key = (stride, shape[0], shape[1])
            cached = self._center_cache.get(key)
            if cached is None:
                grid_x = np.arange(shape[1]) + 0.5
                grid_y = np.arange(shape[0]) + 0.5
                grid_x, grid_y = np.meshgrid(grid_x, grid_y)
                ct_row = grid_y.flatten() * stride
                ct_col = grid_x.flatten() * stride
                center = np.stack((ct_col, ct_row, ct_col, ct_row), axis=1)
                self._center_cache[key] = center
            else:
                center = cached

            box_distribute = np.reshape(
                box_distribute,
                (-1, center.shape[0], 4, reg_max + 1)).astype(np.float32)
            # softmax over last axis (reg_max+1)
            m = box_distribute.max(axis=-1, keepdims=True)
            e = np.exp(box_distribute - m)
            box_distance = (e / e.sum(axis=-1, keepdims=True)) * reg_range
            box_distance = np.sum(box_distance, axis=-1) * stride
            box_distance[:, :, :2] *= -1
            decode_box = np.expand_dims(center, axis=0) + box_distance

            xmin, ymin, xmax, ymax = (decode_box[:, :, 0], decode_box[:, :, 1],
                                      decode_box[:, :, 2], decode_box[:, :, 3])
            xywh_box = np.transpose(
                [(xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin],
                [1, 2, 0])
            boxes = xywh_box if boxes is None else np.concatenate([boxes, xywh_box], axis=1)

            kpts = kpts.astype(np.float32)
            kpts[..., :2] *= 2
            kpts[..., :2] = stride * (kpts[..., :2] - 0.5) + np.expand_dims(center[..., :2], axis=1)
            decoded_kpts = kpts if decoded_kpts is None else np.concatenate([decoded_kpts, kpts], axis=1)
        return boxes, decoded_kpts

    def _nms_per_image(self, prediction, conf_thres, iou_thres, max_det, n_kpts=17):
        nc = prediction.shape[2] - n_kpts * 3 - 4
        xc = prediction[..., 4] > conf_thres
        ki = 4 + nc
        out = []
        for xi, x in enumerate(prediction):
            x = x[xc[xi]]
            if not x.shape[0]:
                out.append({'bboxes': np.zeros((0, 4)), 'keypoints': np.zeros((0, n_kpts, 3)),
                            'scores': np.zeros((0)), 'num_detections': 0})
                continue
            boxes = self._xywh2xyxy(x[:, :4])
            kpts = x[:, ki:]
            conf = np.expand_dims(x[:, 4:ki].max(1), 1)
            j = np.expand_dims(x[:, 4:ki].argmax(1), 1).astype(np.float32)
            keep = np.squeeze(conf, 1) > conf_thres
            x = np.concatenate((boxes, conf, j, kpts), 1)[keep]
            x = x[x[:, 4].argsort()[::-1][:max_det]]
            if not x.shape[0]:
                out.append({'bboxes': np.zeros((0, 4)), 'keypoints': np.zeros((0, n_kpts, 3)),
                            'scores': np.zeros((0)), 'num_detections': 0})
                continue
            boxes = x[:, :4]
            scores = x[:, 4]
            kpts = x[:, 6:].reshape(-1, n_kpts, 3)
            i = self._nms(np.concatenate((boxes, np.expand_dims(scores, 1)), axis=1), iou_thres)
            out.append({'bboxes': boxes[i], 'keypoints': kpts[i],
                        'scores': scores[i], 'num_detections': len(i)})
        return out

    def decode(self, raw_detections: dict, height: int, width: int,
               class_num: int = 1) -> List[DetectBox]:
        keys = list(raw_detections.keys())
        layer_from_shape = {raw_detections[k].shape: k for k in keys}
        det_ch = (self.regression_length + 1) * 4
        kpt_ch = 17 * 3
        shapes = [
            (1, 20, 20, det_ch), (1, 20, 20, class_num), (1, 20, 20, kpt_ch),
            (1, 40, 40, det_ch), (1, 40, 40, class_num), (1, 40, 40, kpt_ch),
            (1, 80, 80, det_ch), (1, 80, 80, class_num), (1, 80, 80, kpt_ch),
        ]
        try:
            endnodes = [raw_detections[layer_from_shape[s]] for s in shapes]
        except KeyError:
            raise RuntimeError(
                "HEF 输出层与 yolov8-pose 预期不符. 期望 3 尺度(20/40/80) × "
                f"(reg={det_ch}, cls={class_num}, kpt={kpt_ch}); 实际: "
                f"{[tuple(v.shape) for v in raw_detections.values()]}")

        # ---- 先按分数过滤 anchor, 只解码少量候选 (大幅加速) ----
        strides = self.strides[::-1]          # [32, 16, 8] 对应 20/40/80
        thresh = self.score_threshold
        all_box = []
        all_score = []
        all_kp = []

        for sc_i in range(3):
            reg = endnodes[sc_i * 3]           # (1,H,W,64)
            cls = endnodes[sc_i * 3 + 1]       # (1,H,W,class_num)
            kpt = endnodes[sc_i * 3 + 2]       # (1,H,W,51)
            reg = reg[0].reshape(-1, 64) if reg.ndim == 4 else reg.reshape(-1, 64)
            cls_f = (cls[0] if cls.ndim == 4 else cls).reshape(-1, class_num)
            kpt_f = (kpt[0] if kpt.ndim == 4 else kpt).reshape(-1, 51)

            score = cls_f.max(axis=1) if class_num > 1 else cls_f[:, 0]
            idx = np.nonzero(score >= thresh)[0]
            if idx.size == 0:
                continue

            stride = strides[sc_i]
            hw = reg.shape[0]
            # 缓存该尺度的中心点 (flat) 与形状
            center = self._flat_center(stride, height, width)
            if center.shape[0] != hw:
                # 形状不符 (image_dims 与模型不一致), 按实际形状重建
                side = int(round(hw ** 0.5))
                center = self._flat_center(stride, side * stride, side * stride)

            reg_s = reg[idx].astype(np.float32).reshape(-1, 4, self.regression_length + 1)
            m = reg_s.max(axis=-1, keepdims=True)
            e = np.exp(reg_s - m)
            box_dist = (e / e.sum(axis=-1, keepdims=True)) * self._reg_range
            box_dist = box_dist.sum(axis=-1) * stride            # (K,4)
            box_dist[:, :2] *= -1
            c_sel = center[idx]                                   # (K,2)
            center4 = np.concatenate([c_sel[:, 0:1], c_sel[:, 1:2],
                                      c_sel[:, 0:1], c_sel[:, 1:2]], axis=1)
            dec = center4 + box_dist                              # (K,4) x1y1x2y2

            kp_s = kpt_f[idx].astype(np.float32).reshape(-1, 17, 3)
            cx = c_sel[:, 0:1]                                    # (K,1)
            cy = c_sel[:, 1:2]
            kx = stride * (kp_s[:, :, 0] * 2 - 0.5) + cx
            ky = stride * (kp_s[:, :, 1] * 2 - 0.5) + cy
            kconf = self._sigmoid(kp_s[:, :, 2])

            all_box.append(dec)
            all_score.append(score[idx])
            all_kp.append(np.stack([kx, ky, kconf], axis=-1))    # (K,17,3)

        if not all_box:
            return []

        boxes_xyxy = np.concatenate(all_box, axis=0)
        scores = np.concatenate(all_score, axis=0)
        kpts = np.concatenate(all_kp, axis=0)

        # ---- NMS (候选已很少) ----
        keep = self._nms(np.concatenate([boxes_xyxy, scores[:, None]], axis=1),
                         self.nms_iou_thresh)
        keep = keep[scores[keep].argsort()[::-1][:self.max_detections]]

        out: List[DetectBox] = []
        for i in keep:
            xyxy = boxes_xyxy[i]
            out.append(DetectBox(
                0, float(scores[i]),
                float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]),
                kpts[i].astype(np.float32)))
        return out

    def _flat_center(self, stride: int, height: int, width: int) -> np.ndarray:
        key = (stride, height // stride, width // stride)
        c = self._center_cache.get(key)
        if c is None:
            gh, gw = key[1], key[2]
            gy, gx = np.meshgrid(np.arange(gh) + 0.5, np.arange(gw) + 0.5, indexing="ij")
            c = np.stack([gx.flatten() * stride, gy.flatten() * stride], axis=1).astype(np.float32)
            self._center_cache[key] = c
        return c


class HailoPoseModel:
    """Hailo-8 姿态推理 (同步逐帧). 接口对齐 RKNNLiteModel.run()."""

    def __init__(self, hef_path: str, score_threshold: float = 0.25,
                 nms_iou: float = 0.45, max_detections: int = 100):
        if not HAILO_AVAILABLE:
            raise ImportError(
                "hailo_platform 未安装. 需要 PyHailoRT 4.23 aarch64 wheel "
                "(pip install hailort-4.23.0-*-linux_aarch64.whl)")
        if not os.path.exists(hef_path):
            raise FileNotFoundError(f"HEF not found: {hef_path}")

        self.hef_path = hef_path
        params = VDevice.create_params()
        try:
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
            params.group_id = "SHARED"
        except Exception:
            pass
        self.device = VDevice(params)
        self.hef = HEF(hef_path)

        in_info = self.hef.get_input_vstream_infos()[0]
        self.in_h, self.in_w = in_info.shape[0], in_info.shape[1]
        self.in_name = in_info.name

        self.infer_model = self.device.create_infer_model(hef_path)
        self.infer_model.set_batch_size(1)
        # 统一输入 uint8 / 输出 float32
        try:
            self.infer_model.input().set_format_type(FormatType.UINT8)
        except Exception:
            pass
        self.out_names = []
        for o in self.hef.get_output_vstream_infos():
            self.out_names.append(o.name)
            try:
                self.infer_model.output(o.name).set_format_type(FormatType.FLOAT32)
            except Exception:
                pass

        self.post = PosePostProcess(max_detections=max_detections,
                                    score_threshold=score_threshold,
                                    nms_iou_thresh=nms_iou)
        self._cfg_ctx = self.infer_model.configure()
        self.configured_model = self._cfg_ctx.__enter__()

        # 预分配输入/输出缓冲并**复用同一个 binding** (每帧重建 binding 会慢 4x)
        in_shape = self.infer_model.input().shape
        self._in_buf = np.zeros(in_shape, dtype=np.uint8)
        self._out_bufs = {
            name: np.empty(self.infer_model.output(name).shape, dtype=np.float32)
            for name in self.out_names
        }
        self._binding = self.configured_model.create_bindings(
            input_buffers={self.infer_model.input().name: self._in_buf},
            output_buffers=self._out_bufs,
        )
        print(f"[HAILO] loaded {os.path.basename(hef_path)}  "
              f"in={self.in_h}x{self.in_w}  outs={len(self.out_names)}", flush=True)

    def run(self, inputs: np.ndarray) -> List[DetectBox]:
        """inputs: (1,640,640,3) uint8 RGB(letterbox) — 与 RKNN 路径同一缓冲."""
        arr = inputs
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        frame = arr[0] if arr.ndim == 4 else arr
        # 拷入复用的输入缓冲 (HailoRT 的绑定缓冲需保持不变)
        np.copyto(self._in_buf, frame, casting="unsafe")

        self.configured_model.run([self._binding], 10000)

        raw = {}
        for name in self.out_names:
            buf = self._out_bufs[name]
            raw[name] = np.expand_dims(buf, axis=0) if buf.ndim == 3 else buf
        return self.post.decode(raw, self.in_h, self.in_w, class_num=1)

    def release(self):
        try:
            if getattr(self, "_cfg_ctx", None) is not None:
                self._cfg_ctx.__exit__(None, None, None)
                self._cfg_ctx = None
        except Exception:
            pass
        try:
            if getattr(self, "device", None) is not None:
                self.device.release()
                self.device = None
        except Exception:
            pass
