import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np

from motion_utils import clamp_xyxy, compute_iou, xyxy_to_cxcywh

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass
class SOTResult:
    bbox_xyxy: np.ndarray
    raw_score: float
    score: float
    used_dynamic_template: bool = False
    search_factor: float = 4.0
    valid: bool = True


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _hann2d(h: int, w: int) -> np.ndarray:
    """Kenarlarda sıfırlanmayan simetrik 2B Hann penceresi."""
    hy = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(1, h + 1, dtype=np.float32) / (h + 1)))
    hx = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(1, w + 1, dtype=np.float32) / (w + 1)))
    win = np.outer(hy, hx)
    max_v = float(win.max())
    return win / max_v if max_v > 0 else win


def sample_target_patch(
    frame_bgr: np.ndarray,
    center_xy: Tuple[float, float],
    box_wh: Tuple[float, float],
    area_factor: float,
    output_sz: int,
) -> Tuple[np.ndarray, Tuple[float, float], float]:
    """Resmi OSTrack ``sample_target`` kırpma ve normalize adımı.

    Küçültmede aliasing'i önlemek için ``INTER_AREA``, büyütmede ``INTER_LINEAR`` kullanır.

    Returns:
        ``(tensor_nchw_fp32, (actual_crop_cx, actual_crop_cy), float(crop_sz))``
    """
    img_h, img_w = frame_bgr.shape[:2]
    cx, cy = float(center_xy[0]), float(center_xy[1])
    w = max(2.0, float(box_wh[0]))
    h = max(2.0, float(box_wh[1]))

    crop_sz = int(math.ceil(math.sqrt(w * h) * float(area_factor)))
    crop_sz = max(4, min(crop_sz, max(img_w, img_h) * 3))

    x1 = int(round(cx - 0.5 * crop_sz))
    y1 = int(round(cy - 0.5 * crop_sz))
    x2 = x1 + crop_sz
    y2 = y1 + crop_sz

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - img_w)
    pad_b = max(0, y2 - img_h)

    crop = frame_bgr[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
    if crop.size == 0:
        crop = np.full((output_sz, output_sz, 3), 114, dtype=np.uint8)
    elif pad_l or pad_t or pad_r or pad_b:
        mean_bgr = tuple(float(v) for v in cv2.mean(crop)[:3])
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=mean_bgr)

    interp = cv2.INTER_AREA if output_sz < crop.shape[0] else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (output_sz, output_sz), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    chw = np.transpose(rgb, (2, 0, 1))
    norm = (chw - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = np.ascontiguousarray(norm[None, ...], dtype=np.float32)

    actual_cx = x1 + 0.5 * crop_sz
    actual_cy = y1 + 0.5 * crop_sz
    return tensor, (actual_cx, actual_cy), float(crop_sz)


def _match_io_names(inputs_meta, outputs_meta):
    """ONNX/TRT giriş-çıkış tensörlerini isim veya şekle göre eşleştirir."""
    z_name = None
    x_name = None
    z_sz = None
    x_sz = None

    for name, shape in inputs_meta:
        lname = name.lower()
        spatial = None
        if shape and len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            spatial = int(shape[2])
        if z_name is None and (lname in ("z", "template", "tmpl", "z_img") or "template" in lname or "tmpl" in lname):
            z_name, z_sz = name, spatial
        elif x_name is None and (lname in ("x", "search", "x_img") or "search" in lname):
            x_name, x_sz = name, spatial

    if z_name is None or x_name is None:
        if len(inputs_meta) < 2:
            raise ValueError(f"OSTrack modeli en az 2 giriş (z, x) bekler; bulunan: {inputs_meta}")
        # İsimler standart değilse küçük olan şablon (z), büyük olan arama (x)
        ordered = list(inputs_meta[:2])
        s0 = ordered[0][1][2] if (len(ordered[0][1]) == 4 and isinstance(ordered[0][1][2], int)) else 128
        s1 = ordered[1][1][2] if (len(ordered[1][1]) == 4 and isinstance(ordered[1][1][2], int)) else 256
        if s0 <= s1:
            z_name, x_name = ordered[0][0], ordered[1][0]
            z_sz = int(s0) if s0 > 0 else None
            x_sz = int(s1) if s1 > 0 else None
        else:
            z_name, x_name = ordered[1][0], ordered[0][0]
            z_sz = int(s1) if s1 > 0 else None
            x_sz = int(s0) if s0 > 0 else None

    out_map: Dict[str, str] = {}
    for name, _shape in outputs_meta:
        lname = name.lower()
        if "score" not in out_map and ("score" in lname or "ctr" in lname or "cls" in lname or "conf" in lname or "logit" in lname):
            out_map["score"] = name
        elif "size" not in out_map and ("size" in lname or "wh" in lname):
            out_map["size"] = name
        elif "offset" not in out_map and ("offset" in lname or "reg" in lname):
            out_map["offset"] = name
        elif "boxes" not in out_map and "box" in lname:
            out_map["boxes"] = name

    out_names = [n for n, _ in outputs_meta]
    if "score" not in out_map and "size" not in out_map and "offset" not in out_map:
        if len(out_names) >= 3:
            out_map = {"score": out_names[0], "size": out_names[1], "offset": out_names[2]}
        elif len(out_names) == 2:
            out_map = {"boxes": out_names[0], "score": out_names[1]}
        else:
            raise ValueError(f"OSTrack çıkış şekli tanınamadı: {outputs_meta}")

    return z_name, x_name, z_sz, x_sz, out_map


class _OnnxOSTrackBackend:
    def __init__(self, model_path: str):
        # pyrefly: ignore[missing-import]
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not providers:
            providers = avail
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
        self.provider = self.session.get_providers()[0]

        in_meta = [(i.name, list(i.shape)) for i in self.session.get_inputs()]
        out_meta = [(o.name, list(o.shape)) for o in self.session.get_outputs()]
        in_types = {i.name: i.type for i in self.session.get_inputs()}
        self.z_name, self.x_name, self.z_sz, self.x_sz, self.out_map = _match_io_names(in_meta, out_meta)
        self.z_dtype = np.float16 if "float16" in in_types.get(self.z_name, "") else np.float32
        self.x_dtype = np.float16 if "float16" in in_types.get(self.x_name, "") else np.float32
        self.out_names = [o.name for o in self.session.get_outputs()]

        z_batch = in_meta[0][1][0] if in_meta and in_meta[0][1] else 1
        self.supports_batch = not (isinstance(z_batch, int) and z_batch == 1)

    def infer(self, z: np.ndarray, x: np.ndarray) -> Dict[str, np.ndarray]:
        feed = {
            self.z_name: z.astype(self.z_dtype, copy=False),
            self.x_name: x.astype(self.x_dtype, copy=False),
        }
        raw = self.session.run(self.out_names, feed)
        by_name = dict(zip(self.out_names, raw))
        return {k: np.asarray(by_name[v], dtype=np.float32) for k, v in self.out_map.items()}


class _TensorRTOSTrackBackend:
    """pycuda gerektirmeden PyTorch CUDA tensörleriyle TensorRT 8/10/11 çıkarımı."""

    def __init__(self, engine_path: str):
        # pyrefly: ignore[missing-import]
        import tensorrt as trt
        # pyrefly: ignore[missing-import]
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT motoru için CUDA GPU gerekli.")

        self._trt = trt
        self._torch = torch
        self.provider = "TensorRT"
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"TensorRT motoru yüklenemedi: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.use_v3 = hasattr(self.engine, "num_io_tensors") and hasattr(self.context, "execute_async_v3")
        self.supports_batch = False

        in_meta = []
        out_meta = []
        if self.use_v3:
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(name))
                mode = self.engine.get_tensor_mode(name)
                if mode == trt.TensorIOMode.INPUT:
                    in_meta.append((name, list(shape)))
                else:
                    out_meta.append((name, list(shape)))
        else:
            for i in range(self.engine.num_bindings):
                name = self.engine.get_binding_name(i)
                shape = tuple(self.engine.get_binding_shape(i))
                if self.engine.binding_is_input(i):
                    in_meta.append((name, list(shape)))
                else:
                    out_meta.append((name, list(shape)))

        self.z_name, self.x_name, self.z_sz, self.x_sz, self.out_map = _match_io_names(in_meta, out_meta)
        self.out_names = [n for n, _ in out_meta]

    def _trt_to_torch_dtype(self, trt_dtype):
        trt = self._trt
        torch = self._torch
        mapping = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
        }
        return mapping.get(trt_dtype, torch.float32)

    def infer(self, z: np.ndarray, x: np.ndarray) -> Dict[str, np.ndarray]:
        torch = self._torch
        stream = torch.cuda.current_stream()
        by_name: Dict[str, np.ndarray] = {}

        if self.use_v3:
            z_dt = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(self.z_name))
            x_dt = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(self.x_name))
            z_t = torch.from_numpy(z).to(device="cuda", dtype=z_dt).contiguous()
            x_t = torch.from_numpy(x).to(device="cuda", dtype=x_dt).contiguous()

            self.context.set_input_shape(self.z_name, tuple(z_t.shape))
            self.context.set_input_shape(self.x_name, tuple(x_t.shape))
            self.context.set_tensor_address(self.z_name, int(z_t.data_ptr()))
            self.context.set_tensor_address(self.x_name, int(x_t.data_ptr()))

            out_tensors = {}
            for name in self.out_names:
                oshape = tuple(self.context.get_tensor_shape(name))
                odt = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
                t = torch.empty(oshape, dtype=odt, device="cuda")
                out_tensors[name] = t
                self.context.set_tensor_address(name, int(t.data_ptr()))

            ok = self.context.execute_async_v3(stream_handle=int(stream.cuda_stream))
            stream.synchronize()
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 başarısız oldu.")
            for name, t in out_tensors.items():
                by_name[name] = t.float().cpu().numpy()
        else:
            bindings = [0] * self.engine.num_bindings
            z_idx = self.engine.get_binding_index(self.z_name)
            x_idx = self.engine.get_binding_index(self.x_name)
            z_t = torch.from_numpy(z).to(device="cuda", dtype=self._trt_to_torch_dtype(self.engine.get_binding_dtype(z_idx))).contiguous()
            x_t = torch.from_numpy(x).to(device="cuda", dtype=self._trt_to_torch_dtype(self.engine.get_binding_dtype(x_idx))).contiguous()
            self.context.set_binding_shape(z_idx, tuple(z_t.shape))
            self.context.set_binding_shape(x_idx, tuple(x_t.shape))
            bindings[z_idx] = int(z_t.data_ptr())
            bindings[x_idx] = int(x_t.data_ptr())

            out_tensors = {}
            for name in self.out_names:
                idx = self.engine.get_binding_index(name)
                oshape = tuple(self.context.get_binding_shape(idx))
                odt = self._trt_to_torch_dtype(self.engine.get_binding_dtype(idx))
                t = torch.empty(oshape, dtype=odt, device="cuda")
                out_tensors[name] = t
                bindings[idx] = int(t.data_ptr())

            ok = self.context.execute_v2(bindings)
            if not ok:
                raise RuntimeError("TensorRT execute_v2 başarısız oldu.")
            for name, t in out_tensors.items():
                by_name[name] = t.float().cpu().numpy()

        return {k: np.asarray(by_name[v], dtype=np.float32) for k, v in self.out_map.items()}


class _TorchScriptOSTrackBackend:
    def __init__(self, model_path: str, use_fp16: bool = True):
        # pyrefly: ignore[missing-import]
        import torch

        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.provider = f"TorchScript-{self.device.type.upper()}"
        self.z_sz = None
        self.x_sz = None
        self.supports_batch = True
        try:
            self.model = torch.jit.load(model_path, map_location=self.device)
            self.model.eval()
        except Exception as exc:
            raise ValueError(
                f"'{model_path}' TorchScript olarak yüklenemedi ({exc}). "
                "Resmi botaoye/OSTrack .pth.tar ağırlıklarını önce ONNX'e aktarın "
                "(girişler: z[1,3,128,128], x[1,3,256,256]; çıkışlar: score_map, size_map, offset_map)."
            ) from exc

    def infer(self, z: np.ndarray, x: np.ndarray) -> Dict[str, np.ndarray]:
        torch = self._torch
        z_t = torch.from_numpy(z).to(self.device)
        x_t = torch.from_numpy(x).to(self.device)
        with torch.no_grad():
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.model(z_t, x_t)
            else:
                out = self.model(z_t, x_t)

        if isinstance(out, dict):
            res = {}
            for k, v in out.items():
                lk = k.lower()
                if "score" in lk:
                    res["score"] = v.float().cpu().numpy()
                elif "size" in lk:
                    res["size"] = v.float().cpu().numpy()
                elif "offset" in lk:
                    res["offset"] = v.float().cpu().numpy()
                elif "box" in lk:
                    res["boxes"] = v.float().cpu().numpy()
            return res
        if isinstance(out, (tuple, list)) and len(out) >= 3:
            return {
                "score": out[0].float().cpu().numpy(),
                "size": out[1].float().cpu().numpy(),
                "offset": out[2].float().cpu().numpy(),
            }
        raise ValueError("TorchScript OSTrack çıktısı (score_map, size_map, offset_map) bekleniyordu.")


class OSTrackTracker:
    """Geliştirilmiş tek nesne takipçisi (OSTrack + rapor iyileştirmeleri).

    Desteklenen arka uçlar: ``.onnx``, ``.engine``/``.trt`` (TensorRT), ``.ts``/``.pt`` (TorchScript).
    Ayrıca aynı ``(z, x) -> (score_map, size_map, offset_map)`` sözleşmesine sahip
    LiteTrack / HiT / MixFormerV2 / AVTrack ONNX/TRT dışa aktarımlarıyla da çalışır.

    İyileştirmeler:
    - Kalman + CMC tahmini merkezli ``sample_target`` kırpma
    - Düşük skor ve yüksek hızda adaptif ``search_factor`` genişletme (4.0 -> 6.0)
    - Hann penceresi öncesi ham güven skoru (kayıp tespiti için)
    - SAMURAI esinli hibrit skor (görünüm yanıtı + Kalman hareket uyumu)
    - STARK esinli çift şablon (donmuş statik şablon + yüksek güvende/YOLO doğrulamalı dinamik şablon)
    """

    is_neural = True

    def __init__(
        self,
        model_path: str,
        template_size: int = 128,
        search_size: int = 256,
        template_factor: float = 2.0,
        search_factor: float = 4.0,
        hann_weight: float = 0.85,
        alpha_kf: float = 0.25,
        use_dynamic_template: bool = True,
        update_score_thresh: float = 0.65,
        update_iou_thresh: float = 0.60,
        update_interval_sec: float = 0.5,
    ):
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"OSTrack model dosyası bulunamadı: {model_path}")

        ext = os.path.splitext(model_path)[1].lower()
        if ext == ".onnx":
            self.backend = _OnnxOSTrackBackend(model_path)
        elif ext in (".engine", ".trt"):
            self.backend = _TensorRTOSTrackBackend(model_path)
        elif ext in (".ts", ".pt"):
            self.backend = _TorchScriptOSTrackBackend(model_path)
        else:
            raise ValueError(
                f"Desteklenmeyen OSTrack uzantısı '{ext}'. "
                "Desteklenenler: .onnx, .engine, .trt, .ts, .pt (TorchScript)."
            )

        self.model_path = model_path
        self.backend_name = f"OSTrack({self.backend.provider})"
        self.template_size = int(self.backend.z_sz or template_size)
        self.search_size = int(self.backend.x_sz or search_size)
        self.template_factor = float(template_factor)
        self.base_search_factor = float(search_factor)
        self.hann_weight = float(np.clip(hann_weight, 0.0, 1.0))
        self.alpha_kf = float(np.clip(alpha_kf, 0.0, 0.8))

        self.use_dynamic_template = bool(use_dynamic_template)
        self.update_score_thresh = float(update_score_thresh)
        self.update_iou_thresh = float(update_iou_thresh)
        self.update_interval_sec = float(update_interval_sec)

        self.static_template: Optional[np.ndarray] = None
        self.dynamic_template: Optional[np.ndarray] = None
        self.last_box_xyxy: Optional[np.ndarray] = None
        self._last_update_ts = -1e9
        self._hann_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.active = False

        print(
            f"[BİLGİ] {self.backend_name} hazır | "
            f"template={self.template_size}x{self.template_size}, "
            f"search={self.search_size}x{self.search_size}"
        )

    def reset(self) -> None:
        self.static_template = None
        self.dynamic_template = None
        self.last_box_xyxy = None
        self._last_update_ts = -1e9
        self.active = False

    def init(self, frame_bgr: np.ndarray, bbox_xyxy, ts: float = 0.0, gray_frame: Optional[np.ndarray] = None) -> bool:
        h_img, w_img = frame_bgr.shape[:2]
        box = clamp_xyxy(bbox_xyxy, w_img, h_img)
        cx, cy, w, h = xyxy_to_cxcywh(box)
        if w < 2.0 or h < 2.0:
            return False
        tmpl, _, _ = sample_target_patch(frame_bgr, (cx, cy), (w, h), self.template_factor, self.template_size)
        self.static_template = tmpl
        self.dynamic_template = None
        self.last_box_xyxy = box.copy()
        self._last_update_ts = float(ts)
        self.active = True
        return True

    def reset_box(self, frame_bgr: np.ndarray, bbox_xyxy, gray_frame: Optional[np.ndarray] = None) -> None:
        h_img, w_img = frame_bgr.shape[:2]
        self.last_box_xyxy = clamp_xyxy(bbox_xyxy, w_img, h_img)

    def maybe_update_template(
        self,
        frame_bgr: np.ndarray,
        verified_bbox_xyxy,
        raw_score: float,
        yolo_iou: float,
        ts: float,
    ) -> bool:
        """STARK esinli kapılı dinamik şablon güncellemesi (statik şablon korunur)."""
        if not (self.active and self.use_dynamic_template):
            return False
        if raw_score < self.update_score_thresh or yolo_iou < self.update_iou_thresh:
            return False
        if (ts - self._last_update_ts) < self.update_interval_sec:
            return False

        h_img, w_img = frame_bgr.shape[:2]
        box = clamp_xyxy(verified_bbox_xyxy, w_img, h_img)
        cx, cy, w, h = xyxy_to_cxcywh(box)
        if min(w, h) < 10.0:
            return False

        tmpl, _, _ = sample_target_patch(frame_bgr, (cx, cy), (w, h), self.template_factor, self.template_size)
        self.dynamic_template = tmpl
        self._last_update_ts = float(ts)
        return True

    def _compute_search_factor(self, w: float, h: float, low_score_streak: int, speed_px_frame: float) -> float:
        sf = self.base_search_factor
        if low_score_streak > 0:
            sf += 0.65 * min(low_score_streak, 3)
        diag = math.hypot(w, h)
        if speed_px_frame > 0.35 * max(diag, 10.0):
            sf += min(1.5, speed_px_frame / max(diag, 10.0) * 1.2)
        if min(w, h) < 16.0 and low_score_streak == 0:
            # Çok küçük hedeflerin 256x256 kırpma içinde kaybolmasını önle
            sf = min(sf, 4.5)
        return float(np.clip(sf, 3.5, 6.0))

    def _decode_single(
        self,
        outputs: Dict[str, np.ndarray],
        batch_idx: int,
        crop_cx: float,
        crop_cy: float,
        crop_sz: float,
        pred_bbox_xyxy: Optional[np.ndarray],
        img_w: int,
        img_h: int,
    ) -> Tuple[np.ndarray, float, float]:
        if "size" not in outputs or "offset" not in outputs:
            # 2-çıkışlı (pred_boxes, score) sözleşmesi
            boxes = outputs["boxes"][batch_idx].reshape(-1, 4)
            scores = outputs["score"][batch_idx].reshape(-1)
            if scores.size > 0 and (scores.min() < -1e-3 or scores.max() > 1.001):
                scores = _sigmoid_np(scores)
            best_i = int(np.argmax(scores)) if scores.size > 0 else 0
            raw_s = float(scores[best_i]) if scores.size > 0 else 0.0
            bx, by, bw, bh = [float(v) for v in boxes[best_i]]
            bcx = crop_cx + (bx - 0.5) * crop_sz
            bcy = crop_cy + (by - 0.5) * crop_sz
            box = clamp_xyxy([bcx - 0.5 * bw * crop_sz, bcy - 0.5 * bh * crop_sz, bcx + 0.5 * bw * crop_sz, bcy + 0.5 * bh * crop_sz], img_w, img_h)
            return box, raw_s, raw_s

        s_map = outputs["score"][batch_idx]
        if s_map.ndim == 3:
            s_map = s_map[0]
        sz_map = outputs["size"][batch_idx]
        off_map = outputs["offset"][batch_idx]

        if s_map.min() < -1e-3 or s_map.max() > 1.001:
            s_map = _sigmoid_np(s_map)
        if sz_map.min() < -1e-3 or sz_map.max() > 1.001:
            sz_map = _sigmoid_np(sz_map)

        gh, gw = s_map.shape
        hann = self._hann_cache.get((gh, gw))
        if hann is None:
            hann = _hann2d(gh, gw)
            self._hann_cache[(gh, gw)] = hann

        penalty = (1.0 - self.hann_weight) + self.hann_weight * hann
        response = s_map * penalty

        flat = response.reshape(-1)
        top_k = min(5, flat.size)
        if top_k < flat.size:
            cand_indices = np.argpartition(flat, -top_k)[-top_k:]
        else:
            cand_indices = np.arange(flat.size)

        pred_cx = pred_cy = pred_diag = 0.0
        if pred_bbox_xyxy is not None:
            pred_cx, pred_cy, pw, ph = xyxy_to_cxcywh(pred_bbox_xyxy)
            pred_diag = math.hypot(pw, ph)

        best_box = None
        best_hybrid = -1.0
        best_raw = 0.0

        for idx in cand_indices.tolist():
            py, px = divmod(idx, gw)
            ox = float(np.clip(off_map[0, py, px], -0.5, 1.5))
            oy = float(np.clip(off_map[1, py, px], -0.5, 1.5))
            sw = float(np.clip(sz_map[0, py, px], 1e-3, 1.5))
            sh = float(np.clip(sz_map[1, py, px], 1e-3, 1.5))

            bcx = crop_cx + ((px + ox) / float(gw) - 0.5) * crop_sz
            bcy = crop_cy + ((py + oy) / float(gh) - 0.5) * crop_sz
            bw = max(2.0, sw * crop_sz)
            bh = max(2.0, sh * crop_sz)
            cand_box = clamp_xyxy([bcx - 0.5 * bw, bcy - 0.5 * bh, bcx + 0.5 * bw, bcy + 0.5 * bh], img_w, img_h)

            resp_v = float(response[py, px])
            raw_v = float(s_map[py, px])
            if pred_bbox_xyxy is not None and self.alpha_kf > 0.0:
                kf_iou = compute_iou(cand_box, pred_bbox_xyxy)
                dist = math.hypot(bcx - pred_cx, bcy - pred_cy)
                sigma = max(pred_diag * 1.5, 30.0)
                prox = 0.5 * math.exp(-0.5 * (dist / sigma) ** 2)
                motion_s = max(kf_iou, prox)
                hybrid = self.alpha_kf * motion_s + (1.0 - self.alpha_kf) * resp_v
            else:
                hybrid = resp_v

            if hybrid > best_hybrid:
                best_hybrid = hybrid
                best_raw = raw_v
                best_box = cand_box

        return best_box, best_raw, float(np.clip(best_hybrid, 0.0, 1.0))

    def track(
        self,
        frame_bgr: np.ndarray,
        predicted_bbox_xyxy: Optional[np.ndarray] = None,
        gray_frame: Optional[np.ndarray] = None,
        low_score_streak: int = 0,
        speed_px_frame: float = 0.0,
    ) -> SOTResult:
        h_img, w_img = frame_bgr.shape[:2]
        if not self.active or self.static_template is None:
            fallback = clamp_xyxy(predicted_bbox_xyxy if predicted_bbox_xyxy is not None else [0, 0, 2, 2], w_img, h_img)
            return SOTResult(fallback, 0.0, 0.0, valid=False)

        ref_box = predicted_bbox_xyxy if predicted_bbox_xyxy is not None else self.last_box_xyxy
        rcx, rcy, rw, rh = xyxy_to_cxcywh(ref_box)
        sf = self._compute_search_factor(rw, rh, low_score_streak, speed_px_frame)

        search_patch, (crop_cx, crop_cy), crop_sz = sample_target_patch(
            frame_bgr, (rcx, rcy), (rw, rh), sf, self.search_size
        )

        use_dyn = self.use_dynamic_template and (self.dynamic_template is not None)
        if use_dyn and self.backend.supports_batch:
            z_batch = np.concatenate([self.static_template, self.dynamic_template], axis=0)
            x_batch = np.concatenate([search_patch, search_patch], axis=0)
            outs = self.backend.infer(z_batch, x_batch)
            b_st, r_st, h_st = self._decode_single(outs, 0, crop_cx, crop_cy, crop_sz, predicted_bbox_xyxy, w_img, h_img)
            b_dy, r_dy, h_dy = self._decode_single(outs, 1, crop_cx, crop_cy, crop_sz, predicted_bbox_xyxy, w_img, h_img)
            if h_dy > h_st + 0.03:
                best_box, best_raw, best_score, picked_dyn = b_dy, r_dy, h_dy, True
            else:
                best_box, best_raw, best_score, picked_dyn = b_st, r_st, h_st, False
        else:
            outs_st = self.backend.infer(self.static_template, search_patch)
            best_box, best_raw, best_score = self._decode_single(
                outs_st, 0, crop_cx, crop_cy, crop_sz, predicted_bbox_xyxy, w_img, h_img
            )
            picked_dyn = False
            if use_dyn:
                outs_dy = self.backend.infer(self.dynamic_template, search_patch)
                b_dy, r_dy, h_dy = self._decode_single(
                    outs_dy, 0, crop_cx, crop_cy, crop_sz, predicted_bbox_xyxy, w_img, h_img
                )
                if h_dy > best_score + 0.03:
                    best_box, best_raw, best_score, picked_dyn = b_dy, r_dy, h_dy, True

        self.last_box_xyxy = best_box.copy()
        return SOTResult(
            bbox_xyxy=best_box,
            raw_score=best_raw,
            score=best_score,
            used_dynamic_template=picked_dyn,
            search_factor=sf,
            valid=True,
        )


class FallbackFlowTracker:
    """OSTrack ağırlığı verilmediğinde kullanılan güçlendirilmiş LK optik akış takipçisi.

    Önceki koda göre iyileştirmeler:
    - Düşük ``qualityLevel=0.05`` (küçük İHA'larda köşe bulabilir) + ızgara yedeği
    - İç %80 ROI örneklemesi (arka plan köşelerine yapışmayı azaltır)
    - İleri-geri (forward-backward) tutarlılık kontrolü (``<= 1.5 px``)
    - Nokta çifti mesafe oranlarıyla gürbüz ölçek (``w, h``) güncellemesi
    """

    is_neural = False

    def __init__(self, fb_err_thresh: float = 2.5):
        self.backend_name = "FB-OpticalFlow (yedek)"
        self.fb_err_thresh = float(fb_err_thresh)
        self._prev_gray: Optional[np.ndarray] = None
        self._pts: Optional[np.ndarray] = None
        self._box_xyxy: Optional[np.ndarray] = None
        self.active = False
        self._lk_params = dict(
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
        )

    def reset(self) -> None:
        self._prev_gray = None
        self._pts = None
        self._box_xyxy = None
        self.active = False

    def _seed_points(self, gray: np.ndarray, box_xyxy: np.ndarray) -> Optional[np.ndarray]:
        h_img, w_img = gray.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in clamp_xyxy(box_xyxy, w_img, h_img)]
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 4:
            return None

        # Arka plan sızmasını azaltmak için iç %80'den örnekle
        mx = int(bw * 0.10)
        my = int(bh * 0.10)
        ix1, iy1, ix2, iy2 = x1 + mx, y1 + my, max(x1 + mx + 2, x2 - mx), max(y1 + my + 2, y2 - my)
        roi = gray[iy1:iy2, ix1:ix2]
        if roi.size == 0:
            return None

        pts = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=30,
            qualityLevel=0.02,
            minDistance=max(2, min(bw, bh) // 7),
            blockSize=5,
        )
        if pts is not None and len(pts) >= 4:
            pts[:, 0, 0] += ix1
            pts[:, 0, 1] += iy1
            return pts.astype(np.float32)

        # Küçük/düz dokulu İHA'larda 4x4 düzenli ızgara yedeği
        gx = np.linspace(ix1 + 1, ix2 - 1, num=min(4, max(2, ix2 - ix1)), dtype=np.float32)
        gy = np.linspace(iy1 + 1, iy2 - 1, num=min(4, max(2, iy2 - iy1)), dtype=np.float32)
        xv, yv = np.meshgrid(gx, gy)
        return np.stack([xv.ravel(), yv.ravel()], axis=1).reshape(-1, 1, 2)

    def init(self, frame_bgr: np.ndarray, bbox_xyxy, ts: float = 0.0, gray_frame: Optional[np.ndarray] = None) -> bool:
        gray = gray_frame if gray_frame is not None else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]
        box = clamp_xyxy(bbox_xyxy, w_img, h_img)
        self._box_xyxy = box
        self._prev_gray = gray
        self._pts = self._seed_points(gray, box)
        self.active = True
        return True

    def reset_box(self, frame_bgr: np.ndarray, bbox_xyxy, gray_frame: Optional[np.ndarray] = None) -> None:
        gray = gray_frame if gray_frame is not None else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]
        self._box_xyxy = clamp_xyxy(bbox_xyxy, w_img, h_img)
        self._prev_gray = gray
        self._pts = self._seed_points(gray, self._box_xyxy)

    def maybe_update_template(self, *args, **kwargs) -> bool:
        return False

    def track(
        self,
        frame_bgr: np.ndarray,
        predicted_bbox_xyxy: Optional[np.ndarray] = None,
        gray_frame: Optional[np.ndarray] = None,
        low_score_streak: int = 0,
        speed_px_frame: float = 0.0,
    ) -> SOTResult:
        gray = gray_frame if gray_frame is not None else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]
        fallback_box = clamp_xyxy(
            predicted_bbox_xyxy if predicted_bbox_xyxy is not None else (self._box_xyxy if self._box_xyxy is not None else [0, 0, 2, 2]),
            w_img,
            h_img,
        )

        if not self.active or self._prev_gray is None or self._box_xyxy is None or self._pts is None or len(self._pts) < 3:
            self._prev_gray = gray
            self._box_xyxy = fallback_box
            self._pts = self._seed_points(gray, fallback_box)
            return SOTResult(fallback_box, 0.0, 0.0, valid=False)

        pts0 = self._pts
        n_total = len(pts0)
        init_pts = None
        lk_flags = 0
        if predicted_bbox_xyxy is not None:
            ocx, ocy, _, _ = xyxy_to_cxcywh(self._box_xyxy)
            pcx, pcy, _, _ = xyxy_to_cxcywh(predicted_bbox_xyxy)
            sx, sy = pcx - ocx, pcy - ocy
            if math.hypot(sx, sy) > 12.0:
                init_pts = pts0.copy()
                init_pts[:, 0, 0] += sx
                init_pts[:, 0, 1] += sy
                lk_flags = cv2.OPTFLOW_USE_INITIAL_FLOW
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts0, init_pts, flags=lk_flags, **self._lk_params)
        if pts1 is None or st1 is None:
            self._prev_gray = gray
            self._pts = self._seed_points(gray, fallback_box)
            return SOTResult(fallback_box, 0.0, 0.0, valid=False)

        # İleri-geri (FB) tutarlılık kontrolü
        pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, pts1, None, **self._lk_params)
        if pts0_back is None or st2 is None:
            self._prev_gray = gray
            self._pts = self._seed_points(gray, fallback_box)
            return SOTResult(fallback_box, 0.0, 0.0, valid=False)

        fb_err = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err <= self.fb_err_thresh)
        p0 = pts0[good].reshape(-1, 2)
        p1 = pts1[good].reshape(-1, 2)

        if len(p1) < 3:
            self._prev_gray = gray
            self._pts = self._seed_points(gray, fallback_box)
            return SOTResult(fallback_box, 0.1, 0.1, valid=False)

        dx = float(np.median(p1[:, 0] - p0[:, 0]))
        dy = float(np.median(p1[:, 1] - p0[:, 1]))

        # Nokta çiftleri arasındaki medyan mesafe oranıyla gürbüz ölçek kestirimi
        scale = 1.0
        if len(p1) >= 4:
            d0 = np.linalg.norm(p0[:, None, :] - p0[None, :, :], axis=2)
            d1 = np.linalg.norm(p1[:, None, :] - p1[None, :, :], axis=2)
            iu = np.triu_indices(len(p1), k=1)
            v0 = d0[iu]
            v1 = d1[iu]
            mask = v0 > 2.5
            if np.any(mask):
                med_scale = float(np.median(v1[mask] / v0[mask]))
                if math.isfinite(med_scale):
                    scale = float(np.clip(med_scale, 0.92, 1.08))

        cx, cy, bw, bh = xyxy_to_cxcywh(self._box_xyxy)
        ncx, ncy = cx + dx, cy + dy
        nbw, nbh = max(4.0, bw * scale), max(4.0, bh * scale)
        new_box = clamp_xyxy([ncx - 0.5 * nbw, ncy - 0.5 * nbh, ncx + 0.5 * nbw, ncy + 0.5 * nbh], w_img, h_img)

        inlier_ratio = len(p1) / float(max(1, n_total))
        score = float(np.clip(0.25 + 0.60 * inlier_ratio, 0.0, 0.85))
        if len(p1) < 5:
            score *= 0.85

        self._prev_gray = gray
        self._box_xyxy = new_box
        self._pts = p1.reshape(-1, 1, 2).astype(np.float32) if len(p1) >= 6 else self._seed_points(gray, new_box)
        return SOTResult(new_box, score, score, valid=True)


def create_sot_tracker(model_path: Optional[str] = None, **kwargs):
    """Model yolu verilmişse ``OSTrackTracker``, verilmemişse ``FallbackFlowTracker`` döndürür."""
    if model_path:
        return OSTrackTracker(model_path, **kwargs)
    print("[BİLGİ] OSTrack model yolu verilmedi; güçlendirilmiş FB-OpticalFlow + Kalman + CMC kullanılacak.")
    return FallbackFlowTracker()
