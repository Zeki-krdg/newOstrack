import json
import math
import os
import struct
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np
# pyrefly: ignore[missing-import]
from ultralytics import YOLO

from motion_utils import (
    CameraMotionCompensator,
    MultiObjectAssoc,
    Track,
    clamp_xyxy,
    compute_iou,
    expand_xyxy,
    xyxy_to_cxcywh,
)
from ostrack_tracker import SOTResult, create_sot_tracker


@dataclass
class TrackerConfig:
    """Hibrit (YOLO + OSTrack + Kalman + CMC) takip sistemi ayarları."""

    # Dedektör (YOLO)
    imgsz: Optional[int] = None  # None -> modelden otomatik tespit (varsayılan 960)
    det_conf: float = 0.25  # Yüksek recall için düşük tespit eşiği
    max_det: int = 10
    yolo_interval: int = 3  # Takip sırasında kaç karede bir YOLO (ROI/tam) çalışsın
    global_yolo_interval: int = 12  # Yeni giren İHA'ları yakalamak için tam kare tarama aralığı
    use_roi_yolo: bool = True  # Takip anında tam çözünürlüklü ROI kırpmasında YOLO çalıştır
    roi_scale: float = 3.0  # ROI genişliği = max(diag * roi_scale, roi_min_px)
    roi_min_px: int = 320

    # Çoklu hedef eşleştirme (ByteTrack + BoT-SORT)
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.20
    new_track_thresh: float = 0.50
    match_thresh: float = 0.80
    track_buffer: int = 30  # Kayıp track belleği (kare)
    min_confirm_frames: int = 3  # Kilitlenebilir sayılmadan önce tutarlı tespit sayısı

    # Kamera hareketi telafisi (CMC)
    use_cmc: bool = True
    cmc_downscale: int = 2

    # Tek nesne takipçisi (OSTrack veya FB-OpticalFlow yedeği)
    ostrack_model_path: Optional[str] = None
    sot_ok_thresh: float = 0.45
    sot_lost_thresh: float = 0.25
    sot_lost_frames: int = 4
    sot_use_dynamic_template: bool = True
    sot_update_score_thresh: float = 0.65
    sot_update_iou_thresh: float = 0.60
    max_yolo_misses_neural: int = 5  # OSTrack aktifken ardışık YOLO kaçırma sınırı
    max_yolo_misses_flow: int = 2  # Optik akış yedeğinde ardışık YOLO kaçırma sınırı
    coast_max_sec: float = 0.50  # Kayıp durumunda Kalman ile azami sürüklenme süresi

    # TEKNOFEST 2026 kilitlenme kuralları (güvenlik paylı)
    min_size_ratio: float = 0.065  # Şartname %5, tavsiye >=%6
    ah_padding_ratio: float = 0.06  # %90 kapsamayı garantilemek için AH'yi her kenarda +%3 genişlet
    lock_duration: float = 4.3  # Şartname 4.0 sn; güvenlik paylı 4.3 sn
    lock_grace_sec: float = 0.15  # Şartname 200 ms (%5); kilit ortasında azami 150 ms tolerans
    lock_start_confirm_frames: int = 3  # Başta tolerans olmadığı için ardışık geçerli kare şartı
    lock_min_conf: float = 0.45  # Kilit başlatmak için ayrı, daha yüksek tespit güveni
    lock_hold_display_sec: float = 1.5  # Kilit tamamlandıktan sonra LOCKED durumunu tutma süresi


@dataclass
class FrameResult:
    state: str  # NO_TARGET | DETECTED | LOCKING | LOCKED | LOST
    locked_bbox: Optional[Tuple[int, int, int, int, int]]  # (x, y, w, h, track_id) -> AH
    all_bboxes: List[Dict]
    yellow_box: Tuple[int, int, int, int]
    elapsed: float
    sot_score: float = 0.0
    sot_raw_score: float = 0.0
    ran_yolo: bool = False
    yolo_mode: str = "none"  # none | roi | full
    roi_box: Optional[Tuple[int, int, int, int]] = None
    cmc_ok: bool = False
    lock_grace_active: bool = False
    lock_event: Optional[Dict] = None
    # Güdüm (PID / IBVS) entegrasyonu için hazır hedef hatası ve hız
    target_error_px: Optional[Tuple[float, float]] = None
    target_error_norm: Optional[Tuple[float, float]] = None
    target_velocity_px_s: Optional[Tuple[float, float]] = None
    timings_ms: Dict[str, float] = field(default_factory=dict)


def _xyxy_to_int_list(box) -> List[int]:
    return [int(round(float(box[0]))), int(round(float(box[1]))), int(round(float(box[2]))), int(round(float(box[3])))]


def _xyxy_to_locked_tuple(box, track_id: int) -> Tuple[int, int, int, int, int]:
    x1, y1, x2, y2 = _xyxy_to_int_list(box)
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1), int(track_id))


def _read_ultralytics_engine_meta(model_path: str) -> Dict:
    """Ultralytics .engine dosyasının başındaki JSON üst verisini deserialize etmeden okur."""
    try:
        with open(model_path, "rb") as f:
            header = f.read(4)
            if len(header) < 4:
                return {}
            meta_len = struct.unpack("<I", header)[0]
            if 2 <= meta_len <= 1_000_000:
                meta = json.loads(f.read(meta_len).decode("utf-8"))
                if isinstance(meta, dict):
                    return meta
    except Exception:
        pass
    return {}


def _detect_model_imgsz(model_path: str, yolo_model, default: int = 960) -> int:
    ext = os.path.splitext(model_path)[1].lower()
    if ext == ".pt":
        try:
            args = getattr(yolo_model, "overrides", {}) or {}
            if isinstance(args.get("imgsz"), int) and args["imgsz"] >= 64:
                return int(args["imgsz"])
            ckpt = getattr(yolo_model, "ckpt", None) or {}
            t_imgsz = (ckpt.get("train_args") or {}).get("imgsz")
            if isinstance(t_imgsz, int) and t_imgsz >= 64:
                return int(t_imgsz)
            if isinstance(t_imgsz, (list, tuple)) and t_imgsz and isinstance(t_imgsz[0], int):
                return int(t_imgsz[0])
        except Exception:
            pass
    elif ext == ".onnx":
        try:
            # pyrefly: ignore[missing-import]
            import onnxruntime as ort

            sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            shape = sess.get_inputs()[0].shape
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] >= 64:
                return int(shape[2])
        except Exception:
            pass
    elif ext == ".engine":
        meta = _read_ultralytics_engine_meta(model_path)
        m_imgsz = meta.get("imgsz")
        if isinstance(m_imgsz, int) and m_imgsz >= 64:
            return int(m_imgsz)
        if isinstance(m_imgsz, (list, tuple)) and m_imgsz and isinstance(m_imgsz[0], int):
            return int(m_imgsz[0])
    return int(default)


def _cuda_available() -> bool:
    try:
        # pyrefly: ignore[missing-import]
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class SihaTracker:
    """TEKNOFEST 2026 Savaşan İHA için hibrit tespit + takip + kilitlenme motoru.

    Mimari: ``YOLO (tam/ROI) + OSTrack (veya FB-OpticalFlow yedeği) + Kalman + CMC + ByteTrack/BoT-SORT``.
    """

    def __init__(self, model_path: str, use_onnx: bool = False, config: Optional[TrackerConfig] = None, **kwargs):
        self.cfg = config if config is not None else TrackerConfig()
        for k, v in kwargs.items():
            if hasattr(self.cfg, k) and v is not None:
                setattr(self.cfg, k, v)

        # Durum makinesi: NO_TARGET, DETECTED, LOCKING, LOCKED, LOST
        self.state = "NO_TARGET"
        self.locked_bbox: Optional[Tuple[int, int, int, int, int]] = None

        # Zamanlama (video/monotonic zaman damgası ile ölçülür; duvar saatinden bağımsız)
        self.lock_start_ts = 0.0
        self.lock_start_time = 0.0  # Geriye dönük uyumluluk
        self.lock_duration = self.cfg.lock_duration
        self.locking_target_id: Optional[int] = None
        self.last_locked_target_id: Optional[int] = None
        self.last_locked_appearance: Optional[np.ndarray] = None
        self.lock_invalid_since: Optional[float] = None
        self.lock_total_invalid_sec = 0.0
        self._lock_cand_id: Optional[int] = None
        self._lock_cand_streak = 0
        self._locked_until_ts = 0.0
        self._lost_since_ts: Optional[float] = None
        self.lock_count = 0

        self._last_ts: Optional[float] = None
        self._last_result: Optional[FrameResult] = None
        self.primary_target_id: Optional[int] = None
        self.frames_since_yolo = 999
        self.frames_since_global_yolo = 999
        self.sot_low_streak = 0
        self.sot_yolo_mismatch = 0

        # Alt modüller
        self.cmc = CameraMotionCompensator(downscale=self.cfg.cmc_downscale)
        self.mot = MultiObjectAssoc(
            track_high_thresh=self.cfg.track_high_thresh,
            track_low_thresh=self.cfg.track_low_thresh,
            new_track_thresh=self.cfg.new_track_thresh,
            match_thresh=self.cfg.match_thresh,
            track_buffer=self.cfg.track_buffer,
            min_hits=self.cfg.min_confirm_frames,
        )
        self.sot = create_sot_tracker(
            self.cfg.ostrack_model_path,
            use_dynamic_template=self.cfg.sot_use_dynamic_template,
            update_score_thresh=self.cfg.sot_update_score_thresh,
            update_iou_thresh=self.cfg.sot_update_iou_thresh,
        )

        # YOLO modelini yükle
        print(f"[BİLGİ] YOLO Modeli Yükleniyor: {model_path}")
        self.model_path = model_path
        self.yolo_model = YOLO(model_path, task="detect")
        self.has_cuda = _cuda_available()
        ext = os.path.splitext(model_path)[1].lower()
        self.use_onnx = bool(use_onnx or ext == ".onnx")
        # CPU üzerinde veya ONNX CPU sağlayıcısında half=True kullanma
        self.use_half = bool(self.has_cuda and ext in (".pt", ".engine"))
        self.imgsz = int(self.cfg.imgsz) if self.cfg.imgsz else _detect_model_imgsz(model_path, self.yolo_model, default=960)
        engine_meta = _read_ultralytics_engine_meta(model_path) if ext == ".engine" else {}
        self.is_end2end = bool(getattr(getattr(self.yolo_model, "model", None), "end2end", False) or engine_meta.get("end2end", False))
        print(
            f"[BİLGİ] YOLO hazır | imgsz={self.imgsz}, half={self.use_half}, "
            f"cuda={self.has_cuda}, end2end={self.is_end2end}, SOT={self.sot.backend_name}"
        )

    # ------------------------------------------------------------------
    # Şartname geometri kontrolleri (TEKNOFEST 2026 Bölüm 6.1.1)
    # ------------------------------------------------------------------
    def get_yellow_box(self, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        """Hedef Vuruş Alanı (AV): sağ-sol %25, alt-üst %10."""
        margin_x = int(frame_w * 0.25)
        margin_y = int(frame_h * 0.10)
        return (margin_x, margin_y, frame_w - margin_x, frame_h - margin_y)

    def is_center_inside(self, target_box, region_box) -> bool:
        """Kutunun merkezinin belirtilen bölge içinde olup olmadığını kontrol eder."""
        cx = 0.5 * (float(target_box[0]) + float(target_box[2]))
        cy = 0.5 * (float(target_box[1]) + float(target_box[3]))
        return (region_box[0] <= cx <= region_box[2]) and (region_box[1] <= cy <= region_box[3])

    def containment_ratio(self, container_box, target_box) -> float:
        """``container_box``'ın ``target_box`` alanının yüzde kaçını kapsadığını döndürür."""
        cx1 = max(float(container_box[0]), float(target_box[0]))
        cy1 = max(float(container_box[1]), float(target_box[1]))
        cx2 = min(float(container_box[2]), float(target_box[2]))
        cy2 = min(float(container_box[3]), float(target_box[3]))
        if cx2 <= cx1 or cy2 <= cy1:
            return 0.0
        inter = (cx2 - cx1) * (cy2 - cy1)
        target_area = max(0.0, float(target_box[2]) - float(target_box[0])) * max(0.0, float(target_box[3]) - float(target_box[1]))
        return float(inter / target_area) if target_area > 0.0 else 0.0

    def is_large_enough(self, target_box, frame_w: int, frame_h: int, min_ratio: Optional[float] = None) -> bool:
        """HH, ekranın (AK) yatay veya dikey eksenlerinden en az birinin ``min_ratio``'sunu kaplamalı."""
        ratio = self.cfg.min_size_ratio if min_ratio is None else float(min_ratio)
        bw = max(0.0, float(target_box[2]) - float(target_box[0]))
        bh = max(0.0, float(target_box[3]) - float(target_box[1]))
        return (bw / float(frame_w) >= ratio) or (bh / float(frame_h) >= ratio)

    def is_large_enough_in_av(self, target_box, av_box, min_ratio: Optional[float] = None) -> bool:
        """Geriye dönük uyumluluk için korunur (şartname AK eksen oranını esas alır)."""
        ratio = self.cfg.min_size_ratio if min_ratio is None else float(min_ratio)
        av_w = max(1.0, float(av_box[2]) - float(av_box[0]))
        av_h = max(1.0, float(av_box[3]) - float(av_box[1]))
        bw = max(0.0, float(target_box[2]) - float(target_box[0]))
        bh = max(0.0, float(target_box[3]) - float(target_box[1]))
        return (bw / av_w >= ratio) or (bh / av_h >= ratio)

    def is_center_distance_valid(self, ah_box, hh_box) -> bool:
        """AH ve HH merkezleri arası yatayda HH_w/2, dikeyde HH_h/2'den fazla olamaz."""
        ah_cx = 0.5 * (float(ah_box[0]) + float(ah_box[2]))
        ah_cy = 0.5 * (float(ah_box[1]) + float(ah_box[3]))
        hh_cx = 0.5 * (float(hh_box[0]) + float(hh_box[2]))
        hh_cy = 0.5 * (float(hh_box[1]) + float(hh_box[3]))
        hh_w = max(0.0, float(hh_box[2]) - float(hh_box[0]))
        hh_h = max(0.0, float(hh_box[3]) - float(hh_box[1]))
        return (abs(ah_cx - hh_cx) <= 0.5 * hh_w) and (abs(ah_cy - hh_cy) <= 0.5 * hh_h)

    def _check_lock_rules(self, ah_box, hh_box, yellow_box, frame_w: int, frame_h: int) -> bool:
        """AH (çizilen/gönderilen dörtgen) ve HH (gerçek hedef tahmini) üzerinde tüm 6.1.1 kuralları."""
        if not self.is_center_inside(hh_box, yellow_box):
            return False
        if not self.is_center_inside(ah_box, yellow_box):
            return False
        if not self.is_center_inside(hh_box, ah_box):
            return False
        if not self.is_large_enough(hh_box, frame_w, frame_h):
            return False
        if self.containment_ratio(ah_box, hh_box) < 0.90:
            return False
        if not self.is_center_distance_valid(ah_box, hh_box):
            return False
        return True

    # ------------------------------------------------------------------
    # YOLO çıkarımı (tam kare veya tam çözünürlüklü ROI)
    # ------------------------------------------------------------------
    def _compute_roi_box(self, box_xyxy, frame_w: int, frame_h: int) -> Optional[Tuple[int, int, int, int]]:
        cx, cy, bw, bh = xyxy_to_cxcywh(box_xyxy)
        diag = math.hypot(bw, bh)
        side = max(diag * self.cfg.roi_scale, float(self.cfg.roi_min_px))
        if self.sot_low_streak > 0:
            side *= 1.35
        if side >= 0.85 * frame_w and side >= 0.85 * frame_h:
            return None
        half = 0.5 * side
        x1 = int(max(0, math.floor(cx - half)))
        y1 = int(max(0, math.floor(cy - half)))
        x2 = int(min(frame_w, math.ceil(cx + half)))
        y2 = int(min(frame_h, math.ceil(cy + half)))
        if (x2 - x1) < 64 or (y2 - y1) < 64:
            return None
        return (x1, y1, x2, y2)

    def _run_yolo(self, frame: np.ndarray, roi_box: Optional[Tuple[int, int, int, int]] = None) -> List[Dict]:
        h_img, w_img = frame.shape[:2]
        if roi_box is not None:
            rx1, ry1, rx2, ry2 = roi_box
            inp = frame[ry1:ry2, rx1:rx2]
            ox, oy = rx1, ry1
        else:
            inp = frame
            ox, oy = 0, 0

        predict_kwargs = dict(
            conf=self.cfg.det_conf,
            imgsz=self.imgsz,
            verbose=False,
            half=self.use_half,
            max_det=self.cfg.max_det,
        )
        if not self.is_end2end:
            predict_kwargs["agnostic_nms"] = True

        results = self.yolo_model.predict(inp, **predict_kwargs)
        detections: List[Dict] = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes_np = result.boxes.xyxy.cpu().numpy()
            confs_np = result.boxes.conf.cpu().numpy()
            for i in range(len(boxes_np)):
                b = boxes_np[i]
                coords = clamp_xyxy([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy], w_img, h_img)
                detections.append({"coords": coords, "conf": float(confs_np[i])})
        return detections

    def _fuse_boxes(self, yolo_box: np.ndarray, sot_box: np.ndarray, w_pos_sot: float, w_size_sot: float, img_w: int, img_h: int) -> np.ndarray:
        ycx, ycy, yw, yh = xyxy_to_cxcywh(yolo_box)
        scx, scy, sw, sh = xyxy_to_cxcywh(sot_box)
        fcx = w_pos_sot * scx + (1.0 - w_pos_sot) * ycx
        fcy = w_pos_sot * scy + (1.0 - w_pos_sot) * ycy
        fw = w_size_sot * sw + (1.0 - w_size_sot) * yw
        fh = w_size_sot * sh + (1.0 - w_size_sot) * yh
        return clamp_xyxy([fcx - 0.5 * fw, fcy - 0.5 * fh, fcx + 0.5 * fw, fcy + 0.5 * fh], img_w, img_h)

    def _reset_lock_timer(self) -> None:
        self.lock_start_ts = 0.0
        self.lock_start_time = 0.0
        self.locking_target_id = None
        self.lock_invalid_since = None
        self.lock_total_invalid_sec = 0.0
        self._lock_cand_id = None
        self._lock_cand_streak = 0

    def _select_primary_target(self, yellow_box, frame_w: int, frame_h: int, allow_last_locked: bool = True) -> Optional[Track]:
        confirmed = [t for t in self.mot.tracks.values() if t.state == "confirmed"]
        if not confirmed:
            return None

        def _score(tr: Track) -> Tuple[int, int, int, float]:
            not_repeat = 1 if tr.track_id != self.last_locked_target_id else 0
            box = clamp_xyxy(tr.bbox_xyxy, frame_w, frame_h)
            in_av = 1 if self.is_center_inside(box, yellow_box) else 0
            big = 1 if self.is_large_enough(box, frame_w, frame_h) else 0
            return (not_repeat, in_av, big, float(tr.conf))

        pool = confirmed
        if not allow_last_locked:
            pool = [t for t in confirmed if t.track_id != self.last_locked_target_id]
            if not pool:
                return None
        return max(pool, key=_score)

    def _init_primary_sot(self, frame: np.ndarray, gray: np.ndarray, tr: Track, ts: float) -> None:
        self.primary_target_id = tr.track_id
        self.sot_low_streak = 0
        self.sot_yolo_mismatch = 0
        self._lost_since_ts = None
        self.sot.init(frame, tr.bbox_xyxy, ts=ts, gray_frame=gray)

    # ------------------------------------------------------------------
    # Ana kare işleme hattı
    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray, timestamp: Optional[float] = None) -> FrameResult:
        t_start = time.perf_counter()
        h, w = frame.shape[:2]
        ts = float(timestamp) if timestamp is not None else time.monotonic()
        if self._last_ts is None:
            dt = 1.0 / 30.0
        else:
            dt = float(np.clip(ts - self._last_ts, 1e-3, 0.5))
        self._last_ts = ts
        yellow_box = self.get_yellow_box(w, h)

        # 1. Gri dönüşüm ve Kamera Hareketi Telafisi (CMC)
        t_cmc0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        warp = None
        cmc_ok = False
        if self.cfg.use_cmc:
            exclude_boxes = [t.bbox_xyxy for t in self.mot.tracks.values() if t.state != "lost"]
            warp, cmc_ok = self.cmc.apply(gray, exclude_boxes=exclude_boxes)
        cmc_ms = (time.perf_counter() - t_cmc0) * 1000.0

        # 2. Tüm track'ler için Kalman tahmini + CMC
        self.mot.predict_all(dt, warp if cmc_ok else None, w, h)

        # 3. Aktif hedef için SOT (OSTrack veya FB-OpticalFlow)
        t_sot0 = time.perf_counter()
        primary = self.mot.get_track(self.primary_target_id)
        if primary is None and self.primary_target_id is not None:
            self.primary_target_id = None
            self.sot.reset()

        sot_res: Optional[SOTResult] = None
        if primary is not None and self.sot.active and primary.state != "lost":
            pred_box = clamp_xyxy(primary.bbox_xyxy, w, h)
            vx, vy = primary.kalman.velocity
            speed_px_frame = math.hypot(vx, vy) * dt
            sot_res = self.sot.track(
                frame,
                predicted_bbox_xyxy=pred_box,
                gray_frame=gray,
                low_score_streak=self.sot_low_streak,
                speed_px_frame=speed_px_frame,
            )
            if sot_res.valid and sot_res.raw_score >= self.cfg.sot_lost_thresh:
                self.sot_low_streak = 0
            else:
                self.sot_low_streak += 1
        sot_ms = (time.perf_counter() - t_sot0) * 1000.0

        # 4. YOLO çalışma kararı (none | roi | full)
        self.frames_since_yolo += 1
        self.frames_since_global_yolo += 1
        yolo_mode = "none"
        roi_box: Optional[Tuple[int, int, int, int]] = None

        need_full = (
            primary is None
            or self.state in ("NO_TARGET", "LOST")
            or primary.state == "lost"
            or not self.sot.active
            or (sot_res is not None and (not sot_res.valid or sot_res.raw_score < self.cfg.sot_lost_thresh))
            or self.frames_since_global_yolo >= self.cfg.global_yolo_interval
        )
        need_verify = (
            self.frames_since_yolo >= self.cfg.yolo_interval
            or (primary is not None and primary.yolo_misses >= 1)
            or (sot_res is not None and sot_res.raw_score < self.cfg.sot_ok_thresh)
        )

        if need_full:
            yolo_mode = "full"
        elif need_verify:
            if self.cfg.use_roi_yolo and primary is not None:
                roi_box = self._compute_roi_box(primary.bbox_xyxy, w, h)
                yolo_mode = "roi" if roi_box is not None else "full"
            else:
                yolo_mode = "full"

        # 5. YOLO tespiti ve MOT eşleştirme
        t_yolo0 = time.perf_counter()
        matched_info: Dict[int, Dict] = {}
        ran_yolo = yolo_mode != "none"
        if ran_yolo:
            detections = self._run_yolo(frame, roi_box=roi_box)
            self.frames_since_yolo = 0
            if yolo_mode == "full":
                self.frames_since_global_yolo = 0
            matched_info = self.mot.update_with_detections(
                detections,
                ts=ts,
                img_w=w,
                img_h=h,
                frame=frame,
                roi_box=roi_box,
                protected_track_id=self.primary_target_id if self.sot.active else None,
            )
        yolo_ms = (time.perf_counter() - t_yolo0) * 1000.0

        # 6. Aktif hedef için YOLO + SOT füzyonu ve sürüklenme (drift) kurtarma
        primary = self.mot.get_track(self.primary_target_id)
        max_misses = self.cfg.max_yolo_misses_neural if self.sot.is_neural else self.cfg.max_yolo_misses_flow
        if primary is not None:
            yolo_match = matched_info.get(primary.track_id)
            sot_ok = sot_res is not None and sot_res.valid and sot_res.raw_score >= self.cfg.sot_lost_thresh

            if yolo_match is not None and sot_res is not None and sot_res.valid:
                y_box = yolo_match["coords"]
                s_box = sot_res.bbox_xyxy
                iou_ys = compute_iou(y_box, s_box)
                self._lost_since_ts = None

                if iou_ys >= 0.40:
                    self.sot_yolo_mismatch = 0
                    if self.sot.is_neural and sot_res.raw_score >= self.cfg.sot_ok_thresh:
                        # Konumda OSTrack'e, ölçekte YOLO'ya daha fazla güven
                        fused = self._fuse_boxes(y_box, s_box, w_pos_sot=0.55, w_size_sot=0.25, img_w=w, img_h=h)
                    else:
                        fused = self._fuse_boxes(y_box, s_box, w_pos_sot=0.10, w_size_sot=0.10, img_w=w, img_h=h)
                    primary.kalman.update_weighted(fused, pos_scale=0.35, size_scale=0.35)
                    primary.kalman.clamp_to_frame(w, h)
                    primary.source = "fused"
                    primary.frames_since_update = 0
                    primary.last_update_ts = ts
                    self.sot.maybe_update_template(frame, y_box, sot_res.raw_score, iou_ys, ts)
                    self.sot.reset_box(frame, primary.bbox_xyxy, gray_frame=gray)
                else:
                    self.sot_yolo_mismatch += 1
                    primary.kalman.update_weighted(y_box, pos_scale=0.40, size_scale=0.35)
                    primary.kalman.clamp_to_frame(w, h)
                    primary.source = "yolo"
                    primary.frames_since_update = 0
                    primary.last_update_ts = ts
                    if self.sot_yolo_mismatch >= 2 or not self.sot.is_neural or sot_res.raw_score < self.cfg.sot_ok_thresh:
                        self.sot.init(frame, y_box, ts=ts, gray_frame=gray)
                        self.sot_yolo_mismatch = 0
                        self.sot_low_streak = 0
            elif yolo_match is not None:
                y_box = yolo_match["coords"]
                primary.kalman.update_weighted(y_box, pos_scale=0.40, size_scale=0.35)
                primary.kalman.clamp_to_frame(w, h)
                primary.source = "yolo"
                primary.frames_since_update = 0
                primary.last_update_ts = ts
                self._lost_since_ts = None
                self.sot.init(frame, y_box, ts=ts, gray_frame=gray)
                self.sot_low_streak = 0
                self.sot_yolo_mismatch = 0
            elif sot_ok and primary.yolo_misses < max_misses:
                if self.sot.is_neural:
                    pos_s = 0.70 if sot_res.raw_score >= self.cfg.sot_ok_thresh else 1.25
                    size_s = 1.15
                else:
                    pos_s = 0.90
                    size_s = 1.60
                primary.kalman.update_weighted(sot_res.bbox_xyxy, pos_scale=pos_s, size_scale=size_s)
                primary.kalman.clamp_to_frame(w, h)
                primary.source = "sot" if self.sot.is_neural else "flow"
                primary.frames_since_update = 0
                primary.last_update_ts = ts
                self._lost_since_ts = None
            else:
                primary.source = "kalman"
                if (
                    primary.yolo_misses >= max_misses
                    or self.sot_low_streak >= self.cfg.sot_lost_frames
                    or (not self.sot.is_neural and not sot_ok and primary.frames_since_update >= 2)
                ):
                    primary.state = "lost"
                    if self._lost_since_ts is None:
                        self._lost_since_ts = ts
                    if (ts - self._lost_since_ts) > self.cfg.coast_max_sec:
                        self.sot.reset()
                        self.primary_target_id = None
                        primary = None
                        self._lost_since_ts = None

        # 7. Aktif hedef seçimi / geçişi (kilitlenme ortasında hedef değiştirme)
        if self.state != "LOCKING":
            best_tr = self._select_primary_target(yellow_box, w, h, allow_last_locked=True)
            if primary is None and best_tr is not None:
                self._init_primary_sot(frame, gray, best_tr, ts)
                primary = best_tr
            elif primary is not None and best_tr is not None and best_tr.track_id != primary.track_id:
                p_box = clamp_xyxy(primary.bbox_xyxy, w, h)
                b_box = clamp_xyxy(best_tr.bbox_xyxy, w, h)
                p_eligible = (
                    primary.track_id != self.last_locked_target_id
                    and primary.state == "confirmed"
                    and self.is_center_inside(p_box, yellow_box)
                    and self.is_large_enough(p_box, w, h)
                )
                b_eligible = (
                    best_tr.track_id != self.last_locked_target_id
                    and self.is_center_inside(b_box, yellow_box)
                    and self.is_large_enough(b_box, w, h)
                )
                if b_eligible and not p_eligible:
                    self._init_primary_sot(frame, gray, best_tr, ts)
                    primary = best_tr

        # 8. Kilitlenme adaylarını gerçek (AH vs HH) kutularla değerlendir
        eligible: List[Tuple[Track, np.ndarray, np.ndarray]] = []
        per_track_boxes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for tr in self.mot.tracks.values():
            if tr.state != "confirmed":
                continue
            est_box = clamp_xyxy(tr.bbox_xyxy, w, h)
            if tr.track_id in matched_info:
                # YOLO'nun bu karedeki ham tespit kutusu -> gerçek HH doğrulaması;
                # hızlı manevrada Kalman gecikmesini önlemek için AH'yi YOLO + Kalman bileşimine hizala
                hh_box = matched_info[tr.track_id]["coords"]
                if compute_iou(est_box, hh_box) >= 0.50:
                    ah_base = self._fuse_boxes(hh_box, est_box, w_pos_sot=0.20, w_size_sot=0.20, img_w=w, img_h=h)
                else:
                    ah_base = est_box
            elif tr.track_id == self.primary_target_id and sot_res is not None and sot_res.valid:
                hh_box = sot_res.bbox_xyxy
                ah_base = est_box
            else:
                hh_box = est_box
                ah_base = est_box
            ah_box = expand_xyxy(ah_base, self.cfg.ah_padding_ratio, w, h)
            per_track_boxes[tr.track_id] = (ah_box, hh_box)

            if tr.track_id == self.last_locked_target_id:
                continue
            if tr.frames_since_update <= 1 and self._check_lock_rules(ah_box, hh_box, yellow_box, w, h):
                eligible.append((tr, ah_box, hh_box))

        # 9. Kilitlenme durum makinesi (video zaman damgası + <=150 ms grace period)
        lock_event: Optional[Dict] = None
        lock_grace_active = False

        if self.state == "LOCKING":
            ltr = self.mot.get_track(self.locking_target_id)
            cur_valid = False
            cur_ah = None
            if ltr is not None and ltr.state == "confirmed" and ltr.track_id in per_track_boxes:
                cur_ah, cur_hh = per_track_boxes[ltr.track_id]
                cur_valid = ltr.frames_since_update <= 1 and self._check_lock_rules(cur_ah, cur_hh, yellow_box, w, h)

            if cur_valid and ltr is not None and cur_ah is not None:
                self.lock_invalid_since = None
                self.locked_bbox = _xyxy_to_locked_tuple(cur_ah, ltr.track_id)
                elapsed = ts - self.lock_start_ts
                # Kilit bitişinde tolerans yok: yalnızca geçerli bir karede LOCKED'a geç
                if elapsed >= self.cfg.lock_duration:
                    self.state = "LOCKED"
                    self.last_locked_target_id = ltr.track_id
                    self.last_locked_appearance = ltr.appearance.copy() if ltr.appearance is not None else None
                    self._locked_until_ts = ts + self.cfg.lock_hold_display_sec
                    self.lock_count += 1
                    lock_event = {
                        "target_id": int(ltr.track_id),
                        "start_ts": float(self.lock_start_ts),
                        "end_ts": float(ts),
                        "duration": float(elapsed),
                        "ah_xywh": [int(v) for v in self.locked_bbox[:4]],
                        "ah_xyxy": _xyxy_to_int_list(cur_ah),
                    }
            else:
                if self.lock_invalid_since is None:
                    self.lock_invalid_since = ts
                self.lock_total_invalid_sec += dt
                gap = ts - self.lock_invalid_since
                can_grace = (
                    ltr is not None
                    and (ts - self.lock_start_ts) > 0.0
                    and gap <= self.cfg.lock_grace_sec
                    and self.lock_total_invalid_sec <= self.cfg.lock_grace_sec
                )
                if can_grace and ltr is not None:
                    lock_grace_active = True
                    coast_ah = expand_xyxy(clamp_xyxy(ltr.bbox_xyxy, w, h), self.cfg.ah_padding_ratio, w, h)
                    self.locked_bbox = _xyxy_to_locked_tuple(coast_ah, ltr.track_id)
                else:
                    self._reset_lock_timer()
                    self.locked_bbox = None
                    self.state = "DETECTED"

        elif self.state == "LOCKED":
            ltr = self.mot.get_track(self.last_locked_target_id)
            if ltr is not None and ltr.state == "confirmed":
                est_box = clamp_xyxy(ltr.bbox_xyxy, w, h)
                self.locked_bbox = _xyxy_to_locked_tuple(expand_xyxy(est_box, self.cfg.ah_padding_ratio, w, h), ltr.track_id)
            else:
                self.locked_bbox = None

            other_ready = any(t.track_id != self.last_locked_target_id for t, _, _ in eligible)
            if ts >= self._locked_until_ts or other_ready:
                self._reset_lock_timer()
                self.locked_bbox = None
                self.state = "DETECTED" if any(t.state == "confirmed" for t in self.mot.tracks.values()) else "NO_TARGET"

        if self.state not in ("LOCKING", "LOCKED"):
            start_cands = [c for c in eligible if c[0].last_det_conf >= self.cfg.lock_min_conf]
            if start_cands:
                best_tr, best_ah, _ = max(start_cands, key=lambda item: float(item[0].conf))
                if self._lock_cand_id == best_tr.track_id:
                    self._lock_cand_streak += 1
                else:
                    self._lock_cand_id = best_tr.track_id
                    self._lock_cand_streak = 1

                if self._lock_cand_streak >= self.cfg.lock_start_confirm_frames:
                    self.state = "LOCKING"
                    self.locking_target_id = best_tr.track_id
                    self.lock_start_ts = ts
                    self.lock_start_time = ts
                    self.lock_invalid_since = None
                    self.lock_total_invalid_sec = 0.0
                    self.locked_bbox = _xyxy_to_locked_tuple(best_ah, best_tr.track_id)
                    if self.primary_target_id != best_tr.track_id:
                        self._init_primary_sot(frame, gray, best_tr, ts)
                        primary = best_tr
                else:
                    self.state = "DETECTED"
                    self.locked_bbox = None
            else:
                self._lock_cand_id = None
                self._lock_cand_streak = 0
                self.locked_bbox = None
                if primary is not None and primary.state == "lost" and self._lost_since_ts is not None:
                    self.state = "LOST"
                elif any(t.state == "confirmed" for t in self.mot.tracks.values()):
                    self.state = "DETECTED"
                else:
                    self.state = "NO_TARGET"

        # 10. Çıktı listesi ve güdüm hatası
        all_bboxes: List[Dict] = []
        for tr in self.mot.tracks.values():
            if tr.state == "lost" and tr.track_id != self.primary_target_id:
                continue
            if tr.state == "tentative" and tr.track_id not in matched_info:
                continue
            coords = _xyxy_to_int_list(clamp_xyxy(tr.bbox_xyxy, w, h))
            all_bboxes.append(
                {
                    "coords": coords,
                    "id": int(tr.track_id),
                    "conf": float(tr.conf),
                    "source": tr.source,
                    "confirmed": tr.state == "confirmed",
                    "is_last_locked": tr.track_id == self.last_locked_target_id,
                    "lost": tr.state == "lost",
                }
            )

        elapsed = (ts - self.lock_start_ts) if self.state in ("LOCKING", "LOCKED") and self.lock_start_ts > 0.0 else 0.0
        self.lock_start_time = self.lock_start_ts

        err_px = err_norm = vel_px_s = None
        guide_tr = self.mot.get_track(self.locking_target_id) or self.mot.get_track(self.primary_target_id)
        if guide_tr is not None:
            gcx, gcy = guide_tr.kalman.center
            ex, ey = gcx - 0.5 * w, gcy - 0.5 * h
            err_px = (ex, ey)
            err_norm = (ex / (0.5 * w), ey / (0.5 * h))
            vel_px_s = guide_tr.kalman.velocity

        total_ms = (time.perf_counter() - t_start) * 1000.0
        res = FrameResult(
            state=self.state,
            locked_bbox=self.locked_bbox,
            all_bboxes=all_bboxes,
            yellow_box=yellow_box,
            elapsed=float(elapsed),
            sot_score=float(sot_res.score) if sot_res is not None else 0.0,
            sot_raw_score=float(sot_res.raw_score) if sot_res is not None else 0.0,
            ran_yolo=ran_yolo,
            yolo_mode=yolo_mode,
            roi_box=roi_box,
            cmc_ok=cmc_ok,
            lock_grace_active=lock_grace_active,
            lock_event=lock_event,
            target_error_px=err_px,
            target_error_norm=err_norm,
            target_velocity_px_s=vel_px_s,
            timings_ms={"cmc": cmc_ms, "sot": sot_ms, "yolo": yolo_ms, "total": total_ms},
        )
        self._last_result = res
        return res

    # ------------------------------------------------------------------
    # Geriye dönük uyumlu arayüzler
    # ------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None):
        """Geriye dönük uyumlu: ``(state, locked_bbox, all_bboxes, yellow_box, elapsed)``."""
        res = self.update(frame, timestamp=timestamp)
        return res.state, res.locked_bbox, res.all_bboxes, res.yellow_box, res.elapsed

    def update_with_flow(self, frame: np.ndarray, timestamp: Optional[float] = None) -> List[Dict]:
        """Geriye dönük uyumlu: hibrit takip adımını çalıştırır ve ``all_bboxes`` döndürür."""
        res = self.update(frame, timestamp=timestamp)
        return res.all_bboxes

    def verify_lock(self, frame: np.ndarray) -> bool:
        """Mevcut kilitli/kilitlenen alanı tam kare YOLO ile anlık doğrular."""
        if self.locked_bbox is None:
            return False
        bx, by, bw, bh, _lid = self.locked_bbox
        locked_xyxy = [bx, by, bx + bw, by + bh]
        dets = self._run_yolo(frame, roi_box=None)
        for d in dets:
            if compute_iou(d["coords"], locked_xyxy) >= 0.30:
                return True
        self._reset_lock_timer()
        self.locked_bbox = None
        self.state = "NO_TARGET"
        return False

    def _overlaps(self, box1, box2, threshold: float = 0.3) -> bool:
        return compute_iou(box1, box2) >= threshold
