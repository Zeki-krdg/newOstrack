import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np

try:
    # pyrefly: ignore[missing-import]
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


def xyxy_to_cxcywh(box) -> np.ndarray:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state) -> np.ndarray:
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def clamp_xyxy(box, img_w: int, img_h: int, min_size: float = 2.0) -> np.ndarray:
    x1 = float(np.clip(box[0], 0.0, max(0.0, img_w - min_size)))
    y1 = float(np.clip(box[1], 0.0, max(0.0, img_h - min_size)))
    x2 = float(np.clip(box[2], x1 + min_size, float(img_w)))
    y2 = float(np.clip(box[3], y1 + min_size, float(img_h)))
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def expand_xyxy(box, pad_ratio: float, img_w: int, img_h: int) -> np.ndarray:
    """Kutuyu merkezini bozmadan toplamda ``pad_ratio`` oranında genişletir."""
    if pad_ratio <= 0.0:
        return clamp_xyxy(box, img_w, img_h)
    cx, cy, w, h = xyxy_to_cxcywh(box)
    nw = w * (1.0 + pad_ratio)
    nh = h * (1.0 + pad_ratio)
    return clamp_xyxy([cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh], img_w, img_h)


def compute_iou(box1, box2) -> float:
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1 = boxes_a[:, 0:1]
    ay1 = boxes_a[:, 1:2]
    ax2 = boxes_a[:, 2:3]
    ay2 = boxes_a[:, 3:4]
    bx1 = boxes_b[:, 0:1].T
    by1 = boxes_b[:, 1:2].T
    bx2 = boxes_b[:, 2:3].T
    by2 = boxes_b[:, 3:4].T

    iw = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    ih = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def linear_assignment(cost_matrix: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Hungarian (scipy) tabanlı eşleştirme; scipy yoksa açgözlü (greedy) yedeğe düşer."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    matches: List[Tuple[int, int]] = []
    matched_rows = set()
    matched_cols = set()

    if linear_sum_assignment is not None:
        safe_cost = np.where(np.isfinite(cost_matrix), cost_matrix, 1e6)
        row_ind, col_ind = linear_sum_assignment(safe_cost)
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if cost_matrix[r, c] <= thresh:
                matches.append((r, c))
                matched_rows.add(r)
                matched_cols.add(c)
    else:
        flat_order = np.argsort(cost_matrix, axis=None)
        for idx in flat_order.tolist():
            r, c = divmod(idx, n_cols)
            if cost_matrix[r, c] > thresh:
                break
            if r not in matched_rows and c not in matched_cols:
                matches.append((r, c))
                matched_rows.add(r)
                matched_cols.add(c)

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


def compute_appearance_feature(frame: np.ndarray, box_xyxy, min_dim: int = 12) -> Optional[np.ndarray]:
    """Hafif görünüm özniteliği (HSV renk + normalize gri yama) hesaplar."""
    if frame is None:
        return None
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in clamp_xyxy(box_xyxy, w_img, h_img)]
    if (x2 - x1) < min_dim or (y2 - y1) < min_dim:
        return None
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    # İç %80'lik bölgeyi alarak arka plan (gökyüzü/zemin) etkisini azalt
    rh, rw = roi.shape[:2]
    mx, my = max(0, int(rw * 0.1)), max(0, int(rh * 0.1))
    inner = roi[my : rh - my, mx : rw - mx] if (rw - 2 * mx >= 4 and rh - 2 * my >= 4) else roi

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    gray_small = cv2.resize(cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY), (8, 8), interpolation=cv2.INTER_AREA).flatten()
    gray_small = gray_small.astype(np.float32)
    gray_small = (gray_small - gray_small.mean()) / (gray_small.std() + 1e-4)

    def _norm(v):
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else v

    feat = np.concatenate([_norm(hist_h) * 0.5, _norm(hist_s) * 0.3, _norm(hist_v) * 0.4, _norm(gray_small) * 1.0])
    return _norm(feat).astype(np.float32)


def cosine_distance(feat_a: Optional[np.ndarray], feat_b: Optional[np.ndarray]) -> float:
    if feat_a is None or feat_b is None:
        return 0.5
    sim = float(np.clip(np.dot(feat_a, feat_b), -1.0, 1.0))
    return 0.5 * (1.0 - sim)


class KalmanBoxTracker:
    """BoT-SORT tarzı 8 durumlu Kalman filtresi: ``[cx, cy, w, h, vx, vy, vw, vh]``.

    - Hızlar piksel/saniye cinsindendir; değişken FPS ve kare atlama ``dt`` ile yönetilir.
    - ``apply_cmc`` ile küresel kamera hareketi (2x3 affine) durum ve kovaryansa uygulanır.
    - ``update_weighted`` ile konum ve ölçek gürültüsü ayrı ayrı ağırlıklandırılabilir.
    """

    _H = np.eye(4, 8, dtype=np.float64)
    _I8 = np.eye(8, dtype=np.float64)
    _REF_FPS = 30.0

    def __init__(self, bbox_xyxy, min_size: float = 4.0):
        self.min_size = float(min_size)
        z = xyxy_to_cxcywh(bbox_xyxy)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = z

        w, h = max(z[2], self.min_size), max(z[3], self.min_size)
        std_init = np.array(
            [
                2.0 * 0.05 * w,
                2.0 * 0.05 * h,
                2.0 * 0.05 * w,
                2.0 * 0.05 * h,
                0.25 * w * self._REF_FPS,
                0.25 * h * self._REF_FPS,
                0.08 * w * self._REF_FPS,
                0.08 * h * self._REF_FPS,
            ],
            dtype=np.float64,
        )
        std_init = np.maximum(std_init, [2.0, 2.0, 2.0, 2.0, 30.0, 30.0, 10.0, 10.0])
        self.P = np.diag(np.square(std_init))

        self.std_weight_pos = 0.05
        self.std_weight_size = 0.025
        self.std_weight_vel_pos = 0.025
        self.std_weight_vel_size = 0.006

    def predict(self, dt: float, coasting: bool = False) -> np.ndarray:
        dt = float(np.clip(dt, 1e-3, 0.5))
        step = dt * self._REF_FPS
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt

        # Kayıp/coast anında hızın ve özellikle ölçeğin kontrolden çıkmasını engelle
        vel_damp = (0.88 if coasting else 0.96) ** step
        size_damp = (0.70 if coasting else 0.85) ** step
        F[4, 4] = vel_damp
        F[5, 5] = vel_damp
        F[6, 6] = size_damp
        F[7, 7] = size_damp

        w = max(self.x[2], self.min_size)
        h = max(self.x[3], self.min_size)
        sqrt_step = math.sqrt(max(0.25, step))
        std_q = np.array(
            [
                max(1.0, self.std_weight_pos * w) * sqrt_step,
                max(1.0, self.std_weight_pos * h) * sqrt_step,
                max(1.0, self.std_weight_size * w) * sqrt_step,
                max(1.0, self.std_weight_size * h) * sqrt_step,
                max(0.5, self.std_weight_vel_pos * w) * self._REF_FPS * sqrt_step,
                max(0.5, self.std_weight_vel_pos * h) * self._REF_FPS * sqrt_step,
                max(0.2, self.std_weight_vel_size * w) * self._REF_FPS * sqrt_step,
                max(0.2, self.std_weight_vel_size * h) * self._REF_FPS * sqrt_step,
            ],
            dtype=np.float64,
        )
        Q = np.diag(np.square(std_q))

        self.x = F @ self.x
        self.x[2] = max(self.min_size, self.x[2])
        self.x[3] = max(self.min_size, self.x[3])
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return self.bbox_xyxy

    def apply_cmc(self, warp_matrix: Optional[np.ndarray]) -> None:
        """2x3 benzerlik/affine kamera hareketi matrisini durum ve kovaryansa uygular."""
        if warp_matrix is None:
            return
        R = warp_matrix[:, :2].astype(np.float64)
        t = warp_matrix[:, 2].astype(np.float64)
        det = float(np.linalg.det(R))
        scale = math.sqrt(max(0.5, min(2.0, abs(det))))

        self.x[0:2] = R @ self.x[0:2] + t
        self.x[2:4] = np.maximum(self.min_size, self.x[2:4] * scale)
        self.x[4:6] = R @ self.x[4:6]
        self.x[6:8] = self.x[6:8] * scale

        M = np.eye(8, dtype=np.float64)
        M[0:2, 0:2] = R
        M[4:6, 4:6] = R
        M[2, 2] = scale
        M[3, 3] = scale
        M[6, 6] = scale
        M[7, 7] = scale
        self.P = M @ self.P @ M.T
        self.P = 0.5 * (self.P + self.P.T)

    def update_weighted(self, bbox_xyxy, pos_scale: float = 1.0, size_scale: float = 1.0) -> np.ndarray:
        """Ölçümü Joseph formuyla günceller. Küçük ``*_scale`` daha yüksek güven demektir."""
        z = xyxy_to_cxcywh(bbox_xyxy)
        w = max(self.x[2], z[2], self.min_size)
        h = max(self.x[3], z[3], self.min_size)
        std_r = np.array(
            [
                max(1.5, 0.05 * w) * max(0.1, float(pos_scale)),
                max(1.5, 0.05 * h) * max(0.1, float(pos_scale)),
                max(1.5, 0.06 * w) * max(0.1, float(size_scale)),
                max(1.5, 0.06 * h) * max(0.1, float(size_scale)),
            ],
            dtype=np.float64,
        )
        R = np.diag(np.square(std_r))

        H = self._H
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        self.x[2] = max(self.min_size, self.x[2])
        self.x[3] = max(self.min_size, self.x[3])

        IKH = self._I8 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return self.bbox_xyxy

    def update(self, bbox_xyxy, noise_scale: float = 1.0) -> np.ndarray:
        return self.update_weighted(bbox_xyxy, pos_scale=noise_scale, size_scale=noise_scale)

    def reset_box(self, bbox_xyxy, keep_velocity: bool = True) -> None:
        z = xyxy_to_cxcywh(bbox_xyxy)
        self.x[:4] = z
        if not keep_velocity:
            self.x[4:] = 0.0

    def clamp_to_frame(self, img_w: int, img_h: int) -> None:
        self.x[2] = float(np.clip(self.x[2], self.min_size, float(img_w)))
        self.x[3] = float(np.clip(self.x[3], self.min_size, float(img_h)))
        self.x[0] = float(np.clip(self.x[0], 0.0, float(img_w)))
        self.x[1] = float(np.clip(self.x[1], 0.0, float(img_h)))

    @property
    def bbox_xyxy(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.x[:4])

    @property
    def center(self) -> Tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> Tuple[float, float]:
        return float(self.x[4]), float(self.x[5])


class CameraMotionCompensator:
    """BoT-SORT tarzı seyrek optik akış tabanlı Kamera Hareketi Telafisi (CMC).

    Hedef İHA kutuları maskelenerek yalnızca arka plan noktalarından RANSAC ile
    2x3 kısmi affine dönüşüm (öteleme + dönme + eşölçek) kestirilir.
    Dokusuz gökyüzü gibi yetersiz nokta durumlarında birim matrise güvenli dönüş yapar.
    """

    def __init__(self, downscale: int = 2, max_corners: int = 150, min_inliers: int = 12):
        self.downscale = max(1, int(downscale))
        self.max_corners = int(max_corners)
        self.min_inliers = int(min_inliers)
        self._prev_small: Optional[np.ndarray] = None
        self._prev_mask: Optional[np.ndarray] = None
        self._lk_params = dict(
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
        )

    def reset(self) -> None:
        self._prev_small = None
        self._prev_mask = None

    def _build_mask(self, h: int, w: int, scale: float, exclude_boxes) -> np.ndarray:
        mask = np.full((h, w), 255, dtype=np.uint8)
        if not exclude_boxes:
            return mask
        margin = max(6, int(round(14 * scale)))
        for box in exclude_boxes:
            x1 = max(0, int(math.floor(float(box[0]) * scale)) - margin)
            y1 = max(0, int(math.floor(float(box[1]) * scale)) - margin)
            x2 = min(w, int(math.ceil(float(box[2]) * scale)) + margin)
            y2 = min(h, int(math.ceil(float(box[3]) * scale)) + margin)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
        return mask

    def apply(self, gray_frame: np.ndarray, exclude_boxes=None) -> Tuple[np.ndarray, bool]:
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        h_orig, w_orig = gray_frame.shape[:2]
        ds = self.downscale if min(h_orig, w_orig) >= 300 else 1
        if ds > 1:
            curr_small = cv2.resize(gray_frame, (w_orig // ds, h_orig // ds), interpolation=cv2.INTER_AREA)
        else:
            curr_small = gray_frame

        hs, ws = curr_small.shape[:2]
        scale = ws / float(w_orig)
        curr_mask = self._build_mask(hs, ws, scale, exclude_boxes)

        if self._prev_small is None or self._prev_small.shape != curr_small.shape:
            self._prev_small = curr_small
            self._prev_mask = curr_mask
            return identity, False

        prev_pts = cv2.goodFeaturesToTrack(
            self._prev_small,
            maxCorners=self.max_corners,
            qualityLevel=0.02,
            minDistance=12,
            blockSize=5,
            mask=self._prev_mask,
        )

        warp = identity
        ok = False
        if prev_pts is not None and len(prev_pts) >= self.min_inliers:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_small, curr_small, prev_pts, None, **self._lk_params
            )
            if curr_pts is not None and status is not None:
                valid = status.ravel() == 1
                p0 = prev_pts[valid].reshape(-1, 2)
                p1 = curr_pts[valid].reshape(-1, 2)

                if len(p1) >= self.min_inliers:
                    # Yeni karede de hedef kutusunun içine düşen noktaları ele
                    ix = np.clip(np.round(p1[:, 0]).astype(int), 0, ws - 1)
                    iy = np.clip(np.round(p1[:, 1]).astype(int), 0, hs - 1)
                    bg_keep = curr_mask[iy, ix] > 0
                    p0 = p0[bg_keep]
                    p1 = p1[bg_keep]

                if len(p1) >= self.min_inliers:
                    M, inliers = cv2.estimateAffinePartial2D(
                        p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=1000, confidence=0.99
                    )
                    if M is not None and inliers is not None:
                        n_inliers = int(inliers.sum())
                        inlier_ratio = n_inliers / float(len(p1))
                        est_scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
                        est_angle = abs(math.atan2(float(M[1, 0]), float(M[0, 0])))
                        tx_full = float(M[0, 2]) / scale
                        ty_full = float(M[1, 2]) / (hs / float(h_orig))
                        max_shift = 0.25 * max(w_orig, h_orig)

                        if (
                            n_inliers >= self.min_inliers
                            and inlier_ratio >= 0.35
                            and 0.88 <= est_scale <= 1.12
                            and est_angle <= 0.26
                            and math.hypot(tx_full, ty_full) <= max_shift
                        ):
                            warp = np.array(
                                [
                                    [float(M[0, 0]), float(M[0, 1]), tx_full],
                                    [float(M[1, 0]), float(M[1, 1]), ty_full],
                                ],
                                dtype=np.float64,
                            )
                            ok = True

        self._prev_small = curr_small
        self._prev_mask = curr_mask
        return warp, ok


@dataclass
class Track:
    track_id: int
    kalman: KalmanBoxTracker
    conf: float
    last_update_ts: float
    last_det_box: np.ndarray
    last_det_conf: float
    last_det_ts: float
    state: str = "tentative"  # tentative | confirmed | lost
    hits: int = 1
    consecutive_hits: int = 1
    age: int = 1
    frames_since_update: int = 0
    yolo_misses: int = 0
    source: str = "yolo"
    appearance: Optional[np.ndarray] = None
    extra: Dict = field(default_factory=dict)

    @property
    def bbox_xyxy(self) -> np.ndarray:
        return self.kalman.bbox_xyxy

    @property
    def is_confirmed(self) -> bool:
        return self.state == "confirmed"

    def update_appearance(self, feat: Optional[np.ndarray], alpha: float = 0.15) -> None:
        if feat is None:
            return
        if self.appearance is None:
            self.appearance = feat.copy()
        else:
            blended = (1.0 - alpha) * self.appearance + alpha * feat
            norm = float(np.linalg.norm(blended))
            self.appearance = blended / norm if norm > 1e-6 else self.appearance


class MultiObjectAssoc:
    """ByteTrack + BoT-SORT tarzı çoklu hedef eşleştirici.

    - Yüksek güvenli tespitlerle 1. aşama, düşük güvenli tespitlerle 2. aşama (ByteTrack).
    - Kayıp (``lost``) track'ler ``track_buffer`` kare boyunca bellekte tutulur;
      tek karelik tespit kaybında ID sıfırlanmaz.
    - Yeni track'ler ``min_hits`` kez doğrulanmadan kilitlenebilir sayılmaz.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.20,
        new_track_thresh: float = 0.50,
        match_thresh: float = 0.80,
        match_thresh_low: float = 0.72,
        match_thresh_lost: float = 0.85,
        track_buffer: int = 30,
        min_hits: int = 3,
        max_tentative_miss: int = 2,
        appearance_weight: float = 0.15,
    ):
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.match_thresh_low = float(match_thresh_low)
        self.match_thresh_lost = float(match_thresh_lost)
        self.track_buffer = int(track_buffer)
        self.min_hits = max(1, int(min_hits))
        self.max_tentative_miss = max(1, int(max_tentative_miss))
        self.appearance_weight = float(appearance_weight)

        self.tracks: Dict[int, Track] = {}
        self.next_id = 1
        self.id_switches = 0

    def predict_all(self, dt: float, warp_matrix: Optional[np.ndarray], img_w: int, img_h: int) -> None:
        for tr in self.tracks.values():
            tr.age += 1
            tr.frames_since_update += 1
            coasting = tr.state == "lost" or tr.frames_since_update > 1
            tr.kalman.predict(dt, coasting=coasting)
            if warp_matrix is not None:
                tr.kalman.apply_cmc(warp_matrix)
            tr.kalman.clamp_to_frame(img_w, img_h)

    def _cost_matrix(
        self,
        track_list: List[Track],
        det_boxes: np.ndarray,
        det_feats: Optional[List[Optional[np.ndarray]]],
        img_w: int,
        img_h: int,
        dist_mult: float = 2.5,
        min_gate_px: float = 60.0,
    ) -> np.ndarray:
        if not track_list or len(det_boxes) == 0:
            return np.zeros((len(track_list), len(det_boxes)), dtype=np.float64)

        tr_boxes = np.array([clamp_xyxy(t.bbox_xyxy, img_w, img_h) for t in track_list], dtype=np.float64)
        ious = compute_iou_matrix(tr_boxes, det_boxes)
        cost = np.ones_like(ious)

        for i, tr in enumerate(track_list):
            tb = tr_boxes[i]
            tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
            diag = math.hypot(tb[2] - tb[0], tb[3] - tb[1])
            gate = max(diag * dist_mult, min_gate_px)
            # Uzun süre kayıp kalan track'lerde belirsizlik kapısını hafifçe genişlet
            if tr.state == "lost":
                gate *= min(2.0, 1.0 + 0.04 * tr.yolo_misses)

            for j in range(len(det_boxes)):
                db = det_boxes[j]
                dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                dist = math.hypot(dcx - tcx, dcy - tcy)
                dist_cost = min(1.0, dist / gate)
                iou_cost = 1.0 - float(ious[i, j])
                geo_cost = min(iou_cost, 0.55 + 0.45 * dist_cost)

                if det_feats is not None and tr.appearance is not None and det_feats[j] is not None and self.appearance_weight > 0:
                    app_cost = cosine_distance(tr.appearance, det_feats[j])
                    c_val = (1.0 - self.appearance_weight) * geo_cost + self.appearance_weight * app_cost
                else:
                    c_val = geo_cost
                cost[i, j] = c_val
        return cost

    def _is_inside_roi(self, box_xyxy, roi_box) -> bool:
        if roi_box is None:
            return True
        cx = 0.5 * (float(box_xyxy[0]) + float(box_xyxy[2]))
        cy = 0.5 * (float(box_xyxy[1]) + float(box_xyxy[3]))
        return roi_box[0] <= cx <= roi_box[2] and roi_box[1] <= cy <= roi_box[3]

    def update_with_detections(
        self,
        detections: List[Dict],
        ts: float,
        img_w: int,
        img_h: int,
        frame: Optional[np.ndarray] = None,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
        protected_track_id: Optional[int] = None,
    ) -> Dict[int, Dict]:
        """YOLO tespitleriyle track'leri eşleştirir ve günceller.

        Args:
            roi_box: Yalnızca ROI içinde YOLO çalıştırıldıysa, ROI dışındaki
                track'ler kayıp sayılmaz.
            protected_track_id: Aktif SOT tarafından takip edilen hedef ID'si;
                bu track'in Kalman güncellemesi füzyon için ``SihaTracker``'a bırakılır
                ve burada yalnızca eşleşen tespit döndürülür.

        Returns:
            dict: ``{track_id: {"coords": np.ndarray, "conf": float, "feature": Optional[np.ndarray]}}``
        """
        high_dets = [d for d in detections if d["conf"] >= self.track_high_thresh]
        low_dets = [d for d in detections if self.track_low_thresh <= d["conf"] < self.track_high_thresh]

        high_boxes = np.array([d["coords"] for d in high_dets], dtype=np.float64) if high_dets else np.empty((0, 4))
        low_boxes = np.array([d["coords"] for d in low_dets], dtype=np.float64) if low_dets else np.empty((0, 4))
        high_feats = [compute_appearance_feature(frame, d["coords"]) for d in high_dets] if (frame is not None and high_dets) else None

        confirmed = [t for t in self.tracks.values() if t.state == "confirmed" and self._is_inside_roi(t.bbox_xyxy, roi_box)]
        lost = [t for t in self.tracks.values() if t.state == "lost" and self._is_inside_roi(t.bbox_xyxy, roi_box)]
        tentative = [t for t in self.tracks.values() if t.state == "tentative" and self._is_inside_roi(t.bbox_xyxy, roi_box)]

        matched_info: Dict[int, Dict] = {}
        matched_ids = set()

        def _apply_match(tr: Track, det: Dict, feat: Optional[np.ndarray]):
            coords = clamp_xyxy(det["coords"], img_w, img_h)
            conf = float(det["conf"])
            matched_ids.add(tr.track_id)
            matched_info[tr.track_id] = {"coords": coords, "conf": conf, "feature": feat}

            was_lost = tr.state == "lost"
            tr.hits += 1
            tr.consecutive_hits += 1
            tr.frames_since_update = 0
            tr.yolo_misses = 0
            tr.conf = conf
            tr.last_update_ts = ts
            tr.last_det_box = coords.copy()
            tr.last_det_conf = conf
            tr.last_det_ts = ts
            if feat is not None and conf >= self.track_high_thresh:
                tr.update_appearance(feat)

            if tr.state == "tentative" and tr.hits >= self.min_hits:
                tr.state = "confirmed"
            elif was_lost:
                tr.state = "confirmed"

            if tr.track_id != protected_track_id:
                tr.kalman.update_weighted(coords, pos_scale=1.0, size_scale=0.8)
                tr.kalman.clamp_to_frame(img_w, img_h)
                tr.source = "yolo"

        # 1. Aşama: Onaylı track'ler <-> Yüksek güvenli tespitler
        cost1 = self._cost_matrix(confirmed, high_boxes, high_feats, img_w, img_h, dist_mult=2.5, min_gate_px=65.0)
        m1, um_conf_idx, um_high_idx = linear_assignment(cost1, self.match_thresh)
        for ri, ci in m1:
            _apply_match(confirmed[ri], high_dets[ci], high_feats[ci] if high_feats else None)

        # 2. Aşama (ByteTrack): Eşleşmemiş onaylı track'ler <-> Düşük güvenli tespitler
        rem_conf_recent = [confirmed[i] for i in um_conf_idx if confirmed[i].yolo_misses <= 1]
        if rem_conf_recent and len(low_boxes) > 0:
            cost2 = self._cost_matrix(rem_conf_recent, low_boxes, None, img_w, img_h, dist_mult=2.0, min_gate_px=50.0)
            m2, _, _ = linear_assignment(cost2, self.match_thresh_low)
            for ri, ci in m2:
                _apply_match(rem_conf_recent[ri], low_dets[ci], None)

        # 3. Aşama: Kayıp track'ler <-> Kalan yüksek güvenli tespitler (yeniden yakalama)
        if lost and um_high_idx:
            rem_high_boxes = high_boxes[um_high_idx]
            rem_high_feats = [high_feats[i] for i in um_high_idx] if high_feats else None
            cost3 = self._cost_matrix(lost, rem_high_boxes, rem_high_feats, img_w, img_h, dist_mult=3.5, min_gate_px=95.0)
            m3, _, um_high_sub = linear_assignment(cost3, self.match_thresh_lost)
            for ri, ci in m3:
                orig_ci = um_high_idx[ci]
                _apply_match(lost[ri], high_dets[orig_ci], high_feats[orig_ci] if high_feats else None)
            um_high_idx = [um_high_idx[i] for i in um_high_sub]

        # 4. Aşama: Aday (tentative) track'ler <-> Kalan yüksek güvenli tespitler
        if tentative and um_high_idx:
            rem_high_boxes = high_boxes[um_high_idx]
            rem_high_feats = [high_feats[i] for i in um_high_idx] if high_feats else None
            cost4 = self._cost_matrix(tentative, rem_high_boxes, rem_high_feats, img_w, img_h, dist_mult=2.5, min_gate_px=65.0)
            m4, _, um_high_sub = linear_assignment(cost4, self.match_thresh)
            for ri, ci in m4:
                orig_ci = um_high_idx[ci]
                _apply_match(tentative[ri], high_dets[orig_ci], high_feats[orig_ci] if high_feats else None)
            um_high_idx = [um_high_idx[i] for i in um_high_sub]

        # 5. Aşama: Eşleşmemiş yüksek güvenli tespitlerden yeni aday track aç
        matched_boxes = [m["coords"] for m in matched_info.values()]
        for ci in um_high_idx:
            det = high_dets[ci]
            if det["conf"] < self.new_track_thresh:
                continue
            coords = clamp_xyxy(det["coords"], img_w, img_h)
            if any(compute_iou(coords, mb) > 0.60 for mb in matched_boxes):
                continue
            tid = self.next_id
            self.next_id += 1
            feat = high_feats[ci] if high_feats else None
            init_state = "confirmed" if self.min_hits <= 1 else "tentative"
            self.tracks[tid] = Track(
                track_id=tid,
                kalman=KalmanBoxTracker(coords),
                conf=float(det["conf"]),
                last_update_ts=ts,
                last_det_box=coords.copy(),
                last_det_conf=float(det["conf"]),
                last_det_ts=ts,
                state=init_state,
                appearance=feat.copy() if feat is not None else None,
            )
            matched_ids.add(tid)
            matched_boxes.append(coords)

        # Eşleşmeyen track'leri güncelle/temizle
        to_delete = []
        for tid, tr in self.tracks.items():
            if tid in matched_ids:
                continue
            if tid == protected_track_id:
                if self._is_inside_roi(tr.bbox_xyxy, roi_box):
                    tr.yolo_misses += 1
                    tr.consecutive_hits = 0
                continue
            if not self._is_inside_roi(tr.bbox_xyxy, roi_box):
                # ROI dışındaki track'ler yalnızca genel buffer süresi dolunca silinir
                if tr.frames_since_update > self.track_buffer:
                    to_delete.append(tid)
                continue
            tr.yolo_misses += 1
            tr.consecutive_hits = 0
            tr.source = "kalman"
            if tr.state == "tentative" and tr.yolo_misses > self.max_tentative_miss:
                to_delete.append(tid)
            elif tr.state == "confirmed" and tr.yolo_misses >= 2:
                tr.state = "lost"
            elif tr.state == "lost" and tr.frames_since_update > self.track_buffer:
                to_delete.append(tid)

        for tid in to_delete:
            del self.tracks[tid]

        return matched_info

    def get_track(self, track_id: Optional[int]) -> Optional[Track]:
        if track_id is None:
            return None
        return self.tracks.get(track_id)

    def find_similar_track_id(
        self,
        target_feat: Optional[np.ndarray],
        exclude_ids=(),
        max_cosine_dist: float = 0.25,
    ) -> Optional[int]:
        if target_feat is None:
            return None
        best_id = None
        best_dist = max_cosine_dist
        for tid, tr in self.tracks.items():
            if tid in exclude_ids or tr.appearance is None:
                continue
            d = cosine_distance(target_feat, tr.appearance)
            if d < best_dist:
                best_dist = d
                best_id = tid
        return best_id
