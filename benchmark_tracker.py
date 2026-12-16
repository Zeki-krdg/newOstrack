"""Ölçüm ve A/B karşılaştırma aracı (Rapor Adım 1).

Kullanım:
    python benchmark_tracker.py video/kamikaze.mp4 --model runs/detect/best_26s.pt
    python benchmark_tracker.py seq.mp4 --gt groundtruth.txt --ostrack ostrack256.onnx --out-json res.json
"""

import argparse
import json
import math
import time
from collections import Counter
from typing import List, Optional

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np

from motion_utils import compute_iou
from siha_tracker import SihaTracker, TrackerConfig


def load_groundtruth_xywh(path: str) -> List[Optional[np.ndarray]]:
    """GOT-10k / LaSOT biçimindeki ``groundtruth.txt`` (x,y,w,h) satırlarını okur."""
    boxes: List[Optional[np.ndarray]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                boxes.append(None)
                continue
            parts = s.replace(",", " ").replace("\t", " ").split()
            if len(parts) < 4:
                boxes.append(None)
                continue
            try:
                x, y, w, h = [float(p) for p in parts[:4]]
            except ValueError:
                boxes.append(None)
                continue
            if not (math.isfinite(x) and math.isfinite(y) and w > 0 and h > 0):
                boxes.append(None)
            else:
                boxes.append(np.array([x, y, x + w, y + h], dtype=np.float64))
    return boxes


def evaluate(args) -> dict:
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {args.video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps < 1.0:
        fps = 30.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    gt_boxes = load_groundtruth_xywh(args.gt) if args.gt else None

    cfg = TrackerConfig(
        imgsz=args.imgsz,
        yolo_interval=args.yolo_interval,
        ostrack_model_path=args.ostrack,
        use_cmc=not args.no_cmc,
        use_roi_yolo=not args.no_roi_yolo,
        min_size_ratio=args.min_size_ratio,
        lock_duration=args.lock_duration,
    )
    tracker = SihaTracker(args.model, config=cfg)

    state_counts = Counter()
    yolo_modes = Counter()
    confirmed_ids = set()
    timings = {"cmc": [], "sot": [], "yolo": [], "total": []}
    cmc_ok_count = 0
    grace_frames = 0
    max_lock_elapsed = 0.0
    lock_events = []

    # GT metrikleri (yalnızca --gt verildiğinde)
    gt_ious = []
    gt_center_errs = []
    gt_norm_errs = []
    gt_containment_ok = 0
    gt_visible_frames = 0
    gt_id_switches = 0
    last_gt_tid = None

    idx = 0
    t_wall0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if args.max_width > 0 and frame.shape[1] > args.max_width:
            h, w = frame.shape[:2]
            scale = args.max_width / float(w)
            frame = cv2.resize(frame, (args.max_width, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

        ts = idx / fps
        res = tracker.update(frame, timestamp=ts)

        state_counts[res.state] += 1
        yolo_modes[res.yolo_mode] += 1
        if res.cmc_ok:
            cmc_ok_count += 1
        if res.lock_grace_active:
            grace_frames += 1
        if res.elapsed > max_lock_elapsed:
            max_lock_elapsed = res.elapsed
        if res.lock_event is not None:
            lock_events.append(res.lock_event)
        for item in res.all_bboxes:
            if item.get("confirmed"):
                confirmed_ids.add(item["id"])
        for k in timings:
            timings[k].append(res.timings_ms.get(k, 0.0))

        if gt_boxes is not None and idx < len(gt_boxes) and gt_boxes[idx] is not None:
            gt = gt_boxes[idx]
            gt_visible_frames += 1
            best_iou = 0.0
            best_box = None
            best_tid = None
            for item in res.all_bboxes:
                b = np.array(item["coords"], dtype=np.float64)
                iou = compute_iou(b, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_box = b
                    best_tid = item["id"]
            if best_box is not None and best_iou > 0.1:
                gt_ious.append(best_iou)
                gcx, gcy = 0.5 * (gt[0] + gt[2]), 0.5 * (gt[1] + gt[3])
                gw, gh = max(1.0, gt[2] - gt[0]), max(1.0, gt[3] - gt[1])
                pcx, pcy = 0.5 * (best_box[0] + best_box[2]), 0.5 * (best_box[1] + best_box[3])
                err = math.hypot(pcx - gcx, pcy - gcy)
                nerr = math.hypot((pcx - gcx) / gw, (pcy - gcy) / gh)
                gt_center_errs.append(err)
                gt_norm_errs.append(nerr)
                if last_gt_tid is not None and best_tid != last_gt_tid:
                    gt_id_switches += 1
                last_gt_tid = best_tid
                if tracker.containment_ratio(best_box, gt) >= 0.90 and tracker.is_center_distance_valid(best_box, gt):
                    gt_containment_ok += 1
            else:
                gt_ious.append(0.0)
                gt_center_errs.append(float("inf"))
                gt_norm_errs.append(float("inf"))

        idx += 1
        if args.max_frames > 0 and idx >= args.max_frames:
            break

    cap.release()
    wall = max(1e-6, time.perf_counter() - t_wall0)

    def _stats(vals):
        if not vals:
            return {"mean_ms": 0.0, "p95_ms": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean_ms": round(float(arr.mean()), 2), "p95_ms": round(float(np.percentile(arr, 95)), 2)}

    # İlk kare warmup hariç tutularak p95/ortalama daha anlamlı ölçülür
    warmup = 1 if idx > 10 else 0
    yolo_ran = yolo_modes["full"] + yolo_modes["roi"]
    summary = {
        "video": args.video,
        "model": args.model,
        "ostrack": args.ostrack,
        "sot_backend": tracker.sot.backend_name,
        "imgsz": tracker.imgsz,
        "video_fps": round(fps, 2),
        "frames_processed": idx,
        "frames_total": total_video_frames,
        "wall_sec": round(wall, 3),
        "effective_fps": round(idx / wall, 2),
        "yolo_calls": {"full": yolo_modes["full"], "roi": yolo_modes["roi"], "none": yolo_modes["none"], "pct": round(100.0 * yolo_ran / max(1, idx), 1)},
        "cmc_ok_pct": round(100.0 * cmc_ok_count / max(1, idx), 1),
        "states": dict(state_counts),
        "unique_confirmed_ids": len(confirmed_ids),
        "grace_frames": grace_frames,
        "max_lock_elapsed_sec": round(max_lock_elapsed, 3),
        "completed_locks": len(lock_events),
        "lock_events": lock_events,
        "latency": {k: _stats(v[warmup:]) for k, v in timings.items()},
    }

    if gt_boxes is not None and gt_visible_frames > 0:
        ious_arr = np.asarray(gt_ious, dtype=np.float64)
        thresholds = np.linspace(0.0, 1.0, 21)
        auc = float(np.mean([(ious_arr > t).mean() for t in thresholds]))
        errs_arr = np.asarray(gt_center_errs, dtype=np.float64)
        nerrs_arr = np.asarray(gt_norm_errs, dtype=np.float64)
        summary["gt_metrics"] = {
            "visible_frames": gt_visible_frames,
            "auc_success": round(auc * 100.0, 2),
            "mean_iou": round(float(ious_arr.mean()), 4),
            "prec_20px": round(float((errs_arr <= 20.0).mean()) * 100.0, 2),
            "norm_prec": round(float((nerrs_arr <= 0.20).mean()) * 100.0, 2),
            "spec_90_containment_pct": round(100.0 * gt_containment_ok / gt_visible_frames, 2),
            "id_switches": gt_id_switches,
        }

    return summary


def main():
    parser = argparse.ArgumentParser(description="SihaTracker benchmark ve GOT-10k/LaSOT doğrulama aracı")
    parser.add_argument("video", help="Test videosu yolu")
    parser.add_argument("--model", required=True, help="YOLO model yolu (.pt, .onnx, .engine)")
    parser.add_argument("--ostrack", default=None, help="OSTrack model yolu (.onnx, .engine, .ts, .pt)")
    parser.add_argument("--gt", default=None, help="İsteğe bağlı groundtruth.txt (x,y,w,h)")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--yolo-interval", type=int, default=3)
    parser.add_argument("--max-width", type=int, default=0)
    parser.add_argument("--min-size-ratio", type=float, default=0.065)
    parser.add_argument("--lock-duration", type=float, default=4.3)
    parser.add_argument("--no-cmc", action="store_true")
    parser.add_argument("--no-roi-yolo", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--out-json", default=None, help="Sonuç JSON çıktı yolu")
    args = parser.parse_args()

    summary = evaluate(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[BİLGİ] Sonuç kaydedildi: {args.out_json}")


if __name__ == "__main__":
    main()
