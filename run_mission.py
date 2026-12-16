import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from typing import Optional

# pyrefly: ignore[missing-import]
import cv2
# pyrefly: ignore[missing-import]
import numpy as np

from siha_tracker import FrameResult, SihaTracker, TrackerConfig
from video_stream import VideoStream


def _open_video_writer(path: str, width: int, height: int, fps: float) -> Optional[cv2.VideoWriter]:
    """Sabit FPS'li değerlendirme videosu yazar (önce H.264/avc1, olmazsa mp4v)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    out_fps = max(15.0, float(fps))
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, out_fps, (width, height))
        if writer.isOpened():
            print(f"[BİLGİ] Video kaydı açıldı: {path} ({width}x{height} @ {out_fps:.2f} FPS, codec={codec})")
            if width < 640 or height < 480:
                print("[UYARI] Kayıt çözünürlüğü şartnamedeki minimum 640x480 değerinin altında!")
            return writer
        writer.release()
    print(f"[HATA] VideoWriter açılamadı: {path}")
    return None


def _put_text(frame: np.ndarray, text: str, org, scale: float, color, thickness: int = 1) -> None:
    """Açık/koyu arka planda okunabilir olması için 1 px gölgeli yazı çizer."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = int(org[0]), int(org[1])
    cv2.putText(frame, text, (x + 1, y + 1), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_overlay(
    frame: np.ndarray,
    res: FrameResult,
    fps: float,
    sot_backend_name: str,
    server_clock_offset_ms: float = 0.0,
    clean_eval: bool = False,
    debug: bool = False,
) -> np.ndarray:
    """TEKNOFEST 2026 Şekil 2'ye uygun çizim (AV/AH kalınlığı <= 3 px, AH=#FF0000)."""
    frame_h, frame_w = frame.shape[:2]
    yx1, yy1, yx2, yy2 = res.yellow_box
    font = cv2.FONT_HERSHEY_SIMPLEX
    sf = float(np.clip(frame_h / 720.0, 0.55, 1.35))
    # Şartname: AV ve AH çizgi kalınlığı en fazla 3 piksel
    box_thick = 3 if frame_h >= 720 else 2
    txt_thick = 2 if frame_h >= 600 else 1

    # 1. Hedef Vuruş Alanı (AV) — sarı, sağ-sol %25, alt-üst %10
    cv2.rectangle(frame, (yx1, yy1), (yx2, yy2), (0, 255, 255), box_thick)

    # 2. Kilitlenme dörtgeni (AH) — kilit süresince her karede kırmızı (#FF0000 -> BGR 0,0,255)
    if res.locked_bbox is not None and res.state == "LOCKING":
        bx, by, bw, bh, _lid = res.locked_bbox
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), box_thick)

    # 3. Sağ üstte milisaniye hassasiyetinde sunucu saati (HH:MM:SS.mmm)
    now = datetime.now() + timedelta(milliseconds=float(server_clock_offset_ms))
    server_time = now.strftime("%H:%M:%S.%f")[:-3]
    clk_scale = 0.65 * sf
    (stw, sth), _ = cv2.getTextSize(server_time, font, clk_scale, txt_thick)
    _put_text(frame, server_time, (frame_w - stw - 12, max(20, sth + 8)), clk_scale, (255, 255, 255), txt_thick)

    if clean_eval:
        return frame

    # 4. Kamera Görüş Alanı (AK) — dış yeşil çerçeve
    cv2.rectangle(frame, (1, 1), (frame_w - 2, frame_h - 2), (0, 255, 0), 3)
    lbl_scale = 0.58 * sf
    _put_text(frame, "AK", (10, frame_h - 10), lbl_scale, (0, 255, 0), txt_thick)
    _put_text(frame, "AV", (yx1 + 8, yy2 - 8), lbl_scale, (0, 255, 255), txt_thick)

    if debug and res.roi_box is not None and res.yolo_mode == "roi":
        rx1, ry1, rx2, ry2 = res.roi_box
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 220, 0), 1)

    for item in res.all_bboxes:
        is_confirmed = bool(item.get("confirmed"))
        is_lost = bool(item.get("lost"))
        tid = item["id"]
        is_locking_target = res.locked_bbox is not None and res.locked_bbox[4] == tid and res.state == "LOCKING"

        # Varsayılan görünümde yalnızca onaylı (veya aktif kilitlenen) hedefleri çiz
        if not debug and not is_confirmed and not is_locking_target:
            continue
        if not debug and is_lost and not is_locking_target:
            continue

        if is_locking_target and res.locked_bbox is not None:
            bx, by, bw, bh, _ = res.locked_bbox
            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
        else:
            x1, y1, x2, y2 = item["coords"]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        if not is_locking_target:
            if is_lost:
                color = (128, 128, 255)
            elif not is_confirmed:
                color = (180, 180, 180)
            else:
                color = (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Hedef merkezine beyaz "HH" yazısı (Şekil 2 ile uyumlu)
        hh_scale = 0.48 * sf
        (hh_w, hh_h), _ = cv2.getTextSize("HH", font, hh_scale, 1)
        cx, cy = x1 + bw // 2, y1 + bh // 2
        _put_text(frame, "HH", (cx - hh_w // 2, cy + hh_h // 2), hh_scale, (255, 255, 255), 1)

        id_text = f"ID:{tid}"
        id_scale = 0.42 * sf
        (itw, ith), _ = cv2.getTextSize(id_text, font, id_scale, 1)

        if is_locking_target:
            # Kırmızı AH etiketini kutunun hemen altına ortala (Şekil 2 ile uyumlu)
            tag = "AH (GRACE)" if (debug and res.lock_grace_active) else "AH"
            ah_scale = 0.56 * sf
            (ah_w, ah_h), _ = cv2.getTextSize(tag, font, ah_scale, txt_thick)
            ah_x = max(4, min(frame_w - ah_w - 4, cx - ah_w // 2))
            ah_y = min(frame_h - 6, y2 + ah_h + 6)
            _put_text(frame, tag, (ah_x, ah_y), ah_scale, (0, 0, 255), txt_thick)
            _put_text(frame, id_text, (min(frame_w - itw - 4, x2 - itw), max(ith + 4, y1 - 5)), id_scale, (255, 255, 255), 1)
        else:
            if item.get("is_last_locked"):
                _put_text(frame, "ayni siha", (x1, max(14, y1 - 6)), id_scale, (0, 165, 255), 1)
            elif debug:
                _put_text(frame, f"{item.get('source', '')} {item['conf']:.2f}", (x1, max(14, y1 - 6)), id_scale, (0, 200, 255), 1)
            _put_text(frame, id_text, (min(frame_w - itw - 4, x2 - itw), min(frame_h - 4, y2 + ith + 4)), id_scale, (255, 255, 255), 1)

    # Kilitlenme aktifken hedefin kendisi MOT listesinde yoksa dahi AH etiketini çiz
    if res.state == "LOCKING" and res.locked_bbox is not None:
        timer_text = f"{res.elapsed:.1f}s"
        t_scale = 0.65 * sf
        (ttw, _), _ = cv2.getTextSize(timer_text, font, t_scale, txt_thick)
        _put_text(frame, timer_text, (yx2 - ttw, max(18, yy1 - 8)), t_scale, (0, 0, 255), txt_thick)
    elif res.state == "LOCKED":
        _put_text(frame, "kilitlenme basarili", (yx1, max(18, yy1 - 8)), 0.6 * sf, (0, 255, 0), txt_thick)

    # Sol üst bilgi alanı (sarı AV kutusuyla çakışmayacak şekilde sol %25 boşlukta)
    mod_scale = 0.56 * sf
    y_mod = max(22, int(34 * sf))
    y_fps = y_mod + max(22, int(30 * sf))
    if res.state == "NO_TARGET":
        _put_text(frame, "MOD: ARAMA", (12, y_mod), mod_scale, (0, 0, 255), txt_thick)
    elif res.state == "LOST":
        _put_text(frame, "MOD: ARAMA", (12, y_mod), mod_scale, (0, 140, 255), txt_thick)
    elif res.state == "DETECTED":
        _put_text(frame, "MOD: TESPIT", (12, y_mod), mod_scale, (0, 165, 255), txt_thick)
    elif res.state == "LOCKING":
        _put_text(frame, "MOD: KILITLENIYOR", (12, y_mod), mod_scale, (0, 0, 255), txt_thick)
    elif res.state == "LOCKED":
        lid = res.locked_bbox[4] if res.locked_bbox is not None else -1
        _put_text(frame, "MOD: KILITLI", (12, y_mod), mod_scale, (0, 255, 0), txt_thick)
        _put_text(frame, f"id:{lid} kilitlendi", (12, y_fps + max(22, int(30 * sf))), 0.52 * sf, (0, 255, 0), txt_thick)

    _put_text(frame, f"FPS: {fps:.1f}", (12, y_fps), 0.56 * sf, (255, 255, 0), txt_thick)

    if debug:
        info = (
            f"{sot_backend_name} s={res.sot_raw_score:.2f} | "
            f"YOLO:{res.yolo_mode} | CMC:{'OK' if res.cmc_ok else '-'} | "
            f"{res.timings_ms.get('total', 0.0):.1f}ms"
        )
        _put_text(frame, info, (10, frame_h - max(28, int(34 * sf))), 0.46 * sf, (255, 255, 0), 1)
    return frame


def run_mission(
    video_path,
    model_path: str,
    headless: bool = False,
    ostrack_model: Optional[str] = None,
    imgsz: Optional[int] = None,
    yolo_interval: int = 3,
    max_width: int = 0,
    live: Optional[bool] = None,
    save_video: Optional[str] = None,
    clean_eval: bool = False,
    debug: bool = False,
    server_clock_offset_ms: float = 0.0,
    use_cmc: bool = True,
    use_roi_yolo: bool = True,
    max_frames: int = 0,
    config: Optional[TrackerConfig] = None,
):
    print("[BAŞLATILIYOR] Video akışı başlatılıyor...")
    vs = VideoStream(video_path, live=live).start()
    if vs.stopped and not vs.more():
        print("[HATA] Video akışı başlatılamadı, çıkılıyor.")
        return

    cfg = config if config is not None else TrackerConfig(
        imgsz=imgsz,
        yolo_interval=yolo_interval,
        ostrack_model_path=ostrack_model,
        use_cmc=use_cmc,
        use_roi_yolo=use_roi_yolo,
    )
    tracker_system = SihaTracker(model_path, config=cfg)

    writer: Optional[cv2.VideoWriter] = None
    window_name = "Siha Tracker"
    window_initialized = False
    fps = 0.0
    frame_count = 0
    yolo_calls = 0
    cmc_hits = 0
    total_ms_sum = 0.0
    lock_events = []
    fps_t0 = time.perf_counter()
    run_t0 = fps_t0

    try:
        while vs.more():
            grabbed, frame, ts, _frame_idx = vs.read_with_meta(timeout=0.05)
            if not grabbed or frame is None:
                continue

            # Varsayılan olarak ham çözünürlük korunur (Ultralytics letterbox yapar).
            # Küçültme istenirse aliasing'i önleyen INTER_AREA kullanılır.
            if max_width > 0 and frame.shape[1] > max_width:
                h, w = frame.shape[:2]
                scale = max_width / float(w)
                frame = cv2.resize(frame, (max_width, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

            if save_video and writer is None:
                writer = _open_video_writer(save_video, frame.shape[1], frame.shape[0], vs.fps)

            res = tracker_system.update(frame, timestamp=ts)
            frame_count += 1
            if res.ran_yolo:
                yolo_calls += 1
            if res.cmc_ok:
                cmc_hits += 1
            total_ms_sum += res.timings_ms.get("total", 0.0)

            if res.lock_event is not None:
                lock_events.append(res.lock_event)
                print(f"[KİLİTLENME PAKETİ] {json.dumps(res.lock_event)}")

            if not headless or writer is not None:
                vis = _draw_overlay(
                    frame,
                    res,
                    fps=fps,
                    sot_backend_name=tracker_system.sot.backend_name,
                    server_clock_offset_ms=server_clock_offset_ms,
                    clean_eval=clean_eval,
                    debug=debug,
                )
                if writer is not None:
                    writer.write(vis)
                if not headless:
                    if not window_initialized:
                        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                        vh, vw = vis.shape[:2]
                        disp_scale = min(1.0, 1280.0 / float(vw), 720.0 / float(vh))
                        cv2.resizeWindow(window_name, max(320, int(round(vw * disp_scale))), max(240, int(round(vh * disp_scale))))
                        window_initialized = True
                    cv2.imshow(window_name, vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

            if frame_count % 30 == 0:
                fps_elapsed = time.perf_counter() - fps_t0
                fps = 30.0 / max(fps_elapsed, 1e-6)
                print(
                    f"[DURUM] Kare:{frame_count:4d} | FPS:{fps:5.1f} | Mod:{res.state:9s} | "
                    f"Kilit:{res.elapsed:4.2f}s | SOT:{res.sot_raw_score:.2f} | YOLO:{res.yolo_mode}",
                    flush=True,
                )
                fps_t0 = time.perf_counter()

            if max_frames > 0 and frame_count >= max_frames:
                break

    except KeyboardInterrupt:
        print("\n[BİLGİ] Kullanıcı tarafından durduruldu.")
    finally:
        wall = max(1e-6, time.perf_counter() - run_t0)
        avg_fps = frame_count / wall
        avg_ms = total_ms_sum / max(1, frame_count)
        yolo_pct = 100.0 * yolo_calls / max(1, frame_count)
        cmc_pct = 100.0 * cmc_hits / max(1, frame_count)
        print(
            f"[ÖZET] Kare:{frame_count} | Süre:{wall:.2f}s | Ort.FPS:{avg_fps:.2f} | "
            f"Ort.İşlem:{avg_ms:.2f}ms | YOLO:{yolo_calls} ({yolo_pct:.1f}%) | "
            f"CMC:{cmc_pct:.1f}% | Atlanan(canlı):{vs.dropped_frames} | Kilit:{len(lock_events)}"
        )
        print("[KAPATILIYOR] Sistem temizleniyor...")
        vs.stop()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()


def _parse_source(val: Optional[str]):
    if val is None:
        for candidate in (r"video\kamikaze.mp4", r"C:\Users\ZEKİ\Desktop\Yeni klasör\0706 (1).mp4"):
            if os.path.isfile(candidate):
                return candidate
        return r"video\kamikaze.mp4"
    if val.isdigit():
        return int(val)
    return val


def _default_model_path() -> str:
    for candidate in (
        r"runs\detect\best (1).engine",
        r"runs\detect\best_26s.pt",
        r"runs\detect\best (1).pt",
        r"runs\detect\best_yolo11n.pt",
    ):
        if os.path.isfile(candidate):
            return candidate
    return r"runs\detect\best (1).pt"


def main():
    parser = argparse.ArgumentParser(description="TEKNOFEST 2026 Savaşan İHA Hibrit Tespit ve Takip")
    parser.add_argument("source", nargs="?", default=None, help="Video yolu, kamera indeksi (0) veya RTSP URL")
    parser.add_argument("--model", default=_default_model_path(), help="YOLO model yolu (.pt, .onnx, .engine)")
    parser.add_argument("--ostrack", default=None, help="OSTrack model yolu (.onnx, .engine, .trt, .ts, .pt)")
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO giriş boyutu (boşsa modelden otomatik)")
    parser.add_argument("--yolo-interval", type=int, default=3, help="Takip sırasında YOLO çalışma aralığı (kare)")
    parser.add_argument("--max-width", type=int, default=0, help="İsteğe bağlı küçültme genişliği (INTER_AREA, 0=kapalı)")
    parser.add_argument("--live", action="store_true", help="Canlı akış modunu (sadece en güncel kare) zorla")
    parser.add_argument("--headless", action="store_true", help="Pencere göstermeden çalıştır")
    parser.add_argument("--save-video", default=None, help="Sabit FPS çıktı videosu (.mp4)")
    parser.add_argument("--clean-eval", action="store_true", help="Hakem kaydı için yalnızca AV/AH/saat çiz")
    parser.add_argument("--debug", action="store_true", help="ROI kutusu, kaynak/skor etiketi ve alt durum satırını göster")
    parser.add_argument("--server-clock-offset-ms", type=float, default=0.0, help="Sunucu saati farkı (ms)")
    parser.add_argument("--no-cmc", action="store_true", help="Kamera hareketi telafisini kapat")
    parser.add_argument("--no-roi-yolo", action="store_true", help="ROI kırpmalı YOLO yerine hep tam kare çalıştır")
    parser.add_argument("--max-frames", type=int, default=0, help="Test için işlenecek en fazla kare sayısı")
    args = parser.parse_args()

    run_mission(
        video_path=_parse_source(args.source),
        model_path=args.model,
        headless=args.headless,
        ostrack_model=args.ostrack,
        imgsz=args.imgsz,
        yolo_interval=args.yolo_interval,
        max_width=args.max_width,
        live=True if args.live else None,
        save_video=args.save_video,
        clean_eval=args.clean_eval,
        debug=args.debug,
        server_clock_offset_ms=args.server_clock_offset_ms,
        use_cmc=not args.no_cmc,
        use_roi_yolo=not args.no_roi_yolo,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
