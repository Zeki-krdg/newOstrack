import cv2
import time
from datetime import datetime
from video_stream import VideoStream
from siha_tracker import SihaTracker

def run_mission(video_path, model_path, headless=False):
    print("[BAŞLATILIYOR] Video akışı başlatılıyor...")
    
    # Videoyu Asenkron olarak okumaya başla
    vs = VideoStream(video_path).start()
    time.sleep(1.0) # Kameranın veya videonun ısınması için kısa bir süre bekle
    
    # SİHA Tracker sistemini başlat (TensorRT hata verdiği için ONNX kullanacağız)
    tracker_system = SihaTracker(model_path)
    
    # Performans ölçümü için değişkenler
    fps = 0
    frame_count = 0
    start_time = time.time()
    verify_timer = 0.0  # Son YOLO doğrulama zamanı (LOCKED modu için)
    
    try:
        while vs.more():
            # Sıradaki frame'i kuyruktan çek
            grabbed, frame = vs.read()
            if not grabbed or frame is None:
                continue
                
            # Jetson optimizasyonu: Hedef genişlik 960px (1280'den düşürüldü)
            # INTER_NEAREST: En hızlı interpolasyon yöntemi
            h, w = frame.shape[:2]
            if w > 960:
                scale = 960 / w
                frame = cv2.resize(frame, (960, int(h * scale)), interpolation=cv2.INTER_NEAREST)
            
            # Tracker işleme (Kare Atlama / Frame Skipping)
            # Her 5 karede 1 YOLO'yu çalıştır. Diğer karelerde optik akış ile güncelle.
            # NOT: 8'e çıkarmak kutuyu geride bırakıyor, 5 en iyi denge noktası.
            if frame_count % 5 == 0:
                state, locked_bbox, all_bboxes, yellow_box, elapsed = tracker_system.process_frame(frame)
                # LOCKED durumuna yeni girildiyse doğrulama saatini sıfırla
                if state == "LOCKED" and verify_timer == 0.0:
                    verify_timer = time.time()
            elif 'yellow_box' not in locals():
                # Eğer ilk karede process_frame çalışmadıysa boş değerler ata
                state, locked_bbox, all_bboxes, yellow_box, elapsed = "NO_TARGET", None, [], (0,0,0,0), 0.0
            else:
                # ---- Optik Akış: YOLO olmayan karelerde bbox'ları güncelle ----
                all_bboxes = tracker_system.update_with_flow(frame)
                locked_bbox = tracker_system.locked_bbox
                if state in ["LOCKING", "LOCKED"] and tracker_system.lock_start_time > 0:
                    elapsed = time.time() - tracker_system.lock_start_time
            
            # --- LOCKED doğrulama: her 3 saniyede YOLO ile kilitlenen alanı kontrol et ---
            if state == "LOCKED" and verify_timer > 0.0 and (time.time() - verify_timer) >= 3.0:
                verified = tracker_system.verify_lock(frame)
                verify_timer = time.time()  # zamanlayıcıyı sıfırla
                if not verified:
                    # Doğrulama başarısız → kilidi serbest bırak
                    state = "NO_TARGET"
                    locked_bbox = None
                    all_bboxes = []
                    elapsed = 0.0
                    verify_timer = 0.0
            
            # LOCKED değilse doğrulama saatini sıfırla
            if state != "LOCKED":
                verify_timer = 0.0
            
            # Sonuçları ekrana çizdir (Headless mod kapalıysa)
            if not headless:
                # 0. AK: Kamera Görüş Alanı (Yeşil dikdörtgen - ekranın kenarı)
                frame_h, frame_w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (frame_w - 1, frame_h - 1), (0, 255, 0), 3)
                cv2.putText(frame, "AK", (5, frame_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # 1. Sabit Sarı Kutuyu Çiz (Hedef Vuruş Alanı)
                yx1, yy1, yx2, yy2 = yellow_box
                cv2.rectangle(frame, (yx1, yy1), (yx2, yy2), (0, 255, 255), 2)
                cv2.putText(frame, "AV", (yx1 + 5, yy2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                if state == "NO_TARGET":
                    cv2.putText(frame, "MOD: ARAMA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    # Tüm SİHA'ları Turuncu ile çiz (Kilitlenilen hariç)
                    for item in all_bboxes:
                        coords = item["coords"]
                        track_id = item["id"]
                        
                        bx, by = coords[0], coords[1]
                        bw = coords[2] - coords[0]
                        bh = coords[3] - coords[1]
                        
                        # Kilitlenilmiş hedefin aynısını çizmemek için kontrol
                        is_locked_target = False
                        if locked_bbox is not None:
                            lx, ly, lw, lh, lid = locked_bbox
                            if lx == bx and ly == by and lw == bw and lh == bh:
                                is_locked_target = True
                        
                        # SİHA'nın (Hedef Hava Aracı) tam ortasına beyaz "Hн" yaz
                        text_hh = "HH"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale_hh = 0.5
                        thickness_hh = 1
                        tsize, _ = cv2.getTextSize(text_hh, font, font_scale_hh, thickness_hh)
                        tw, th = tsize[0], tsize[1]
                        
                        cx = bx + bw // 2
                        cy = by + bh // 2
                        # Tam merkeze hizala
                        tx = cx - tw // 2
                        ty = cy + th // 2
                        
                        # ID yazısını kutunun SAĞ ALT köşesine yaz
                        id_text = f"ID:{track_id}"
                        id_tsize, _ = cv2.getTextSize(id_text, font, 0.4, 1)
                        id_tx = bx + bw - id_tsize[0]  # sağa hizala
                        id_ty = by + bh + id_tsize[1] + 3  # kutunun hemen altı
                        
                        cv2.putText(frame, text_hh, (tx, ty), font, font_scale_hh, (255, 255, 255), thickness_hh)
                        cv2.putText(frame, id_text, (id_tx, id_ty), font, 0.4, (255, 255, 255), 1)
                        
                        if not is_locked_target:
                            # Sadece tespit edildi (Turuncu)
                            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 165, 255), 2)
                    
                    # Eğer kilitlenilen bir hedef varsa onu Kırmızı ile çiz
                    if locked_bbox is not None:
                        bx, by, bw, bh, lid = locked_bbox
                        
                        if state == "LOCKING":
                            # Kilitlenme devam ediyor (Kırmızı)
                            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
                            cv2.putText(frame, "AH", (bx, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                            cv2.putText(frame, "MOD: KILITLENIYOR...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1)
                            
                            # Saniyeyi sarı kutunun SAĞ ÜSTÜNE yaz
                            timer_text = f"{elapsed:.1f}s"
                            (tw, th), _ = cv2.getTextSize(timer_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            timer_x = yx2 - tw  # sağa hizala
                            timer_y = yy1 - 6   # kutunun hemen üstü
                            cv2.putText(frame, timer_text, (timer_x, timer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                            
                            # Kilitlenme sırasında 'id kilitlendi' yazısını gösterme, sadece 4 saniye dolunca gösterilecek
                            
                        elif state == "LOCKED":
                            # Kilitlenme tamamlandı (Tespit rengine/Turuncu'ya dönsün, 'ayni siha' yazsın)
                            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 165, 255), 2)
                            cv2.putText(frame, "ayni siha", (bx, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                            cv2.putText(frame, "MOD: KILITLI", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
                            
                            # # Saniyeyi sarı kutunun SAĞ ÜSTÜNE yaz (sabit 4.0s+)
                            # timer_text = "4.0s+"
                            # (tw, th), _ = cv2.getTextSize(timer_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            # timer_x = yx2 - tw  # sağa hizala
                            # timer_y = yy1 - 6   # kutunun hemen üstü
                            # cv2.putText(frame, timer_text, (timer_x, timer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                            
                            # Sol tarafa kilitlenilen id'yi yazdır
                            cv2.putText(frame, f"id:{lid} kilitlendi", (0, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                            
                            # Sarı kutunun hemen üzerine küçük, siyah "kilitlenme basarili" yazısı
                            text_size = 0.6
                            text_color = (0, 0, 0) # Siyah
                            cv2.putText(frame, "kilitlenme basarili", (yx1, yy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, text_size, text_color, 1)
                    elif state == "DETECTED":
                        cv2.putText(frame, "MOD: TESPIT (TURUNCU)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 160, 255), 1)
                
                # Sunucu Saati: Sağ üst köşeye milisaniye hassasiyetinde
                # Şartname: "Görüntü üzerinde sağ üst tarafta ms hassasiyetinde sunucu saati yazılmalıdır."
                server_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                (tw, th), _ = cv2.getTextSize(server_time, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.putText(frame, server_time, (frame_w - tw - 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # FPS Değerini Ekrana Bas
                cv2.putText(frame, f"FPS: {fps:.1f}", (0, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                cv2.imshow("Siha Tracker", frame)
                
                # 'q' tuşuna basıldığında çık
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
            
            # Terminal Çıktısı ve FPS Hesaplama
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps = 30 / elapsed
                print(f"[DURUM] FPS: {fps:.2f} | Mod: {state}")
                start_time = time.time()

    except KeyboardInterrupt:
        print("\n[BİLGİ] Kullanıcı tarafından durduruldu.")
    finally:
        print("[KAPATILIYOR] Sistem temizleniyor...")
        vs.stop()
        cv2.destroyAllWindows()

import sys

if __name__ == "__main__":
    # Eğer terminalden argüman verilmişse onu kullan
    if len(sys.argv) > 1:
        VIDEO_PATH = sys.argv[1]
    else:
        # Terminalden verilmemişse varsayılan video yolu
        VIDEO_PATH = r"C:\Users\ZEKİ\Desktop\Yeni klasör\0706 (1).mp4" 
    
    # Modeli TensorRT motoru (.engine) olarak güncelledik (Maksimum performans için)
    MODEL_PATH = r"runs\detect\best (1).engine"
    
    run_mission(VIDEO_PATH, MODEL_PATH, headless=False)
