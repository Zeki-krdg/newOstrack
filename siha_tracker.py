import time
import math
import cv2
import numpy as np
from ultralytics import YOLO

class SihaTracker:
    def __init__(self, model_path, use_onnx=False):
        # Durumlar: NO_TARGET, DETECTED, LOCKING, LOCKED
        self.state = "NO_TARGET"
        self.locked_bbox = None
        
        # Zamanlayıcı değişkenleri
        self.lock_start_time = 0
        self.lock_duration = 4.0 # Saniye
        # Özel Tracker Değişkenleri
        self.active_tracks = {}
        self.next_id = 1
        
        # Optik Akış Değişkenleri
        self.prev_gray = None          # Önceki karenin gri görüntüsü
        self.all_bboxes_cache = []     # Son YOLO tespiti
        self.track_points = {}         # ID → noktalar (global koordinat)
        
        # Modeli Yükle
        print(f"[BİLGİ] YOLO Modeli Yükleniyor: {model_path}")
        self.yolo_model = YOLO(model_path, task='detect')
        
    def get_yellow_box(self, frame_w, frame_h):
        # Görseldeki Teknofest kuralı: Sağ-sol %25, alt-üst %10
        margin_x = int(frame_w * 0.25)
        margin_y = int(frame_h * 0.10)
        
        x1 = margin_x
        y1 = margin_y
        x2 = frame_w - margin_x
        y2 = frame_h - margin_y
        
        return (x1, y1, x2, y2)
        
    def is_inside(self, target_box, yellow_box):
        # target_box (YOLO): [x1, y1, x2, y2]
        # yellow_box: [x1, y1, x2, y2]
        tx1, ty1, tx2, ty2 = target_box
        yx1, yy1, yx2, yy2 = yellow_box
        
        # Hedef kutusu %100 sarı kutunun içinde mi?
        return (tx1 >= yx1 and ty1 >= yy1 and tx2 <= yx2 and ty2 <= yy2)

    def process_frame(self, frame):
        h, w, _ = frame.shape
        yellow_box = self.get_yellow_box(w, h)
        
        # YOLO ile sadece tespit yap (predict), takibi biz yapacağız
        # NOT: Mevcut TensorRT engine 960x960 ile oluşturulmuş, bu yüzden imgsz=960 zorunlu.
        # Jetson'da yeni engine oluşturulursa imgsz=640'a düşürülebilir (2.25x hız kazanımı).
        results = self.yolo_model.predict(
            frame, conf=0.4, imgsz=960, verbose=False, half=True,
            max_det=10, agnostic_nms=True
        )
        
        current_detections = []
        for result in results:
            # Tüm kutuları tek seferde CPU'ya çek (her döngüde ayrı ayrı değil)
            if len(result.boxes) > 0:
                all_boxes_np = result.boxes.xyxy.cpu().numpy()
                all_confs_np = result.boxes.conf.cpu().numpy()
                for i in range(len(all_boxes_np)):
                    box = all_boxes_np[i]
                    coords = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
                    cx = (coords[0] + coords[2]) / 2
                    cy = (coords[1] + coords[3]) / 2
                    conf = float(all_confs_np[i])
                    current_detections.append({'coords': coords, 'cx': cx, 'cy': cy, 'conf': conf})
                
        new_active_tracks = {}
        all_bboxes = []
        
        # Tespitleri mevcut track'ler ile eşleştir
        for det in current_detections:
            best_id = None
            best_dist = float('inf')
            
            for track_id, track_data in self.active_tracks.items():
                dist = math.hypot(det['cx'] - track_data['cx'], det['cy'] - track_data['cy'])
                if dist < 150 and dist < best_dist: # Maksimum kayma mesafesi (piksel)
                    best_id = track_id
                    best_dist = dist
                    
            if best_id is not None:
                # Eşleşme bulundu, ID'yi koru
                new_active_tracks[best_id] = {'cx': det['cx'], 'cy': det['cy']}
                all_bboxes.append({"coords": det['coords'], "id": best_id, "conf": det['conf']})
                del self.active_tracks[best_id] # Başka bir tespit aynı ID'yi almasın
            else:
                # Eşleşme bulunamadı, yeni ardışık ID ata
                new_id = self.next_id
                self.next_id += 1
                new_active_tracks[new_id] = {'cx': det['cx'], 'cy': det['cy']}
                all_bboxes.append({"coords": det['coords'], "id": new_id, "conf": det['conf']})
                
        # Güncel track listesini kaydet (Eşleşmeyen eski trackler silinmiş oldu)
        self.active_tracks = new_active_tracks
                
        if len(all_bboxes) == 0:
            self.state = "NO_TARGET"
            self.locked_bbox = None
            self.lock_start_time = 0
            return self.state, self.locked_bbox, all_bboxes, yellow_box, 0.0
            
        # Sarı kutu içindeki hedefler arasından YOLO güven skoru en yüksek olanı seç
        target = None
        best_conf = -1.0
        for item in all_bboxes:
            if self.is_inside(item["coords"], yellow_box):
                if item["conf"] > best_conf:
                    best_conf = item["conf"]
                    target = item
                
        if target is not None:
            # Hedef içerde
            t_coords = target["coords"]
            self.locked_bbox = (t_coords[0], t_coords[1], 
                                t_coords[2] - t_coords[0], 
                                t_coords[3] - t_coords[1],
                                target["id"])
                                
            if self.state in ["NO_TARGET", "DETECTED"]:
                # Yeni girdi, sayacı başlat
                self.state = "LOCKING"
                self.lock_start_time = time.time()
            elif self.state == "LOCKING":
                # Zaten içerde, süreyi kontrol et
                elapsed = time.time() - self.lock_start_time
                if elapsed >= self.lock_duration:
                    self.state = "LOCKED"
            elif self.state == "LOCKED":
                # Kilitlenme süresi çoktan doldu, kilitli kalmaya devam et
                pass
        else:
            # Hedefler bulundu ama hiçbiri Sarı Kutunun tam içinde değil
            self.state = "DETECTED"
            self.locked_bbox = None
            self.lock_start_time = 0 # Dışarı çıktığı an sayacı sıfırla
            
        elapsed = 0.0
        if self.state in ["LOCKING", "LOCKED"]:
            elapsed = time.time() - self.lock_start_time
        
        # Optik akış için mevcut durumu kaydet
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._extract_flow_points(curr_gray, all_bboxes)
        self.prev_gray = curr_gray
        self.all_bboxes_cache = list(all_bboxes)
            
        return self.state, self.locked_bbox, all_bboxes, yellow_box, elapsed

    def verify_lock(self, frame):
        """LOCKED durumunda YOLO ile kilitlenen alanı doğrula.
        Kilitli bbox üzerinde örtüşen bir tespit varsa True dönür,
        yoksa kilidi serbest bırakır ve False döndürür."""
        if self.locked_bbox is None:
            return False

        bx, by, bw, bh, _lid = self.locked_bbox
        locked_xyxy = [bx, by, bx + bw, by + bh]

        # Doğrulama için de aynı optimize parametreleri kullan
        results = self.yolo_model.predict(
            frame, conf=0.4, imgsz=960, verbose=False, half=True,
            max_det=10, agnostic_nms=True
        )

        for result in results:
            if len(result.boxes) > 0:
                all_boxes_np = result.boxes.xyxy.cpu().numpy()
                for i in range(len(all_boxes_np)):
                    box = all_boxes_np[i]
                    det_coords = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
                    if self._overlaps(det_coords, locked_xyxy, threshold=0.3):
                        return True  # Doğrulama başarılı, kilit geçerli

        # Hiçbir tespit örtüşmedi → kilidi serbest bırak
        self.state = "NO_TARGET"
        self.locked_bbox = None
        self.lock_start_time = 0
        return False

    def _overlaps(self, box1, box2, threshold=0.3):
        """IoU ≥ threshold ise iki kutu örtüşüyor sayılır."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return False  # Örtüşme yok

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return (intersection / union) >= threshold if union > 0 else False

    def _extract_flow_points(self, frame_gray, bboxes):
        """Her bbox içindeki Shi-Tomasi köşe noktalarını çıkart, global koordinatlara çevir."""
        self.track_points = {}
        for item in bboxes:
            x1, y1, x2, y2 = item['coords']
            # Bbox sınırı kontrolü (frame dışına taşmasın)
            x1c, y1c = max(x1, 0), max(y1, 0)
            roi = frame_gray[y1c:y2, x1c:x2]
            if roi.size == 0:
                continue
            pts = cv2.goodFeaturesToTrack(
                roi, maxCorners=20, qualityLevel=0.3,
                minDistance=7, blockSize=7
            )
            if pts is not None:
                # Global frame koordinatlarına çevir
                pts[:, 0, 0] += x1c
                pts[:, 0, 1] += y1c
                self.track_points[item['id']] = pts

    def update_with_flow(self, frame):
        """YOLO çalışmadığı karelerde LK optik akış ile bbox'ları güncelle."""
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Önceki kare yoksa sadece cache'i döndür
        if self.prev_gray is None or not self.all_bboxes_cache:
            self.prev_gray = curr_gray
            return list(self.all_bboxes_cache)

        lk_params = dict(
            winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        updated_bboxes = []
        for item in self.all_bboxes_cache:
            track_id = item['id']
            x1, y1, x2, y2 = item['coords']

            if track_id in self.track_points and self.track_points[track_id] is not None:
                pts = self.track_points[track_id]
                new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, curr_gray, pts, None, **lk_params
                )

                if new_pts is not None and status is not None:
                    good_old = pts[status.ravel() == 1]
                    good_new = new_pts[status.ravel() == 1]

                    if len(good_new) >= 3:  # En az 3 nokta şart
                        dx = int(np.median(good_new[:, 0, 0] - good_old[:, 0, 0]))
                        dy = int(np.median(good_new[:, 0, 1] - good_old[:, 0, 1]))

                        new_coords = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
                        self.track_points[track_id] = good_new.reshape(-1, 1, 2)

                        new_item = dict(item)
                        new_item['coords'] = new_coords
                        updated_bboxes.append(new_item)

                        # Kilitli hedefin bbox'unu da güncelle
                        if self.locked_bbox is not None and self.locked_bbox[4] == track_id:
                            bw = new_coords[2] - new_coords[0]
                            bh = new_coords[3] - new_coords[1]
                            self.locked_bbox = (new_coords[0], new_coords[1], bw, bh, track_id)
                        continue

            # Optik akış başarısız → eski koordinatları koru
            updated_bboxes.append(item)

        self.all_bboxes_cache = updated_bboxes
        self.prev_gray = curr_gray
        return updated_bboxes
