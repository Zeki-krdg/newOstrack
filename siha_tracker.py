import time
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
        # NOT: TensorRT motorları (.engine) 'export' edilirken hangi çözünürlükle oluşturulduysa
        # o çözünürlüğü ister. Sizin modeliniz 960 ile oluşturulduğu için imgsz=960 kullanıyoruz.
        results = self.yolo_model.predict(frame, conf=0.35, imgsz=960, verbose=False, half=True)
        
        current_detections = []
        for result in results:
            for box_data in result.boxes:
                box = box_data.xyxy[0].cpu().numpy()
                coords = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
                cx = (coords[0] + coords[2]) / 2
                cy = (coords[1] + coords[3]) / 2
                current_detections.append({'coords': coords, 'cx': cx, 'cy': cy})
                
        import math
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
                all_bboxes.append({"coords": det['coords'], "id": best_id})
                del self.active_tracks[best_id] # Başka bir tespit aynı ID'yi almasın
            else:
                # Eşleşme bulunamadı, yeni ardışık ID ata
                new_id = self.next_id
                self.next_id += 1
                new_active_tracks[new_id] = {'cx': det['cx'], 'cy': det['cy']}
                all_bboxes.append({"coords": det['coords'], "id": new_id})
                
        # Güncel track listesini kaydet (Eşleşmeyen eski trackler silinmiş oldu)
        self.active_tracks = new_active_tracks
                
        if len(all_bboxes) == 0:
            self.state = "NO_TARGET"
            self.locked_bbox = None
            self.lock_start_time = 0
            return self.state, self.locked_bbox, all_bboxes, yellow_box, 0.0
            
        # Hangi hedefin sarı kutuda olduğunu bul (ilk gireni seçiyoruz)
        target = None
        for item in all_bboxes:
            if self.is_inside(item["coords"], yellow_box):
                target = item
                break
                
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
            
        return self.state, self.locked_bbox, all_bboxes, yellow_box, elapsed
