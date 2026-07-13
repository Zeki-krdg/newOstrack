import cv2
import threading
import time
import os
from queue import Queue

class VideoStream:
    def __init__(self, src, queue_size=128):
        # Kaynağı başlat — Jetson'da GStreamer HW decode dene, olmazsa normal aç
        self.stream = self._open_source(src)
        self.stopped = False
        self.Q = Queue(maxsize=queue_size)
        
        # İlk kareyi oku ve akışın başarılı olup olmadığını kontrol et
        self.grabbed, self.frame = self.stream.read()
        if not self.grabbed:
            print(f"[HATA] Video kaynağı açılamadı: {src}")
            self.stopped = True

    def _open_source(self, src):
        """Jetson'da GStreamer HW decode pipeline'ı dener, başarısız olursa normal açar."""
        # Sadece dosya yolları için GStreamer dene (kamera değil)
        if isinstance(src, str) and os.path.isfile(src):
            # GStreamer pipeline — nvv4l2decoder ile donanımsal H264/H265 decode
            gst_pipeline = (
                f'filesrc location="{src}" ! qtdemux ! h264parse ! '
                'nvv4l2decoder ! nvvidconv ! '
                'video/x-raw, format=BGRx ! videoconvert ! '
                'video/x-raw, format=BGR ! appsink drop=1'
            )
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                print("[BİLGİ] GStreamer HW decode aktif (nvv4l2decoder)")
                return cap
            else:
                print("[BİLGİ] GStreamer kullanılamıyor, normal decode kullanılıyor")
                cap.release()
        
        # Fallback: Standart OpenCV decode (CPU)
        return cv2.VideoCapture(src)

    def start(self):
        # Kareleri kuyruğa doldurmak için thread başlat
        if not self.stopped:
            t = threading.Thread(target=self.update, args=())
            t.daemon = True
            t.start()
        return self

    def update(self):
        # Sonsuz döngüde frame oku
        while True:
            if self.stopped:
                return
            
            if not self.Q.full():
                grabbed, frame = self.stream.read()
                
                # Video bittiyse dur
                if not grabbed:
                    self.stopped = True
                    return
                
                # Frame'i kuyruğa ekle
                self.Q.put(frame)
            else:
                # Kuyruk doluysa bekle
                time.sleep(0.01)

    def read(self):
        # Kuyruktan sıradaki frame'i dön
        if not self.Q.empty():
            return True, self.Q.get()
        return False, None

    def more(self):
        # Kuyrukta frame var mı veya video hala devam ediyor mu
        return self.Q.qsize() > 0 or not self.stopped

    def stop(self):
        # Akışı durdur
        self.stopped = True
        self.stream.release()
