import cv2
import threading
import time
from queue import Queue

class VideoStream:
    def __init__(self, src, queue_size=128):
        # Kaynağı başlat
        self.stream = cv2.VideoCapture(src)
        self.stopped = False
        self.Q = Queue(maxsize=queue_size)
        
        # İlk kareyi oku ve akışın başarılı olup olmadığını kontrol et
        self.grabbed, self.frame = self.stream.read()
        if not self.grabbed:
            print(f"[HATA] Video kaynağı açılamadı: {src}")
            self.stopped = True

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
