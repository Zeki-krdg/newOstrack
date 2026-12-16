import math
import os
import threading
import time
from pathlib import Path
from queue import Empty, Full, Queue

# pyrefly: ignore[missing-import]
import cv2


def _opencv_has_gstreamer():
    """OpenCV derlemesinde GStreamer desteğinin aktif olup olmadığını kontrol eder."""
    try:
        info = cv2.getBuildInformation()
    except Exception:
        return False
    for line in info.splitlines():
        if "GStreamer:" in line:
            return "YES" in line.upper()
    return False


class VideoStream:
    """Asenkron video/kamera okuyucu.

    - Canlı akışlarda (kamera, RTSP, UDP) yalnızca **en güncel kare** tutulur
      (kuyruk birikmesi ve saniyelerce gecikme önlenir).
    - Video dosyalarında hiçbir kare atlanmaması için sınırlı FIFO kuyruğu kullanılır.
    - Her kareye kararlı bir zaman damgası (dosyada ``frame_idx / fps``,
      canlı akışta ``time.monotonic()``) ve kare indeksi eklenir.
    """

    def __init__(self, src, queue_size=32, live=None, fallback_fps=30.0):
        if isinstance(src, Path):
            src = str(src)

        self.src = src
        self.is_file = isinstance(src, str) and os.path.isfile(src)
        if live is None:
            self.is_live = not self.is_file
        else:
            self.is_live = bool(live)

        self.stream = self._open_source(src, is_file=self.is_file, is_live=self.is_live)
        self.stopped = False
        self._thread = None
        self.dropped_frames = 0
        self._frame_idx = 0

        # Dosya modu için kuyruk, canlı mod için tek-yuvalı (latest-frame) tampon
        self.Q = Queue(maxsize=max(1, int(queue_size)))
        self._lock = threading.Lock()
        self._has_frame = threading.Event()
        self._latest_item = None

        raw_fps = float(self.stream.get(cv2.CAP_PROP_FPS) or 0.0) if self.stream.isOpened() else 0.0
        if not math.isfinite(raw_fps) or raw_fps < 1.0 or raw_fps > 240.0:
            self.fps = float(fallback_fps)
        else:
            self.fps = raw_fps

        self.width = 0
        self.height = 0
        self.grabbed = False
        self.frame = None

        if self.stream.isOpened():
            grabbed, frame = self.stream.read()
            ts = 0.0 if not self.is_live else time.monotonic()
            if grabbed and frame is not None:
                self.grabbed = True
                self.frame = frame
                self.height, self.width = frame.shape[:2]
                # İlk kareyi (frame 0) kaybetmeden tampona koy
                self._push_item((frame, ts, 0))
                self._frame_idx = 1
            else:
                print(f"[HATA] Video kaynağı okunamadı: {src}")
                self.stopped = True
        else:
            print(f"[HATA] Video kaynağı açılamadı: {src}")
            self.stopped = True

        mode_str = "CANLI (en güncel kare)" if self.is_live else f"DOSYA (kuyruk={self.Q.maxsize})"
        if not self.stopped:
            print(f"[BİLGİ] VideoStream hazır: {self.width}x{self.height} @ {self.fps:.2f} FPS | Mod: {mode_str}")

    def _open_source(self, src, is_file=False, is_live=False):
        """Jetson'da GStreamer HW decode dener; başarısızsa standart OpenCV ile açar."""
        has_gst = _opencv_has_gstreamer()

        if has_gst and is_file:
            gst_pipeline = (
                f'filesrc location="{src}" ! qtdemux ! h264parse ! '
                "nvv4l2decoder ! nvvidconv ! "
                "video/x-raw, format=BGRx ! videoconvert ! "
                "video/x-raw, format=BGR ! appsink drop=0 sync=false"
            )
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                print("[BİLGİ] GStreamer HW decode aktif (dosya / nvv4l2decoder)")
                return cap
            cap.release()
        elif has_gst and isinstance(src, str) and src.lower().startswith("rtsp://"):
            gst_pipeline = (
                f'rtspsrc location="{src}" latency=0 ! rtph264depay ! h264parse ! '
                "nvv4l2decoder ! nvvidconv ! "
                "video/x-raw, format=BGRx ! videoconvert ! "
                "video/x-raw, format=BGR ! appsink drop=1 max-buffers=1 sync=false"
            )
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                print("[BİLGİ] GStreamer HW decode aktif (RTSP / düşük gecikme)")
                return cap
            cap.release()

        cap = cv2.VideoCapture(src)
        if is_live and cap.isOpened():
            # Backend tamponunu 1 karede tut (kamera/RTSP gecikmesini düşürür)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _push_item(self, item):
        if self.is_live:
            with self._lock:
                if self._latest_item is not None:
                    self.dropped_frames += 1
                self._latest_item = item
                self._has_frame.set()
        else:
            while not self.stopped:
                try:
                    self.Q.put(item, timeout=0.05)
                    return
                except Full:
                    continue

    def start(self):
        """Kareleri arka planda okuyan iş parçacığını başlatır."""
        if not self.stopped and self._thread is None:
            self._thread = threading.Thread(target=self.update, name="VideoStreamReader", daemon=True)
            self._thread.start()
        return self

    def update(self):
        """Sonsuz döngüde kare okur."""
        while not self.stopped:
            if not self.is_live and self.Q.full():
                time.sleep(0.005)
                continue

            grabbed, frame = self.stream.read()
            if not grabbed or frame is None:
                self.stopped = True
                self._has_frame.set()
                return

            idx = self._frame_idx
            self._frame_idx += 1
            ts = time.monotonic() if self.is_live else (idx / self.fps)
            self._push_item((frame, ts, idx))

    def read_with_meta(self, timeout=0.05):
        """Sıradaki (veya canlı modda en güncel) kareyi zaman damgasıyla döndürür.

        Returns:
            tuple: ``(grabbed, frame, timestamp_sec, frame_idx)``
        """
        if self.is_live:
            if not self._has_frame.wait(timeout=timeout):
                return False, None, 0.0, -1
            with self._lock:
                item = self._latest_item
                self._latest_item = None
                self._has_frame.clear()
            if item is None:
                return False, None, 0.0, -1
            return True, item[0], item[1], item[2]

        try:
            frame, ts, idx = self.Q.get(timeout=timeout)
            return True, frame, ts, idx
        except Empty:
            return False, None, 0.0, -1

    def read(self):
        """Geriye dönük uyumlu okuma arayüzü: ``(grabbed, frame)``."""
        grabbed, frame, _ts, _idx = self.read_with_meta(timeout=0.02)
        return grabbed, frame

    def more(self):
        """Tamponda işlenecek kare varsa veya akış sürüyorsa True döndürür."""
        if self.is_live:
            return self._has_frame.is_set() or not self.stopped
        return (not self.Q.empty()) or (not self.stopped)

    def stop(self):
        """Akışı ve okuyucu iş parçacığını güvenli biçimde kapatır."""
        self.stopped = True
        self._has_frame.set()
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)
        try:
            self.stream.release()
        except Exception:
            pass
