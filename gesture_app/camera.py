"""摄像头后台线程：主线程打开VideoCapture，子线程只读取帧，规避opencv5.0子线程打开摄像头bug"""
import threading
import time
import cv2
from .recognizer import HandGestureRecognizer

class CameraWorker:
    def __init__(self, frame_callback, status_callback, camera_index=0):
        self.frame_callback = frame_callback
        self.status_callback = status_callback
        self.camera_index = camera_index
        self._stop_event = threading.Event()
        self._thread = None
        self.capture = None
        self.recognizer = None
        self._started = False

    def open_camera_on_main(self):
        # 【重点】这个函数必须在GUI主线程调用！！！
        backends = [
            ("DirectShow", cv2.CAP_DSHOW),
            ("Media Foundation", cv2.CAP_MSMF),
            ("自动后端", cv2.CAP_ANY)
        ]
        indexes = [0, 1, 2, 3, 4]
        opened_device = False
        for index in indexes:
            for backend_name, backend in backends:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    opened_device = True
                    ok, frame = False, None
                    for _ in range(10):
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            break
                        time.sleep(0.1)
                    if ok and frame is not None:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        self.capture = cap
                        self.status_callback(f"摄像头已连接（设备 {index}，{backend_name}）")
                        return True
                    cap.release()
        if opened_device:
            self.status_callback(
                "ERROR:摄像头已打开但无法读取画面；请关闭其他正在使用摄像头的程序后重试"
            )
        else:
            self.status_callback(
                "ERROR:无法打开摄像头（已检查设备 0-4）；请确认设备未被其他程序占用"
            )
        return False

    def start(self):
        if self.capture is None:
            self.status_callback("ERROR:请先调用open_camera_on_main()")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self.recognizer = HandGestureRecognizer()
            self._started = True
            self.status_callback("摄像头已启动，正在识别")
            while not self._stop_event.is_set():
                capture = self.capture
                if capture is None:
                    break
                ok, frame = capture.read()
                if not ok or frame is None:
                    self.status_callback("ERROR:摄像头画面读取失败")
                    break
                frame = cv2.resize(frame, (960, 540))
                frame = cv2.flip(frame, 1)
                processed, gestures, hand_count = self.recognizer.process(frame)
                self.frame_callback(processed, gestures, hand_count)
        except Exception as exc:
            self.status_callback(f"ERROR:识别失败：{type(exc).__name__}: {exc}")
        finally:
            if self.recognizer:
                try:
                    self.recognizer.close()
                except Exception:
                    pass
                self.recognizer = None
            # 无论正常停止还是读取异常，都确保摄像头句柄释放。
            capture, self.capture = self.capture, None
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            if self._started and self._stop_event.is_set():
                self.status_callback("摄像头已停止")
            self._started = False

    def stop(self):
        self._stop_event.set()
        # 在 join 前释放 VideoCapture，避免 read() 阻塞导致线程无法及时退出。
        capture, self.capture = self.capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
