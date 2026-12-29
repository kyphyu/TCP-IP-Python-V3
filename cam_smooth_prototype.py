"""
cam_smooth_prototype.py
-----------------------
Standalone camera + tracking prototype. No robot arm involved.

Goals:
  * silky live feed (threaded reader, latest-wins, no old-frame lag)
  * fast colour detection on half-res, mapped back to full-res
  * alpha-beta tracker: smooths jitter, predicts ahead of latency
  * distance-based speed ramp (mock): far = fast, near = slow

Controls:
  click object   = teach colour
  q / Esc        = quit
  s              = save snapshot
  r              = reset tracker + colour
"""

import time
import math
from collections import deque
import threading

import cv2
import numpy as np

# ---------------- settings ----------------
CAMERA_INDEX = 0          # change with camtest.py if needed
FRAME_W, FRAME_H = 640, 480
CAM_FPS = 30
DETECT_SCALE = 0.5        # detect on 320x240, then scale centres back up
MIN_AREA_SMALL = 40       # ~150 px at full res (area scales by 4)
FOLLOW_DEADBAND_PX = 15   # ignore jitter smaller than this (full-res px)
ALPHA = 0.6               # tracker position gain
BETA = 0.15               # tracker velocity gain
PREDICT_TAU = 0.10        # seconds to lead the object (camera + command latency)
PIXELS_PER_MM = 3.0       # fake scale for mock mm/s (set after real calibration)
SPEED_MIN, SPEED_MAX = 10, 90   # mock mm/s
SPEED_D0 = 60             # mm at which speed is ~63% of max
MAX_STEP_MM = 40          # safety cap per cycle

TRAIL_LEN = 60


# ---------------- camera ----------------
class Camera:
    """Threaded reader: keeps only the newest frame, never blocks on old ones."""
    def __init__(self, index, w, h, fps):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        # force MJPG + fixed size + fps; Logitech cams often jump from ~10 to ~30 fps
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        try:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # 0.25 = manual on many DSShow cams
        except Exception:
            pass
        try:
            self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        except Exception:
            pass

        self._lock = threading.Lock()
        self._latest = None
        self._count = 0
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._latest = frame
                    self._count += 1
            else:
                time.sleep(0.005)

    def read(self):
        """Non-blocking latest frame. Returns (ok, bgr, count)."""
        with self._lock:
            if self._latest is None:
                return False, None, self._count
            return True, self._latest, self._count

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join()
        self.cap.release()


# ---------------- colour finder ----------------
class ColourFinder:
    """Click to teach HSV. Finds biggest matching blob near the last position."""
    def __init__(self):
        self.hsv = None
        self.last_xy = None

    def learn(self, bgr, x, y):
        x = int(x); y = int(y)
        h, w = bgr.shape[:2]
        patch = bgr[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        if patch.size == 0:
            return
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
        idx = int(np.argmax(hsv[:, 1]))     # most saturated pixel in the patch
        self.hsv = hsv[idx]
        self.last_xy = np.array([x, y], float)
        print(f"  learned colour HSV=({self.hsv[0]:.0f},{self.hsv[1]:.0f},{self.hsv[2]:.0f}) at ({x},{y})")

    def find(self, bgr):
        if self.hsv is None:
            return None
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE)
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV).astype(int)

        hh, ss, vv = self.hsv
        hue_err = np.abs((hsv[..., 0] - hh + 90) % 180 - 90)   # hue circle wraparound
        match = (
            (hue_err < 10)
            & (hsv[..., 1] > max(40, 0.55 * ss))
            & (hsv[..., 2] > max(40, 0.4 * vv))
        )
        mask = match.astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        best = None
        best_score = -1.0
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < MIN_AREA_SMALL:
                continue
            # scale small-res centre back to full-res
            cx = cents[i, 0] / DETECT_SCALE
            cy = cents[i, 1] / DETECT_SCALE
            score = area if self.last_xy is None else area / (
                1.0 + (np.hypot(cx - self.last_xy[0], cy - self.last_xy[1]) / 80.0) ** 2
            )
            if score > best_score:
                best_score = score
                best = (cx, cy, float(area))

        if best is not None:
            self.last_xy = np.array(best[:2], float)
        return best   # (cx, cy, area) in full-res pixels, or None


# ---------------- alpha-beta tracker ----------------
class AlphaBetaTracker:
    """pos and vel estimate. predict() leads by tau to compensate latency."""
    def __init__(self, alpha=ALPHA, beta=BETA):
        self.alpha = alpha
        self.beta = beta
        self.pos = None
        self.vel = np.zeros(2)
        self.t_last = None

    def update(self, meas, t):
        meas = np.array(meas, float)
        if self.pos is None:
            self.pos = meas.copy()
            self.t_last = t
            return self.pos.copy(), self.vel.copy()

        dt = max(1e-3, t - self.t_last)
        pred = self.pos + self.vel * dt
        resid = meas - pred
        self.pos = pred + self.alpha * resid
        self.vel = self.vel + (self.beta / dt) * resid
        self.t_last = t
        return self.pos.copy(), self.vel.copy()

    def predict(self, tau):
        if self.pos is None:
            return None
        return self.pos + self.vel * tau


# ---------------- helpers ----------------
def speed_ramp(d_mm):
    """mock mm/s: slow near target, fast far away, tanh shape"""
    return SPEED_MIN + (SPEED_MAX - SPEED_MIN) * math.tanh(d_mm / SPEED_D0)


def draw_cross(img, c, color, size=12, thickness=2):
    x, y = int(c[0]), int(c[1])
    cv2.line(img, (x - size, y), (x + size, y), color, thickness)
    cv2.line(img, (x, y - size), (x, y + size), color, thickness)


def put_text(img, text, org, color=(0, 255, 0), scale=0.6, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# ---------------- main ----------------
def main():
    cam = Camera(CAMERA_INDEX, FRAME_W, FRAME_H, CAM_FPS)
    cam.start()
    finder = ColourFinder()
    tracker = AlphaBetaTracker()
    trail = deque(maxlen=TRAIL_LEN)
    fps_times = deque(maxlen=30)

    title = "smooth cam prototype (click object, q = quit)"
    cv2.namedWindow(title)

    frame_holder = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            finder.learn(frame_holder[0], x, y)

    cv2.setMouseCallback(title, on_mouse)

    print("  controls: click object to teach colour  |  q quit  |  s save  |  r reset")
    try:
        while True:
            t0 = time.perf_counter()
            ok, frame, count = cam.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            frame_holder[0] = frame

            h, w = frame.shape[:2]
            target = np.array([w / 2, h / 2], float)

            meas = finder.find(frame)
            t_now = time.perf_counter()

            if meas is not None:
                pos, vel = tracker.update((meas[0], meas[1]), t_now)
                pred = tracker.predict(PREDICT_TAU)
                trail.append((int(pos[0]), int(pos[1])))
            else:
                pos = vel = pred = None

            # error & mock speed (use predicted position so we LEAD the object)
            ref = pred if pred is not None else (pos if pos is not None else target)
            err_vec = target - ref
            err_px = float(np.hypot(*err_vec))
            d_mm = err_px / PIXELS_PER_MM
            mock_speed = speed_ramp(d_mm) if err_px > FOLLOW_DEADBAND_PX else 0.0

            # ---- draw ----
            view = frame.copy()
            draw_cross(view, target, (255, 255, 255), size=14, thickness=2)
            cv2.circle(view, (int(target[0]), int(target[1])), 3, (255, 255, 255), -1)

            if meas is not None:
                cv2.circle(view, (int(meas[0]), int(meas[1])), 6, (0, 255, 0), 2)
                cv2.circle(view, (int(meas[0]), int(meas[1])), 2, (0, 255, 0), -1)
            if pos is not None:
                cv2.circle(view, (int(pos[0]), int(pos[1])), 5, (0, 200, 255), 2)
            if pred is not None:
                cv2.circle(view, (int(pred[0]), int(pred[1])), 8, (0, 255, 255), 2)
                cv2.circle(view, (int(pred[0]), int(pred[1])), 2, (0, 255, 255), -1)

            pts = list(trail)
            for i in range(1, len(pts)):
                cv2.line(view, pts[i - 1], pts[i], (80, 80, 80), 1)

            if ref is not None:
                cv2.line(view, (int(ref[0]), int(ref[1])), (int(target[0]), int(target[1])), (0, 0, 255), 1)

            dt_loop = time.perf_counter() - t0
            fps_times.append(dt_loop)
            fps = 1.0 / (sum(fps_times) / len(fps_times)) if fps_times else 0.0

            status = "tracking" if meas is not None else "no object"
            put_text(view, f"fps {fps:5.1f}  loop {dt_loop * 1000:4.1f} ms  {status}", (10, 28), (0, 255, 0))
            put_text(view, f"error {err_px:6.1f} px  ~{d_mm:5.1f} mm  mock {mock_speed:5.1f} mm/s", (10, 52), (0, 200, 255))
            if finder.hsv is not None:
                put_text(view, f"HSV ({finder.hsv[0]:.0f},{finder.hsv[1]:.0f},{finder.hsv[2]:.0f})", (10, 76), (200, 200, 0))
            if vel is not None:
                put_text(view, f"vel ({vel[0]:6.1f},{vel[1]:6.1f}) px/s", (10, 100), (255, 180, 0))

            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                name = time.strftime("snapshot_%Y%m%d_%H%M%S.png")
                cv2.imwrite(name, view)
                print("  saved", name)
            elif key == ord("r"):
                finder.hsv = None
                finder.last_xy = None
                tracker.pos = None
                tracker.vel = np.zeros(2)
                tracker.t_last = None
                trail.clear()
                print("  reset")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()