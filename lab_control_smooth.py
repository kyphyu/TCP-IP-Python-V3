"""
lab_control_smooth.py
---------------------------
Self-contained smooth camera + ServoP streaming follow for the Dobot CR3.

Architecture
------------
* Camera thread  : threaded reader, latest-wins frame, half-res colour detect,
  MJPG + locked exposure (no choppy feed).
* Control thread : ServoP streaming loop at ~20 Hz. Reads latest target from a
  thread-safe slot, computes an error-dependent step (far = fast, near = slow),
  clamps to corner box + table clearance, and sends ServoP(x,y,z,a,b,c) so the
  controller blends motion continuously. Never blocks the video feed.
* Main thread    : display + keys.

No mapping required: tune MM_PER_PIXEL live with + / -.

Controls
--------
  click object   = teach colour
  q / Esc        = quit
  s              = save snapshot
  r              = reset tracker + colour
  d              = toggle dry / live (starts dry)
  c              = recenter home to current pose
  + / -          = adjust mm-per-pixel scale live

Signs
-----
Flip X_SIGN / Y_SIGN at the top if the arm chases the wrong direction.
"""

import csv
import json
import logging
import math
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# ---------- robot layer (module import only; this script runs standalone) ----------
from lab_control_concise import (
    Robot,
    RobotError,
    Refused,
    check_table,
    numbers,
    TOOL,
    POSES_FILE,
    load_poses,
    CAMERA_INDEX,
)

log = logging.getLogger("smooth_servo")

# ---------- tuning ----------
DETECT_SCALE = 0.5
MIN_AREA_SMALL = 40
ALPHA = 0.6
BETA = 0.15
PREDICT_TAU = 0.08            # seconds to lead the object
DEFAULT_MM_PER_PIXEL = 0.35   # tune live with + / -
FOLLOW_DEADBAND_PX = 15
CYCLE_TIME = 0.05             # ServoP stream period (~20 Hz)
V_MAX_MM_S = 150.0            # max approach speed (mm/s)
V_MIN_MM_S = 8.0              # creep speed when close
SPEED_D0 = 40.0               # mm for tanh shaping
MAX_STEP_PER_CYCLE = 12.0     # hard safety cap per stream tick (mm)
STALE_TARGET_S = 0.5
LOST_TIMEOUT_S = 2.0
CAM_W, CAM_H, CAM_FPS = 640, 480, 30

# Flip these to -1 if the arm chases the wrong direction in x / y
X_SIGN = 1.0
Y_SIGN = 1.0

# ---------- command slot (thread-safe, latest-wins) ----------
class CommandSlot:
    def __init__(self):
        self._lock = threading.Lock()
        self._target = None   # np.array([x, y]) or None
        self._ts = 0.0

    def put(self, target):
        with self._lock:
            self._target = None if target is None else np.array(target, float).copy()
            self._ts = time.perf_counter()

    def get(self):
        with self._lock:
            if self._target is None:
                return None, 0.0
            return self._target.copy(), self._ts

    def clear(self):
        with self._lock:
            self._target = None

# ---------- camera ----------
class Cam:
    def __init__(self, index, w, h, fps):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RobotError(f"cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        try:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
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
        with self._lock:
            if self._latest is None:
                return False, None, self._count
            return True, self._latest.copy(), self._count

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join()
        self.cap.release()

# ---------- colour finder ----------
class ColourFinder:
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
        idx = int(np.argmax(hsv[:, 1]))
        self.hsv = hsv[idx]
        self.last_xy = np.array([x, y], float)
        log.info("learned HSV=(%.0f,%.0f,%.0f) at (%d,%d)", *self.hsv, x, y)

    def find(self, bgr):
        if self.hsv is None:
            return None
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE)
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV).astype(int)

        hh, ss, vv = self.hsv
        hue_err = np.abs((hsv[..., 0] - hh + 90) % 180 - 90)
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
            cx = cents[i, 0] / DETECT_SCALE
            cy = cents[i, 1] / DETECT_SCALE
            score = area if self.last_xy is None else area / (
                1.0 + (math.hypot(cx - self.last_xy[0], cy - self.last_xy[1]) / 80.0) ** 2
            )
            if score > best_score:
                best_score = score
                best = (cx, cy, float(area))

        if best is not None:
            self.last_xy = np.array(best[:2], float)
        return best  # (cx, cy, area) full-res pixels, or None

# ---------- alpha-beta tracker ----------
class AlphaBetaTracker:
    def __init__(self, alpha=ALPHA, beta=BETA):
        self.alpha = alpha
        self.beta = beta
        self.pos = None
        self.vel = np.zeros(2)
        self._t = None

    def update(self, meas, t):
        meas = np.array(meas, float)
        if self.pos is None:
            self.pos = meas.copy()
            self._t = t
            return self.pos.copy(), self.vel.copy()
        dt = max(1e-3, t - self._t)
        pred = self.pos + self.vel * dt
        resid = meas - pred
        self.pos = pred + self.alpha * resid
        self.vel = self.vel + (self.beta / dt) * resid
        self._t = t
        return self.pos.copy(), self.vel.copy()

    def predict(self, tau):
        if self.pos is None:
            return None
        return self.pos + self.vel * tau

# ---------- helpers ----------
def speed_ramp_mm_s(d_mm):
    """tanh ramp: far = fast, near = slow (mm/s)"""
    return V_MIN_MM_S + (V_MAX_MM_S - V_MIN_MM_S) * math.tanh(d_mm / SPEED_D0)

def draw_cross(img, c, color, size=12, thickness=2):
    x, y = int(c[0]), int(c[1])
    cv2.line(img, (x - size, y), (x + size, y), color, thickness)
    cv2.line(img, (x, y - size), (x, y + size), color, thickness)

def put_text(img, text, org, color=(0, 255, 0), scale=0.6, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

# ---------- ServoP streaming control thread ----------
def servo_stream_loop(robot, slot, mm_per_px, low, high, tool_length, dry, stop_event):
    """Continuous Cartesian streaming loop. Sends ServoP every CYCLE_TIME."""
    last_send = 0.0
    lost_since = None
    stream_mode = "HOLD"

    log.info("servo stream loop started (dry=%s)", dry)
    while not stop_event.is_set():
        target_xy, ts = slot.get()
        now = time.perf_counter()

        # --- determine if we have a fresh target ---
        fresh = target_xy is not None and (now - ts) <= STALE_TARGET_S
        if not fresh:
            if target_xy is None and lost_since is None:
                lost_since = now
            elif target_xy is None and lost_since is not None and now - lost_since > LOST_TIMEOUT_S:
                if stream_mode != "LOST":
                    log.info("object lost too long, holding last pose")
                    stream_mode = "LOST"
            time.sleep(0.01)
            # still pump a hold pose so the controller doesn't starve
            try:
                if robot.mode() == 5:
                    cur = np.array(robot.pose())
                    if not dry:
                        cmd = f"ServoP({numbers(cur)})"
                        code, _ = robot.motion.send(cmd)
                        if code != "0":
                            log.warning("hold ServoP rejected: %s", code)
            except Exception:
                pass
            continue
        lost_since = None
        stream_mode = "TRACK"

        # --- cycle timing guard ---
        if now - last_send < CYCLE_TIME:
            time.sleep(0.002)
            continue

        try:
            if robot.mode() != 5:
                time.sleep(0.02)
                continue

            cur = np.array(robot.pose())
            dx = target_xy[0] - cur[0]
            dy = target_xy[1] - cur[1]
            dist = math.hypot(dx, dy)

            deadband_mm = FOLLOW_DEADBAND_PX * mm_per_px
            if dist < deadband_mm:
                # hold in place (still stream current pose)
                if not dry:
                    cmd = f"ServoP({numbers(cur)})"
                    code, _ = robot.motion.send(cmd)
                    if code != "0":
                        log.warning("hold ServoP rejected: %s", code)
                last_send = now
                continue

            # desired velocity from distance ramp
            v = speed_ramp_mm_s(dist)
            step = min(dist, v * CYCLE_TIME, MAX_STEP_PER_CYCLE)
            if step < 0.5:
                step = 0.5

            ux, uy = dx / dist, dy / dist
            step_x = ux * step
            step_y = uy * step

            target = cur.copy()
            target[0] = cur[0] + step_x
            target[1] = cur[1] + step_y
            target[2:] = cur[2:]   # keep z, rx, ry, rz

            # corner box clamp
            if low is not None and high is not None:
                target[0] = min(max(target[0], low[0]), high[0])
                target[1] = min(max(target[1], low[1]), high[1])

            dx = target[0] - cur[0]
            dy = target[1] - cur[1]
            dist = math.hypot(dx, dy)
            if dist < 0.5:
                continue

            # table clearance
            check_table([cur, target], tool_length)

            if not dry:
                cmd = f"ServoP({numbers(target)})"
                code, _ = robot.motion.send(cmd)
                if code != "0":
                    log.warning("ServoP rejected: %s", code)
            else:
                log.info("dry servo step x %+5.1f y %+5.1f mm  dist %4.1f mm  v %4.0f mm/s",
                         step_x, step_y, dist, v)

            last_send = now

        except Refused as e:
            log.warning("refused: %s", e)
        except RobotError as e:
            log.warning("robot error: %s", e)
        except Exception:
            log.exception("servo stream error")

        # --- sleep to hold cycle time ---
        elapsed = time.perf_counter() - now
        if elapsed < CYCLE_TIME:
            time.sleep(CYCLE_TIME - elapsed)

    log.info("servo stream loop stopped")

# ---------- main ----------
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    robot = Robot()
    print("  connecting ...")
    robot.connect()
    print("  enabling ...")
    robot.on()
    print("  ready. speed", robot.speed, "%")

    # ---- scale + optional corner box (poses.json only if present) ----
    poses = load_poses()
    cam_map = poses.get("_cam")
    mm_per_px = DEFAULT_MM_PER_PIXEL
    if cam_map and "A" in cam_map:
        A = np.array(cam_map["A"], float)
        s = np.linalg.svd(A, compute_uv=False)
        px_per_mm = float(s.mean())
        mm_per_px = 1.0 / px_per_mm
        print(f"  scale from _cam mapping: {mm_per_px:.4f} mm/px")
    else:
        print(f"  no _cam mapping. using default {mm_per_px:.4f} mm/px — tune with + / -")

    low = high = None
    if all(f"corner{i}" in poses for i in range(1, 5)):
        corners = np.array([robot.pose(poses[f"corner{i}"]["joints"])[:2] for i in range(1, 5)])
        low, high = corners.min(axis=0), corners.max(axis=0)
        print(f"  corner box: x {low[0]:.0f}..{high[0]:.0f}, y {low[1]:.0f}..{high[1]:.0f}")
    else:
        print("  no corners saved: corner box disabled (table check still active)")

    home = np.array(robot.pose())
    print(f"  home pose: x {home[0]:.1f} y {home[1]:.1f} z {home[2]:.1f}")

    dry = True
    slot = CommandSlot()
    stop_event = threading.Event()

    ctrl = threading.Thread(
        target=servo_stream_loop,
        args=(robot, slot, mm_per_px, low, high, robot.tool_length, dry, stop_event),
        daemon=True,
    )
    ctrl.start()

    cam = Cam(CAMERA_INDEX, CAM_W, CAM_H, CAM_FPS)
    cam.start()

    finder = ColourFinder()
    tracker = AlphaBetaTracker()
    trail = deque(maxlen=60)
    fps_times = deque(maxlen=30)

    title = ("smooth ServoP follow | click object | q quit | s save | r reset | "
             "d dry/live | c home | + - scale")
    cv2.namedWindow(title)
    frame_holder = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            finder.learn(frame_holder[0], x, y)

    cv2.setMouseCallback(title, on_mouse)

    print("  controls: click object to teach colour")
    print("            q quit   |   s save   |   r reset   |   d toggle dry/live")
    print("            c recenter home   |   + - adjust mm-per-pixel")

    try:
        while True:
            t0 = time.perf_counter()
            ok, frame, count = cam.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            frame_holder[0] = frame

            h, w = frame.shape[:2]
            centre = np.array([w / 2, h / 2], float)

            meas = finder.find(frame)
            t_now = time.perf_counter()

            if meas is not None:
                pos, vel = tracker.update((meas[0], meas[1]), t_now)
                pred = tracker.predict(PREDICT_TAU)
                trail.append((int(pos[0]), int(pos[1])))
            else:
                pos = vel = pred = None

            ref = pred if pred is not None else (pos if pos is not None else centre)
            err_vec = centre - ref
            dist_px = float(math.hypot(*err_vec))
            dist_mm = dist_px * mm_per_px
            mv_speed = speed_ramp_mm_s(dist_mm) if dist_px > FOLLOW_DEADBAND_PX else 0.0

            # target in robot base frame = home + pixel offset converted to mm
            move_mm = np.array([err_vec[0] * X_SIGN, err_vec[1] * Y_SIGN]) * mm_per_px
            target_xy = np.array([home[0] + move_mm[0], home[1] + move_mm[1]])
            slot.put(target_xy)

            # ---- draw ----
            view = frame.copy()
            draw_cross(view, centre, (255, 255, 255), size=14, thickness=2)
            cv2.circle(view, (int(centre[0]), int(centre[1])), 3, (255, 255, 255), -1)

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
                cv2.line(view, (int(ref[0]), int(ref[1])), (int(centre[0]), int(centre[1])), (0, 0, 255), 1)

            dt = time.perf_counter() - t0
            fps_times.append(dt)
            fps = 1.0 / (sum(fps_times) / len(fps_times)) if fps_times else 0.0

            mode_str = "DRY" if dry else "LIVE"
            put_text(view, f"fps {fps:5.1f}  loop {dt*1000:4.1f} ms  [{mode_str}]", (10, 28), (0, 255, 0))
            put_text(view, f"error {dist_px:6.1f} px  ~{dist_mm:5.1f} mm  speed {mv_speed:5.0f} mm/s",
                     (10, 52), (0, 200, 255))
            put_text(view, f"scale {mm_per_px:.4f} mm/px  ( + / - to tune )", (10, 76), (200, 200, 0))
            if finder.hsv is not None:
                put_text(view, f"HSV ({finder.hsv[0]:.0f},{finder.hsv[1]:.0f},{finder.hsv[2]:.0f})",
                         (10, 100), (255, 200, 0))
            if vel is not None:
                put_text(view, f"vel ({vel[0]:6.1f},{vel[1]:6.1f}) px/s", (10, 124), (255, 180, 0))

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
                tracker._t = None
                trail.clear()
                slot.clear()
                print("  reset")
            elif key == ord("d"):
                dry = not dry
                print("  dry =", dry)
            elif key == ord("c"):
                home = np.array(robot.pose())
                print("  home set:", " ".join(f"{v:.1f}" for v in home))
            elif key in (ord("+"), ord("=")):
                mm_per_px += 0.01
                print(f"  scale {mm_per_px:.4f} mm/px")
            elif key == ord("-"):
                mm_per_px = max(0.01, mm_per_px - 0.01)
                print(f"  scale {mm_per_px:.4f} mm/px")

    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        ctrl.join(timeout=2)
        cam.stop()
        cv2.destroyAllWindows()
        try:
            robot.ask("DisableRobot()")
            print("  robot disabled, bye")
        except Exception:
            print("  could not disable: use physical e-stop")

if __name__ == "__main__":
    main()