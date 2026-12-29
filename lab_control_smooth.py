"""
lab_control_smooth.py
---------------------
Prototype: smooth live camera + object-following for the Dobot CR3.

Architecture
------------
* Camera thread  : threaded reader (latest-wins frame), half-res colour detect,
  alpha-beta tracker with latency lead, draws overlay. Never blocks.
* Control thread : reads latest target from a thread-safe slot, clamps step,
  deadband, corner box and table clearance, then sends MovL at an
  error-dependent speed (far = fast, near = slow). Runs independently of the
  camera so the feed stays fluid while the arm moves.
* Main thread    : display + keys.

Safety
------
* table clearance (reused from lab_control_concise)
* corner-box clamp (corner1..corner4)
* max step per cycle (FOLLOW_STEP)
* deadband (FOLLOW_DEADBAND px)
* object-lost timeout
* dry-run mode (no robot motion) — starts dry by default
* Ctrl+C stops the arm

Run:  python lab_control_smooth.py
Prereqs: robot already on & enabled (run: on in lab_control_concise),
         camera mapped (run: map), corners saved.
"""

import csv
import json
import logging
import math
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# reuse the robot comms layer from the concise file
from lab_control_concise import (
    Robot, RobotError, Refused,
    rotation, pose_change, heights, check_table, numbers, show,
    AXES, TABLE_Z, CLEARANCE, WIDE_RADIUS, WIDE_LENGTH,
    MOVE_RATIO, BIG_MM, BIG_DEG,
    FOLLOW_SPEED, FOLLOW_ACC, FOLLOW_STEP, FOLLOW_GAIN, FOLLOW_DEADBAND,
    POSES_FILE, load_poses, store_poses, HERE, ROBOT_IP, CAMERA_INDEX, TOOL, LOAD_KG, START_SPEED,
    Port,
)

log = logging.getLogger("smooth")

# ---------------- tuning ----------------
DETECT_SCALE = 0.5          # detect on 320x240, scale centres back up
MIN_AREA_SMALL = 40         # blob area in small-res pixels (~150 at full res)
ALPHA = 0.6                 # tracker position gain
BETA = 0.15                 # tracker velocity gain
PREDICT_TAU = 0.08          # seconds to lead the object (camera + command latency)
PX_PER_MM_OVERRIDE = None   # set to override scale estimated from _cam["A"]

SPEED_MIN = 15              # min SpeedL % when very close
SPEED_MAX = 80              # max SpeedL % when far away
SPEED_D0 = 40.0             # mm at which speed is ~63% of max (tanh)
CYCLE_TIME = 0.05           # control-thread cycle (~20 Hz)
MIN_SEND_INTERVAL = 0.02    # don't flood the controller
STALE_TARGET_S = 0.5        # ignore targets older than this
LOST_TIMEOUT_S = 2.0        # stop moving if object unseen this long

# ---------------- command slot (thread safe, latest-wins) ----------------
class CommandSlot:
    def __init__(self):
        self._lock = threading.Lock()
        self._target = None   # np.array([x, y]) or None
        self._speed = 0.0
        self._ts = 0.0

    def put(self, target, speed):
        with self._lock:
            self._target = None if target is None else np.array(target, float).copy()
            self._speed = float(speed)
            self._ts = time.perf_counter()

    def get(self):
        with self._lock:
            if self._target is None:
                return None, 0.0, 0.0
            return self._target.copy(), self._speed, self._ts

    def clear(self):
        with self._lock:
            self._target = None

# ---------------- camera ----------------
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

# ---------------- colour finder ----------------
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

# ---------------- alpha-beta tracker ----------------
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

# ---------------- helpers ----------------
def speed_ramp(d_mm):
    """mm -> SpeedL percent. tanh: slow near target, fast far away."""
    return SPEED_MIN + (SPEED_MAX - SPEED_MIN) * math.tanh(d_mm / SPEED_D0)

def estimate_px_per_mm(cam_map):
    if PX_PER_MM_OVERRIDE is not None:
        return PX_PER_MM_OVERRIDE
    A = np.array(cam_map["A"], float)
    s = np.linalg.svd(A, compute_uv=False)
    return float(s.mean())

def draw_cross(img, c, color, size=12, thickness=2):
    x, y = int(c[0]), int(c[1])
    cv2.line(img, (x - size, y), (x + size, y), color, thickness)
    cv2.line(img, (x, y - size), (x, y + size), color, thickness)

def put_text(img, text, org, color=(0, 255, 0), scale=0.6, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

# ---------------- control thread ----------------
def control_loop(robot, slot, px_per_mm, low, high, tool_length, dry, stop_event):
    """Reads latest target and sends smooth MovL commands. Runs in its own thread."""
    last_send = 0.0
    lost_since = None

    log.info("control loop started (dry=%s)", dry)
    while not stop_event.is_set():
        target_xy, speed, ts = slot.get()
        now = time.perf_counter()

        if target_xy is None or (now - ts) > STALE_TARGET_S:
            if target_xy is None and lost_since is None:
                lost_since = now
            elif target_xy is None and lost_since is not None and now - lost_since > LOST_TIMEOUT_S:
                log.info("object lost too long, holding")
            time.sleep(0.01)
            continue
        lost_since = None  # object seen

        if now - last_send < MIN_SEND_INTERVAL:
            time.sleep(0.005)
            continue

        try:
            if robot.mode() != 5:
                time.sleep(0.02)
                continue

            cur = np.array(robot.pose())
            dx = target_xy[0] - cur[0]
            dy = target_xy[1] - cur[1]
            dist = math.hypot(dx, dy)

            deadband_mm = FOLLOW_DEADBAND / px_per_mm
            if dist < deadband_mm:
                continue

            if dist > FOLLOW_STEP:
                sc = FOLLOW_STEP / dist
                dx *= sc; dy *= sc
                dist = FOLLOW_STEP

            target = cur.copy()
            target[0] = cur[0] + dx
            target[1] = cur[1] + dy
            target[2:] = cur[2:]  # keep z, rx, ry, rz

            # corner box clamp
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
                cmd = ("MovL(" + numbers(target)
                       + f",User=0,Tool={TOOL},SpeedL={int(speed)},AccL={int(speed)})")
                code, _ = robot.motion.send(cmd)
                if code != "0":
                    log.warning("MovL rejected: %s", code)
                last_send = now
            else:
                log.info("dry move x %+5.1f y %+5.1f mm  speed %3.0f%%  dist %4.1f mm",
                         dx, dy, speed, dist)

        except Refused as e:
            log.warning("refused: %s", e)
        except RobotError as e:
            log.warning("robot error: %s", e)
        except Exception:
            log.exception("control loop error")

    log.info("control loop stopped")

# ---------------- main ----------------
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    robot = Robot()
    print("  connecting ...")
    robot.connect()
    print("  enabling (may take ~10 s if powered off) ...")
    robot.on()
    print("  ready. speed", robot.speed, "%")

    poses = load_poses()
    cam_map = poses.get("_cam")
    if not cam_map or "A" not in cam_map:
        raise RobotError("no _cam mapping. Run 'map' in lab_control_concise first")
    if not all(f"corner{i}" in poses for i in range(1, 5)):
        raise RobotError("save corner1..corner4 first")

    px_per_mm = estimate_px_per_mm(cam_map)
    pixels_to_mm = np.linalg.inv(np.array(cam_map["A"], float))
    print(f"  estimated scale: {px_per_mm:.2f} px/mm")

    corners = np.array([robot.pose(poses[f"corner{i}"]["joints"])[:2] for i in range(1, 5)])
    low, high = corners.min(axis=0), corners.max(axis=0)
    print(f"  corner box: x {low[0]:.0f}..{high[0]:.0f}, y {low[1]:.0f}..{high[1]:.0f}")

    home = np.array(robot.pose())
    print(f"  home pose: {show(home)}")

    dry = True              # start safe; press 'd' to toggle real moves
    slot = CommandSlot()
    stop_event = threading.Event()

    ctrl = threading.Thread(
        target=control_loop,
        args=(robot, slot, px_per_mm, low, high, robot.tool_length, dry, stop_event),
        daemon=True,
    )
    ctrl.start()

    cam = Cam(CAMERA_INDEX, 640, 480, 30)
    cam.start()

    finder = ColourFinder()
    tracker = AlphaBetaTracker()
    trail = deque(maxlen=60)
    fps_times = deque(maxlen=30)

    title = "smooth follow (click object | q quit | s save | r reset | d dry/live | c recenter)"
    cv2.namedWindow(title)
    frame_holder = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            finder.learn(frame_holder[0], x, y)

    cv2.setMouseCallback(title, on_mouse)

    print("  controls: click object to teach colour")
    print("            q quit   |   s save snapshot   |   r reset tracker")
    print("            d toggle dry/live   |   c recenter home to current pose")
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
            move_mm = pixels_to_mm @ err_vec
            d_mm = float(math.hypot(*move_mm))
            mv_speed = speed_ramp(d_mm) if d_mm > FOLLOW_DEADBAND / px_per_mm else 0.0

            # send absolute target to arm (aims at predicted position)
            target_xy = np.array([home[0] + move_mm[0], home[1] + move_mm[1]])
            slot.put(target_xy, mv_speed)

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
            put_text(view, f"error {np.linalg.norm(err_vec):6.1f} px  ~{d_mm:5.1f} mm  speed {mv_speed:3.0f}%",
                     (10, 52), (0, 200, 255))
            if finder.hsv is not None:
                put_text(view, f"HSV ({finder.hsv[0]:.0f},{finder.hsv[1]:.0f},{finder.hsv[2]:.0f})",
                         (10, 76), (200, 200, 0))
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
                tracker._t = None
                trail.clear()
                slot.clear()
                print("  reset")
            elif key == ord("d"):
                dry = not dry
                print("  dry =", dry)
            elif key == ord("c"):
                home = np.array(robot.pose())
                print("  home set:", show(home))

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