"""
lab_control.py - drive the Dobot CR3 from one-line commands.

Switch the robot to TCP/IP mode in DobotStudio Pro, then:  python lab_control.py
It connects, enables, selects the probe tip and sets the speed by itself. Type help for the commands.

The pose is always the probe TIP: x y z in mm, rx ry rz in degrees, in the robot's base frame.
"""
import csv
import json
import logging
import logging.handlers
import re
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------- settings ----------
ROBOT_IP = "192.168.5.1"
CAMERA_INDEX = 0        # find the right index with camtest.py
TOOL = 2                # the probe-tip tool made in DobotStudio Pro
LOAD_KG = 1.0           # probe + camera + bracket
START_SPEED = 30        # global speed after start-up, percent

TABLE_Z = -17           # height of the table surface (tip z minus the measured gap to the table)
CLEARANCE = 20          # nothing may come closer to the table than this, mm
WIDE_RADIUS = 110       # how far the camera/frame sticks out sideways from the probe axis, mm
WIDE_LENGTH = 60        # how far below the flange the camera/frame ends, mm

MOVE_RATIO = 30         # speed and acceleration of normal moves, percent (multiplied by the global speed)
BIG_MM, BIG_DEG = 200, 60   # typed moves larger than this ask once (catches typos)

FOLLOW_SPEED, FOLLOW_ACC = 60, 80   # speed and acceleration of follow moves, percent
FOLLOW_STEP = 40        # largest single follow move, mm
FOLLOW_GAIN = 0.8       # fraction of the error corrected per move
FOLLOW_DEADBAND = 15    # errors smaller than this are ignored, pixels

HERE = Path(__file__).resolve().parent
POSES_FILE = HERE / "poses.json"
CAPTURES = HERE / "captures"
AXES = ["x", "y", "z", "rx", "ry", "rz"]
MODES = {3: "powered off", 4: "disabled", 5: "ready", 6: "drag mode", 7: "moving",
         8: "recording a drag path", 9: "ALARM", 10: "paused", 11: "jogging"}

HELP = """
  MOVE BY AN AMOUNT                      MOVE TO A PLACE
    z -20         20 mm down               go corner1       a saved pose
    x 50 y -30    both at once             go z 100         only z changes
    rx 10         tilt about the tip       go x 250 y -200
    tz 10         along the probe axis     go j1 90         one joint
    j1 15         turn one joint
    .             repeat the last line     jog              drive with the arrow keys

  POSES     save NAME    del NAME    list
  ROBOT     speed 40     drag        s (status)     on (recover + enable)     off
  CAMERA    cam          record 10 2 (10 s, 2 images/s, keeps running while you move the arm)
  OBJECT    map (click the object; once per height or tilt)     follow      follow dry

  Ctrl+C stops the arm.  Add ! to skip the table check:  z -10 !          quit
"""

log = logging.getLogger("robot")


class RobotError(Exception):
    """Something the user should read. Shown as one line."""


class Refused(RobotError):
    """A move that was not sent, because it is out of reach or too low."""


# ---------- geometry ----------
def rotation(rx, ry, rz):
    """Rotation matrix of a Dobot pose (Rz @ Ry @ Rx)."""
    (sx, sy, sz), (cx, cy, cz) = np.sin(np.radians([rx, ry, rz])), np.cos(np.radians([rx, ry, rz]))
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def pose_change(start, target):
    """target - start, with the angles taken the short way round (179 to -179 is 2 degrees)."""
    change = np.subtract(target, start)
    change[3:] = (change[3:] + 180) % 360 - 180
    return change


def heights(pose, tool_length):
    """Lowest z of the probe tip and of the wide camera/frame part, for one tip pose."""
    axis_z = rotation(*pose[3:])[2, 2]              # -1 = the probe points straight down
    flange_z = pose[2] - tool_length * axis_z
    wide_z = flange_z + min(0, WIDE_LENGTH * axis_z) - WIDE_RADIUS * np.sqrt(max(0, 1 - axis_z ** 2))
    return pose[2], wide_z


def check_table(path, tool_length, to_saved_pose=False):
    """Refuse a path that comes too close to the table. A path that already starts too low
    (or ends in a saved pose that is low) may go that low, but no lower."""
    z = np.array([heights(p, tool_length) for p in path])
    allowed = np.minimum(TABLE_Z + CLEARANCE, z[0])
    if to_saved_pose:
        allowed = np.minimum(allowed, z[-1])
    if (z.min(axis=0) < allowed - 1).any():
        part = int(np.argmin(z.min(axis=0) - allowed))
        gap = z[:, part].min() - TABLE_Z
        raise Refused(f"too low: the {['tip', 'camera/frame'][part]} would "
                      + (f"come within {gap:.0f} mm of the table" if gap > 0 else "hit the table")
                      + ". Add ! to do it anyway.")


def numbers(values):
    return ",".join(f"{v:.4f}" for v in values)


def show(pose):
    return "  ".join(f"{a} {v:.1f}" for a, v in zip(AXES, pose))


# ---------- robot ----------
class Port:
    """One text connection to the controller. Every reply looks like:  ErrorID,{values},Command();"""

    def __init__(self, number):
        try:
            self.socket = socket.create_connection((ROBOT_IP, number), timeout=5)
        except OSError:
            raise RobotError(f"cannot reach the robot at {ROBOT_IP}. "
                             "Check the cable and TCP/IP mode, then type: on") from None
        self.lock = threading.Lock()
        self.buffer = ""

    def send(self, command):
        """Send a command and return (error code, text between the braces)."""
        name = command.split("(")[0]
        with self.lock:
            log.info("> %s", command)
            try:
                self.socket.sendall(command.encode())
                while True:
                    while ";" not in self.buffer:
                        data = self.socket.recv(1024)
                        if not data:
                            raise OSError
                        self.buffer += data.decode(errors="replace")
                    reply, _, self.buffer = self.buffer.partition(";")
                    log.info("< %s", reply)
                    if name.lower() in reply.lower():       # skip an old reply left over after Ctrl+C
                        break
            except OSError:
                raise RobotError(f"no answer to {name}. Type: on") from None
        code, _, rest = reply.partition(",")
        return code.strip(), rest.partition("{")[2].partition("}")[0]


class Robot:
    def __init__(self):
        self.dash = self.motion = None
        self.speed = START_SPEED
        self.tool_length = 0.0

    # --- talking to the controller ---
    def connect(self):
        for old in (self.dash, self.motion):
            if old:
                old.socket.close()
        self.dash, self.motion = Port(29999), Port(30003)       # settings and questions; movements

    def ask(self, command, port=None):
        """Send one command and return the numbers in the reply."""
        code, values = (port or self.dash).send(command)
        if code != "0":
            raise RobotError(f"the robot refused {command.split('(')[0]} (error {code})")
        return [float(v) for v in values.split(",") if v.strip()]

    def mode(self):
        return int(self.ask("RobotMode()")[0])

    def alarms(self):
        return ", ".join(re.findall(r"\d+", self.dash.send("GetErrorID()")[1])) or "unknown"

    def joints(self):
        return self.ask("GetAngle()")

    def pose(self, joints=None, tool=TOOL):
        """Pose for these joints (default: where the arm is now). Computed from the joints because
        GetPose ignores its Tool argument on this controller."""
        q = self.joints() if joints is None else joints
        return self.ask(f"PositiveSolution({numbers(q)},0,{tool})")

    # --- power ---
    def on(self):
        """Clear alarms, enable, select the probe tip, set the speed."""
        self.connect()
        mode = self.mode()
        if mode == 9:
            print(f"  clearing alarm {self.alarms()}")
            self.ask("ClearError()")
        if mode in (9, 10):
            self.dash.send("continue()")
        if mode == 3:
            print("  powering on (about 10 s) ...")
            self.ask("PowerOn()")
            self.wait_for_mode(4, 5, seconds=20)
        self.ask(f"EnableRobot({LOAD_KG})")
        self.wait_for_mode(5, seconds=10)
        self.ask(f"Tool({TOOL})", self.motion)
        self.set_speed(self.speed)
        q = self.joints()
        self.tool_length = float(np.linalg.norm(np.subtract(self.pose(q)[:3], self.pose(q, tool=0)[:3])))
        if self.tool_length < 1:
            raise RobotError(f"tool {TOOL} has no length. Set the probe tip in DobotStudio Pro, then type: on")

    def wait_for_mode(self, *modes, seconds):
        end = time.time() + seconds
        while (mode := self.mode()) not in modes:
            if time.time() > end:
                raise RobotError(f"the robot is still '{MODES.get(mode, mode)}'. Check the e-stop, then type: on")
            time.sleep(0.2)

    def set_speed(self, percent):
        self.speed = int(np.clip(percent, 1, 100))
        self.ask(f"SpeedFactor({self.speed})")

    def stop(self):
        self.ask("ResetRobot()")

    # --- moving ---
    def move_line(self, target, speed=MOVE_RATIO, acc=MOVE_RATIO, force=False):
        """Straight line of the tip to a pose."""
        q = self.joints()
        start = np.array(self.pose(q))
        change = pose_change(start, target)
        steps = 1 + int(np.linalg.norm(change[:3]) // 40)
        for i in range(1, steps + 1):                   # is every part of the line reachable?
            point = start + change * i / steps
            point[3:] = (point[3:] + 180) % 360 - 180
            code, reply = self.dash.send(f"InverseSolution({numbers(point)},0,{TOOL},1,{{{numbers(q)}}})")
            if code != "0":
                raise Refused("out of reach" if i == steps else
                              "the straight line there is out of reach. Go around it in two moves")
            q = [float(v) for v in reply.split(",")]
        if not force:
            check_table([start, point], self.tool_length)
        self.run(f"MovL({numbers(point)},User=0,Tool={TOOL},SpeedL={speed},AccL={acc})",
                 lambda: pose_change(self.pose(), point))

    def move_joints(self, target, force=False, to_saved_pose=False):
        """Joint move. The tip follows a curve, so the whole path is checked against the table."""
        start, target = np.array(self.joints()), np.asarray(target, float)
        if not force:
            path = [self.pose(start + t * (target - start)) for t in np.linspace(0, 1, 31)]
            check_table(path, self.tool_length, to_saved_pose)
        self.run(f"JointMovJ({numbers(target)},SpeedJ={MOVE_RATIO},AccJ={MOVE_RATIO})",
                 lambda: self.joints() - target)

    def run(self, command, distance_left):
        """Send a move and wait until the arm is there. Asking again and again (instead of Sync)
        is what lets Ctrl+C stop the arm in the middle of a move."""
        mode = self.mode()
        if mode != 5:
            raise RobotError(f"the robot is '{MODES.get(mode, mode)}'. Type: on")
        self.ask(command, self.motion)
        last_active = time.time()
        while True:
            mode = self.mode()
            if mode == 9:
                raise RobotError(f"ALARM {self.alarms()}: the arm stopped. Type: on")
            if mode != 5:
                last_active = time.time()
            elif (left := np.abs(distance_left()).max()) < 0.5:
                return
            elif time.time() - last_active > 1:
                raise RobotError(f"the arm stopped {left:.1f} short of the target")
            time.sleep(0.02)


# ---------- files ----------
def load_poses():
    return json.loads(POSES_FILE.read_text()) if POSES_FILE.exists() else {}


def store_poses(poses):
    POSES_FILE.write_text(json.dumps(poses, indent=2))


def save_image(robot, frame):
    """Save a picture, and the robot's joints and pose at that moment in captures/log.csv."""
    CAPTURES.mkdir(exist_ok=True)
    now, mode, q = datetime.now(), robot.mode(), robot.joints()
    name = now.strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".png"
    cv2.imwrite(str(CAPTURES / name), frame)
    table = CAPTURES / "log.csv"
    is_new = not table.exists()
    with table.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time", "file", "mode"] + [f"j{i}" for i in range(1, 7)] + AXES)
        writer.writerow([now.isoformat(timespec="milliseconds"), name, mode, *q, *robot.pose(q)])
    return name


# ---------- movement commands ----------
MOVE = re.compile(r"(t[xyz]|r[xyz]|[xyz]|j[1-6])\s*([-+]?(?:\d+\.?\d*|\.\d+))")


def parse_move(text):
    """'x 50 y -20' -> {'x': 50, 'y': -20}. None if the text is not a move."""
    if MOVE.sub("", text).strip(" ,"):
        return None
    return {name: float(value) for name, value in MOVE.findall(text)} or None


def cmd_move(robot, parts, absolute, force):
    """Relative ('x 50') or absolute ('go x 250') move, of the tip or of the joints."""
    joint_move = all(name[0] == "j" for name in parts)
    if not joint_move and any(name[0] == "j" for name in parts):
        raise RobotError("move joints and x/y/z in separate commands")
    if absolute and any(name[0] == "t" for name in parts):
        raise RobotError("tx ty tz are relative: leave out 'go'")

    start = np.array(robot.joints() if joint_move else robot.pose())
    target = start.copy()
    for name, value in parts.items():
        if name[0] == "t":
            target[:3] += rotation(*start[3:])[:, "xyz".index(name[1])] * value
        else:
            i = int(name[1]) - 1 if joint_move else AXES.index(name)
            target[i] = value if absolute else target[i] + value

    change = np.abs(target - start if joint_move else pose_change(start, target))
    mm, deg = (0, change.max()) if joint_move else (np.linalg.norm(change[:3]), change[3:].max())
    if (mm > BIG_MM or deg > BIG_DEG) and input(f"  big move ({mm:.0f} mm, {deg:.0f} deg). Enter = go, n = cancel: "):
        return
    (robot.move_joints if joint_move else robot.move_line)(target, force=force)
    print(" ", show(robot.pose()))


def cmd_go(robot, name, force):
    pose = load_poses().get(name)
    if name.startswith("_") or not pose:
        raise RobotError(f"no pose called '{name}'. Type: list")
    robot.move_joints(pose["joints"], force, to_saved_pose=True)
    print(" ", show(robot.pose()))


def cmd_jog(robot):
    """One key press = one step. The arrows are as seen from the front of the table (x+ is left, y+ is toward you)."""
    import msvcrt                                   # Windows only
    keys = {"K": (0, 1), "M": (0, -1), "H": (1, -1), "P": (1, 1), "w": (2, 1), "s": (2, -1)}
    step = 20.0
    print("  arrows = x / y    w s = up / down    + - = step size    q = done")
    while True:
        print(f"\r  step {step:g} mm   {show(robot.pose())}      ", end="", flush=True)
        while msvcrt.kbhit():                       # forget keys pressed while the arm was moving
            msvcrt.getwch()
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):                 # arrow keys arrive as two characters
            key = msvcrt.getwch()
        elif key in "KMHP":                         # the plain letters are not arrows
            continue
        if key in ("q", "\x1b", "\x03"):
            print()
            return
        if key in "+=-":
            step = float(np.clip(step / 2 if key == "-" else step * 2, 1.25, 80))
        elif key in keys:
            axis, sign = keys[key]
            target = np.array(robot.pose())
            target[axis] += sign * step
            try:
                robot.move_line(target)
            except RobotError as error:
                print(f"\n  {error}")


def cmd_drag(robot):
    """Hand guiding. The table check does not work here: your hands are in charge."""
    input("  Hold the arm, then press Enter to release it. ")
    robot.ask("StartDrag()")
    done = threading.Event()

    def readout():
        while not done.wait(0.3):
            print(f"\r  {show(robot.pose())}   Enter = lock ", end="", flush=True)

    reader = threading.Thread(target=readout, daemon=True)
    reader.start()
    try:
        input()
    finally:
        done.set()
        reader.join()
        robot.ask("StopDrag()")
    print("  locked. Keep this pose with: save NAME")


# ---------- other commands ----------
def cmd_status(robot):
    mode, q = robot.mode(), robot.joints()
    pose = robot.pose(q)
    print(f"  {MODES.get(mode, mode)}{' ' + robot.alarms() if mode == 9 else ''}   speed {robot.speed}%")
    print(f"  tip     {show(pose)}")
    print("  joints  " + "  ".join(f"j{i} {v:.1f}" for i, v in enumerate(q, 1)))
    print(f"  table   the tip is {pose[2] - TABLE_Z:.0f} mm above it (limit {CLEARANCE} mm)")


def cmd_save(robot, name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise RobotError("give it a name, for example: save hover")
    poses, q = load_poses(), robot.joints()
    word = "replaced" if name in poses else "saved"
    poses[name] = {"joints": q, "pose": robot.pose(q), "tool": TOOL,
                   "saved": datetime.now().isoformat(timespec="seconds")}
    store_poses(poses)
    print(f"  {word} {name}: {show(poses[name]['pose'])}")


def cmd_delete(name):
    poses = load_poses()
    if name.startswith("_") or name not in poses:
        raise RobotError(f"no pose called '{name}'")
    del poses[name]
    store_poses(poses)
    print(f"  deleted {name}")


def cmd_list(robot):
    for name, pose in load_poses().items():
        if not name.startswith("_"):
            print(f"  {name:12s} {show(robot.pose(pose['joints']))}")


# ---------- camera ----------
class Camera:
    """'with Camera() as cam' opens the webcam and always closes it again.
    A thread keeps reading, so there are never old images waiting in a queue."""
    busy = False

    def __enter__(self):
        if Camera.busy:
            raise RobotError("the camera is busy recording")
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RobotError(f"cannot open camera {CAMERA_INDEX} (used by another program?)")
        Camera.busy = self.running = True
        self.image, self.count, self.new_image = None, 0, threading.Condition()
        self.thread = threading.Thread(target=self.keep_reading, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.running = False
        self.thread.join()
        self.cap.release()
        Camera.busy = False

    def keep_reading(self):
        while self.running:
            ok, image = self.cap.read()
            if ok:
                with self.new_image:
                    self.image, self.count = image, self.count + 1
                    self.new_image.notify_all()
            else:
                time.sleep(0.05)

    def frame(self):
        """An image taken after this call. (The next one may already be half exposed, so take the second.)"""
        with self.new_image:
            wanted = self.count + 2
            if not self.new_image.wait_for(lambda: self.count >= wanted, timeout=5):
                raise RobotError("the camera gives no images")
            return self.image.copy()


def cmd_camera(robot):
    print("  s = save an image    q = close")
    with Camera() as cam:
        while True:
            image = cam.frame()
            cv2.imshow("camera", image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                print("  saved", save_image(robot, image))
            if key in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


def cmd_record(robot, seconds=10.0, per_second=2.0):
    """Save images + poses in the background, so you can move the arm meanwhile."""
    def work():
        count, start = 0, time.time()
        try:
            with Camera() as cam:
                for i in range(int(seconds * per_second)):
                    time.sleep(max(0, start + i / per_second - time.time()))
                    save_image(robot, cam.frame())
                    count += 1
        except (RobotError, OSError) as error:
            print(f"\n  recording stopped: {error}")
        print(f"\n  recorded {count} images in captures/\n> ", end="", flush=True)

    if Camera.busy:
        raise RobotError("already recording")
    threading.Thread(target=work, daemon=True).start()
    print(f"  recording for {seconds:g} s. You can keep typing commands.")


# ---------- object: find it, map the camera, follow it ----------
class Finder:
    """A window that finds one coloured object. Click the object to teach its colour."""
    MIN_AREA = 150          # smaller spots are noise, pixels

    def __init__(self, title, colour=None, ignore=()):
        self.title, self.colour, self.ignore = title, colour, ignore
        self.last = None                            # where the object was in the previous image
        self.clicked = None
        cv2.namedWindow(title)
        cv2.setMouseCallback(title, self.on_mouse)

    def on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked = (x, y)

    def learn(self, image):
        """Take the colour (hue, saturation, brightness) around the clicked point."""
        (x, y), self.clicked = self.clicked, None
        patch = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3)
        self.colour = [float(v) for v in patch[np.argsort(patch[:, 1])[len(patch) // 2]]]
        self.last = np.array([x, y], float)

    def blobs(self, image):
        """Every spot with the object's colour, as (centre, area, box)."""
        hue, sat, val = self.colour
        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV).astype(int)
        hue_error = np.abs((hsv[..., 0] - hue + 90) % 180 - 90)         # hue is a circle of 180 steps
        match = (hue_error < 9) & (hsv[..., 1] > max(60, 0.55 * sat)) & (hsv[..., 2] > max(40, 0.4 * val))
        for x, y, w, h in self.ignore:
            match[y:y + h, x:x + w] = False
        mask = cv2.morphologyEx(match.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))       # fill glare spots
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
        return [(centre, area, box) for centre, (*box, area) in zip(centres[1:], stats[1:]) if area > self.MIN_AREA]

    def find(self, image):
        """Centre of the object in pixels, or None. Prefers big spots near the previous position."""
        if self.clicked:
            self.learn(image)
        if self.colour is None:
            return None

        def score(blob):
            centre, area, _ = blob
            return area if self.last is None else area / (1 + (np.linalg.norm(centre - self.last) / 80) ** 2)

        best = max(self.blobs(image), key=score, default=None)
        if best is None:
            return None
        self.last, _, (x, y, w, h) = best
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return self.last

    def show(self, image, text=""):
        """Draw the window and return the key pressed ('' if none)."""
        cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 160, 0), 2)
        cv2.imshow(self.title, image)
        key = cv2.waitKey(1) & 0xFF
        return "q" if key == 27 else chr(key) if key < 128 else ""

    def locate(self, cam):
        """Steady position: the median over 5 images. Also returns all spots seen in the last one."""
        points = []
        for _ in range(5):
            image = cam.frame()
            spots = self.blobs(image)
            if (point := self.find(image)) is not None:
                points.append(point)
        if len(points) < 3:
            raise RobotError("lost the object. Put it nearer the image centre and try again")
        return np.median(points, axis=0), spots


def cmd_map(robot, step=20):
    """Learn the object's colour and how the image moves when the arm moves (two small test moves).
    Saves the 2x2 matrix A, where  pixel shift = A @ (dx, dy in mm)."""
    print("  Put the object on the table. In the window: click it, then SPACE = start, q = cancel")
    home = np.array(robot.pose())
    with Camera() as cam:
        finder, key, seen = Finder("map"), "", None
        while key != " " or seen is None:
            image = cam.frame()
            seen = finder.find(image)
            key = finder.show(image, "click the object" if seen is None else "SPACE = start, or click again")
            if key == "q":
                return
        before, spots = finder.locate(cam)
        shifts = []
        for axis in (0, 1):
            target = home.copy()
            target[axis] += step
            robot.move_line(target)
            time.sleep(0.3)                         # let the arm stop shaking
            try:
                after, spots_after = finder.locate(cam)
            finally:
                robot.move_line(home)
            shifts.append((after - before) / step)
            # spots that stay put while the camera moves are parts of the robot itself
            spots = [spot for spot in spots
                     if any(np.linalg.norm(spot[0] - other[0]) < 5 for other in spots_after)]
    matrix = np.column_stack(shifts)
    large, small = np.linalg.svd(matrix, compute_uv=False)
    if small < 0.4 or large / small > 1.5:          # it barely moved, or x and y do not agree
        raise RobotError("the result looks wrong (did the object move?). Not saved, try again")
    poses = load_poses()
    poses["_cam"] = {"A": matrix.tolist(), "pose": home.tolist(), "colour": finder.colour,
                     "ignore": [[max(0, int(x) - 10), max(0, int(y) - 10), int(w) + 20, int(h) + 20]
                                for _, _, (x, y, w, h) in spots],
                     "saved": datetime.now().isoformat(timespec="seconds")}
    store_poses(poses)
    print(f"  mapped: 1 mm = {(large + small) / 2:.2f} pixels. "
          f"Ignoring {len(spots)} robot part(s) of the same colour. Now try: follow dry")


def cmd_follow(robot, dry=False):
    """Keep the object in the middle of the image. Moves x and y only, inside the four corners."""
    poses = load_poses()
    if "colour" not in poses.get("_cam", {}):
        raise RobotError("type map first")
    cam_map, home = poses["_cam"], np.array(robot.pose())
    change = np.abs(pose_change(cam_map["pose"], home))
    if change[2] > 40 or change[3:].max() > 10:
        raise RobotError(f"the height or angle changed since map (z {cam_map['pose'][2]:.0f}, "
                         f"rz {cam_map['pose'][5]:.0f}). Go back there or type map again")
    if not all(f"corner{i}" in poses for i in range(1, 5)):
        raise RobotError("save corner1 to corner4 first: they are the area follow stays in")
    corners = np.array([robot.pose(poses[f"corner{i}"]["joints"])[:2] for i in range(1, 5)])
    low, high = corners.min(axis=0), corners.max(axis=0)
    pixels_to_mm = np.linalg.inv(cam_map["A"])

    print("  following" + (" (dry run, the arm stays still)" if dry else "") + ".  q in the window or Ctrl+C = stop")
    with Camera() as cam:
        finder, key = Finder("follow", cam_map["colour"], cam_map["ignore"]), ""
        while key != "q":
            image = cam.frame()
            seen, text = finder.find(image), "object not found"
            if seen is not None:
                offset, text = np.array(image.shape[1::-1]) / 2 - seen, "centred"
                if np.linalg.norm(offset) > FOLLOW_DEADBAND:
                    move = pixels_to_mm @ offset * FOLLOW_GAIN
                    move *= min(1, FOLLOW_STEP / np.linalg.norm(move))
                    here = np.array(robot.pose()[:2])
                    target = np.clip(here + move, np.minimum(low, here), np.maximum(high, here))
                    text = f"move x {target[0] - here[0]:+.0f}  y {target[1] - here[1]:+.0f}"
                    if np.linalg.norm(target - here) < 1:
                        text = "edge of the table"
                    elif not dry:
                        try:
                            robot.move_line([*target, *home[2:]], FOLLOW_SPEED, FOLLOW_ACC)
                        except Refused as error:
                            text = str(error)
            key = finder.show(image, text)


# ---------- main loop ----------
def execute(robot, line):
    """Run one typed line."""
    force = line.endswith("!")
    line = line.rstrip("! ")
    word, _, rest = line.partition(" ")
    rest = rest.strip()
    if parts := parse_move(line):
        cmd_move(robot, parts, absolute=False, force=force)
    elif word == "go" and (parts := parse_move(rest)):
        cmd_move(robot, parts, absolute=True, force=force)
    elif word == "go":
        cmd_go(robot, rest, force)
    elif word == "jog":
        cmd_jog(robot)
    elif word == "drag":
        cmd_drag(robot)
    elif word == "save":
        cmd_save(robot, rest)
    elif word == "del":
        cmd_delete(rest)
    elif word == "list":
        cmd_list(robot)
    elif word == "speed" and rest.isdigit():
        robot.set_speed(int(rest))
        print(f"  speed {robot.speed}%")
    elif word in ("s", "status"):
        cmd_status(robot)
    elif word == "on":
        robot.on()
        cmd_status(robot)
    elif word == "off":
        robot.ask("DisableRobot()")
        print("  disabled")
    elif word == "cam":
        cmd_camera(robot)
    elif word == "record" and re.fullmatch(r"[\d. ]*", rest):
        cmd_record(robot, *map(float, rest.split()[:2]))
    elif word == "map":
        cmd_map(robot)
    elif word == "follow":
        cmd_follow(robot, dry=rest == "dry")
    elif word in ("help", "?"):
        print(HELP)
    else:
        print(f"  I don't know '{line}'. Type: help")


def main():
    handler = logging.handlers.RotatingFileHandler(HERE / "robot.log", maxBytes=2_000_000, backupCount=1)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

    robot, line, last = Robot(), "on", ""
    print("Connecting and enabling. Keep the physical e-stop in reach.")
    while line not in ("quit", "q", "exit"):
        try:
            if line:
                execute(robot, line)
        except KeyboardInterrupt:
            try:
                robot.stop()
                print("\n  STOPPED")
            except Exception:
                print("\n  could not send stop: use the physical e-stop")
        except RobotError as error:
            print(f"  {error}")
        except Exception as error:                  # a bug or a lost connection must not end the session
            log.exception("error in '%s'", line)
            print(f"  {type(error).__name__}: {error}   (details in robot.log)")
        finally:
            cv2.destroyAllWindows()
        try:
            line = input("\n> ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            line = "quit"
        if line == ".":
            line = last
        last = line or last
    if robot.dash:
        try:
            robot.ask("DisableRobot()")
            print("  robot disabled, bye")
        except RobotError as error:
            print(f"  not disabled: {error}")


if __name__ == "__main__":
    main()
