"""
lab_control.py (v5) - a hands-on console for the Dobot CR3 (V3 controller).
v4: probe-tip tool (TCP), floor checked along the WHOLE path (not just the destination), swing command.
v5: red object following: mapcam (teach image-to-robot mapping) and follow (keep the object centred).

Setup (once):
  1. Download Dobot-Arm/TCP-IP-Python-V3 and put THIS file in the same folder as dobot_api.py.
  2. pip install numpy opencv-python
  3. The lead puts the robot in TCP/IP mode in DobotStudio Pro.
Run:   python lab_control.py

How it is built (read this once, it is the whole idea):
  - Three connections to the controller: dashboard (29999: enable, speed, status),
    move (30003: motion commands), feedback (30004: a stream of the robot's state).
  - Every command is a text message. The robot answers "ErrorID,{values},echo;"
    and ErrorID 0 means it worked.
  - Motion commands are QUEUED: they return at once. Sync() waits until the arm is done.
  - Every motion asks you to type y first, and is capped to small sizes.
"""
import contextlib
import csv
import io
import json
import math
import os
import threading
import time
from datetime import datetime

ROBOT_IP = "192.168.5.1"   # confirm with the lead
CAMERA_INDEX = 0           # find the right index with camtest.py
SPEED_CAP = 50             # the global speed can never be set above this
MOVE_RATIO = 30            # per-move speed/accel ratio sent WITH every move (percent)
MAX_MM = 20                # biggest single nudge, in mm
MAX_DEG = 10               # biggest single nudge, in degrees
OUT_DIR = "captures"
POSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poses.json")
MAX_GOTO_MM = 300          # biggest single absolute move of the tip, in mm (goxyz)
J5_MIN = 15                # refuse targets where |J5| is below this many degrees (wrist singularity)
TOOL_INDEX = 1             # tool coordinate system that holds the probe TIP (0 = flange centre, no probe)
FLOOR_MARGIN = 20          # mm kept above the stored floor
PATH_STEPS = 30            # waypoints checked along a move
PROBE_LEN_GUESS = 150      # mm, only used for rough checks while no tool is defined
ENVELOPE_DEFAULT = 100     # mm: assumed sideways reach of camera/frame from the probe axis until you set it

MODES = {1: "initialised", 2: "brake open", 3: "powered off", 4: "disabled",
         5: "enabled and idle", 6: "drag mode", 7: "running", 8: "recording",
         9: "ERROR (alarm)", 10: "paused", 11: "jogging"}
AXES = ["x", "y", "z", "rx", "ry", "rz"]


# ---------- stand-ins so you can practise with no robot ----------
class DryCalls:
    """Prints each command instead of sending it."""
    def __getattr__(self, name):
        def call(*args):
            print(f"   [dry-run] would send {name}{args}")
            return f"0,{{5}},{name}();"
        return call


class DryFeed:
    def feedBackData(self):
        return {"robot_mode": [5], "enable_status": [1], "error_status": [0],
                "q_actual": [[0.0, 0.0, -90.0, 0.0, 90.0, 0.0]],
                "tool_vector_actual": [[300.0, 0.0, 200.0, 180.0, 0.0, 0.0]],
                "time_stamp": [int(time.time() * 1000)]}


# ---------- the arm ----------
class Arm:
    def __init__(self, dry):
        self.dry = dry
        self.speed = None            # you must set the speed before any motion
        self.tool = 0                # active tool index: 0 = flange centre, >0 = probe tip (see: tool)
        self.probe_len = PROBE_LEN_GUESS
        self.radius = ENVELOPE_DEFAULT   # sideways reach of the end effector around the probe axis, mm
        if dry:
            self.dash, self.move, self.feed = DryCalls(), DryCalls(), DryFeed()
        else:
            self.connect()

    def connect(self):
        """(Re)open the three connections. Safe to call again after a dropped link."""
        from dobot_api import DobotApiDashboard, DobotApiMove, DobotApiFeedBack
        for name in ("dash", "move", "feed"):
            old = getattr(self, name, None)
            try:
                if old is not None and hasattr(old, "close"):
                    old.close()
            except Exception:
                pass
        print(f"Connecting to {ROBOT_IP} ...")
        self.dash = DobotApiDashboard(ROBOT_IP, 29999)
        self.move = DobotApiMove(ROBOT_IP, 30003)
        self.feed = DobotApiFeedBack(ROBOT_IP, 30004)
        # a stuck Sync() must not freeze the console: give up waiting after 30 s
        for api in (self.dash, self.move, self.feed):
            sock = getattr(api, "socket_dobot", None)
            if sock:
                try:
                    sock.settimeout(30)
                except Exception:
                    pass
        print("Connected on ports 29999, 30003, 30004.")

    def _nums(self, reply):
        """Pull the numbers out of a reply like 0,{1.5,2.5},GetAngle();"""
        import re
        m = re.search(r"\{(.*?)\}", str(reply))
        if not m or not m.group(1).strip():
            return []
        return [float(v) for v in m.group(1).split(",") if v.strip()]

    def state(self):
        """One snapshot of the robot. On the real robot this asks the dashboard port
        (29999), because the feedback stream (30004) gave garbage on this controller."""
        if self.dry:
            info = self.feed.feedBackData()
            pose = [float(v) for v in info["tool_vector_actual"][0]]
            if self.tool:
                pose[2] -= self.probe_len
            return {"mode": int(info["robot_mode"][0]),
                    "enabled": int(info["enable_status"][0]),
                    "error": int(info["error_status"][0]),
                    "joints": [float(v) for v in info["q_actual"][0]],
                    "pose": pose,
                    "time_ms": int(time.time() * 1000)}
        mode = self._nums(self.dash.RobotMode())
        joints = self._nums(self.dash.GetAngle())
        pose = self._nums(self.dash.sendRecvMsg(f"GetPose(User=0,Tool={self.tool})"))
        if len(mode) < 1 or len(joints) < 6 or len(pose) < 6:
            return None
        m = int(mode[0])
        return {"mode": m, "enabled": 1 if m in (5, 7) else 0,
                "error": 1 if m == 9 else 0,
                "joints": joints[:6], "pose": pose[:6],
                "time_ms": int(time.time() * 1000)}


def send_rel(arm, name, offs, frame_index=None):
    """Send one relative move with its speed AND acceleration written into the command.
    Actual speed = per-move ratio x the Playback speed set in the software x the global ratio
    (TCP/IP guide, 'Speed parameters'). Joint moves use SpeedJ/AccJ, linear moves SpeedL/AccL."""
    sp, ac = ("SpeedL", "AccL") if name.endswith(("LUser", "LTool")) else ("SpeedJ", "AccJ")
    args = ",".join(f"{o:.4f}" for o in offs)
    if frame_index is not None:
        args += f",{frame_index}"
    cmd = f"{name}({args},{sp}={MOVE_RATIO},{ac}={MOVE_RATIO})"
    return arm.move.sendRecvMsg(cmd)


def say(reply):
    print("   robot says:", str(reply).strip())


def fmt(values):
    return "  ".join(f"{v:9.2f}" for v in values)


def ask_float(prompt, lo, hi):
    while True:
        try:
            v = float(input(prompt))
        except ValueError:
            print("   please type a number")
            continue
        if lo <= v <= hi:
            return v
        print(f"   must be between {lo} and {hi}")


def ask_choice(prompt, options):
    while True:
        v = input(prompt).strip().lower()
        if v in options:
            return v
        print("   choose one of:", ", ".join(options))


# ---------- probe tip (tool), floor and path checks ----------
def quiet():
    """Hide the library's send/receive printing inside long sampling loops."""
    return contextlib.redirect_stdout(io.StringIO())


def ask_default(prompt, default, lo, hi):
    while True:
        raw = input(prompt).strip()
        if raw == "":
            return default
        try:
            v = float(raw)
        except ValueError:
            print("   please type a number or press Enter")
            continue
        if lo <= v <= hi:
            return v
        print(f"   must be between {lo} and {hi}")


def apply_tool(arm):
    """Make the probe-tip tool the controller's global tool. Tool() is a queued command and may be
    forgotten after enabling, so this is called again after every enable."""
    if arm.dry or arm.tool == 0:
        return
    say(arm.move.sendRecvMsg(f"Tool({arm.tool})"))


def read_pose(arm, tool):
    """Pose of the arm in the base frame for a given tool index, or None if that tool does not exist."""
    reply = arm.dash.sendRecvMsg(f"GetPose(User=0,Tool={tool})")
    first = str(reply).split(",")[0].strip()
    nums = arm._nums(reply)
    if first != "0" or len(nums) < 6:
        return None
    return nums[:6]


def detect_tool(arm):
    """At start-up: if tool TOOL_INDEX exists and differs from the flange, use it."""
    if arm.dry:
        return
    p0, pn = read_pose(arm, 0), read_pose(arm, TOOL_INDEX)
    if p0 is None or pn is None:
        print(f"   Tool {TOOL_INDEX} is not defined on the controller. Run: tool   (until then z means the flange centre)")
        return
    d = sum((a - b) ** 2 for a, b in zip(p0[:3], pn[:3])) ** 0.5
    if d < 1.0:
        print(f"   Tool {TOOL_INDEX} exists but sits at the flange centre. Run: tool   to set the probe tip.")
        return
    arm.tool, arm.probe_len = TOOL_INDEX, d
    arm.radius = load_poses().get("_tool", {}).get("radius", ENVELOPE_DEFAULT)
    print(f"   Using tool {TOOL_INDEX}: the probe tip is {d:.1f} mm from the flange. Poses now mean the TIP.")
    print(f"   Sides assumed to reach {arm.radius:g} mm from the probe axis (change with: envelope).")
    apply_tool(arm)


def fk(arm, joints, tool=None):
    """Pose of a tool (default: the active one) for these joint angles, asked from the controller."""
    t = arm.tool if tool is None else tool
    if arm.dry:
        return list(arm.state()["pose"])
    cmd = "PositiveSolution(" + ",".join(f"{v:.4f}" for v in joints) + f",0,{t})"
    reply = arm.dash.sendRecvMsg(cmd)
    first = str(reply).split(",")[0].strip()
    nums = arm._nums(reply)
    if first != "0" or len(nums) < 6:
        return None
    return nums[:6]


def tilt_deg(arm, joints):
    """Angle between the probe axis and straight down (0 = vertical), from the flange and tip positions."""
    if arm.dry or arm.tool == 0:
        return 0.0
    tip, fl = fk(arm, joints), fk(arm, joints, 0)
    if tip is None or fl is None:
        return 90.0                      # cannot tell: assume the worst
    v = [a - b for a, b in zip(tip[:3], fl[:3])]
    n = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
    if n < 1.0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, -v[2] / n))))


def envelope_drop(arm, joints):
    """How far BELOW the tip the lowest side of the end effector can reach at this tilt, in mm.
    The end effector is treated as a cylinder around the probe axis whose radius is the farthest
    sideways reach of the camera or frame. It is a cautious (never too small) estimate."""
    if arm.tool == 0 or arm.radius <= 0:
        return 0.0
    return arm.radius * math.sin(math.radians(min(90.0, tilt_deg(arm, joints))))


def floor_limit(arm, poses):
    """(lowest allowed z, None)  - a floor exists for the active tool
       (None, message)           - a floor exists but was stored for another tool
       (None, None)              - no floor stored at all"""
    fl = poses.get("_floor")
    if fl is None:
        return None, None
    ft = fl.get("tool", 0)
    if ft != arm.tool:
        return None, (f"the floor was stored for tool {ft}, but tool {arm.tool} is active. "
                      "Run: floor   (or: tool, which can convert it)")
    return fl["z"] + FLOOR_MARGIN, None


def path_problems(arm, j0, j1, limit, strict_end=True):
    """Walk a joint-interpolated move in PATH_STEPS small steps and ask the controller where the
    tip would be at each one. Report any point below the limit. A move that STARTS below the limit
    (for example from the packing pose) may only go up or sideways, never lower than where it started."""
    if limit is None:
        print("   NO FLOOR SET: this path is not checked against the table. Run: floor")
        return []
    zs = []
    with quiet():
        for i in range(PATH_STEPS + 1):
            t = i / PATH_STEPS
            q = [a + (b - a) * t for a, b in zip(j0, j1)]
            p = fk(arm, q)
            if p is None:
                return ["the controller could not compute the path"]
            zs.append(p[2] - envelope_drop(arm, q))
    allowed = min(limit, zs[0] - 2)
    low = min(zs)
    k = zs.index(low)
    print(f"   lowest point (tip and sides) along the move: {low:.0f} mm (at {100 * k // PATH_STEPS}% of the way); limit {allowed:.0f} mm")
    probs = []
    if low < allowed - 0.5:
        probs.append(f"the tip or the sides would dip to z = {low:.0f} mm at {100 * k // PATH_STEPS}% of the move (limit {allowed:.0f})")
    if strict_end and zs[-1] < limit - 0.5:
        probs.append(f"the destination z = {zs[-1]:.0f} mm is below the floor limit {limit:.0f}")
    return probs


def line_problems(arm, cur, target, limit):
    """Check a straight-line move by walking along it: reachable at every step, no wrist
    singularity, no sudden change of arm configuration, never below the limit."""
    probs = []
    prev = list(cur["joints"])
    zs = [cur["pose"][2] - envelope_drop(arm, cur["joints"])]
    with quiet():
        for i in range(1, PATH_STEPS + 1):
            t = i / PATH_STEPS
            p = [a + (b - a) * t for a, b in zip(cur["pose"], target)]
            q = ik(arm, p, prev)
            if q is None:
                probs.append(f"the straight line becomes unreachable {100 * i // PATH_STEPS}% of the way "
                             "(out of reach, a joint limit or a singularity)")
                break
            if abs(q[4]) < J5_MIN:
                probs.append(f"J5 would pass {q[4]:.0f} deg {100 * i // PATH_STEPS}% of the way (wrist singularity)")
                break
            jump = max(abs(a - b) for a, b in zip(q, prev))
            if jump > 25:
                probs.append(f"the arm would have to flip its configuration {100 * i // PATH_STEPS}% of the way")
                break
            prev = q
            zs.append(p[2] - envelope_drop(arm, q))
    if limit is not None:
        allowed = min(limit, zs[0] - 2)
        low = min(zs)
        if low < allowed - 0.5:
            probs.append(f"the tip or the sides would dip to z = {low:.0f} mm (limit {allowed:.0f})")
        if zs[-1] < limit - 0.5:
            probs.append(f"the destination (tip or sides) would be at z = {zs[-1]:.0f}, below the floor limit {limit:.0f}")
    else:
        print("   NO FLOOR SET: this path is not checked against the table. Run: floor")
    return probs


def nudge_problems(arm, cur, frame, offs, limit):
    """Reasons a nudge could take the tip under the floor limit."""
    if limit is None:
        print("   NO FLOOR SET: this nudge is not checked against the table. Run: floor")
        return []
    z0 = cur["pose"][2]
    side_cur = envelope_drop(arm, cur["joints"])
    allowed = min(limit, z0 - side_cur - 2)
    if frame == "1":
        tgt = [c + o for c, o in zip(cur["joints"], offs)]
        return path_problems(arm, cur["joints"], tgt, limit, strict_end=False)
    rot = math.radians(max(abs(offs[3]), abs(offs[4]), abs(offs[5])))
    swing = arm.probe_len * rot if arm.tool == 0 else 0.0     # with no tip defined, a rotation swings the probe
    side = 0.0
    if arm.tool and arm.radius > 0:        # the sides may swing lower when the probe tilts further
        th = min(90.0, tilt_deg(arm, cur["joints"]) + math.degrees(rot))
        side = arm.radius * math.sin(math.radians(th))
    if frame == "2":
        lowest = min(z0, z0 + offs[2]) - swing - side
    else:
        lowest = z0 - (offs[0] ** 2 + offs[1] ** 2 + offs[2] ** 2) ** 0.5 - swing - side   # cautious bound
    if lowest < allowed - 0.5:
        return [f"the tip could drop to z = {lowest:.0f} mm; the limit is {allowed:.0f}"]
    return []


# ---------- commands ----------
def cmd_status(arm):
    s = arm.state()
    if s is None:
        print("   no reply from the robot (is it in TCP/IP mode?)")
        return
    print(f"   mode      : {s['mode']} = {MODES.get(s['mode'], '?')}")
    print(f"   enabled   : {s['enabled']}    alarm: {'YES' if s['error'] else 'no'}")
    print(f"   joints    : {fmt(s['joints'])}   (J1..J6, degrees)")
    print(f"   pose      : {fmt(s['pose'])}   (x y z mm, rx ry rz degrees)")
    print(f"   tool      : {arm.tool} = {'probe TIP (poses are the tip)' if arm.tool else 'flange centre (the probe is NOT modelled: run tool)'}")
    if arm.tool:
        print(f"   envelope  : sides assumed within {arm.radius:g} mm of the probe axis; tilt now {tilt_deg(arm, s['joints']):.1f} deg")
    if abs(s["joints"][4]) < J5_MIN:
        print(f"   WARNING: J5 = {s['joints'][4]:.1f} deg is close to the wrist singularity (0).")
    if not arm.dry:
        try:
            say(arm.dash.GetErrorID())
        except Exception as e:
            print("   (GetErrorID not available:", e, ")")


def cmd_power(arm):
    if input("Send PowerOn? It takes about 10 s. Type y: ") != "y":
        return
    say(arm.dash.PowerOn())
    if not arm.dry:
        for i in range(10, 0, -1):
            print(f"   waiting {i} s ...", end="\r")
            time.sleep(1)
        print()


def cmd_clear(arm):
    say(arm.dash.ClearError())
    if hasattr(arm.dash, "Continue"):
        say(arm.dash.Continue())
    print("   (after clearing an alarm you must enable the robot again)")


def cmd_reconnect(arm):
    """Reopen all connections. Use this if a move got an empty reply or WinError 10053."""
    if arm.dry:
        print("   dry run: nothing to reconnect")
        return
    arm.connect()
    print("   Now run: clear, then enable, then try a small joint nudge.")


def cmd_enable(arm):
    print("Enter the load the lead gave you: probe + sensor + camera + bracket together.")
    print("Eccentric = how far the load's balance point is from the flange centre.")
    load = ask_float("   load weight in kg (0 if unknown): ", 0, 3)
    cx = ask_float("   eccentric X in mm: ", -500, 500)
    cy = ask_float("   eccentric Y in mm: ", -500, 500)
    cz = ask_float("   eccentric Z in mm: ", -500, 500)
    if input(f"EnableRobot({load},{cx},{cy},{cz})  type y to send: ") != "y":
        return
    say(arm.dash.EnableRobot(load, cx, cy, cz))
    time.sleep(1)
    apply_tool(arm)
    cmd_status(arm)


def cmd_disable(arm):
    say(arm.dash.DisableRobot())


def cmd_speed(arm):
    v = int(ask_float(f"Global speed in percent (1 to {SPEED_CAP}): ", 1, SPEED_CAP))
    say(arm.dash.SpeedFactor(v))
    arm.speed = v
    print(f"   Every move also carries its own ratio of {MOVE_RATIO}% (speed and acceleration).")
    print(f"   Real speed = {MOVE_RATIO}% x the Playback speed in DobotStudio x {v}%.")
    print("   NOTE: enabling resets the global speed. Run speed again after every enable.")


def cmd_nudge(arm):
    if arm.speed is None:
        print("   Set the speed first (command: speed).")
        return
    s = arm.state()
    if s is not None and s["enabled"] != 1:
        print("   The robot is not enabled yet (command: enable).")
        return
    print("Frame: 1 = joint,  2 = base frame (user 0),  3 = tool frame (the active tool)")
    frame = ask_choice("   frame (1/2/3): ", ["1", "2", "3"])
    offs = [0.0] * 6
    fi = 0
    if frame == "1":
        j = int(ask_float("   joint number 1-6: ", 1, 6))
        offs[j - 1] = ask_float(f"   degrees (±{MAX_DEG}): ", -MAX_DEG, MAX_DEG)
        text = f"RelJointMovJ{tuple(offs)}"
        run = lambda: send_rel(arm, "RelJointMovJ", offs)
    else:
        axis = ask_choice("   axis (x y z rx ry rz): ", AXES)
        lim = MAX_MM if axis in ("x", "y", "z") else MAX_DEG
        offs[AXES.index(axis)] = ask_float(f"   amount, {'mm' if lim == MAX_MM else 'degrees'} (±{lim}): ", -lim, lim)
        path = ask_choice("   path: l = straight line, j = joint-interpolated: ", ["l", "j"])
        name = ("RelMovL" if path == "l" else "RelMovJ") + ("User" if frame == "2" else "Tool")
        fi = arm.tool if frame == "3" else 0
        text = f"{name}{tuple(offs)} with frame index {fi}"
        run = lambda: send_rel(arm, name, offs, fi)
    if not any(abs(o) > 0 for o in offs):
        print("   amount is 0, nothing to do")
        return
    if s is not None:
        lim_z, msg = floor_limit(arm, load_poses())
        probs = [msg] if msg else nudge_problems(arm, s, frame, offs, lim_z)
        if probs:
            for pr in probs:
                print("   REFUSED:", pr)
            return
    print(f"About to send: {text}   at speed {arm.speed}%")
    if input("   Hands clear and e-stop in reach? Type y to send: ") != "y":
        return
    before = arm.state()
    reply = run()
    if not str(reply).strip() or str(reply).strip() in ("b\'\'", ""):
        print("   The motion port gave no reply, so the move was NOT sent.")
        print("   Type reconnect, then clear, then enable, and try again.")
        return
    say(reply)
    say(arm.move.Sync())            # wait until the arm has finished moving
    settle(arm)
    after = arm.state()
    if before and after:
        print("   change in joints:", fmt([a - b for a, b in zip(after["joints"], before["joints"])]))
        print("   change in pose  :", fmt([a - b for a, b in zip(after["pose"], before["pose"])]))


def cmd_watch(arm, seconds=None):
    if seconds is None:
        seconds = ask_float("Watch for how many seconds (1-120)? ", 1, 120)
    print("   Move the arm (jog in DobotStudio Pro or hand-guide). Ctrl+C to stop.")
    end = time.time() + seconds
    try:
        while time.time() < end:
            s = arm.state()
            if s:
                print(f"   joints {fmt(s['joints'])} | pose {fmt(s['pose'])}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("   stopped watching")


def cmd_drag(arm):
    print("Drag mode: the arm goes limp and YOU guide it by hand. Support the arm first.")
    if input("Type y to start drag mode: ") != "y":
        return
    say(arm.dash.StartDrag())
    try:
        cmd_watch(arm, 60)
    finally:
        say(arm.dash.StopDrag())
        print("   drag mode off")


def cmd_stop(arm):
    say(arm.dash.ResetRobot())
    print("   stopped and cleared the command queue")


def cmd_estop(arm):
    print("The PHYSICAL emergency stop is always your first choice.")
    if input("Send software EmergencyStop? Type y: ") == "y":
        say(arm.dash.EmergencyStop())


# ---------- camera ----------
def open_camera():
    try:
        import cv2
    except ImportError:
        print("   OpenCV missing. Run: pip install opencv-python")
        return None, None
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"   Could not open camera {CAMERA_INDEX}. Try another CAMERA_INDEX.")
        return None, None
    return cv2, cap


def save_frame(cv2, frame, arm):
    """Save the image and one line in captures/log.csv with the robot's pose at that moment."""
    os.makedirs(OUT_DIR, exist_ok=True)
    now = datetime.now()
    path = os.path.join(OUT_DIR, now.strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".png")
    cv2.imwrite(path, frame)
    s = arm.state() if arm else None
    row = [now.isoformat(timespec="milliseconds"), os.path.basename(path),
           s["mode"] if s else ""] + (s["joints"] + s["pose"] if s else [""] * 12)
    header = ["time", "file", "mode"] + [f"j{i}" for i in range(1, 7)] + AXES
    for name in ("log.csv", "log_locked_copy.csv"):
        log = os.path.join(OUT_DIR, name)
        try:
            new = not os.path.exists(log)
            with open(log, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(header)
                w.writerow(row)
            if name != "log.csv":
                print("   log.csv is open in another program (Excel?). Wrote to", name, "instead.")
            break
        except OSError:
            continue
    else:
        print("   WARNING: could not write any log row. Close log.csv in Excel.")
    print("   saved", path)
    return path


def cmd_camera(arm):
    cv2, cap = open_camera()
    if cap is None:
        return
    print("   Preview window: press s to save a frame, q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("   camera gave no frame")
                break
            cv2.imshow("camera  (s = save, q = quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                save_frame(cv2, frame, arm)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def cmd_record(arm):
    seconds = ask_float("Record for how many seconds (1-60)? ", 1, 60)
    hz = ask_float("Samples per second (1-5)? ", 1, 5)
    cv2, cap = open_camera()
    if cap is None:
        return
    print("   Move the arm now (jog or hand-guide). Each sample = one image + one pose row.")
    period, n, start = 1.0 / hz, int(seconds * hz), time.monotonic()
    for i in range(n):
        ok, frame = cap.read()
        if ok:
            save_frame(cv2, frame, arm)
        wait = start + (i + 1) * period - time.monotonic()
        if wait > 0:
            time.sleep(wait)
    cap.release()
    print(f"   done: {n} samples in {OUT_DIR}/ (see log.csv)")


def cmd_sweep(arm):
    """Record images + poses WHILE the arm does a short series of joint moves.
    One thread takes pictures; this thread sends the moves. Joint moves only."""
    if arm.speed is None:
        print("   Set the speed first (command: speed).")
        return
    s = arm.state()
    if s is not None and s["enabled"] != 1:
        print("   The robot is not enabled yet (command: enable).")
        return
    j = int(ask_float("   joint number 1-6: ", 1, 6))
    sign = 1 if ask_choice("   direction (+ or -): ", ["+", "-"]) == "+" else -1
    step = ask_float(f"   degrees per step (1 to {MAX_DEG // 2}): ", 1, MAX_DEG // 2)
    count = int(ask_float("   number of steps (1 to 4): ", 1, 4))
    back = ask_choice("   come back to the start afterwards? (y/n): ", ["y", "n"]) == "y"
    hz = ask_float("   images per second (1 to 4): ", 1, 4)
    moves = [sign * step] * count + ([-sign * step] * count if back else [])
    print(f"   Plan: joint {j}, {len(moves)} moves of {step} deg at speed {arm.speed}% "
          f"(total out: {count * step} deg), images at {hz}/s")
    if input("   Hands clear, camera cable free, e-stop in reach? Type y to start: ") != "y":
        return
    cv2, cap = open_camera()
    if cap is None:
        return
    stop = threading.Event()
    taken = [0]

    def sampler():
        period = 1.0 / hz
        nxt = time.monotonic()
        while not stop.is_set():
            ok, frame = cap.read()
            if ok:
                try:
                    save_frame(cv2, frame, arm)
                    taken[0] += 1
                except Exception as e:
                    print("   sampler error:", e)
            nxt += period
            wait = nxt - time.monotonic()
            if wait > 0:
                stop.wait(wait)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
        time.sleep(1.0)                      # a second of images before moving
        for k, d in enumerate(moves, 1):
            offs = [0.0] * 6
            offs[j - 1] = d
            reply = send_rel(arm, "RelJointMovJ", offs)
            if not str(reply).strip() or str(reply).strip() == "b''":
                print("   The motion port gave no reply, so this move was NOT sent. Stopping.")
                break
            arm.move.Sync()                  # wait until the arm has finished this move
            print(f"   move {k}/{len(moves)} done ({d:+.1f} deg)")
            time.sleep(0.5)
        time.sleep(1.0)                      # a second of images after the last move
    except KeyboardInterrupt:
        print("\n   interrupted: stopping the arm")
        try:
            say(arm.dash.ResetRobot())
        except Exception:
            pass
    finally:
        stop.set()
        t.join(timeout=5)
        cap.release()
    print(f"   done: {taken[0]} images + pose rows in {OUT_DIR}/ (see log.csv)")


def _robot_moved_ok(reply):
    r = str(reply).strip()
    return bool(r) and r != "b''" and r.startswith("0")


def cmd_verify(arm):
    """Automatic quality test of the Cartesian nudges (base frame and tool frame).
    Every test moves out and back. PASS needs: no alarm, the move did what was asked,
    and the arm returns to where it started."""
    if arm.speed is None:
        print("   Set the speed first (command: speed).")
        return
    s0 = arm.state()
    if s0 is None or s0["enabled"] != 1:
        print("   The robot is not enabled yet (command: enable).")
        return
    j5 = s0["joints"][4]
    if abs(j5) < 10 or abs(j5) > 170:
        print(f"   J5 is {j5:.1f} deg, too close to a wrist singularity. Nudge J5 to about 30 deg first.")
        return
    lim_z, msg = floor_limit(arm, load_poses())
    if msg:
        print("   REFUSED:", msg)
        return
    if lim_z is not None and s0["pose"][2] < lim_z + 25:
        print(f"   The tip is at z = {s0['pose'][2]:.0f} mm, too close to the floor limit {lim_z:.0f}. "
              "verify moves the tool down by 10 mm. Raise the arm by at least 25 mm above the limit first.")
        return
    d = 10.0      # mm for translations
    a = 5.0       # degrees for rotations
    tests = []
    for axis in ("x", "y", "z"):
        tests.append(("base", axis, d))
    for axis in ("x", "y", "z"):
        tests.append(("tool", axis, d))
    for axis in ("rx", "ry", "rz"):
        tests.append(("tool", axis, a))
    print(f"   Plan: {len(tests)} tests, each one out and back, speed {arm.speed}%.")
    print("   Base x,y,z +10 mm | tool x,y,z +10 mm | tool rx,ry,rz +5 deg. Takes a few minutes.")
    print("   First a joint refresh (J1 +2 then -2): the pose reading right after enable can be wrong.")
    if input("   Hands clear, camera cable free, e-stop in reach? Type y to start: ") != "y":
        return

    def joint_move(deg):
        offs = [0.0] * 6
        offs[0] = deg
        r = send_rel(arm, "RelJointMovJ", offs)
        if not _robot_moved_ok(r):
            return False
        arm.move.Sync()
        time.sleep(0.4)
        return True

    if not (joint_move(2.0) and joint_move(-2.0)):
        print("   Refresh move failed. Type reconnect, clear, enable and try again.")
        return

    def cart(frame, axis, amount):
        offs = [0.0] * 6
        offs[AXES.index(axis)] = amount
        name = "RelMovLUser" if frame == "base" else "RelMovLTool"
        r = send_rel(arm, name, offs, 0 if frame == "base" else arm.tool)
        if not _robot_moved_ok(r):
            return False
        arm.move.Sync()
        time.sleep(0.4)
        return True

    results = []
    start_all = arm.state()
    for frame, axis, amount in tests:
        b = arm.state()
        ok1 = cart(frame, axis, amount)
        m = arm.state()
        ok2 = ok1 and cart(frame, axis, -amount)
        e = arm.state()
        if not (ok1 and ok2) or b is None or m is None or e is None:
            results.append((frame, axis, amount, "FAIL", "move not accepted"))
            print(f"   {frame:4s} {axis:2s} FAIL: move not accepted. Stopping.")
            break
        if m["mode"] == 9 or e["mode"] == 9:
            results.append((frame, axis, amount, "FAIL", "alarm"))
            print(f"   {frame:4s} {axis:2s} FAIL: alarm. Stopping.")
            break
        dp = [mv - bv for mv, bv in zip(m["pose"], b["pose"])]
        back = [ev - bv for ev, bv in zip(e["pose"], b["pose"])]
        pos_back = max(abs(v) for v in back[:3])
        rot_back = max(abs(v) for v in back[3:])
        notes = []
        if axis in ("x", "y", "z"):
            if frame == "base":
                want = [0.0] * 3
                want[AXES.index(axis)] = amount
                err = max(abs(dp[i] - want[i]) for i in range(3))
                if err > 0.3:
                    notes.append(f"moved wrong: error {err:.2f} mm")
            else:
                norm = (dp[0] ** 2 + dp[1] ** 2 + dp[2] ** 2) ** 0.5
                if abs(norm - abs(amount)) > 0.3:
                    notes.append(f"moved {norm:.2f} mm, asked {abs(amount):.0f}")
            if max(abs(v) for v in dp[3:]) > 0.1:
                notes.append("orientation changed")
        else:
            if max(abs(v) for v in dp[:3]) > 0.5:
                notes.append(f"tip moved {max(abs(v) for v in dp[:3]):.2f} mm during a rotation")
            if max(abs(v) for v in dp[3:]) < 1.0:
                notes.append("orientation barely changed")
        if pos_back > 0.2 or rot_back > 0.2:
            notes.append(f"did not return: {pos_back:.2f} mm, {rot_back:.2f} deg")
        status = "PASS" if not notes else "FAIL"
        results.append((frame, axis, amount, status, "; ".join(notes)))
        print(f"   {frame:4s} {axis:2s} {status}  moved {fmt(dp)}   back-error {pos_back:.2f} mm {rot_back:.2f} deg"
              + (f"   <- {'; '.join(notes)}" if notes else ""))
    print("\n   SUMMARY")
    for frame, axis, amount, st, note in results:
        print(f"   {frame:4s} {axis:2s} {amount:+5.1f}  {st}  {note}")
    n_ok = sum(1 for r in results if r[3] == "PASS")
    print(f"   {n_ok}/{len(tests)} passed")
    fin = arm.state()
    if start_all and fin:
        drift = [f - st for f, st in zip(fin["pose"], start_all["pose"])]
        print("   total drift from the starting pose:", fmt(drift))


# ---------- saved poses and absolute moves ----------
def load_poses():
    try:
        with open(POSES_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def store_poses(poses):
    with open(POSES_FILE, "w") as f:
        json.dump(poses, f, indent=2)


def ready_for_motion(arm):
    if arm.speed is None:
        print("   Set the speed first (command: speed).")
        return None
    s = arm.state()
    if s is None or s["enabled"] != 1:
        print("   The robot is not enabled yet (command: enable).")
        return None
    return s


def check_target_joints(joints, poses_floor=None):
    """Return a list of reasons NOT to go to these joints (empty = fine)."""
    problems = []
    if abs(joints[4]) < J5_MIN:
        problems.append(f"J5 would be {joints[4]:.1f} deg: too close to the wrist singularity")
    return problems


def ik(arm, pose, near=None):
    """Ask the controller for the joint angles that reach this base-frame pose of the ACTIVE tool.
    'near' (joint angles) makes it pick the solution closest to those. None if it cannot."""
    if arm.dry:
        return list(arm.state()["joints"])
    cmd = "InverseSolution(" + ",".join(f"{v:.4f}" for v in pose) + f",0,{arm.tool}"
    if near:
        cmd += ",1,{" + ",".join(f"{v:.4f}" for v in near) + "}"
    cmd += ")"
    reply = arm.dash.sendRecvMsg(cmd)
    first = str(reply).split(",")[0].strip()
    nums = arm._nums(reply)
    if first != "0" or len(nums) < 6:
        return None
    return nums[:6]


def table_floor(poses):
    return poses.get("_floor", {}).get("z")


def settle(arm, timeout=240):
    """Wait until the arm has really stopped (mode 7 = running). Sync() alone can time out on long moves."""
    if arm.dry:
        return
    end = time.time() + timeout
    waited = False
    while time.time() < end:
        s = arm.state()
        if s is not None and s["mode"] != 7:
            break
        if not waited:
            print("   still moving, waiting for the arm to stop ...")
            waited = True
        time.sleep(0.5)
    time.sleep(0.3)


def run_absolute(arm, text, cmd, target_pose, target_joints=None):
    """Confirm, send one absolute move, wait for it, report how close it got."""
    print("About to send:", text, f"  at speed {arm.speed}%")
    if input("   Hands clear and e-stop in reach? Type y to send: ").strip().lower() != "y":
        return
    reply = arm.move.sendRecvMsg(cmd)
    if not _robot_moved_ok(reply):
        print("   The robot did not accept the move. Reply:", str(reply).strip() or "(nothing)")
        print("   If it is empty, type reconnect, then clear, then enable.")
        return
    say(reply)
    say(arm.move.Sync())
    settle(arm)
    s = arm.state()
    if s is None:
        return
    if target_joints is not None:
        err = max(abs(a - b) for a, b in zip(s["joints"], target_joints))
        print(f"   arrived. biggest joint error {err:.3f} deg")
    if target_pose is not None:
        err = max(abs(a - b) for a, b in zip(s["pose"][:3], target_pose[:3]))
        print(f"   tip error {err:.2f} mm")
    print(f"   now at joints {fmt(s['joints'])}")
    print(f"   now at pose   {fmt(s['pose'])}")


def cmd_tool(arm):
    """Tell the controller where the probe tip is, so poses, rotations and the floor all mean the TIP."""
    print("Tool = where the probe tip is, measured from the flange centre. After this, every pose is the")
    print("tip's pose, tilting pivots around the tip, and the floor is about the tip.")
    idx = int(ask_default(f"   tool index 1-9 [{TOOL_INDEX}]: ", TOOL_INDEX, 1, 9))
    how = ask_choice("   (d)efine it here with SetTool, or (u)se a tool you already made in DobotStudio? (d/u): ", ["d", "u"])
    offset = None
    if how == "d":
        z = ask_default(f"   distance flange centre -> tip along the flange's z axis, mm [{PROBE_LEN_GUESS}]: ",
                        PROBE_LEN_GUESS, 0, 400)
        x = ask_default("   sideways offset x, mm [0]: ", 0.0, -200, 200)
        y = ask_default("   sideways offset y, mm [0]: ", 0.0, -200, 200)
        rx = ask_default("   rx, deg [0]: ", 0.0, -180, 180)
        ry = ask_default("   ry, deg [0]: ", 0.0, -180, 180)
        rz = ask_default("   rz, deg [0]: ", 0.0, -180, 180)
        offset = [x, y, z, rx, ry, rz]
        cmd = f"SetTool({idx},{{{x:g},{y:g},{z:g},{rx:g},{ry:g},{rz:g}}})"
        if input(f"   {cmd}   type y to send: ").strip().lower() != "y":
            return
        if arm.dry:
            print("   [dry-run] SetTool not sent")
        else:
            reply = arm.dash.sendRecvMsg(cmd)
            if str(reply).split(",")[0].strip() != "0":
                print("   The controller did not accept SetTool (it needs controller V3.5.7 or newer).")
                print(f"   Make tool {idx} in DobotStudio Pro instead: Settings > Coordinate system > Tool, then run: tool  and choose u.")
                return
    if arm.dry:
        arm.tool = idx
        arm.probe_len = offset[2] if offset else PROBE_LEN_GUESS
        arm.radius = ask_default(f"   farthest sideways reach of the camera / frame from the probe axis, mm, round UP [{ENVELOPE_DEFAULT}]: ",
                                 ENVELOPE_DEFAULT, 0, 300)
        print(f"   [dry-run] tool {idx} would now be active")
        return
    p0, pn = read_pose(arm, 0), read_pose(arm, idx)
    if p0 is None or pn is None:
        print(f"   Tool {idx} does not exist on the controller yet.")
        return
    d = sum((a - b) ** 2 for a, b in zip(p0[:3], pn[:3])) ** 0.5
    print("   flange pose :", fmt(p0))
    print("   tip pose    :", fmt(pn))
    print(f"   the tip is {d:.1f} mm from the flange centre")
    if offset is not None:
        want = (offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2) ** 0.5
        print(f"   (you asked for {want:.1f} mm: {'matches' if abs(d - want) < 1.0 else 'DOES NOT MATCH, stop and tell me'})")
    arm.tool, arm.probe_len = idx, d
    apply_tool(arm)
    poses = load_poses()
    saved_r = poses.get("_tool", {}).get("radius", ENVELOPE_DEFAULT)
    print("   The probe is not a thin pole: the camera and frame stick out sideways. The checks treat the")
    print("   end effector as a cylinder around the probe axis. How far from the axis does the farthest part reach?")
    arm.radius = ask_default(f"   farthest sideways reach, mm, round UP [{saved_r:g}]: ", saved_r, 0, 300)
    poses["_tool"] = {"index": idx, "offset": offset, "radius": arm.radius,
                      "saved": datetime.now().isoformat(timespec="seconds")}
    fl = poses.get("_floor")
    cur = arm.state()
    if fl is not None and fl.get("tool", 0) == 0 and cur is not None:
        vertical = abs(abs(cur["pose"][3]) - 180) < 5 and abs(cur["pose"][4]) < 5
        if vertical:
            new = fl["z"] - d
            print(f"   The old floor was flange z = {fl['z']:.1f} mm. For the tip that is about z = {new:.1f} mm")
            print("   (valid only because the probe points straight down).")
            if input("   Convert the floor to this tip height? (y/n): ").strip().lower() == "y":
                poses["_floor"] = {"z": new, "tool": idx}
                print(f"   floor stored for tool {idx}: z = {new:.1f} mm")
        else:
            print("   The probe is not vertical now, so I cannot convert the floor. Run: floor   when it is.")
    store_poses(poses)
    print("   CHECK IT WITH YOUR EYES before trusting it:")
    print("   1. Lower the tip to about 30 mm above a mark on the table (nudge z, 10 mm at a time).")
    print("   2. nudge frame 3, axis rx, +15 degrees, then -15; then the same with ry.")
    print("   3. The tip must stay over the mark. If it swings sideways, the length or offset is wrong.")


def cmd_swing(arm):
    """Rotate the whole arm around the base axis. The tip moves along a circle at the same height."""
    cur = ready_for_motion(arm)
    if cur is None:
        return
    print("Swing: turn J1 (the whole arm around the base) and J6 by the same angle, so the tool keeps")
    print("pointing the same way. The tip moves along a circle at the same height and radius.")
    print("+ swings from the left side toward the front (toward you) and on to the right side; - swings toward the back.")
    p = cur["pose"]
    if not (abs(abs(p[3]) - 180) < 5 and abs(p[4]) < 5):
        print("   (the tool is not vertical, so its orientation will change during the swing)")
    d = ask_float("   degrees to swing (±150): ", -150, 150)
    if d == 0:
        print("   0 degrees, nothing to do")
        return
    tgt = list(cur["joints"])
    tgt[0] += d
    tgt[5] += d
    probs = []
    if abs(tgt[0]) > 355 or abs(tgt[5]) > 355:
        probs.append("J1 or J6 would leave its range (±360 deg)")
    probs += check_target_joints(tgt)
    poses = load_poses()
    lim, msg = floor_limit(arm, poses)
    if msg:
        probs.append(msg)
    else:
        probs += path_problems(arm, cur["joints"], tgt, lim, strict_end=False)
    end = fk(arm, tgt)
    if end is not None:
        print(f"   the tip would end at x {end[0]:.0f}  y {end[1]:.0f}  z {end[2]:.0f} mm")
    if probs:
        for pr in probs:
            print("   REFUSED:", pr)
        return
    if abs(d) > 40 and input("   That is a big swing. Is the whole area around the arm clear? Type yes: ").strip().lower() != "yes":
        return
    cmd = ("JointMovJ(" + ",".join(f"{v:.4f}" for v in tgt) + f",SpeedJ={MOVE_RATIO},AccJ={MOVE_RATIO})")
    run_absolute(arm, f"swing {d:+.1f} deg (J1 and J6)", cmd, None, tgt)


def cmd_floor(arm):
    s = arm.state()
    if s is None:
        return
    what = "probe tip" if arm.tool else "flange centre (the probe is NOT modelled; run: tool)"
    print("   Jog the arm so the LOWEST part of the probe, camera and bracket is about 30 mm above the table.")
    print(f"   Current z of the {what} = {s['pose'][2]:.1f} mm")
    if input(f"   Store this z as the floor? Nothing may go lower than floor + {FLOOR_MARGIN} mm. (y/n): ").strip().lower() != "y":
        return
    poses = load_poses()
    poses["_floor"] = {"z": s["pose"][2], "tool": arm.tool}
    store_poses(poses)
    print(f"   floor stored: z = {s['pose'][2]:.1f} mm for tool {arm.tool}")


def cmd_save(arm):
    s = arm.state()
    if s is None:
        print("   cannot read the robot")
        return
    name = input("   name for this pose (for example corner1, hover, home): ").strip().lower().replace(" ", "_")
    if not name or name.startswith("_"):
        print("   need a name (no leading underscore)")
        return
    poses = load_poses()
    if name in poses and input(f"   {name} already exists. Overwrite? (y/n): ").strip().lower() != "y":
        return
    poses[name] = {"joints": s["joints"], "pose": s["pose"], "tool": arm.tool,
                   "saved": datetime.now().isoformat(timespec="seconds")}
    store_poses(poses)
    print(f"   saved {name}: joints {fmt(s['joints'])}")
    print(f"                 pose   {fmt(s['pose'])}   (tool {arm.tool})")
    print("   (stored in", POSES_FILE + ")")


def cmd_poses(arm):
    poses = load_poses()
    names = [n for n in poses if not n.startswith("_")]
    if not names:
        print("   no saved poses yet. Move the arm, then use: save")
    for n in names:
        print(f"   {n:14s} joints {fmt(poses[n]['joints'])}")
    fl = poses.get("_floor")
    if fl is not None:
        print(f"   floor z = {fl['z']:.1f} mm for tool {fl.get('tool', 0)} (targets below floor + {FLOOR_MARGIN} mm are refused)")
    print(f"   active tool: {arm.tool} ({'probe tip' if arm.tool else 'flange centre'})")


def _floor_gate(arm, poses, hard):
    """Shared by go / gojoints. Returns False if the move must not happen."""
    for pr in hard:
        print("   REFUSED:", pr)
    return not hard


def cmd_go(arm):
    """Go to a saved pose by its JOINT angles (same arm posture every time). The whole path is checked."""
    cur = ready_for_motion(arm)
    if cur is None:
        return
    poses = load_poses()
    names = [n for n in poses if not n.startswith("_")]
    if not names:
        print("   no saved poses yet. Move the arm, then use: save")
        return
    print("   saved poses:", ", ".join(names))
    name = input("   go to which pose? ").strip().lower()
    if name not in poses:
        print("   no such pose")
        return
    tgt = poses[name]
    hard = check_target_joints(tgt["joints"])
    delta = [t - c for t, c in zip(tgt["joints"], cur["joints"])]
    biggest = max(abs(d) for d in delta)
    print("   joint change:", fmt(delta), f"  (biggest {biggest:.1f} deg)")
    soft = []
    lim, msg = floor_limit(arm, poses)
    if msg:
        soft.append(msg)
    else:
        soft += path_problems(arm, cur["joints"], tgt["joints"], lim)
    if not _floor_gate(arm, poses, hard):
        return
    if soft:
        for pr in soft:
            print("   FLOOR:", pr)
        if input("   Type PARK to go anyway (only to return to the packing pose, table clear, hand on the e-stop): ").strip() != "PARK":
            return
    if biggest > 40 and input("   That is a big swing. Is the whole area around the arm clear? Type yes: ").strip().lower() != "yes":
        return
    cmd = ("JointMovJ(" + ",".join(f"{v:.4f}" for v in tgt["joints"])
           + f",SpeedJ={MOVE_RATIO},AccJ={MOVE_RATIO})")
    run_absolute(arm, f"JointMovJ to {name}", cmd, None, tgt["joints"])


def cmd_gojoints(arm):
    """Go to joint angles you type (Enter keeps a joint). The whole path is checked against the floor."""
    cur = ready_for_motion(arm)
    if cur is None:
        return
    target = []
    for i, v in enumerate(cur["joints"], 1):
        while True:
            raw = input(f"   J{i} [{v:.1f}]: ").strip()
            if raw == "":
                target.append(v)
                break
            try:
                target.append(float(raw))
                break
            except ValueError:
                print("   please type a number or press Enter")
    hard = check_target_joints(target)
    delta = [t - c for t, c in zip(target, cur["joints"])]
    biggest = max(abs(d) for d in delta)
    print("   joint change:", fmt(delta), f"  (biggest {biggest:.1f} deg)")
    soft = []
    poses = load_poses()
    lim, msg = floor_limit(arm, poses)
    if msg:
        soft.append(msg)
    else:
        soft += path_problems(arm, cur["joints"], target, lim)
    if not _floor_gate(arm, poses, hard):
        return
    if soft:
        for pr in soft:
            print("   FLOOR:", pr)
        if input("   Type PARK to go anyway (only to return to the packing pose, table clear, hand on the e-stop): ").strip() != "PARK":
            return
    if biggest > 40 and input("   That is a big swing. Is the whole area around the arm clear? Type yes: ").strip().lower() != "yes":
        return
    cmd = ("JointMovJ(" + ",".join(f"{v:.4f}" for v in target)
           + f",SpeedJ={MOVE_RATIO},AccJ={MOVE_RATIO})")
    run_absolute(arm, f"JointMovJ to {fmt(target)}", cmd, None, target)


def cmd_goxyz(arm):
    """Go to any base-frame pose of the ACTIVE tool. Enter keeps the current value of a coordinate.
    The whole path is checked, not only the destination."""
    cur = ready_for_motion(arm)
    if cur is None:
        return
    poses = load_poses()
    labels = ["x (mm)", "y (mm)", "z (mm)", "rx (deg)", "ry (deg)", "rz (deg)"]
    target = []
    for lab, v in zip(labels, cur["pose"]):
        while True:
            raw = input(f"   {lab} [{v:.1f}]: ").strip()
            if raw == "":
                target.append(v)
                break
            try:
                target.append(float(raw))
                break
            except ValueError:
                print("   please type a number or press Enter")
    dist = sum((t - c) ** 2 for t, c in zip(target[:3], cur["pose"][:3])) ** 0.5
    problems = []
    if dist > MAX_GOTO_MM:
        problems.append(f"the tip would move {dist:.0f} mm; the limit is {MAX_GOTO_MM} mm per command")
    path = ask_choice("   path: l = straight line, j = joint-interpolated: ", ["l", "j"])
    lim, msg = floor_limit(arm, poses)
    if msg:
        problems.append(msg)
    joints = ik(arm, target, cur["joints"])
    if joints is None:
        problems.append("the controller cannot reach that pose (out of reach, a singularity, or a joint limit)")
    else:
        problems += check_target_joints(joints)
        if not msg:
            if path == "l":
                problems += line_problems(arm, cur, target, lim)
            else:
                problems += path_problems(arm, cur["joints"], joints, lim)
    print(f"   tip moves {dist:.1f} mm")
    if joints is not None:
        print("   joints would change by:", fmt([t - c for t, c in zip(joints, cur["joints"])]))
    if problems:
        for pr in problems:
            print("   REFUSED:", pr)
        return
    name, sp, ac = ("MovL", "SpeedL", "AccL") if path == "l" else ("MovJ", "SpeedJ", "AccJ")
    cmd = (f"{name}(" + ",".join(f"{v:.4f}" for v in target)
           + f",User=0,Tool={arm.tool},{sp}={MOVE_RATIO},{ac}={MOVE_RATIO})")
    run_absolute(arm, f"{name} to {fmt(target)}", cmd, target, None)



def cmd_envelope(arm):
    """Change how far the camera / frame is assumed to stick out sideways from the probe axis."""
    print(f"   Now: {arm.radius:g} mm. Bigger = more cautious when the probe tilts near the table.")
    arm.radius = ask_default(f"   farthest sideways reach, mm, round UP [{arm.radius:g}]: ", arm.radius, 0, 300)
    poses = load_poses()
    poses.setdefault("_tool", {})["radius"] = arm.radius
    store_poses(poses)
    print(f"   stored: {arm.radius:g} mm")


# ---------- red object: find it, map the camera to the robot, follow it ----------
FOLLOW_RATIO = 60              # per-move speed/accel ratio (percent) for follow moves; real speed also scales with the global speed
FOLLOW_STEP_MM = 20            # STEP CAP: the biggest single move follow may make per cycle
FOLLOW_ACC = 80                # acceleration ratio (percent) for follow moves: short, snappy steps
FOLLOW_GAIN = 0.6              # fraction of the measured error corrected per cycle (below 1 = no overshoot)
FOLLOW_DEADBAND_PX = 15        # errors smaller than this are ignored (no jitter)
FOLLOW_BOX_INSET = 0           # mm kept inside the rectangle of the four saved corners (0 = the corners themselves)
FOLLOW_MIN_ABOVE_FLOOR = 120   # the tip must hover at least this far above the stored floor
FOLLOW_LOST_S = 15             # stop following when the object has been gone this long
MAP_STEP_MM = 20               # size of the two test moves in mapcam
RED_DEFAULTS = (110, 70, 300)  # saturation min, value min, min blob area (pixels)
FOLLOW_TARGET_PX = None        # None = centre of the image. Later: the pixel where the probe tip appears.


def find_red(cv2, frame, sat_min, val_min, min_area):
    """Red blobs in a BGR frame, biggest first. Each: dict(x, y, w, h, cx, cy, area). Also returns the mask."""
    import numpy as np
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, sat_min, val_min), (10, 255, 255))
    high = cv2.inRange(hsv, (170, sat_min, val_min), (180, 255, 255))   # red wraps around the hue circle
    mask = cv2.bitwise_or(low, high)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        m = cv2.moments(c)
        found.append(dict(x=x, y=y, w=w, h=h, cx=m["m10"] / m["m00"], cy=m["m01"] / m["m00"], area=area))
    found.sort(key=lambda o: -o["area"])
    return found, mask


# --- the maths, kept free of robot and camera so it can be tested alone ---
def solve_map(c0, c1, c2, step):
    """How the object moves in the image per mm of camera motion.
    c0 = object pixel before; c1 = after the camera moved +x by 'step' mm; c2 = after +y by 'step' mm.
    Returns A = [[a, b], [c, d]] with:  pixel change = A * (camera dx, dy)."""
    return [[(c1[0] - c0[0]) / step, (c2[0] - c0[0]) / step],
            [(c1[1] - c0[1]) / step, (c2[1] - c0[1]) / step]]


def map_problems(A):
    """Reasons not to trust a mapping. For a camera looking straight down, A is a scaled rotation
    (maybe mirrored): both columns the same length and at right angles."""
    (a, b), (c, d) = A
    s1, s2 = math.hypot(a, c), math.hypot(b, d)
    probs = []
    if min(s1, s2) < 0.4:
        probs.append(f"the object barely moved in the image ({s1:.2f} and {s2:.2f} px per mm): "
                     "use a bigger test move, or hover lower")
        return probs
    if not 0.7 <= s1 / s2 <= 1.43:
        probs.append(f"x and y give different image scales ({s1:.2f} vs {s2:.2f} px per mm)")
    if abs(a * d - b * c) < 0.6 * s1 * s2:
        probs.append("x and y moves are not at right angles in the image")
    return probs


def px_to_mm(A, e):
    """Camera move (mm, base frame x and y) that shifts the object by e pixels in the image."""
    (a, b), (c, d) = A
    det = a * d - b * c
    return (d * e[0] - b * e[1]) / det, (-c * e[0] + a * e[1]) / det


def follow_step(A, obj, target, gain=FOLLOW_GAIN, deadband=FOLLOW_DEADBAND_PX, cap=FOLLOW_STEP_MM):
    """One control decision. obj and target are pixels. Returns (dx, dy) in mm for the camera to move."""
    e = (target[0] - obj[0], target[1] - obj[1])
    if math.hypot(e[0], e[1]) < deadband:
        return 0.0, 0.0
    mx, my = px_to_mm(A, e)
    mx, my = mx * gain, my * gain
    n = math.hypot(mx, my)
    if n > cap:
        mx, my = mx * cap / n, my * cap / n
    return mx, my


def table_box(poses):
    """(xmin, xmax, ymin, ymax) of the four saved corners, pulled in by FOLLOW_BOX_INSET. None if a corner is missing."""
    xs, ys = [], []
    for n in ("corner1", "corner2", "corner3", "corner4"):
        p = poses.get(n)
        if p and "pose" in p:
            xs.append(p["pose"][0])
            ys.append(p["pose"][1])
    if len(xs) < 4:
        return None
    i = FOLLOW_BOX_INSET
    return min(xs) + i, max(xs) - i, min(ys) + i, max(ys) - i


def clamp_to_box(box, x, y):
    return min(max(x, box[0]), box[1]), min(max(y, box[2]), box[3])


# --- camera helpers ---
def red_window(cv2, title):
    cv2.namedWindow(title)
    for name, start, top in (("sat min", RED_DEFAULTS[0], 255), ("val min", RED_DEFAULTS[1], 255),
                             ("min area", RED_DEFAULTS[2], 5000)):
        cv2.createTrackbar(name, title, start, top, lambda v: None)


def red_params(cv2, title):
    return tuple(cv2.getTrackbarPos(n, title) for n in ("sat min", "val min", "min area"))


def fresh_frame(cap, flush=3):
    """The newest frame: the camera keeps a few old ones buffered while the arm moves."""
    for _ in range(flush):
        cap.grab()
    return cap.read()


def measure_object(cv2, cap, title, n=7):
    """Median pixel position of the biggest red blob over n fresh frames, or None if it was not seen reliably."""
    import statistics
    pts = []
    for _ in range(n):
        ok, frame = fresh_frame(cap, 1)
        if not ok:
            continue
        objs, _ = find_red(cv2, frame, *red_params(cv2, title))
        if objs:
            pts.append((objs[0]["cx"], objs[0]["cy"]))
        cv2.waitKey(1)
    if len(pts) < n // 2 + 1:
        return None
    return (statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts))


# --- one small safe move ---
def servo_move(arm, cur, target, limit, ratio, acc=None, wait_settle=True):
    """One small straight-line move of the active tool to target (x y z rx ry rz).
    Cheap checks first (reachable, no wrist singularity, no big joint change, above the floor), then MovL and wait.
    Returns (True, "") or (False, reason). Nothing is sent when it is False."""
    q = ik(arm, target, cur["joints"])
    if q is None:
        return False, "the controller cannot reach that point"
    if abs(q[4]) < J5_MIN:
        return False, f"J5 would be {q[4]:.0f} deg (wrist singularity)"
    if max(abs(a - b) for a, b in zip(q, cur["joints"])) > 15:
        return False, "the arm would have to change its joints by more than 15 deg"
    if limit is not None and target[2] - envelope_drop(arm, q) < limit - 0.5:
        return False, "it would go below the floor limit"
    cmd = ("MovL(" + ",".join(f"{v:.4f}" for v in target)
           + f",User=0,Tool={arm.tool},SpeedL={ratio},AccL={acc or ratio})")
    reply = arm.move.sendRecvMsg(cmd)
    if not _robot_moved_ok(reply):
        return False, f"the robot did not accept the move (reply: {str(reply).strip() or 'nothing'})"
    arm.move.Sync()
    if wait_settle:        # follow skips this: the 0.3 s pause and the state polling only add dead time
        settle(arm, 10)
    return True, ""


def hover_problems(arm, cur, lim, poses):
    """Everything that must be true before mapcam or follow may move the arm. Returns (problems, box)."""
    probs = []
    if arm.tool == 0:
        probs.append("the tip tool is not active (run: tool)")
    box = table_box(poses)
    if box is None:
        probs.append("save all four corners first (corner1 to corner4): they define the area follow may use")
    if lim is None:
        probs.append("no floor is stored (run: floor)")
    else:
        above = cur["pose"][2] - (lim - FLOOR_MARGIN)
        if above < FOLLOW_MIN_ABOVE_FLOOR:
            probs.append(f"the tip is only {above:.0f} mm above the floor; hover at least {FOLLOW_MIN_ABOVE_FLOOR} mm "
                         "above it (nudge z up, or goxyz)")
    tilt = tilt_deg(arm, cur["joints"])
    if tilt > 5:
        probs.append(f"the probe is tilted {tilt:.0f} deg; it must point straight down (within 5 deg)")
    if box is not None:
        x, y = cur["pose"][0], cur["pose"][1]
        if not (box[0] <= x <= box[1] and box[2] <= y <= box[3]):
            probs.append(f"the tip (x {x:.0f}, y {y:.0f}) is outside the table area x {box[0]:.0f}..{box[1]:.0f}, "
                         f"y {box[2]:.0f}..{box[3]:.0f}")
    return probs, box


def cmd_mapcam(arm):
    """Teach the script how the image relates to the robot: two small test moves, watching the red object."""
    cur = ready_for_motion(arm)
    if cur is None:
        return
    poses = load_poses()
    lim, msg = floor_limit(arm, poses)
    if msg:
        print("   REFUSED:", msg)
        return
    probs, box = hover_problems(arm, cur, lim, poses)
    if probs:
        for pr in probs:
            print("   REFUSED:", pr)
        return
    d = MAP_STEP_MM
    p0 = list(cur["pose"])
    for dx, dy in ((d, 0), (0, d)):
        if not (box[0] <= p0[0] + dx <= box[1] and box[2] <= p0[1] + dy <= box[3]):
            print("   REFUSED: the test move would leave the table area. Move the arm nearer the middle.")
            return
    cv2, cap = open_camera()
    if cap is None:
        return
    title = "mapcam"
    red_window(cv2, title)
    try:
        print("   Put the red object on the table where the camera sees it, away from the image edge.")
        print("   In the preview window: SPACE when the object is boxed, q to cancel. Use the sliders if needed.")
        while True:
            ok, frame = fresh_frame(cap, 1)
            if not ok:
                print("   camera gave no frame")
                return
            objs, mask = find_red(cv2, frame, *red_params(cv2, title))
            view = frame.copy()
            for o in objs[:1]:
                cv2.rectangle(view, (o["x"], o["y"]), (o["x"] + o["w"], o["y"] + o["h"]), (0, 255, 0), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                return
            if key == 32 and objs:
                break
        c0 = measure_object(cv2, cap, title)
        if c0 is None:
            print("   The object was not seen reliably. Improve the lighting or the sliders and try again.")
            return
        print(f"   object at pixel ({c0[0]:.0f}, {c0[1]:.0f}). The arm will now move {d} mm in +x, back, {d} mm in +y, back.")
        if input("   Hands clear and e-stop in reach? Type y to send: ").strip().lower() != "y":
            return
        results = []
        for dx, dy, label in ((d, 0, "+x"), (0, d, "+y")):
            tgt = [p0[0] + dx, p0[1] + dy] + p0[2:]
            ok, why = servo_move(arm, arm.state(), tgt, lim, FOLLOW_RATIO)
            if not ok:
                print("   REFUSED:", why)
                break
            c = measure_object(cv2, cap, title)
            back_ok, why2 = servo_move(arm, arm.state(), p0, lim, FOLLOW_RATIO)
            if not back_ok:
                print("   WARNING: could not return to the start:", why2)
                return
            if c is None:
                print(f"   The object was lost during the {label} move (out of view?). Try again nearer the image centre.")
                return
            print(f"   after {label} {d} mm the object was at pixel ({c[0]:.0f}, {c[1]:.0f})")
            results.append(c)
        if len(results) < 2:
            return
        A = solve_map(c0, results[0], results[1], d)
        for pr in map_problems(A):
            print("   WARNING:", pr)
        bad = bool(map_problems(A))
        print(f"   mapping: a camera move of 1 mm in x shifts the object by ({A[0][0]:+.2f}, {A[1][0]:+.2f}) px; "
              f"in y by ({A[0][1]:+.2f}, {A[1][1]:+.2f}) px")
        if bad and input("   Save it anyway? (y/n): ").strip().lower() != "y":
            return
        poses = load_poses()
        poses["_cam"] = {"A": A, "z": p0[2], "rz": p0[5], "step_mm": d,
                         "image": [int(frame.shape[1]), int(frame.shape[0])],
                         "saved": datetime.now().isoformat(timespec="seconds")}
        store_poses(poses)
        print("   saved. Next: follow (start with the dry run).")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def cmd_follow(arm):
    """Keep the red object in the middle of the image by moving the arm sideways (x and y only, height fixed)."""
    cur = ready_for_motion(arm)
    if cur is None:
        return
    poses = load_poses()
    cam = poses.get("_cam")
    if not cam:
        print("   REFUSED: run mapcam first (it teaches the script how the image relates to the robot).")
        return
    lim, msg = floor_limit(arm, poses)
    if msg:
        print("   REFUSED:", msg)
        return
    probs, box = hover_problems(arm, cur, lim, poses)
    if abs(cur["pose"][2] - cam["z"]) > 40:
        probs.append(f"mapcam was done at z = {cam['z']:.0f} mm and the tip is at {cur['pose'][2]:.0f}: run mapcam again here")
    rz_diff = abs((cur["pose"][5] - cam["rz"] + 180) % 360 - 180)
    if rz_diff > 10:
        probs.append(f"the tool is turned {rz_diff:.0f} deg from where mapcam was done: run mapcam again")
    if probs:
        for pr in probs:
            print("   REFUSED:", pr)
        return
    A = cam["A"]
    dry = input("   Dry run (show the moves, send nothing)? (y/n) [y]: ").strip().lower() != "n"
    print(f"   step cap {FOLLOW_STEP_MM} mm per cycle, gain {FOLLOW_GAIN}, deadband {FOLLOW_DEADBAND_PX} px, "
          f"height fixed at z = {cur['pose'][2]:.0f}")
    print(f"   area: x {box[0]:.0f}..{box[1]:.0f}, y {box[2]:.0f}..{box[3]:.0f}.  Stop: q or Esc in the window, or Ctrl+C.")
    if not dry:
        print(f"   Real moves: speed {arm.speed}% global x {FOLLOW_RATIO}% per move.")
        if input("   Hands clear and e-stop in reach? Type y to start: ").strip().lower() != "y":
            return
    cv2, cap = open_camera()
    if cap is None:
        return
    title = "follow (q or Esc = stop)"
    red_window(cv2, title)
    anchor = list(cur["pose"])          # z and the three angles stay exactly as they are now
    lost_since = None
    cycles = 0
    try:
        while True:
            ok, frame = fresh_frame(cap, 2)
            if not ok:
                print("   camera gave no frame")
                break
            h, w = frame.shape[:2]
            target_px = FOLLOW_TARGET_PX or (w / 2, h / 2)
            objs, mask = find_red(cv2, frame, *red_params(cv2, title))
            view = frame.copy()
            cv2.drawMarker(view, (int(target_px[0]), int(target_px[1])), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
            status = ""
            if objs:
                lost_since = None
                o = objs[0]
                cv2.rectangle(view, (o["x"], o["y"]), (o["x"] + o["w"], o["y"] + o["h"]), (0, 255, 0), 2)
                dx, dy = follow_step(A, (o["cx"], o["cy"]), target_px)
                if dx == 0.0 and dy == 0.0:
                    status = "centred"
                else:
                    now = arm.state()
                    if now is None:
                        status = "no robot state"
                    else:
                        nx, ny = clamp_to_box(box, now["pose"][0] + dx, now["pose"][1] + dy)
                        moved = math.hypot(nx - now["pose"][0], ny - now["pose"][1])
                        if moved < 1.0:
                            status = "at the edge of the table area"
                        else:
                            tgt = [nx, ny] + anchor[2:]
                            if dry:
                                status = f"would move ({nx - now['pose'][0]:+.1f}, {ny - now['pose'][1]:+.1f}) mm"
                            else:
                                done, why = servo_move(arm, now, tgt, lim, FOLLOW_RATIO, FOLLOW_ACC, wait_settle=False)
                                status = (f"moved ({nx - now['pose'][0]:+.1f}, {ny - now['pose'][1]:+.1f}) mm"
                                          if done else f"step refused: {why}")
                print(f"   object ({o['cx']:.0f}, {o['cy']:.0f}) px  ->  {status}")
            else:
                if lost_since is None:
                    lost_since = time.time()
                    print("   object lost: holding still")
                elif time.time() - lost_since > FOLLOW_LOST_S:
                    print(f"   object gone for {FOLLOW_LOST_S} s: stopping")
                    break
            cv2.putText(view, ("DRY RUN " if dry else "") + (status or "lost"), (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 0xFF
            cycles += 1
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print("\n   interrupted")
        if not dry:
            cmd_stop(arm)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    print(f"   follow ended after {cycles} cycles")


# ---------- menu ----------
HELP = """
  status   what is the robot doing, where is it (reads two ways)
  power    PowerOn (takes ~10 s)
  clear    clear alarms and resume (then enable again)
  reconnect  reopen the connections if a move gets an empty reply
  enable   enter the load numbers and enable the arm
  speed    set global speed (capped)
  nudge    one small move: joint / base frame / tool frame
  watch    print live joints and pose while you move the arm
  drag     hand-guiding mode with live readout
  cam      live camera preview, press s to save frames
  record   save images + poses for a few seconds (arm not moving by itself)
  sweep    joint moves AND image+pose recording together, one command
  verify   automatic test of every Cartesian nudge (base + tool), PASS/FAIL
  save     store the arm's current pose under a name (corner1, hover, home ...)
  poses    list saved poses
  go       move to a saved pose (joint-interpolated, with safety checks)
  goxyz    move to any x y z rx ry rz you type (reachability check first)
  gojoints move to six joint angles you type (Enter keeps a joint)
  floor    store a floor height (of the probe TIP once tool is set) so nothing goes lower
  tool     tell the controller where the probe tip is (do this first)
  envelope how far the camera/frame sticks out sideways (for tilt safety)
  swing    turn the whole arm around the base at constant height (for the right-hand corners)
  mapcam   teach the script how the camera image relates to the robot (red object on the table)
  follow   keep the red object centred in the image by moving the arm (dry run first)
  stop     stop the arm and clear the queue
  estop    software emergency stop
  disable  disable the robot
  help     show this list
  quit     leave
"""
COMMANDS = {"status": cmd_status, "reconnect": cmd_reconnect, "power": cmd_power, "clear": cmd_clear, "enable": cmd_enable,
            "speed": cmd_speed, "nudge": cmd_nudge, "watch": cmd_watch, "drag": cmd_drag,
            "cam": cmd_camera, "record": cmd_record, "sweep": cmd_sweep, "verify": cmd_verify, "save": cmd_save, "poses": cmd_poses, "go": cmd_go, "goxyz": cmd_goxyz, "gojoints": cmd_gojoints, "floor": cmd_floor, "tool": cmd_tool, "envelope": cmd_envelope, "swing": cmd_swing, "mapcam": cmd_mapcam, "follow": cmd_follow, "stop": cmd_stop, "estop": cmd_estop,
            "disable": cmd_disable}


def main():
    print("Dobot lab console. The physical emergency stop always comes first.")
    real = input("Connect to the real robot? (y = real, anything else = dry run, no robot): ").strip().lower() == "y"
    arm = Arm(dry=not real)
    detect_tool(arm)
    print(HELP)
    while True:
        try:
            word = input("\n> ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            word = "quit"
        if word in ("quit", "q", "exit"):
            if not arm.dry and input("Disable the robot before leaving? (y/n): ").strip().lower() == "y":
                cmd_disable(arm)
            break
        if word in ("help", "?", ""):
            print(HELP)
            continue
        fn = COMMANDS.get(word)
        if fn is None:
            print("   unknown command, type help")
            continue
        try:
            fn(arm)
        except KeyboardInterrupt:
            print("\n   interrupted")
        except Exception as e:
            print("   ERROR:", e)


if __name__ == "__main__":
    main()
