"""
lab_control.py - a hands-on console for the Dobot CR3 (V3 controller).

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
import csv
import os
import time
from datetime import datetime

ROBOT_IP = "192.168.5.1"   # confirm with the lead
CAMERA_INDEX = 0           # try 1 if the webcam does not open
SPEED_CAP = 20             # SpeedFactor can never go above this today
MAX_MM = 20                # biggest single nudge, in mm
MAX_DEG = 10               # biggest single nudge, in degrees
OUT_DIR = "captures"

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
        if dry:
            self.dash, self.move, self.feed = DryCalls(), DryCalls(), DryFeed()
        else:
            from dobot_api import DobotApiDashboard, DobotApiMove, DobotApiFeedBack
            print(f"Connecting to {ROBOT_IP} ...")
            self.dash = DobotApiDashboard(ROBOT_IP, 29999)
            self.move = DobotApiMove(ROBOT_IP, 30003)
            self.feed = DobotApiFeedBack(ROBOT_IP, 30004)
            print("Connected on ports 29999, 30003, 30004.")

    def state(self):
        """One snapshot of the robot, read from the feedback stream (port 30004)."""
        info = self.feed.feedBackData()
        if info is None:
            return None
        return {"mode": int(info["robot_mode"][0]),
                "enabled": int(info["enable_status"][0]),
                "error": int(info["error_status"][0]),
                "joints": [float(v) for v in info["q_actual"][0]],
                "pose": [float(v) for v in info["tool_vector_actual"][0]],
                "time_ms": int(info["time_stamp"][0])}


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


# ---------- commands ----------
def cmd_status(arm):
    s = arm.state()
    if s is None:
        print("   no feedback packet (is the robot in TCP/IP mode?)")
        return
    print(f"   mode      : {s['mode']} = {MODES.get(s['mode'], '?')}")
    print(f"   enabled   : {s['enabled']}    error flag: {s['error']}")
    print(f"   joints    : {fmt(s['joints'])}   (J1..J6, degrees)")
    print(f"   pose      : {fmt(s['pose'])}   (x y z mm, rx ry rz degrees)")
    print("   Same numbers, asked a second way (dashboard commands):")
    say(arm.dash.GetAngle())
    say(arm.dash.GetPose())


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
    print("   (after clearing an alarm you must enable the robot again)")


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
    cmd_status(arm)


def cmd_disable(arm):
    say(arm.dash.DisableRobot())


def cmd_speed(arm):
    v = int(ask_float(f"Global speed in percent (1 to {SPEED_CAP}): ", 1, SPEED_CAP))
    say(arm.dash.SpeedFactor(v))
    arm.speed = v


def cmd_nudge(arm):
    if arm.speed is None:
        print("   Set the speed first (command: speed).")
        return
    s = arm.state()
    if s is not None and s["enabled"] != 1:
        print("   The robot is not enabled yet (command: enable).")
        return
    print("Frame: 1 = joint,  2 = base frame (user 0),  3 = tool frame (tool 0)")
    frame = ask_choice("   frame (1/2/3): ", ["1", "2", "3"])
    offs = [0.0] * 6
    if frame == "1":
        j = int(ask_float("   joint number 1-6: ", 1, 6))
        offs[j - 1] = ask_float(f"   degrees (±{MAX_DEG}): ", -MAX_DEG, MAX_DEG)
        text = f"RelJointMovJ{tuple(offs)}"
        run = lambda: arm.move.RelJointMovJ(*offs)
    else:
        axis = ask_choice("   axis (x y z rx ry rz): ", AXES)
        lim = MAX_MM if axis in ("x", "y", "z") else MAX_DEG
        offs[AXES.index(axis)] = ask_float(f"   amount, {'mm' if lim == MAX_MM else 'degrees'} (±{lim}): ", -lim, lim)
        path = ask_choice("   path: l = straight line, j = joint-interpolated: ", ["l", "j"])
        name = ("RelMovL" if path == "l" else "RelMovJ") + ("User" if frame == "2" else "Tool")
        fn = getattr(arm.move, name)
        text = f"{name}{tuple(offs)} with frame index 0"
        run = lambda: fn(*offs, 0)
    print(f"About to send: {text}   at speed {arm.speed}%")
    if input("   Hands clear and e-stop in reach? Type y to send: ") != "y":
        return
    before = arm.state()
    say(run())
    say(arm.move.Sync())            # wait until the arm has finished moving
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
    log = os.path.join(OUT_DIR, "log.csv")
    new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "file", "mode"] + [f"j{i}" for i in range(1, 7)] + AXES)
        w.writerow([now.isoformat(timespec="milliseconds"), os.path.basename(path),
                    s["mode"] if s else ""] + (s["joints"] + s["pose"] if s else [""] * 12))
    print("   saved", path)
    return path


def cmd_camera(arm):
    cv2, cap = open_camera()
    if cap is None:
        return
    print("   Preview window: press s to save a frame, q to quit.")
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
    cap.release()
    cv2.destroyAllWindows()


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


# ---------- menu ----------
HELP = """
  status   what is the robot doing, where is it (reads two ways)
  power    PowerOn (takes ~10 s)
  clear    clear alarms (then enable again)
  enable   enter the load numbers and enable the arm
  speed    set global speed (capped)
  nudge    one small move: joint / base frame / tool frame
  watch    print live joints and pose while you move the arm
  drag     hand-guiding mode with live readout
  cam      live camera preview, press s to save frames
  record   save images + poses for a few seconds
  stop     stop the arm and clear the queue
  estop    software emergency stop
  disable  disable the robot
  help     show this list
  quit     leave
"""
COMMANDS = {"status": cmd_status, "power": cmd_power, "clear": cmd_clear, "enable": cmd_enable,
            "speed": cmd_speed, "nudge": cmd_nudge, "watch": cmd_watch, "drag": cmd_drag,
            "cam": cmd_camera, "record": cmd_record, "stop": cmd_stop, "estop": cmd_estop,
            "disable": cmd_disable}


def main():
    print("Dobot lab console. The physical emergency stop always comes first.")
    real = input("Connect to the real robot? (y = real, anything else = dry run, no robot): ").strip().lower() == "y"
    arm = Arm(dry=not real)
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
