"""Find which camera index is which. Run:  python camtest.py
It tries camera numbers 0-5 with two Windows backends and saves one picture per
working camera into the folder camtest/. Open the pictures to see which is the
Logitech on the robot (cover its lens with your hand to be sure)."""
import os
import cv2

os.makedirs("camtest", exist_ok=True)
backends = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}
found = 0
for bname, backend in backends.items():
    for i in range(6):
        cap = cv2.VideoCapture(i, backend)
        if not cap.isOpened():
            print(f"{bname} index {i}: not available")
            cap.release()
            continue
        ok = False
        for _ in range(10):          # let auto-exposure settle
            ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            cv2.putText(frame, f"{bname} index {i}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            path = os.path.join("camtest", f"{bname}_{i}.png")
            cv2.imwrite(path, frame)
            print(f"{bname} index {i}: OK {w}x{h}  saved {path}")
            found += 1
        else:
            print(f"{bname} index {i}: opened but no picture")
        cap.release()
print(f"\n{found} working camera views saved in the camtest folder.")
