import os
import csv
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

MODEL = "yolo26m.pt"
IMGSZ = 1280
TRACKER = "my_tracker.yaml"
LINE = 0.5          # line height: 0.5 = middle
ZONE = 0.03         # dead zone above and below the line (share of height)
SMOOTH = 5          # average of the last 5 positions
SAVE_VIDEO = True

os.makedirs("results", exist_ok=True)

model = YOLO(MODEL)
cap = cv2.VideoCapture("data/people.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if SAVE_VIDEO:
    out = cv2.VideoWriter("results/count.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
t = max(1, w // 800)
scale = 1280 / w

ly = int(LINE * h)
zone = int(ZONE * h)

ys = {}         # id -> recent y positions
state = {}      # id -> "up" or "down"
count_in = 0
count_out = 0
events = []
rows = []
n = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    r = model.track(frame, classes=[0], conf=0.2, imgsz=IMGSZ, max_det=1000,
                    tracker=TRACKER, persist=True, device=0, verbose=False)[0]

    if r.boxes.id is not None:
        for box, pid in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist()):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            ys.setdefault(pid, []).append(cy)
            ys[pid] = ys[pid][-SMOOTH:]
            y = sum(ys[pid]) / len(ys[pid])

            # only decide when clearly outside the dead zone
            if y < ly - zone:
                now = "up"
            elif y > ly + zone:
                now = "down"
            else:
                now = state.get(pid)

            before = state.get(pid)
            if before == "up" and now == "down":
                count_in += 1
                events.append({"sec": round(n / fps, 2), "id": pid, "dir": "in"})
            elif before == "down" and now == "up":
                count_out += 1
                events.append({"sec": round(n / fps, 2), "id": pid, "dir": "out"})
            if now:
                state[pid] = now

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), t)
            cv2.circle(frame, (cx, int(y)), 3 * t, (0, 0, 255), -1)

    cv2.line(frame, (0, ly), (w, ly), (0, 255, 255), 3 * t)
    cv2.line(frame, (0, ly - zone), (w, ly - zone), (0, 200, 200), t)
    cv2.line(frame, (0, ly + zone), (w, ly + zone), (0, 200, 200), t)

    text = f"IN: {count_in}   OUT: {count_out}   TOTAL: {count_in + count_out}"
    cv2.rectangle(frame, (0, 0), (w, 40 * t), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 28 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * t, (255, 255, 255), t)

    rows.append({"sec": round(n / fps, 2), "in": count_in, "out": count_out})

    if SAVE_VIDEO:
        out.write(frame)
    if n == total // 2:
        cv2.imwrite("results/count_frame.jpg", frame)
    if n % 30 == 0:
        print(f"frame {n}/{total}")

    cv2.imshow("counting (q to stop)", cv2.resize(frame, None, fx=scale, fy=scale))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    n += 1

cap.release()
if SAVE_VIDEO:
    out.release()
cv2.destroyAllWindows()

with open("results/count_events.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["sec", "id", "dir"])
    wr.writeheader()
    wr.writerows(events)

print(f"IN {count_in}, OUT {count_out}, TOTAL {count_in + count_out}")

sec = [r["sec"] for r in rows]
plt.figure(figsize=(10, 4))
plt.plot(sec, [r["in"] for r in rows], label=f"in ({count_in})", color="steelblue")
plt.plot(sec, [r["out"] for r in rows], label=f"out ({count_out})", color="gray")
plt.xlabel("time (s)")
plt.ylabel("people counted")
plt.title(f"People crossing the line ({MODEL}, imgsz {IMGSZ})")
plt.legend()
plt.tight_layout()
plt.savefig("results/count.png", dpi=150)