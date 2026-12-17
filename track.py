import os
import csv
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

TRACKER = "my_tracker.yaml"  # try "bytetrack.yaml" and "botsort.yaml" too
name = TRACKER.replace(".yaml", "")

os.makedirs("results", exist_ok=True)

model = YOLO("yolo26m.pt")
cap = cv2.VideoCapture("data/people.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

out = cv2.VideoWriter(f"results/track_{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
t = max(1, w // 800)
scale = 1280 / w

nice = {}       # tracker id -> 1, 2, 3...
paths = {}
rows = []
n = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    r = model.track(frame, classes=[0], conf=0.2, imgsz=1280, max_det=1000,
                    tracker=TRACKER, persist=True, device=0, verbose=False)[0]

    people = 0
    if r.boxes.id is not None:
        ids = r.boxes.id.int().tolist()
        people = len(ids)

        for box, tid in zip(r.boxes.xyxy.tolist(), ids):
            if tid not in nice:
                nice[tid] = len(nice) + 1
            pid = nice[tid]

            x1, y1, x2, y2 = map(int, box)
            c = ((x1 + x2) // 2, (y1 + y2) // 2)   # centre, camera looks down

            paths.setdefault(pid, []).append(c)
            paths[pid] = paths[pid][-30:]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), t)
            cv2.putText(frame, str(pid), (x1 + 3, y1 + 18 * t), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6 * t, (0, 255, 0), t)
            cv2.circle(frame, c, 3 * t, (0, 0, 255), -1)

            p = paths[pid]
            for i in range(1, len(p)):
                cv2.line(frame, p[i - 1], p[i], (255, 0, 0), t)

    text = f"in frame: {people}   people so far: {len(nice)}"
    cv2.rectangle(frame, (0, 0), (w, 40 * t), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 28 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * t, (255, 255, 255), t)

    rows.append({"frame": n, "sec": round(n / fps, 2), "people": people, "ids": len(nice)})

    out.write(frame)
    if n == total // 2:
        cv2.imwrite(f"results/track_{name}.jpg", frame)

    cv2.imshow("tracking (q to stop)", cv2.resize(frame, None, fx=scale, fy=scale))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    n += 1

cap.release()
out.release()
cv2.destroyAllWindows()

with open(f"results/track_{name}.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)

print(f"{name}: frames {len(rows)}, people so far {len(nice)}")

sec = [r["sec"] for r in rows]
plt.figure(figsize=(10, 4))
plt.plot(sec, [r["people"] for r in rows], label="people in frame", color="steelblue")
plt.plot(sec, [r["ids"] for r in rows], label="people so far (ids)", color="gray")
plt.xlabel("time (s)")
plt.title(f"Tracking with {name}")
plt.legend()
plt.tight_layout()
plt.savefig(f"results/track_{name}.png", dpi=150)