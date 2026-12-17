import os
import csv
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

os.makedirs("results", exist_ok=True)

model = YOLO("yolo26m.pt")
cap = cv2.VideoCapture("data/people.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"video: {w}x{h}, {fps:.0f} fps, {total} frames")

out = cv2.VideoWriter("results/video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
t = max(2, w // 600)
scale = 1280 / w   # so the window fits the screen

rows = []
n = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # max_det: allow more than the default number of boxes in crowds
    r = model(frame, classes=[0], conf=0.2, imgsz=1280, max_det=1000,
              device=0, verbose=False)[0]
    people = len(r.boxes)

    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), t)

    cv2.putText(frame, f"people: {people}", (20, 40 * t),
                cv2.FONT_HERSHEY_SIMPLEX, t, (0, 255, 255), t * 2)

    rows.append({"frame": n, "sec": round(n / fps, 2), "people": people,
                 "ms": round(r.speed["inference"], 1)})

    out.write(frame)
    if n == total // 2:
        cv2.imwrite("results/video_frame.jpg", frame)

    cv2.imshow("video (q to stop)", cv2.resize(frame, None, fx=scale, fy=scale))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    n += 1

cap.release()
out.release()
cv2.destroyAllWindows()

with open("results/video.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)

counts = [r["people"] for r in rows]
avg_ms = sum(r["ms"] for r in rows) / len(rows)
print(f"frames: {len(rows)}, average {avg_ms:.1f} ms, about {1000 / avg_ms:.1f} fps")
print(f"people per frame: min {min(counts)}, max {max(counts)}")

sec = [r["sec"] for r in rows]
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax[0].plot(sec, counts, color="steelblue")
ax[0].set_ylabel("people in frame")
ax[0].set_title("People visible over time (yolo26m)")

ax[1].plot(sec, [r["ms"] for r in rows], color="gray")
ax[1].set_ylabel("inference (ms)")
ax[1].set_xlabel("time (s)")

plt.tight_layout()
plt.savefig("results/video.png", dpi=150)