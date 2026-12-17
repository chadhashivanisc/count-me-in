import os
import csv
import time
import cv2
import torch
import pynvml
import matplotlib.pyplot as plt
from ultralytics import YOLO

MY_COUNT = 46   # people I counted by hand (head visible)
RUNS = 30       # runs per model

os.makedirs("results", exist_ok=True)

pynvml.nvmlInit()
gpu = pynvml.nvmlDeviceGetHandleByIndex(0)

def watts():
    return pynvml.nvmlDeviceGetPowerUsage(gpu) / 1000

img = cv2.imread("data/test.jpg")
t = max(2, img.shape[1] // 400)

time.sleep(3)
idle = watts()
print(f"GPU idle power: {idle:.1f} W")

names = ["yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"]
rows = []

for name in names:
    model = YOLO(name + ".pt")
    for i in range(3):  # warm up
        model(img, classes=[0], imgsz=1280, device=0, verbose=False)

    torch.cuda.reset_peak_memory_stats()
    power = []
    start = time.time()

    for i in range(RUNS):
        r = model(img, classes=[0], conf=0.2, imgsz=1280, device=0, verbose=False)[0]
        power.append(watts())

    sec = (time.time() - start) / RUNS
    found = len(r.boxes)
    avg_w = sum(power) / len(power)

    row = {
        "model": name,
        "people": found,
        "accuracy_%": round(found / MY_COUNT * 100, 1),
        "ms": round(sec * 1000, 1),
        "fps": round(1 / sec, 1),
        "gpu_mb": round(torch.cuda.max_memory_allocated() / 1024**2),
        "watts": round(avg_w, 1),
        "joules": round(avg_w * sec, 2),
    }
    rows.append(row)
    print(row)

    # boxes only, no numbers
    out = img.copy()
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), t)

    text = f"{name}: {found} people"
    cv2.rectangle(out, (0, 0), (len(text) * 22 * t, 50 * t), (0, 0, 0), -1)
    cv2.putText(out, text, (20, 38 * t), cv2.FONT_HERSHEY_SIMPLEX, t, (255, 255, 255), t * 2)
    cv2.imwrite(f"results/{name}.jpg", out)

    del model
    torch.cuda.empty_cache()

with open("results/models.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

fig, ax = plt.subplots(2, 2, figsize=(10, 7))

ax[0, 0].bar(names, [r["people"] for r in rows], color="steelblue")
ax[0, 0].bar_label(ax[0, 0].containers[0])
ax[0, 0].axhline(MY_COUNT, color="red", linestyle="--", label=f"hand count ({MY_COUNT})")
ax[0, 0].set_title("People detected")
ax[0, 0].legend(loc="lower right")

ax[0, 1].bar(names, [r["fps"] for r in rows], color="gray")
ax[0, 1].bar_label(ax[0, 1].containers[0])
ax[0, 1].set_title("Speed (FPS)")

ax[1, 0].bar(names, [r["gpu_mb"] for r in rows], color="gray")
ax[1, 0].bar_label(ax[1, 0].containers[0])
ax[1, 0].set_title("GPU memory (MB)")

ax[1, 1].bar(names, [r["joules"] for r in rows], color="gray")
ax[1, 1].bar_label(ax[1, 1].containers[0])
ax[1, 1].set_title("Energy per image (J)")

for a in ax.flat:
    a.margins(y=0.15)   # room for the numbers on top

fig.suptitle(f"YOLO26 sizes on a GTX 1650 laptop, imgsz 1280 (idle {idle:.0f} W)")
plt.tight_layout()
plt.savefig("results/models.png", dpi=150)