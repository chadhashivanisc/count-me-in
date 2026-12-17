import os
import csv
import cv2

TOL = 1.5   # seconds: a program crossing this close in time counts as a match

def load(path):
    with open(path) as f:
        return [(float(r["sec"]), r["dir"]) for r in csv.DictReader(f)]

prog = load("results/count_events.csv")
hand = load("results/hand_events.csv")

used = set()
missed = []
for t, d in hand:
    match = None
    for i, (pt, pd) in enumerate(prog):
        if i not in used and pd == d and abs(pt - t) <= TOL:
            match = i
            break
    if match is None:
        missed.append((t, d))
    else:
        used.add(match)

extra = [prog[i] for i in range(len(prog)) if i not in used]

print("missed by program (hand count has it):")
for t, d in missed:
    print(f"  {t:5.1f}s  {d}")
print("extra in program (hand count does not have it):")
for t, d in extra:
    print(f"  {t:5.1f}s  {d}")

os.makedirs("results/missed", exist_ok=True)
cap = cv2.VideoCapture("results/count.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
for t, d in missed:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    if ok:
        small = cv2.resize(frame, None, fx=0.5, fy=0.5)
        cv2.imwrite(f"results/missed/{d}_{t:.1f}s.jpg", small)
cap.release()
print("pictures saved in results/missed/")