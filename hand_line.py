import csv
import cv2

LINE = 0.5   # same as in count.py

cap = cv2.VideoCapture("data/people.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
ly = int(LINE * h)
scale = 1280 / w

events = []
paused = False
n = 0
frame = None

while True:
    if not paused or frame is None:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1

    view = frame.copy()
    cv2.line(view, (0, ly), (w, ly), (0, 255, 255), 6)
    view = cv2.resize(view, None, fx=scale, fy=scale)

    n_in = sum(1 for e in events if e["dir"] == "in")
    n_out = len(events) - n_in
    cv2.putText(view, f"IN {n_in}  OUT {n_out}   i=in o=out u=undo space=pause q=quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("hand count", view)

    key = cv2.waitKey(100) & 0xFF   # slow playback
    if key == ord("i"):
        events.append({"sec": round(n / fps, 2), "dir": "in"})
    elif key == ord("o"):
        events.append({"sec": round(n / fps, 2), "dir": "out"})
    elif key == ord("u") and events:
        events.pop()
    elif key == ord(" "):
        paused = not paused
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

with open("results/hand_events.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["sec", "dir"])
    wr.writeheader()
    wr.writerows(events)

n_in = sum(1 for e in events if e["dir"] == "in")
print(f"hand count: IN {n_in}, OUT {len(events) - n_in}, TOTAL {len(events)}")