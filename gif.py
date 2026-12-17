import cv2
from PIL import Image

START = 0.5     # seconds
LENGTH = 5      # seconds
WIDTH = 800     # pixels, keeps the file small
EVERY = 4       # use every 4th frame

cap = cv2.VideoCapture("results/count.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(START * fps))

frames = []
for i in range(int(LENGTH * fps)):
    ok, frame = cap.read()
    if not ok:
        break
    if i % EVERY != 0:
        continue
    h = int(frame.shape[0] * WIDTH / frame.shape[1])
    frame = cv2.resize(frame, (WIDTH, h))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frames.append(Image.fromarray(frame))
cap.release()

ms = int(1000 * EVERY / fps)
frames[0].save("results/demo.gif", save_all=True, append_images=frames[1:],
               duration=ms, loop=0, optimize=True)
print(f"saved results/demo.gif with {len(frames)} frames")