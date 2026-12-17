import os
import cv2
from ultralytics import YOLO

os.makedirs("results", exist_ok=True)

model = YOLO("yolo26l.pt")
img = cv2.imread("data/test.jpg")

# class 0 = person
results = model(img, classes=[0], conf=0.2, imgsz=1280, device=0)
boxes = results[0].boxes
print("people:", len(boxes))

# thicker lines for big photos
t = max(2, img.shape[1] // 400)

for box in boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), t)

cv2.putText(img, f"people: {len(boxes)}", (40, 40 + 30 * t),
            cv2.FONT_HERSHEY_SIMPLEX, t, (0, 255, 255), t * 2)

cv2.imwrite("results/test.jpg", img)