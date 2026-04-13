from ultralytics import YOLO
import cv2

# 🔥 LOAD YOUR TRAINED MODEL
model = YOLO("runs/detect/train3/weights/best.pt")

image_path = "fish.jpg"

results = model(image_path)

for r in results:
    annotated_frame = r.plot()

    for box in r.boxes:
        cls = int(box.cls[0])
        label = model.names[cls]
        print(f"Detected: {label}")

# Save output image (VERY IMPORTANT)
cv2.imwrite("output.jpg", annotated_frame)

cv2.imshow("Fish Detection", annotated_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()