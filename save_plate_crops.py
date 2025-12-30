import cv2
import os
from ultralytics import YOLO

# Load your trained plate detection model
model = YOLO("best.pt")   # ✅ Correct path (from your screenshot)

# Input images folder
INPUT_DIR = "raw_vehicle_images"
OUTPUT_DIR = "char_dataset/plates"

os.makedirs(OUTPUT_DIR, exist_ok=True)

count = 0

for img_name in os.listdir(INPUT_DIR):
    img_path = os.path.join(INPUT_DIR, img_name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    results = model(img)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        crop = img[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        save_path = os.path.join(OUTPUT_DIR, f"plate_{count}.jpg")
        cv2.imwrite(save_path, crop)
        count += 1

print(f"✅ Saved {count} plate crops to {OUTPUT_DIR}")
