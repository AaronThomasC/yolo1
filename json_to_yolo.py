import json
import os
import cv2

# CHANGE THIS ONLY IF NEEDED
IMAGE_DIR = r"char_dataset/images"
LABEL_DIR = r"char_dataset/labels"

os.makedirs(LABEL_DIR, exist_ok=True)

# 36 classes: 0–9 + A–Z
CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CLASS_MAP = {c: i for i, c in enumerate(CLASSES)}

def convert():
    files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(".json")]

    print(f"Found {len(files)} JSON files")

    for jf in files:
        json_path = os.path.join(IMAGE_DIR, jf)

        with open(json_path, "r") as f:
            data = json.load(f)

        img_path = os.path.join(IMAGE_DIR, jf.replace(".json", ".jpg"))
        if not os.path.exists(img_path):
            print("Missing image:", img_path)
            continue

        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        yolo_lines = []

        for shape in data["shapes"]:
            label = shape["label"].upper()

            if label not in CLASS_MAP:
                continue

            points = shape["points"]
            x_vals = [p[0] for p in points]
            y_vals = [p[1] for p in points]

            x_min, x_max = min(x_vals), max(x_vals)
            y_min, y_max = min(y_vals), max(y_vals)

            x_center = ((x_min + x_max) / 2) / w
            y_center = ((y_min + y_max) / 2) / h
            bw = (x_max - x_min) / w
            bh = (y_max - y_min) / h

            class_id = CLASS_MAP[label]

            yolo_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}"
            )

        if yolo_lines:
            txt_name = jf.replace(".json", ".txt")
            with open(os.path.join(LABEL_DIR, txt_name), "w") as out:
                out.write("\n".join(yolo_lines))

            print("Converted:", txt_name)

    print("\n✅ JSON → YOLO conversion complete")

if __name__ == "__main__":
    convert()
