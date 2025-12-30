import os
import json
from PIL import Image

LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def convert(json_path, image_path, out_txt):
    with open(json_path) as f:
        data = json.load(f)

    img = Image.open(image_path)
    w, h = img.size

    lines = []
    for shape in data["shapes"]:
        label = shape["label"]
        if label not in LABELS:
            continue

        points = shape["points"]
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]

        x1, x2 = min(x_coords), max(x_coords)
        y1, y2 = min(y_coords), max(y_coords)

        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        cls = LABELS.index(label)
        lines.append(f"{cls} {xc} {yc} {bw} {bh}")

    with open(out_txt, "w") as f:
        f.write("\n".join(lines))


img_dir = "char_dataset/images"
label_dir = "char_dataset/labels"

for file in os.listdir(label_dir):
    if file.endswith(".json"):
        base = file.replace(".json", "")
        convert(
            f"{label_dir}/{file}",
            f"{img_dir}/{base}.jpg",
            f"{label_dir}/{base}.txt"
        )
