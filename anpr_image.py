import cv2
from ultralytics import YOLO
import os

PLATE_MODEL = "best.pt"
CHAR_MODEL = "char_best.pt"

plate_model = YOLO(PLATE_MODEL)
char_model = YOLO(CHAR_MODEL)

CHAR_CLASSES = [
    '0','1','2','3','4','5','6','7','8','9',
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z'
]

def read_plate(image_path):
    img = cv2.imread(image_path)
    orig = img.copy()

    results = plate_model(img, conf=0.3, imgsz=640)

    plate_text = ""

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            plate_crop = img[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue

            # draw plate box
            cv2.rectangle(orig, (x1,y1), (x2,y2), (0,255,0), 2)

            # character detection
            char_results = char_model(plate_crop, conf=0.25, imgsz=64)

            chars = []
            for cr in char_results:
                for cbox in cr.boxes:
                    cls_id = int(cbox.cls[0])
                    x_char = int(cbox.xyxy[0][0])

                    if cls_id < len(CHAR_CLASSES):
                        chars.append((x_char, CHAR_CLASSES[cls_id]))

            # sort left → right
            chars = sorted(chars, key=lambda x: x[0])
            plate_text = "".join([c[1] for c in chars])

            cv2.putText(orig, plate_text, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imwrite("static/output.jpg", orig)

    if plate_text:
        print("✅ Number Plate:", plate_text)
        return plate_text
    else:
        print("❌ No valid number plate detected")
        return "Not Detected"
