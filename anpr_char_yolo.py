import cv2
from ultralytics import YOLO

PLATE_MODEL = YOLO("best.pt")
CHAR_MODEL = YOLO("char_best.pt")

def extract_plate_text(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return "Image error", None

    plate_results = PLATE_MODEL(img, conf=0.3, imgsz=960, verbose=False)

    for r in plate_results:
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            plate = img[y1:y2, x1:x2]

            # Character detection
            char_results = CHAR_MODEL(plate, conf=0.4, imgsz=320, verbose=False)

            chars = []
            for cr in char_results:
                for cbox in cr.boxes:
                    cx1,cy1,cx2,cy2 = map(int, cbox.xyxy[0])
                    cls = int(cbox.cls[0])
                    char = CHAR_MODEL.names[cls]

                    x_center = (cx1 + cx2) // 2
                    chars.append((x_center, char))

            if not chars:
                continue

            # Sort left → right
            chars = sorted(chars, key=lambda x: x[0])
            plate_text = "".join([c[1] for c in chars])

            # Draw plate box
            cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(img,plate_text,(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            cv2.imwrite("static/output.jpg", img)
            return plate_text, "static/output.jpg"

    return "No plate detected", None
