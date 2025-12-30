from flask import Flask, render_template, request
from ultralytics import YOLO
import cv2
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===================== MODEL PATHS =====================
PLATE_MODEL_PATH = "models/best.pt"
CHAR_MODEL_PATH  = "models/indian_char_best.pt"
# ======================================================

plate_model = YOLO(PLATE_MODEL_PATH)
char_model  = YOLO(CHAR_MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    plate_text = ""
    image_path = ""

    if request.method == "POST":
        file = request.files["image"]
        if file.filename == "":
            return render_template("index.html")

        image_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(image_path)

        img = cv2.imread(image_path)

        # ================= PLATE DETECTION =================
        plate_results = plate_model(img, conf=0.3)

        if len(plate_results[0].boxes) > 0:
            px1, py1, px2, py2 = map(
                int, plate_results[0].boxes.xyxy[0].cpu().numpy()
            )

            plate_crop = img[py1:py2, px1:px2]

            # save cropped plate
            crop_path = os.path.join(UPLOAD_FOLDER, "plate_crop.jpg")
            cv2.imwrite(crop_path, plate_crop)

            # ================= CHAR DETECTION =================
            char_results = char_model(plate_crop, conf=0.25)

            chars = []
            for box, cls in zip(
                char_results[0].boxes.xyxy,
                char_results[0].boxes.cls
            ):
                x1, y1, x2, y2 = map(int, box.cpu().numpy())
                label = char_model.names[int(cls)]
                chars.append((x1, label))

            # sort left → right
            chars.sort(key=lambda x: x[0])
            plate_text = "".join([c[1] for c in chars])

            image_path = crop_path

    return render_template(
        "index.html",
        plate_text=plate_text,
        image=image_path
    )

if __name__ == "__main__":
    app.run(debug=True)
