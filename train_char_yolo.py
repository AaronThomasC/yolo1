from ultralytics import YOLO

def main():
    # Load a small fast model (best for characters)
    model = YOLO("yolov8n.pt")

    model.train(
        data="char_dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        name="indian_char_detector",
        workers=4
    )

if __name__ == "__main__":
    main()
