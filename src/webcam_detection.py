from collections import Counter
import time

import cv2
import torch
import yaml
from ultralytics import YOLO


with open("config.yaml", "r") as file:
    config = yaml.safe_load(file)

camera_index = config["camera_index"]
frame_width = config["frame_width"]
frame_height = config["frame_height"]
model_path = config["model_path"]
confidence = config["confidence"]
image_size = config["image_size"]
tracker = config["tracker"]
device = config["device"]
show_analytics = config["show_analytics"]

if device.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Check the PyTorch installation.")

model = YOLO(model_path)
model.to(device)

cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError(
        f"Unable to open camera {camera_index}. "
        "Make sure Camo Studio is running and the iPhone is connected."
    )

cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Device: {device}")
if device.startswith("cuda"):
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Camera: {width}x{height}")
print("Press Q to quit.")

unique_ids = set()
fps = 0.0
previous_time = time.perf_counter()

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Failed to read camera frame.")
            break

        results = model.track(
            source=frame,
            imgsz=image_size,
            device=device,
            conf=confidence,
            tracker=tracker,
            persist=True,
            verbose=False
        )

        result = results[0]
        boxes = result.boxes

        object_names = []

        if boxes is not None and len(boxes):
            class_ids = boxes.cls.int().cpu().tolist()

            object_names = [
                model.names[class_id]
                for class_id in class_ids
            ]

            if boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                unique_ids.update(ids)

        object_counts = Counter(object_names)
        current_objects = len(object_names)

        frame = result.plot()

        current_time = time.perf_counter()
        elapsed = current_time - previous_time

        if elapsed > 0:
            fps = 1 / elapsed

        previous_time = current_time

        if show_analytics:
            panel_x = 15
            panel_y = 15
            panel_width = 330
            panel_height = 155

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (panel_x, panel_y),
                (panel_x + panel_width, panel_y + panel_height),
                (15, 15, 15),
                -1
            )

            frame = cv2.addWeighted(
                overlay,
                0.45,
                frame,
                0.55,
                0
            )

            cv2.putText(
                frame,
                "YOLO26 | LIVE ANALYTICS",
                (panel_x + 12, panel_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (panel_x + 12, panel_y + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Objects: {current_objects}",
                (panel_x + 12, panel_y + 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Unique IDs: {len(unique_ids)}",
                (panel_x + 12, panel_y + 96),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            y = panel_y + 120

            for name, count in object_counts.items():
                if y > panel_y + panel_height - 5:
                    break

                cv2.putText(
                    frame,
                    f"{name}: {count}",
                    (panel_x + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA
                )

                y += 18

        cv2.imshow("YOLO26 + ByteTrack", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    cv2.destroyAllWindows()

print(f"Unique tracked IDs: {len(unique_ids)}")