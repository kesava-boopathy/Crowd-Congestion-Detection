from ultralytics import YOLO
import cv2
import time
import os

# =========================
# CONFIG
# =========================
video_path = "test/day/daylight2.mp4"
models_to_test = [
    "yolov5s.pt",
    "yolov8s.pt",
    "yolov8m.pt"
]

output_folder = "yolo_comparison_outputs"
os.makedirs(output_folder, exist_ok=True)

# =========================
# PROCESS EACH MODEL
# =========================
for model_name in models_to_test:

    print(f"\n==============================")
    print(f"Testing Model: {model_name}")
    print(f"==============================")

    model = YOLO(model_name)

    cap = cv2.VideoCapture(video_path)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_input = cap.get(cv2.CAP_PROP_FPS)

    output_path = os.path.join(output_folder, f"{model_name}_output.mp4")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps_input, (width, height))

    total_frames = 0
    total_people = 0

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, classes=[0], conf=0.4)

        annotated = results[0].plot()

        people_count = len(results[0].boxes)
        total_people += people_count
        total_frames += 1

        cv2.putText(
            annotated,
            f"People: {people_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        out.write(annotated)

    end_time = time.time()

    cap.release()
    out.release()

    total_time = end_time - start_time
    avg_fps = total_frames / total_time
    avg_people = total_people / total_frames if total_frames > 0 else 0

    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Average People per Frame: {avg_people:.2f}")
    print(f"Output Saved: {output_path}")

print("\nAll models tested successfully.")
