from ultralytics import YOLO
import cv2
import time

# =========================
# CONFIG
# =========================
video_path = "test/day/daylight2.mp4"

models_to_test = [
    #"yolov8n.pt",
    #"yolov8s.pt",
    "yolov8m.pt",
    "yolo11m.pt",  # uncomment if installed
]

conf_threshold = 0.4
device = "cpu"

# =========================
# TEST LOOP
# =========================

results_summary = []

for model_name in models_to_test:

    print("\n===================================")
    print(f"Testing Model: {model_name}")
    print("===================================")

    model = YOLO(model_name)
    model.to(device)

    cap = cv2.VideoCapture(video_path)

    total_frames = 0
    total_people = 0

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, classes=[0], conf=conf_threshold, verbose=False)

        people_count = len(results[0].boxes)
        total_people += people_count
        total_frames += 1

    cap.release()

    total_time = time.time() - start_time
    avg_fps = total_frames / total_time if total_time > 0 else 0
    avg_people = total_people / total_frames if total_frames > 0 else 0

    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Average People per Frame: {avg_people:.2f}")

    results_summary.append(
        f"{model_name} | FPS: {avg_fps:.2f} | Avg People: {avg_people:.2f}"
    )

# =========================
# SAVE TO TEXT FILE
# =========================

with open("yolo_comparison_results.txt", "w") as f:
    for line in results_summary:
        f.write(line + "\n")

print("\nResults saved to yolo_comparison_results.txt")
