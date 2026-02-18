from ultralytics import YOLO
import cv2
import numpy as np
import math
from sklearn.cluster import DBSCAN

# =========================
# LOAD MODEL
# =========================
model = YOLO("models/yolov8m.pt")

# =========================
# VIDEO INPUT
# =========================
cap = cv2.VideoCapture("test/day/daylight2.mp4")

original_fps = cap.get(cv2.CAP_PROP_FPS)
TARGET_FPS = 10
frame_skip = max(1, int(original_fps / TARGET_FPS))

# =========================
# PARAMETERS
# =========================
EPS = 0.6              # normalized distance threshold
MIN_SAMPLES = 3        # DBSCAN density parameter
CONGESTION_SIZE =3   # minimum people in cluster
PERSISTENCE_FRAMES = 5 # temporal stability

# =========================
# STATE VARIABLES
# =========================
frame_count = 0
last_annotated = None
congestion_counter = 0

# =========================
# MAIN LOOP
# =========================
while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # ==========================================
    # SKIP FRAMES (but display last processed)
    # ==========================================
    if frame_count % frame_skip != 0:
        if last_annotated is not None:
            cv2.imshow("Congestion Detection", last_annotated)
        else:
            cv2.imshow("Congestion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # =========================
    # YOLO DETECTION
    # =========================
    results = model(frame, conf=0.4, classes=[0])
    boxes = results[0].boxes
    annotated = results[0].plot()

    center_points = []
    box_heights = []

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Use foot point for better geometry
        cx = int((x1 + x2) / 2)
        cy = int(y2)

        center_points.append((cx, cy))
        box_heights.append(y2 - y1)

        cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

    congestion_detected = False

    # =========================
    # DBSCAN CLUSTERING
    # =========================
    if len(center_points) > 0:

        points = np.array(center_points)
        heights = np.array(box_heights)

        N = len(points)
        distance_matrix = np.zeros((N, N))

        for i in range(N):
            for j in range(N):
                if i == j:
                    continue

                d = np.linalg.norm(points[i] - points[j])

                h1 = heights[i]
                h2 = heights[j]

                if h1 == 0 or h2 == 0:
                    continue

                d_norm = d / math.sqrt(h1 * h2)
                distance_matrix[i, j] = d_norm

        clustering = DBSCAN(
            eps=EPS,
            min_samples=MIN_SAMPLES,
            metric='precomputed'
        ).fit(distance_matrix)

        labels = clustering.labels_
        unique_labels = set(labels)

        for label in unique_labels:

            if label == -1:
                continue

            cluster_indices = np.where(labels == label)[0]

            if len(cluster_indices) >= CONGESTION_SIZE:
                congestion_detected = True

                if congestion_counter >= PERSISTENCE_FRAMES:

                    cluster_points = points[cluster_indices]

                    cx = int(np.mean(cluster_points[:, 0]))
                    cy = int(np.mean(cluster_points[:, 1]))

                    radius = int(max(
                        np.linalg.norm(p - [cx, cy])
                        for p in cluster_points
                    ))

                    cv2.circle(
                        annotated,
                        (cx, cy),
                        radius + 25,
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        annotated,
                        "CONGESTION",
                        (cx - 60, cy - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

    # =========================
    # TEMPORAL STABILITY
    # =========================
    if congestion_detected:
        congestion_counter += 1
    else:
        congestion_counter = 0

    # =========================
    # DISPLAY COUNT
    # =========================
    cv2.putText(
        annotated,
        f"People: {len(center_points)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Save processed frame
    last_annotated = annotated.copy()

    cv2.imshow("Congestion Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
