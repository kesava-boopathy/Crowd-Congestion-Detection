import os
import shutil
import numpy as np
from scipy.io import loadmat
from tqdm import tqdm
from scipy.spatial import KDTree
import cv2

# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET_ROOT = r"D:\ML project's\ShanghaiTech"   # <-- CHANGE THIS
OUTPUT_ROOT = r"D:\ML project's\ShanghaiYOLO"    # <-- CHANGE THIS

BETA = 0.4   # Adaptive scaling factor

# ==========================================================
# CREATE YOLO FOLDER STRUCTURE
# ==========================================================

for split in ["train", "val"]:
    os.makedirs(os.path.join(OUTPUT_ROOT, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_ROOT, "labels", split), exist_ok=True)

# ==========================================================
# PROCESS FUNCTION
# ==========================================================

def process_part(part_name):

    for mode in ["train_data", "test_data"]:

        image_folder = os.path.join(DATASET_ROOT, part_name, mode, "images")
        gt_folder = os.path.join(DATASET_ROOT, part_name, mode, "ground-truth")

        split = "train" if mode == "train_data" else "val"

        image_files = os.listdir(image_folder)

        for img_name in tqdm(image_files, desc=f"{part_name}-{mode}"):

            if not img_name.endswith(".jpg"):
                continue

            img_path = os.path.join(image_folder, img_name)
            gt_name = "GT_" + img_name.replace(".jpg", ".mat")
            gt_path = os.path.join(gt_folder, gt_name)

            if not os.path.exists(gt_path):
                continue

            # Copy image
            shutil.copy(img_path, os.path.join(OUTPUT_ROOT, "images", split, img_name))

            # Load image to get dimensions
            img = cv2.imread(img_path)
            h_img, w_img = img.shape[:2]

            # Load .mat file
            mat = loadmat(gt_path)
            points = mat["image_info"][0][0][0][0][0]

            if len(points) == 0:
                continue

            tree = KDTree(points)

            label_lines = []

            for point in points:

                x, y = point

                # Nearest neighbor distance
                distances, _ = tree.query(point, k=2)
                nearest_dist = distances[1] if len(distances) > 1 else 20

                box_size = BETA * nearest_dist

                w_box = box_size
                h_box = box_size

                x1 = max(0, x - w_box / 2)
                y1 = max(0, y - h_box / 2)
                x2 = min(w_img, x + w_box / 2)
                y2 = min(h_img, y + h_box / 2)

                x_center = ((x1 + x2) / 2) / w_img
                y_center = ((y1 + y2) / 2) / h_img
                w_norm = (x2 - x1) / w_img
                h_norm = (y2 - y1) / h_img

                label_line = f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
                label_lines.append(label_line)

            # Save YOLO label file
            label_path = os.path.join(
                OUTPUT_ROOT,
                "labels",
                split,
                img_name.replace(".jpg", ".txt")
            )

            with open(label_path, "w") as f:
                f.write("\n".join(label_lines))

# ==========================================================
# RUN CONVERSION
# ==========================================================

process_part("part_A")
process_part("part_B")

print("Conversion completed successfully.")
